---
title: "SGLang CUDA Graph 深度解析：从 Launch 瓶颈到 BCG、变长静态化、EP MoE 与重叠调度"
date: 2026-12-29 17:40:00
categories:
  - LLM Inference
  - Distributed Inference
tags:
  - SGLang
  - CUDA Graph
  - Breakable CUDA Graph
  - Chunked Prefill
  - MoE
  - Expert Parallelism
  - Overlap Scheduling
---

在 LLM 推理引擎中，即使单个算子（FlashAttention、CUTLASS GEMM、DeepGEMM）已经优化到接近硬件算力极限，端到端延迟依然可能被 **CPU 侧的 Kernel 发射开销（Launch Overhead）** 严重拖垮。**CUDA Graph** 是消除这一瓶颈的核心手段。

在 SGLang 中，CUDA Graph 早已不再只是“给 Decode 套个壳”，而是演化成了一套覆盖 **Decode、Prefill、投机解码（EAGLE）、MoE 专家并行（EP）甚至多模态 ViT** 的完整执行子系统。本文从底层硬件机制出发，结合 SGLang 的最新工程架构，系统拆解以下八个核心主题：

1. **为什么需要 CUDA Graph**：拆解不同层次的算子发射耗时，以及为何现代 Prefill 同样受限于 Launch 开销。
2. **SGLang 的两层架构**：Runner 与 Backend 解耦，对比 Full、Breakable（BCG）与 TC Piecewise 三种后端。
3. **变长输入如何静态化**：1D 拍平、Chunked Prefill 削峰与分桶 Padding 的协同机制。
4. **变长 KV Cache 与 `int *N` 底层哲学**：理解 CUDA Graph 到底“锁死了什么”，以及 Attention 如何借助 Paged KV Pool 与 Persistent Kernel 跑进静态图。
5. **Breakable CUDA Graph（BCG）底层原理**：零编译运行时断图、持久化边界缓冲与三重显存复用。
6. **多卡并行（TP / EP）下的 CUDA Graph**：当 MoE 选中的专家完全动态时，Dispatch、Compute 与 Combine 如何静态化。
7. **捕获禁忌、多流传染与 Overlap Scheduler 协同**：同步禁令、Fork-Join 捕获传染、`data_ptr()` 静默踩踏陷阱，以及异步重叠调度如何不写脏静态 Buffer。
8. **显存与冷启动优化、常用参数与排障三板斧**。

<!-- more -->

---

## 一、为什么需要 CUDA Graph：算一笔 Kernel Launch 账

一次 Transformer 前向传播并不是一个大算子，而是几十上百层乘以每层十几个碎算子（RMSNorm、RoPE、QKV 投影、Attention、O_proj、Residual、MLP/MoE 路由、AllReduce 等），单步前向要发起 **1,000 ~ 2,000 次** kernel 发射。

不同层次下，“发射一个算子”的 CPU 侧耗时差距极大：

| 发射层次 | CPU 侧单次耗时 | 主要开销来源 |
| :--- | :--- | :--- |
| **纯底层 CUDA C++（`cudaLaunchKernel`）** | 2 ~ 10 µs（常见 3 ~ 5 µs） | 仅将参数和指令压入驱动队列（异步） |
| **PyTorch Eager（Python 调算子）** | 15 ~ 50 µs（常见 20 ~ 30 µs） | Python 解释器、pybind11、ATen Dispatcher、shape 推导、缓存分配器查询 + `cudaLaunchKernel` |
| **自定义 Triton / Python Wrapper** | 30 ~ 80 µs | 额外带参数校验、grid 计算等 Python 逻辑 |
| **CUDA Graph 回放（`cudaGraphLaunch`）** | **整张图仅 3 ~ 10 µs** | 一次性把整张 DAG 交给 GPU（图内 kernel 间 GPU 硬件调度间隙仅 ~1–2 µs，且可流水线掩盖） |

### 放到 LLM 推理里算一笔账

以一个 80 层模型为例，一次前向约 **1,500 个 kernel**：
- **PyTorch Eager 模式**：`1,500 × 20 µs ≈ 30 ms`。光 CPU 排队发指令就要花掉 30 ms；而小 batch Decode 时 GPU 真正算完这 80 层可能只需要 10 ~ 15 ms，结果 GPU 一半以上时间都在“空等”CPU（Nsight Systems 时间线上出现大片空白气泡）。
- **开启 CUDA Graph 后**：整次前向 CPU 侧耗时降至 ~10 µs，30 ms 发射瓶颈归零，小 batch Decode 延迟往往可直接提速 **2 ~ 3 倍**。

### 为什么 Prefill 现在也要用 CUDA Graph？

早期常认为 Prefill 是计算密集型（compute-bound），能盖住 CPU 发射开销；但在现代部署场景里，**Prefill 经常也是 launch-bound**：
1. **Prefix Cache / RadixAttention 命中**：多轮对话或 Agent 工具调用中，前几千 token 命中了缓存，本次 Extend 实际只剩几十到几百个新 token。
2. **新卡算得太快 + TP/EP 摊薄单卡计算量**：在 H100 / B200 / GB300 上开 TP4/TP8，单卡 GEMM 耗时极短，但每层发射的 kernel 数量一点没少，CPU 喂指令速度直接跟不上。
3. **Chunked Prefill & 混合 Batch**：高并发切块和 DP Attention 混合批处理下，算子更碎，host 侧空隙非常明显。

实测在短到中等 prompt 长度下，Prefill 延迟曲线几乎呈水平线——这是典型的 launch-bound 特征。开启图捕获后，单 Prefill 阶段即可获得 **1.6× ~ 1.9×** 加速。

---

## 二、SGLang 的两层架构：Runner 与 Backend 解耦

早期 SGLang 为 Decode、Prefill 和投机解码分别维护了独立的 `CudaGraphRunner`，代码重复度高且参数耦合。重构之后，SGLang 将其清晰拆分为两层：

1. **Runner 层（管“执行路径与静态状态”）**
   - 负责特定阶段的形状分桶（shape buckets）、静态输入/输出 Buffer 分配、Attention metadata 准备、以及把运行时动态 batch **padding** 到最近的已捕获形状。
   - 不同路径各自拥有 Runner：`DecodeCudaGraphRunner`、`PrefillCudaGraphRunner`，以及 EAGLE 投机解码的 draft / draft-extend / target verify 专用 Runner。
2. **Backend 层（管“如何把 forward 变成可回放的图”）**
   - 提供统一的捕获/回放接口，Decode 和 Prefill 可以按需独立选择后端：

| 后端 | 核心机制 | 优点 | 局限 / 适用场景 |
| :--- | :--- | :--- | :--- |
| **Full CUDA Graph** | 将整个 forward 录成**一整张** `torch.cuda.CUDAGraph`，无任何 eager 区域。 | Replay 开销最低、性能上限最高。 | 要求图内所有算子严格满足静态约束。**Decode 默认后端**；Prefill 在 FA4/FlashInfer 下可实验性开启。 |
| **Breakable CUDA Graph（BCG）** | SGLang 首创并开源（独立库 `meta-pytorch/breakable-cuda-graphs`）。**零编译**，在不支持捕获的算子处运行时断开，切成**多段 Graph + 少量 Eager**。 | 建图比 TC Piecewise 快 **3.8–5.2×**；代码量仅 1/4；兼容性极强；无 Dynamo guard 开销，回放更快。 | 每个断点有一小段 eager 开销。**目前是 SGLang Prefill 的默认后端**。 |
| **TC Piecewise CUDA Graph** | 基于 `torch.compile`（TorchDynamo）先 trace 成 FX Graph，在切分点拆图后逐段编译并录图。 | 早期分段方案，兼容尚未验证 BCG 的平台。 | 冷启动编译极慢（占建图时间 78%–86%），复杂模型/自定义算子易 trace 失败。 |

---

## 三、变长输入如何静态化：拍平、Chunked Prefill 与分桶 Padding

CUDA Graph 要求每次 replay 的张量形状与显存地址严格不变，而线上请求的长度和并发数时刻在变。SGLang 通过三步组合拳把变长请求规整成静态图：

### 1. 一维拍平（Ragged Packing）
SGLang 不会把多条变长请求 pad 成 `[batch_size, max_seq_len]` 的二维矩阵，而是把所有请求的 token 首尾拼成一维长条：

```text
请求 A (50 tokens) + 请求 B (120 tokens) + 请求 C (130 tokens)
  └── 拍平为 1D: hidden_states.shape = [300, hidden_dim]
```

拍平之后，**除了 Attention 之外的所有算子**（RMSNorm、QKV Linear、RoPE、MLP、MoE 路由等）都是逐 token 计算的，它们根本不关心有几条请求、每条多长，只关心一个维度：**总 token 数 `total_tokens`**。

### 2. Chunked Prefill 削峰 + 分桶 Padding 兜底
- **Chunked Prefill 负责“封顶”**：调度器（Scheduler）设定单步最大 token 预算 `--chunked-prefill-size`（例如 4096 或 8192）。超长请求会被拆块，确保单步送入模型的 `total_tokens` 永远不超过该上限。
- **分桶 Padding 负责“接住零头”**：Runner 启动时会录制一整套从小到大的桶（例如 `64, 128, 256, 512, 1024, 2048, 4096, 8192`），运行时向上选取**大于等于当前 `total_tokens` 的最小桶**。

通过三个具体场景可以直观看到两者的配合：

- **场景 A（超预算切块）**：假设 `chunked_prefill_size = 512`，来了请求 1（200 token）和请求 2（350 token，合计 550 > 512）。
  - **Step 1**：Scheduler 按顺序先完整装入请求 1（200 token），剩 312 预算；于是把请求 2 切一刀，前 312 token 装入 Step 1（凑满 `512`，**0 padding 直接命中 `512` 桶**），剩余 38 token 留到下一步。
  - **Step 2**：请求 2 剩下的 38 token 向上命中 `64` 桶（pad 26 个假 token）跑完。
- **场景 B（不满上限，直接走中间桶）**：假设 `chunked_prefill_size = 8192`，你只输入了 1024（1k）token。
  - Scheduler 发现 `1k <= 8k`，**不会等待凑满 8k，也不会 pad 到 8k**，直接发车；
  - Runner 直接命中 **`1024`** 这个中间桶（0 padding）；若是 1100 token，则命中 `1536` 或 `2048` 桶。
- **Padding 不会写脏 KV Cache**：每个 token 写入 KV Cache 的目标槽位由 `out_cache_loc` 指定，所有 padding token 的写入地址会被统一指向一个预留的 **dummy 垃圾槽位**，绝不污染真实缓存。

> **工程调优铁律：最大捕获桶必须对齐 `chunked_prefill_size`**
> - 如果最大桶 `< chunked_prefill_size`（如桶只到 4k，chunk 是 8k）：打满 chunk 时全部掉回 Eager，Prefill 图白录了；且 Eager 大 chunk 还会产生额外的峰值激活显存。
> - 如果最大桶 `> chunked_prefill_size`：更大的桶永远命中不了，白白浪费显存和启动时间。
> - **恰好对齐时**：常驻的 CUDA Graph 显存池直接替代掉最坏情况的 Eager 激活峰值，不会出现“图占一份 + Eager 峰值再爆一份”的双重显存开销。

---

## 四、变长 KV Cache 与 `int *N` 底层哲学：Attention 如何进图

拍平与分桶搞定了 Linear/MLP，但 **Attention 必须面对变长的历史 KV Cache**（请求 A 的 KV 长 500，请求 B 的 KV 长 30,000）。要理解它怎么进静态图，必须先看清 CUDA Graph 在底层到底“焊死了什么”。

### 1. 核心本质：传值（死路） vs 传 GPU 指针（活路）

CUDA Graph 录完后，焊死在图节点里的是：**kernel 函数、启动配置（`gridDim`、`blockDim`、`sharedMem`）以及形参字节本身**。

- **传标量值 `kernel<<<G, B>>>(x, y, int N)`**：录图时若 `N = 100`，`100` 就被焊死在图参数包里，每次 replay 永远是 `100`。
- **传 GPU 指针 `kernel<<<G, B>>>(x, y, const int* N_ptr)`**：录图时焊死的是 **`N_ptr` 这个显存地址**（如 `0x7f00_1234`），而不是地址里存的整数！每次 `replay()` 前往 `0x7f00_1234` 原位写入新值 `500`，kernel 回放时在 GPU 上解引用 `*N_ptr`，读到的就是 `500`：

```cuda
__global__ void my_kernel(float* x, float* y, const int* N_ptr) {
    int N = *N_ptr;  // 每次 replay 实时从固定地址读取最新长度
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    // 用 grid-stride loop，固定 gridDim 也能处理任意大小的 N
    for (int i = tid; i < N; i += stride) {
        y[i] = x[i] * 2.0f;
    }
}
```

**常见疑问：每次 `*N_ptr` 变了，SM 上 Block 实际干的活不一样，没事吗？**
完全没事！CUDA Graph 只管把 `G` 个 Block 发射给 GPU 硬件调度器（GigaThread Engine），**不管 Block 分到哪个 SM、也不管里面 `for` 循环跑 0 次还是 100 次**。唯一需要权衡的是性能效率：
- 对简单算子或 Persistent Kernel：将 `gridDim` 固定为 `SM 数量`（或其小整数倍），`N` 小时少量 Block 快速退出，`N` 大时全卡满载。
- 对 GEMM：不同 `M` 维度连底层 cuBLAS/CUTLASS 的 kernel 实现和 tile 切分都不同，因此仍需靠分桶来分别录图。

### 2. Attention 变长 KV Cache 的三层静态化方案

把上面的 `int *N` 哲学应用到 Attention，就是三层机制：

1. **显存层（全局 Paged KV Pool）**：启动时预分配一整块固定基址的全局 KV Cache 显存池。无论请求 KV 多长，数据都躺在这块池子里，传给 Attention 的 `k_cache` / `v_cache` 指针永远不变。
2. **参数层（静态 Metadata Buffer 原位覆写）**：`seq_lens`（含历史 KV 的总长度）、`extend_lens`（当前新算的 chunk 长度）以及页表索引 `kv_indices` / `kv_indptr` 全部预分配在固定地址的静态 Buffer 中。每次 `replay()` 前在图外原位覆写最新数值，图内 kernel 解引用读取后按页表循环计算。
3. **并行调度层（Persistent Kernel + 静态任务表）**：长 KV 场景下需要 Split-KV（FlashDecoding）把单条长 KV 切分给多个 Block 并行算再 Reduce，但 CUDA Graph 的 `gridDim` 不能动态变。FlashInfer / FA3 / FA4 的解法是：**录图时写死固定 Grid**；每次 `replay()` 前在图外由 CPU（如 FlashInfer 的 `plan()` 或 FA 的 `scheduler_metadata`）根据当前变长 KV 算好一张“任务分配表”原位写进静态 workspace；回放时固定数量的 Block 从表中动态领活，没活的直接退出。

### 3. Full CUDA Graph for Prefill：零长度哨兵（Zero-length Sentinels）
Decode 每条请求固定出 1 个 token，所以 batch size 固定了，请求数也就固定了；但 Prefill 同时在 **总 token 数** 和 **请求数** 两个维度变化。

SGLang 的 Full Prefill Capture（适配 FA4 / FlashInfer）通过**双维度静态化**解决了这个问题：
- **Token 维度**：按 token 分桶做 Padding（代价较高，padding 行仍会经过 Dense GEMM）。
- **Request 维度**：每张图预留固定数量 `M` 个请求槽位；真实请求占前面的槽位，空闲槽位全部写成 **Zero-length Sentinel（`seq_len = 0, extend_len = 0`）**。因为 FlashAttention 的变长调度器按真实长度分配工作量，零长度哨兵几乎不消耗计算算力，只占极小的元数据开销。

---

## 五、Breakable CUDA Graph（BCG）：抛弃编译器的运行时分段图

尽管 Full Prefill 极限性能最高（实测约 1.93× over Eager），但它强依赖 Attention 后端适配，遇到稀疏注意力、线性注意力或特殊控制流时难以覆盖。因此 **SGLang 将自研的 Breakable CUDA Graph（BCG）设为 Prefill 默认后端**（约 1.70× over Eager）。

### 1. 和传统 TC Piecewise 到底有什么不一样？
从最终运行形态看，两者都是 `[Graph Seg 1] → Eager → [Graph Seg 2] → Eager → ...` 的交替序列；但**构建方式天差地别**：

- **TC Piecewise（重编译器路线）**：必须用 `torch.compile(fullgraph=True)` 将整个 `forward()` 静态 trace 成 FX Graph，要求所有自定义算子注册 `torch.library` + FakeTensor 推导，切图后再逐段编译。冷启动编译占总建图时间的 **78%–86%**（大模型动辄 1.5–2.5 分钟），且复杂模型极易 trace 失败。
- **BCG（零编译运行时断图）**：只需在不能录图的函数（如动态 Attention）上加一个装饰器 **`@eager_on_graph`**（独立库 `meta-pytorch/breakable-cuda-graphs` 中为 `@no_graph`）。录图时正常执行一遍 `forward()`：
  1. 进入 `breakable_graph` 上下文 → 开始捕获 `Segment 1`；
  2. 碰到 `@eager_on_graph` → 立即关闭 `Segment 1`（`EndCapture`），按普通 Eager 执行该函数，并把函数调用记入 `CUDAGraphSequence`；
  3. 函数返回 → 立即开启新的 `Segment 2`（`BeginCapture`），继续往下录。

代码量从 1,771 行骤减至 **521 行**，建图速度提升 **3.8–5.2 倍**，且 BCG 压根不关心 Eager 函数里写了什么代码。

### 2. 断口处的显存地址衔接：持久化边界缓冲（Persistent Boundary Buffer）
这里藏着一个关键工程问题：每次 Replay 时，中间的 Eager 函数正常执行都会**新分配一个不同地址的输出张量 `out_fresh`**；但后面的 `Segment 2` 早已把输入地址焊死成了录图那一次的地址，怎么接上？

```text
【捕获阶段】
Segment 1 录完 ──▶ Eager 跑一遍，返回张量 T_boundary（地址 0xAAAA）
                   BCG 永久保留 T_boundary 作为“边界 Buffer”
               ──▶ Segment 2 对着固定地址 0xAAAA 录图

【每次 Replay 阶段（按 CUDAGraphSequence 顺序执行，不再进 model.forward）】
1. Segment 1.replay()          # 往固定地址写好 q, k, v
2. out_fresh = eager_fn(...)   # Eager 执行，返回新地址 0xBBBB
3. T_boundary.copy_(out_fresh) # 原位拷进 0xAAAA！
4. Segment 2.replay()          # 从 0xAAAA 读到最新结果继续算
```

因为 Replay 时直接遍历 `CUDAGraphSequence`，完全跳过 TorchDynamo 的 guard 检查和分发，实测 BCG 连回放速度都比 TC Piecewise 快约 **17%**。

### 3. 三重显存复用：防止分段导致显存爆炸
一个 80 层模型如果每层断一次，再乘以几十个分桶，若每段各自锁死中间显存会直接 OOM。BCG 通过三招将额外图显存压到极低（实测 78 层 MoE 模型录 42 个桶仅增加 **2.4 GB**）：
1. **同桶内跨段共享 `graph_pool`**：各段严格串行回放，后一段直接复用前一段的中间激活显存。
2. **断点处使用弱引用（Weak Reference）**：传给 Eager 断点的张量，若底层显存已归 `graph_pool` 拥有，则仅持有弱引用（源自 vLLM PR #9724），防止 Python 强引用意外延长中间张量生命周期。
3. **跨分桶共享输出 Buffer**：所有分桶共用同一块最大输出 Buffer，小桶仅切片使用前若干行。

---

## 六、多卡并行（TP / EP）下的 CUDA Graph：专家不固定怎么办？

### 1. TP（张量并行）
TP 下各卡处理的 token 数完全一致，权重按固定分片切分。NCCL `AllReduce` 和 SGLang 的 **Custom AllReduce**（基于 NVLink P2P IPC buffer）形状完全固定，只要在录图前先 **Eager Warmup** 完成通信通道初始化和 IPC buffer 注册，即可直接作为普通节点录进 CUDA Graph。

### 2. EP（专家并行）MoE：三阶段全静态化
EP 下的难点在于 **Router（Gate）动态选专家**：每张卡收到的 token 数量和每个本地专家分配到的行数每步都在变。SGLang 沿用“固定显存 + GPU 自主计数”的思路，将 MoE 三阶段全部静态化：

1. **Dispatch & Combine（通信静态化，如 DeepEP Low-Latency）**：
   - 传统 `ncclAllToAllv` 需要把计数同步回 CPU 填 `sendcounts`，会直接炸掉 CUDA Graph。
   - CUDA Graph 友好方案按最坏上限预分配静态接收区 `recv_buf[num_local_experts, max_tokens_per_expert, hidden]`。Dispatch kernel 由 GPU 直接读取 `topk_ids`，通过 NVSHMEM / NVLink / RDMA 将 token 写入目标卡对应专家的静态槽位，同时原子递增目标卡的静态计数数组 **`expert_recv_counts[expert_id]`**。全程 **0 CPU 同步**，完美进图。
2. **Expert Compute（本地专家计算静态化）**：
   - **Masked Grouped GEMM（DeepGEMM / CUTLASS）**：录图时焊死本地所有专家权重指针、静态 3D Buffer 和 `masked_m = expert_recv_counts`。回放时，若某专家 `masked_m[e] == 0`，对应线程块直接 `return` 跳过；若为 `12`，则只算前 12 行。
   - **排序 + 固定 Grid Fused MoE（Triton）**：先在 GPU 上跑 `moe_align_block_size` 生成静态的 `sorted_token_ids`、`expert_ids` 和 `*num_tokens_post_padded_ptr`；后续 GEMM 按最大块数启动固定 Grid，超出有效块数的 Block 直接退出。
3. **大 Prefill 配合 BCG**：大 Prefill 若按最坏上限预留 EP 通信缓冲会非常吃显存，此时可用 BCG 在动态 All-to-All（如 DeepEP Normal 模式）处断开跑 Eager，其余部分照常走图。

### 3. 全 Rank 对齐分桶（DP Attention + EP）
在 DP Attention + EP 部署中，各卡处理的是不同的用户请求（例如卡 0 有 12 个请求，卡 1 有 28 个请求）。若各卡自行选桶（甚至一卡走图、一卡掉 Eager），进入 EP 通信时极易触发**死锁或严重降速**。因此 SGLang 在每步进模型前会先轻量同步各卡 batch 大小，**取全局最大桶全员对齐**（卡 0 多 pad 几个 dummy token 陪跑），确保所有 Rank 步调一致。

---

## 七、捕获禁忌、多流传染与 Overlap Scheduler 协同

理解 CUDA Graph 捕获期最有效的模型是**“离线录音机”**：在 `BeginCapture` 到 `EndCapture` 之间，**GPU 根本没有开机干活**，驱动只是在记录 DAG。PyTorch 能在捕获期算出 `tensor.shape` 和分配显存地址，是因为这些都在 CPU 侧完成；一旦代码破坏了这个假象，就会翻车。

### 1. 捕获禁忌清单

1. **任何显式或隐式 CPU-GPU 同步 → 报错 `cudaErrorStreamCaptureUnsupported`**
   - 显式：`tensor.item()`、`.cpu()`、`torch.cuda.synchronize()`、`print(gpu_tensor)`、`if (x > 0).any():`。
   - 隐式：**`torch.nonzero(x)` 与布尔掩码索引 `x[mask]`**（输出 shape 依赖 GPU 数值，被迫同步 CPU）；非 pinned memory 的 `cudaMemcpyAsync`；传统 `cudaMalloc` / `empty_cache()`。
2. **默认 Stream（Stream 0）禁令**：Legacy Default Stream 具有全局隐式同步语义，CUDA 禁止在其上捕获，必须在非默认 `side stream` 上录图。
3. **静态地址 `data_ptr()` 被替换（最阴险：不报错但静默算错！）**：
   - 图内焊死的是 `static_x.data_ptr()`（如 `0x1000`）。外部若写成 `static_x = new_x`（变量换绑到 `0x2000`），replay 时图里依然读 `0x1000` 的旧数据！必须用 **`static_x.copy_(new_x)`**（基础切片 `static_x[:bs].copy_(...)` 同样共享底层地址，安全）。
   - **生命周期差异**：图内产生的临时张量由 PyTorch **Graph Memory Pool** 接管锁死，出 `with` 块被 Python GC 回收也安全；但**图外分配的输入张量**不在 `graph_pool` 保护内，必须由 Runner 死死持有引用，否则被 GC 回收复用后会发生静默内存踩踏！

### 2. 多流并行时的“捕获传染”（Fork-Join）
模型内部常开辅助流并行计算（如 MoE 同时跑 Routed Experts 与 Shared Experts）。CUDA 通过 **Event 传染机制**自动将多流录进同一张 DAG：

```python
s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
e1, e2 = torch.cuda.Event(), torch.cuda.Event()

with torch.cuda.graph(g, stream=s1):  # 初始只有 s1 处于捕获态
    a = op_A(x)                       # 节点 A
    e1.record(s1)                     # e1 成为“捕获事件”，指向节点 A

    with torch.cuda.stream(s2):
        s2.wait_event(e1)             # 【传染瞬间】s2 自动被传染进同一张图！
        c = op_C(a)                   # 节点 C（前驱 A，与 B 并行）
        e2.record(s2)                 # e2 指向节点 C

    b = op_B(a)                       # 节点 B（前驱 A）
    s1.wait_event(e2)                 # 【汇合】把支流 s2 收口回主捕获流 s1
    d = op_D(b, c)                    # 节点 D（前驱同时为 B 和 C）
```

最终形成一张菱形 DAG，以后单流调用一次 `g.replay()` 即可由 GPU 硬件自动并发执行 `B` 和 `C`：
- 若结束前忘了把 `s2` 汇合回 `s1`（或汇合后 `s2` 又多发了算子）→ 报错 **`cudaErrorStreamCaptureUnjoined`**；
- 若捕获流反向去 `wait` 一条图外普通流的 event → 报错 **`cudaErrorStreamCaptureIsolation`**。

### 3. Overlap Scheduler（异步重叠调度）如何不写脏静态 Buffer？
开了 CUDA Graph 后，单步推理间的 CPU 调度（D2H 拿 token、查 EOS、更新 Radix Tree、组下一个 batch）会成为新的 1~3 ms 气泡。SGLang 的 **Overlap Scheduler** 让 CPU 永远提前 1 步组好 Step $N+1$ 并提前排进 GPU 队列：

```text
CPU: [准备 Step 1][准备 Step 2][收 Step 1 + 准备 Step 3][收 Step 2 + 准备 Step 4]
GPU:              [跑 Graph 1 ][跑 Graph 2             ][跑 Graph 3             ]
```

这里解决了两个关键问题：
1. **Step 1 还没算完，Step 2 输入什么？** → **Future Token ID**。CPU 提前组 Step 2 时填入负数占位符（指向 Step 1 输出槽位）；在 GPU 队列里紧挨着 Step 2 `graph.replay()` 之前跑一个极小的 `resolve_future_token_ids` kernel，直接在 GPU 显存里把 Step 1 刚采样的真实 token 原位回填进 Step 2 的 `input_ids`（若某请求在 Step 1 已吐出 EOS，最多多跑 1 步再丢弃）。
2. **CPU 提前准备 Step 2，会不会踩脏 Step 1 正在读的静态 Buffer？** → **不会**。
   - **GPU 侧**：Step 2 的 `copy_()`、`resolve_future_token_ids` 和 `graph.replay()` 全部发射到与 Step 1 **同一条 Compute Stream** 上。由于同一条流严格 FIFO，GPU 一定会等 Step 1 整张图彻底执行完，才会动手执行排在后面的 Step 2 `copy_()` 去覆写静态 Buffer。
   - **CPU 侧**：CPU 组装元数据使用的是 Pinned Host Buffer，通过每步轮换/新分配或配合 `cudaEvent` 等待上一次异步 H2D 完成，避免 CPU 踩脏尚未拷完的 Host 内存。

---

## 八、显存与冷启动优化、常用参数与排障三板斧

### 1. 显存与冷启动优化
- **从大到小捕获（Memory Pool 复用）**：SGLang 严格先录最大桶（`max_bs` / 最大 `chunk_size`），再录小桶，全部共享同一个 `graph_pool`。大图先把显存池撑开，小图直接切分复用，避免显存碎片膨胀。
- **CUDA Graph Persistence（Foundry）**：冷启动时 warmup + 录几十张图可能耗时数十秒到数分钟。开启 `--cuda-graph-persistence` 后，Foundry 通过 CUDA driver hook 固定显存分配地址，将捕获好的图和内存布局持久化归档；下次重启直接从归档加载重建，大幅缩短冷启动时间。

### 2. 常用启动参数速查

| 参数 | 说明 |
| :--- | :--- |
| `--disable-cuda-graph` | 完全关闭 CUDA Graph（用于对照排查或显存极度吃紧时） |
| `--cuda-graph-max-bs` / `--cuda-graph-bs` | 控制 Decode 捕获的最大 batch size 或显式指定分桶列表 |
| `--cuda-graph-backend-decode` | Decode 捕获后端，默认 `full`，可设为 `breakable` |
| `--cuda-graph-backend-prefill` | Prefill 捕获后端，CUDA 下默认 `breakable`，也可切为 `full` 或 `disabled` |
| `--debug-cuda-graph` | 需配合 decode `breakable` 后端，将整个 forward 包在 eager break 中进行隔离调试 |
| `--cuda-graph-persistence` | 启用基于 Foundry 的 CUDA Graph 持久化保存与加载 |

### 3. 实战排障三板斧
线上遇到“开了 CUDA Graph 就吐乱码 / 精度异常 / 性能没涨”，按以下顺序定位最快：
1. **先二分**：加上 `--disable-cuda-graph`，确认问题是否与 CUDA Graph 有关。
2. **再精准隔离（SGLang 利器）**：开启 `--cuda-graph-backend-decode breakable --debug-cuda-graph`。此时引擎会完整跑一遍 Runner、静态 Buffer、Padding 和 Metadata 准备，但模型算子全部以 Eager 执行：
   - 若 Bug **仍在** → 锁定在 **Padding / Metadata / 静态 Buffer 覆写** 逻辑；
   - 若 Bug **消失** → 锁定在 **CUDA Graph 捕获本身**（如 kernel 隐式状态或非法显存访问）。
3. **性能归因看 `nsys`**：如果开了图但 Nsight Systems 时间线上 GPU 仍有大片空白（gap），重点排查三件事——是否因超桶掉回 Eager、BCG 断点是否过碎导致 launch 再次成为瓶颈、或 CPU 侧 `plan()` / metadata 组装耗时过长。
