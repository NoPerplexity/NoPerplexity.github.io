---
title: "Fused MoE、Grouped GEMM、DeepGEMM 与 DeepEP 全景解析：从单卡融合算子到多机 FP8 推理"
date: 2026-12-27 21:15:00
categories:
  - GPU Kernel
  - LLM Inference
tags:
  - MoE
  - Fused MoE
  - Grouped GEMM
  - Batched GEMM
  - DeepGEMM
  - DeepEP
  - GPU Kernel
---

在稀疏混合专家模型（MoE，如 Mixtral、DeepSeek-V2/V3/R1、Qwen2/Qwen3-MoE）的推理与训练工程中，性能瓶颈往往集中在两件事上：**单卡怎么算得快**，以及**多卡/多机怎么传得快**。围绕这两个核心问题，现代推理框架（vLLM、SGLang、TensorRT-LLM 等）演化出了一套高频出现的底层技术栈：**Fused MoE**、**Grouped GEMM**、**DeepGEMM** 与 **DeepEP**。

本文从底层算子到分布式协同，把这几个容易混淆的概念串成一条完整的技术脉络，按以下六个部分展开：

1. **全景分工**：Fused MoE、Grouped GEMM、DeepGEMM 与 DeepEP 各自负责什么，以及 Fused MoE 到底是单卡还是单机。
2. **从 GEMM 到 Grouped GEMM**：为什么 Batched GEMM 救不了 MoE，以及专家负载不均带来的算力与带宽浪费。
3. **Grouped GEMM 底层核心**：Tile 级拆块、`Persistent Kernel` 调度与 `TILE_M` 的工程权衡。
4. **Fused MoE 完整计算流程拆解**：以 4 Token / 4 专家 / Top-2 的具体数值推演 5 个执行阶段，并理清它与 Grouped GEMM 的关系。
5. **DeepGEMM 与“重排之争”**：细粒度 FP8 两级累加、Contiguous/Masked 两种布局，以及为什么 DeepGEMM 需要重排 Token 而经典 Triton `fused_moe` 不需要。
6. **DeepEP 通信拼图**：传统 NCCL 的短板、双核异构设计，以及它与 DeepGEMM 在 Decode 阶段的无缝衔接。

<!-- more -->

> 关联阅读：关于多卡专家并行的通信量建模、DP/TP Attention 衔接及 EPLB 负载均衡，可参阅前文《[Expert Parallelism（专家并行）原理与推理实践](/2026/12/09/expert-parallelism/)》。

---

## 一、全景分工：四个组件各自解决什么问题

如果把一次跨卡/跨机 MoE 前向传播拆开，它由**跨卡分发（Dispatch）→ 单卡专家计算 → 跨卡回收聚合（Combine）**三步组成：

```mermaid
flowchart TD
    IN["输入 Token 隐状态 X<br/>（分散在各张 GPU）"] --> R["Router 路由打分<br/>输出 topk_ids 与 topk_weights"]
    R --> DISP["DeepEP Dispatch（跨卡/跨机 All-to-All）<br/>按目标专家分发 Token（原生支持 FP8）"]
    subgraph GPU["单张 GPU 内部（本地计算边界）"]
        direction TB
        FMOE["Fused MoE 计算层<br/>索引对齐/重排 · 量化/反量化 · 激活 · 加权聚合"]
        GG["核心引擎：Grouped GEMM / DeepGEMM<br/>并行计算本地活跃专家的变长矩阵乘"]
        FMOE --> GG
    end
    DISP --> FMOE
    GG --> COMB["DeepEP Combine（跨卡/跨机 All-to-All）<br/>结果退回源 GPU 并按路由权重累加"]
    COMB --> OUT["MoE 层输出 Y"]
```

四者的定位与职责可以通过一张表快速对齐：

| 组件 | 作用边界 | 解决的核心问题 | 典型实现 / 搭配 |
| :--- | :---: | :--- | :--- |
| **Fused MoE** | 单卡计算层 | 把路由索引对齐、Gather/Permute、专家矩阵乘、激活函数、反量化、乘路由权重与结果聚合融进极少数 Kernel，压低 HBM 读写与启动开销 | vLLM / SGLang `fused_moe` |
| **Grouped GEMM** | 单卡通用原语 | 在一次 Kernel 调用中并行计算多组**尺寸各不相同**的矩阵乘法（$C_i = A_i \times B_i$），避免逐专家循环和按最大长度补零 | Triton / CUTLASS / DeepGEMM |
| **DeepGEMM** | 单卡硬件特化引擎 | 面向 NVIDIA Hopper 及后续架构与**细粒度 FP8 量化**，把 Grouped GEMM 的算力压榨到极致 | TMA + WGMMA + 运行时 JIT |
| **DeepEP** | 跨卡 / 跨机通信 | 专为 MoE 专家并行（EP）优化的 `Dispatch` 与 `Combine` All-to-All 通信库，降低延迟并与计算异步重叠 | NVLink + RDMA（NVSHMEM / IBGDA） |

### 1.1 关键澄清：Fused MoE 是「单卡」还是「单机」？

严格来说，**Fused MoE 算子本身是纯「单卡（Single-GPU）」的**，但它作为本地计算引擎，广泛用在单卡、单机多卡、多机多卡所有部署形态中：

- **底层 Kernel 层面（纯单卡）**：一个 GPU Kernel（如 Triton / CUTLASS / DeepGEMM 的 `fused_moe` kernel）只能在**单张 GPU** 上运行，只读写当前卡显存里的 Token 和本地专家权重，**本身不包含跨卡通信**。
- **并行部署层面（每张卡各跑一份 + 配合通信）**：
  - **单卡部署**：所有专家都在 1 张卡上 $\to$ 直接跑 **Fused MoE**；
  - **单机多卡（TP 张量并行）**：每个专家的权重被切分到多张卡上 $\to$ 每张卡各自跑 **Fused MoE** 算完本地分片 $\to$ 通过 **AllReduce**（走 NVLink）相加；
  - **单机/多机多卡（EP 专家并行）**：不同专家分布在不同卡上 $\to$ 用 **DeepEP / All-to-All** 分发 Token（Dispatch）$\to$ 每张卡各自跑 **Fused MoE** 算本地持有的专家 $\to$ 再用 **DeepEP / All-to-All** 回收结果（Combine）。

> **两个容易混淆的边界**：
> 1. 在 vLLM / SGLang 源码里，常有一个叫 `FusedMoE` 的高层 `nn.Module` 类，它名字虽然叫 FusedMoE，但内部同时封装了**单卡计算内核**与**多卡通信（TP/EP）**的调度逻辑。
> 2. 前沿研究也有更激进的**通信-计算融合**方案（如 FlashMoE、Triton-distributed、Flux 等），借助 NVSHMEM / NVLink 在单机多卡甚至多机上把通信和 MoE GEMM 融进同一个 Kernel；但工程语境下直接说 “Fused MoE”，默认指的仍是**单卡计算算子**。

---

## 二、从 GEMM 到 Grouped GEMM：为什么 Batched GEMM 救不了 MoE

在朴素的 PyTorch 实现中，MoE 层往往用一个 `for` 循环遍历每个专家并逐个调用矩阵乘。当专家数达到 64、128 甚至 256 个时，这种写法会立刻撞上三堵墙：
1. **Kernel 启动开销极大**：大量小矩阵乘产生密集的 CPU 发射开销，尤其在 Decode 小 Batch 阶段，GPU 根本吃不满，大部分时间都在等指令；
2. **显存带宽（HBM）反复读写**：`Token 重排 → Gate/Up 投影 → 激活 → Down 投影 → 乘路由权重 → Scatter 累加` 每步的中间张量都要落回 HBM 再重新读出；
3. **负载不均**：不同专家分到的 Token 数量差异极大，很难用规则的批量原语一次打包。

### 2.1 三种矩阵乘原语对比：GEMM / Batched GEMM / Grouped GEMM

| 类型 | 一次 Kernel 算几个矩阵乘 | 各组尺寸要求 | 典型库接口 / 场景 |
| :--- | :---: | :--- | :--- |
| **GEMM** | 1 个 | — | 普通 Linear 全连接层 |
| **Batched GEMM** | 多个（$B$ 个） | **必须完全相同**（所有 $M, N, K$ 一致） | `torch.bmm` / `cublasGemmStridedBatchedEx`；Multi-Head Attention（$Q K^\top$） |
| **Grouped GEMM** | 多个（$G$ 个） | **允许各不相同**（如每个专家的 Token 数 $M_i$ 不同） | CUTLASS / DeepGEMM / Triton；**Fused MoE**、多 LoRA 并发推理（S-LoRA/Punica） |

**Batched GEMM** 非常适合 Multi-Head Attention，因为同一个 Batch 里每个样本、每个注意力头的矩阵尺寸完全相同（`[batch_size * num_heads, seq_len, head_dim]`），可以直接打包成规则的 3D 张量 `[B, M, K] × [B, K, N] → [B, M, N]`。

但在 MoE 中，每个专家的隐藏维度 $K$ 和 $N$ 虽然相同，**动态路由分配到的 Token 数 $M_i$ 却各不相同**（这种特例常被称为 **M-Grouped GEMM**），一旦硬套 Batched GEMM 就会踩进“木桶补零”的陷阱。

### 2.2 负载不均下的算力与显存带宽双重浪费

Batched GEMM 要求输入必须是规则的矩形张量，只能按**分到最多 Token 的那个热门专家（最长板 $M_{\max}$）** 给所有专家统一补零（Pad）。

举个直观的例子：假设有 **8 个专家**，当前一个 Batch 总共路由出 **128 个 Token**，分布如下：
- **专家 0（热门）**：50 个 Token
- **专家 1**：28 个 Token
- **专家 2～6**：各 10 个 Token（共 50 个）
- **专家 7（冷门）**：0 个 Token

强行用 Batched GEMM 打包成 `[8, 50, K]` 后：
- 实际有效 Token：**128 个**
- 实际计算的 Token：`8 × 50 = 400 个`
- **结果**：有 `272` 个位置全是补出来的 `0`，**68% 的计算都在拿权重去乘 0**。

在真实大模型部署里，这会带来两个致命后果：
1. **专家越多 / Batch 越小，浪费越极端**：像 DeepSeek-V3 这样的 256 专家模型，在 Decode 小 Batch 阶段绝大多数专家只分到 0～1 个 Token；只要有一个热门专家分到 4 个 Token，强行 Pad 成 `[256, 4]` 就会算 1024 个位置，**超过 90% 都是无效计算**。
2. **比算力浪费更痛的是「显存带宽浪费」**：LLM 推理很多时候是 **Memory-bound（受限于 HBM 带宽）**。使用 Batched GEMM 时，哪怕专家 7 分到了 **0 个 Token**，GPU 依然要把庞大的专家权重矩阵从 HBM 完整读出来，和一堆 0 相乘后再丢掉，白白烧掉宝贵的带宽和显存容量。

### 2.3 Grouped GEMM 的两种传参布局

因为各组矩阵行数 $M_i$ 不一，Grouped GEMM 无法直接用规则的 3D 张量传参，工程上通常采用两种布局：

1. **连续拼接 + 偏移表（MoE 中最常用）**：将所有组的有效 Token 紧挨着拼成一个 2D 大矩阵（例如总行数 `500 + 20 = 520`），再附带一个极小的偏移数组 `offsets = [0, 500, 520, 520]`，告诉 GPU 每组从哪行开始、到哪行结束。
2. **指针数组（通用接口，如 CUTLASS）**：直接传入 `ptr_A[G]`、`ptr_B[G]`、`ptr_C[G]`（各组矩阵首地址）和 `shapes[G]`（各组的 $M_i, N_i, K_i$）。

---

## 三、Grouped GEMM 底层核心：Tile 级拆块与 Persistent Kernel 调度

Grouped GEMM 能在形状极不规则的输入上跑满 GPU 算力，核心秘诀在于：**按统一小方块（Tile）拆任务，而不是按组分配硬件。**

### 3.1 反面教材：按组分配 SM 为何会崩？

现代 GPU（如 H100 有 132 个 SM）就像一座拥有上百个相同车间（SM）的大工厂。假设 4 个专家分到的工作量分别是：专家 0 有 512 个 Token、专家 1 有 64 个、专家 2 有 32 个、专家 3 有 0 个。

如果“按组分配硬件”（每组固定派几个 SM）：
1. **严重的木桶效应（Straggler 长尾等待）**：负责专家 1、2 的 SM 几微秒就干完了，只能原地闲置干等专家 0 算完；
2. **大量算力闲置**：全网只有 4 个专家时，若“1 组 1 个任务”只派出去 4 个任务，其余上百个 SM 全在摸鱼。

### 3.2 统一标准砖块（Tiling）

Grouped GEMM 不管每个矩阵原本多大，统一用同一把网格尺子 `TILE_M × TILE_N`（例如 `64 × 128`）把所有组的输出矩阵剁成标准小方块（Tile）。假设输出列宽 $N = 256$（每组横向切 `256 / 128 = 2` 块）：

```text
专家 0 (512 × 256)  ──切块──▶  8 × 2 = 16 个 Tile   [全局编号  0 ~ 15]
专家 1 ( 64 × 256)  ──切块──▶  1 × 2 =  2 个 Tile   [全局编号 16 ~ 17]
专家 2 ( 32 × 256)  ──切块──▶  1 × 2 =  2 个 Tile   [全局编号 18 ~ 19]（后 32 行靠 Mask 屏蔽）
专家 3 (  0 × 256)  ──切块──▶  0 × 2 =  0 个 Tile   [直接跳过，不进任务池]
```

原本 4 个参差不齐的矩阵，瞬间变成了一个包含 **20 个完全等大标准任务**的全局任务池（`Tile 0 ~ 19`）：
- 大专家自然拆出很多块，**自动吸引更多 SM 并行分摊**；
- 小专家只拆出 1～2 块，随便哪个空闲 SM 顺手就干完；
- 空专家拆出 0 块，**连权重都不读**。

### 3.3 两种 GPU 调度模式：一砖一 Block vs Persistent Kernel

拿到一个 `tile_id` 后，每个 Thread Block（CTA）需要快速反推出「这块砖属于哪个专家的哪一行、哪一列」。工业界主要有两种调度实现：

| 调度模式 | 典型代表 | 工作机制 | 核心优势 |
| :--- | :--- | :--- | :--- |
| **一砖一 Block（Standard Grid）** | vLLM Triton `fused_moe` | 有多少个 Tile 就发射多少个 Thread Block，交由 GPU 硬件调度器分配给空闲 SM；靠预处理生成的 `expert_ids` 数组以 $O(1)$ 查表得知专家归属 | 逻辑直观、易编写和维护，适合中小型 Kernel 与通用 GPU |
| **常驻工人循环抢单（Persistent Kernel）** | CUTLASS / DeepGEMM | **只启动与 SM 数量相等的常驻 Block**（如 H100 上常驻 132 个工人），在 `while` 循环里持续领取下一个 `linear_tile_id` | **零 Block 销毁/重建开销**、无缝跨专家切组、可用 TMA 提前异步预取下一个专家的权重 |

在 **Persistent Kernel** 中，每个常驻工人内部维护一个“当前专家游标”和各专家 Tile 数的前缀和：
1. 判断当前 `linear_tile_id` 是否越过当前专家的末尾，越过则后移游标定位专家 `g`；
2. 减去专家 `g` 的起始 Tile 号得到组内偏移 `local_id`；
3. 计算组内二维坐标：`tile_m = local_id // tiles_n`，`tile_n = local_id % tiles_n`；
4. 查表获取 `A[g]`、`B[g]`、`C[g]` 的基地址，直接启动该 `TILE_M × TILE_N` 的矩阵乘。

在 Hopper / Blackwell 架构上，当前 Tile 还在收尾写回显存时，同一个 SM 的异步搬运引擎（TMA）就可以提前把**下一个专家**的权重拉进共享内存，把换专家的访存延迟完全藏在计算流水线里。

### 3.4 关键工程权衡：`TILE_M` 切多大？

在上面的例子里，专家 2 只有 32 行，切一个 `TILE_M = 64` 的 Tile 依然有一半是空的。因此 `TILE_M` 存在典型的两难权衡：
- **`TILE_M` 太大（如 128）**：Decode 小 Batch 阶段很多专家只有 1～8 个 Token，块内空洞极其严重；
- **`TILE_M` 太小（如 8）**：喂不饱 Tensor Core（如 Hopper WGMMA 指令通常要求 $M = 64$ 才能跑满峰值算力），而且每读一次大权重只乘极少行，数据复用率低，迅速卡死在 HBM 带宽上。

因此成熟框架（vLLM、SGLang、DeepGEMM）都会做 **Autotune 自动调优**：
- **Decode（小 Batch）**：选较小的 `TILE_M`（如 `16` / `32`），减少块内空转；
- **Prefill / 训练（大 Batch）**：选较大的 `TILE_M`（如 `64` / `128`），拉满 Tensor Core 算力。

---

## 四、Fused MoE 完整计算流程拆解（数值实例推演）

下面以经典的 **vLLM / SGLang Triton `fused_moe`** 为蓝本，用具体数字完整推演 Fused MoE 的 5 个阶段。

**设定示例参数**：
- Token 数 $T = 4$（Token 0～3），隐藏维度 $H = 4096$，FFN 中间维度 $I = 14336$；
- 专家数 $E = 4$（E0～E3），每个 Token 选 Top-$K = 2$ 个专家；
- 输入张量 $X$ 形状为 `[4, H]`；
- SwiGLU 权重：$W_1$（Gate 与 Up 拼接）为 `[4, 2I, H]`，$W_2$（Down 投影）为 `[4, H, I]`；
- 演示分块大小：`BLOCK_SIZE_M = 4`（工程中通常为 16 / 32 / 64）。

```mermaid
flowchart TD
    X["输入 X: [T, H]"] --> S0["阶段 0：Router 路由 + Top-K<br/>topk_ids [T, K], topk_weights [T, K]"]
    S0 --> S1["阶段 1：块级索引对齐 moe_align_block_size<br/>仅排轻量索引（不搬运 X）→ sorted_token_ids, expert_ids"]
    S1 --> S2["阶段 2：Fused GEMM 1（Gate + Up）<br/>按 idx//K 隐式 Gather X + 可选反量化 → cache1 [T*K, 2I]"]
    S2 --> S3["阶段 3：SwiGLU 激活<br/>SiLU(Gate) * Up → act_out [T*K, I]"]
    S3 --> S4["阶段 4：Fused GEMM 2（Down）<br/>复用索引表 + Epilogue 融合乘 topk_weights → cache2 [T, K, H]"]
    S4 --> S5["阶段 5：沿 K 维规约求和 Reduce<br/>Output [T, H]"]
```

### 阶段 0：Router 路由（选专家）

输入 $X$ 经门控矩阵打分后，每个 Token 选出 Top-2 专家，共产生 $T \times K = 8$ 条计算任务，编号为逻辑索引 `0 ~ 7`：

| 原 Token | 逻辑索引 | 选中专家（`topk_ids`） | 路由权重（`topk_weights`） |
| :---: | :---: | :---: | :---: |
| Token 0 | `0`, `1` | E2, E0 | 0.6, 0.4 |
| Token 1 | `2`, `3` | E0, E3 | 0.7, 0.3 |
| Token 2 | `4`, `5` | E2, E0 | 0.5, 0.5 |
| Token 3 | `6`, `7` | E0, E2 | 0.8, 0.2 |

> **索引还原技巧**：任意逻辑索引 `idx`，只需整数除法 `idx // K` 就能直接还原对应的原始 Token 编号（例如 `5 // 2 = 2`，即 Token 2）。

按专家归类后：
- **E0**：`[1, 2, 5, 6]`（4 个）
- **E1**：`[]`（**0 个，空专家**）
- **E2**：`[0, 4, 7]`（3 个）
- **E3**：`[3]`（1 个）

### 阶段 1：块级索引对齐（`moe_align_block_size`）

这是经典 Triton Fused MoE 最巧妙的预处理：**完全不拷贝 $X$ 的大向量，只整理极轻量的整数索引数组**。按 `BLOCK_SIZE_M = 4` 将各专家槽位向上对齐，空专家直接跳过：

- **E0**（4 个）$\to$ 1 个块：`[1, 2, 5, 6]`
- **E1**（0 个）$\to$ **0 个块（直接跳过）**
- **E2**（3 个）$\to$ 1 个块：`[0, 4, 7, PAD]`（补 1 个占位符）
- **E3**（1 个）$\to$ 1 个块：`[3, PAD, PAD, PAD]`（补 3 个占位符）

最终仅产出两张很小的映射表：
- **`sorted_token_ids`**：`[1, 2, 5, 6 | 0, 4, 7, PAD | 3, PAD, PAD, PAD]`（总长 12，即 3 个 M-Block）
- **`expert_ids`**：`[0, 2, 3]`（记录第 0 / 1 / 2 个 M-Block 分别归属哪个专家）

对比 Batched GEMM 需要补齐成 `4 × 4 = 16` 行并读取 E1 的全部权重，这里只算 3 个块且彻底跳过了 E1。

### 阶段 2：Fused GEMM 1（Gate + Up 投影）

启动**唯一一个 GPU Kernel** 并行算完所有活跃专家的 $W_1$ 矩阵乘：
1. **Grid 调度**：纵向共 3 个 M-Block（来自 `expert_ids`），横向将 $2I$ 列按 `BLOCK_SIZE_N` 切块，每个 Thread Block 领取 `(pid_m, pid_n)`；
2. **Block 内部执行**（以计算 E2 的块 `pid_m = 1` 为例）：
   - **查专家**：读 `expert_ids[1] = 2`，定位权重 $W_1[2]$ 的显存地址；
   - **查索引**：从 `sorted_token_ids` 取出 `[0, 4, 7, PAD]`；
   - **边算边抓（On-the-fly Gather）**：通过 `offs_token // K` 算出原 Token 编号 `[0, 2, 3, 无效]`，**直接从原始 $X$ 读取第 0、2、3 行**进片上缓存（`PAD` 位置通过 Mask 填 0），省去提前重排复制 $X$；
   - **矩阵乘与反量化融合**：沿 $H$ 维分块循环喂给 Tensor Core；若权重采用 FP8 / INT4 量化，**反量化直接融在内循环里**；
   - **Scatter 写回**：将结果按原始逻辑索引写回 `cache1[0, :]`、`cache1[4, :]`、`cache1[7, :]`（`PAD` 行通过 Mask 丢弃）。

### 阶段 3：SwiGLU 激活

`cache1` 的形状为 `[T*K, 2I]`（即 `[8, 2I]`），沿列拆分为 `Gate` `[8, I]` 与 `Up` `[8, I]`，计算：

$$\text{act\_out} = \text{SiLU}(\text{Gate}) \odot \text{Up} \in \mathbb{R}^{(T \cdot K) \times I}$$

> 在常规 Triton 实现中，因 `Gate` 和 `Up` 落在不同的 N-Block 上，这一步通常是一个极轻量的融合逐元素 Kernel（`silu_and_mul`）；在部分定制 Kernel 中，也会把配对的 Gate/Up 列安排在同一个 CTA 内计算，直接将激活融进 GEMM 1。

### 阶段 4：Fused GEMM 2（Down 投影 + 融合乘路由权重）

再启动**一个 GPU Kernel**，直接**复用阶段 1 的 `sorted_token_ids` 和 `expert_ids`**：
1. 依 `expert_ids[pid_m]` 定位权重 $W_2[e]$；
2. 直接按 `sorted_token_ids` 读取 `act_out` 对应的行（**不再需要 `// K`**，因为每个 `(token, k)` 在 `act_out` 中已有独立的一行）；
3. 沿 $I$ 维用 Tensor Core 完成矩阵乘累加，结果留在高速寄存器内；
4. **尾声融合（Epilogue Fusion）**：趁结果仍在寄存器中，顺手乘上对应的 `topk_weights[offs_token]`（例如索引 0 乘 0.6、索引 4 乘 0.5），避免写回 HBM 后再单独启动乘法 Kernel；
5. 写回 `cache2`，逻辑形状视为 `[T, K, H]`（即 `[4, 2, H]`）。

### 阶段 5：Top-K 规约聚合（Reduce）

对 `cache2` 沿 $K$ 维度求和，得到最终输出 `[T, H]`：

$$\text{Output}[t] = \sum_{k=0}^{K-1} \text{cache2}[t, k]$$

> 为什么通常不在 GEMM 2 写回时直接用 `atomicAdd` 累加进 `[T, H]`？因为多个 Block 并发原子加会产生访存冲突与浮点精度不确定性；当 $K$ 较小（如 2～8）时，先写 `cache2` 再做一次极快的规约求和通常更快更稳。部分极致低延迟场景也会直接融合 `atomicAdd`。

### 4.1 顺带理清：Fused MoE 与 Grouped GEMM 是什么关系？

用一句话概括：**Grouped GEMM 是底层的通用数学发动机，Fused MoE 是围绕这台发动机打造的 MoE 专用动力总成。** 在实际框架中，两者通常有两种结合形态：

1. **形态 A：深度融合进同一个 Kernel（vLLM Triton `fused_moe` 路线）**
   不单独调用外部通用 Grouped GEMM 库，而是直接手写一个“魔改版 Grouped GEMM”：读输入时顺手隐式 Gather，算完尾声顺手乘 `topk_weights` 并 Scatter 写回。此时核心 Kernel 本质上就是带 MoE 定制逻辑的 Grouped GEMM。
2. **形态 B：模块化组合（DeepGEMM / CUTLASS / TensorRT-LLM 路线）**
   底层提供极致优化的独立 **Grouped GEMM** 原语，上层 **Fused MoE** 负责把前后操作紧凑串联：`Permute + FP8 动态量化 → Grouped GEMM 1 → SwiGLU + 量化 → Grouped GEMM 2 → Unpermute + 加权求和`。

---

## 五、DeepGEMM：面向细粒度 FP8 的硬件特化引擎与“重排之争”

如果说 Triton `fused_moe` 胜在通用、好改、跨平台，那么 DeepSeek 开源的 **DeepGEMM** 就是专门针对 **NVIDIA Hopper 及后续架构 + 细粒度 FP8 量化**、把底层硬件指令压榨到极限的矩阵乘法库（核心包含 Dense GEMM 与 MoE 专用 Grouped GEMM）。

### 5.1 为什么已有 cuBLAS / CUTLASS 还要造 DeepGEMM？

主要源于两个硬核痛点：
1. **细粒度 FP8 量化与两级累加（Two-Level Accumulation）**：
   传统 FP8 是整张量共享一个缩放系数（per-tensor），大模型容易掉精度；DeepSeek-V3 采用的是极其精细的 **`1 × 128`（激活）和 `128 × 128`（权重）分块缩放**。而 Hopper FP8 Tensor Core 指令（`WGMMA`）的内部累加精度偏低（约 14-bit 尾数），且硬件不支持中途乘细粒度缩放因子。
   **DeepGEMM 的解法**：每算完一小段 $K = 128$ 的 `WGMMA`，就把结果交给 CUDA Core 乘上缩放系数，再累加到高精度 FP32 寄存器中，并通过极致流水线把 **Tensor Core 矩阵乘** 与 **CUDA Core 缩放累加** 完全重叠起来——**既保住了精度，又几乎不损失吞吐**。
2. **极致精简 + 运行时 JIT 编译**：
   传统 CUTLASS 模板庞大、编译缓慢；DeepGEMM 核心代码极为精简（初始开源版核心内核仅数百行），采用轻量级**运行时 JIT 编译**。运行时拿到真实 `(M, N, K)` 后，把矩阵维度与分块尺寸直接固化为编译期常量，消除分支判断，并能自动挑选包括非 2 的幂次在内的最优分块，减少尾部 SM 闲置。

### 5.2 两种 MoE Grouped GEMM 布局

DeepGEMM 专门为 MoE 的 Prefill（训练）与 Decode 两个阶段设计了两种布局：

1. **Contiguous Layout（连续布局 —— 面向训练 & 推理 Prefill）**
   Batch 大、追求极限吞吐。将各专家的 Token 连续拼接成大 2D 矩阵（按 `BLOCK_SIZE_M` 对齐），配合 `m_indices` 标明每一块归属哪个专家。内存完全连续，方便 Hopper 的 **TMA** 高速异步搬运与 Persistent Kernel 跑满所有 SM。
2. **Masked Layout（掩码布局 —— 面向推理 Decode + DeepEP + CUDA Graph）**
   推理 Decode 阶段为了消除 CPU 调度开销必须开启 **CUDA Graph**（要求所有张量形状静态固定），但 DeepEP 低延迟模式收发完 Token 后，每个专家实际收到的有效 Token 数是动态变化的——若拷回 CPU 查看后再切块，CUDA Graph 就会失效。
   **DeepGEMM 的解法**：给每个专家预分配静态上限缓冲 `[num_experts, max_m, K]`，由 DeepEP 直接把每个专家**实际收到的有效 Token 数**写进 GPU 显存里的小数组 `masked_m[num_experts]`。DeepGEMM 启动后**完全无需 CPU 参与**，每个 SM 自己读取 GPU 上的 `masked_m[g]`：只要当前领到的 Tile 行号超过了 `masked_m[g]`，**直接提前跳过、不搬权重也不计算**。既完美兼容 CUDA Graph（零 CPU 同步），又保留了 Grouped GEMM 不做无效计算的优势。

### 5.3 核心辨析：DeepGEMM 要重排 Token，Triton `fused_moe` 不用，为什么？

在读源码时很容易发现一个差异：**DeepGEMM 要求输入 Token 按专家排好序（连续存放），自己不做乱序 Gather；而经典 Triton `fused_moe` 不重排 Token，只排轻量索引。** 背后有两层关键原因：

1. **硬件根因：TMA 只认连续 2D 内存，不支持乱序 Gather**
   Hopper 上最猛的异步搬运引擎 **TMA（Tensor Memory Accelerator）** 一条指令就能把一整块 2D 连续数据（如 `128 × 128`）从显存直灌共享内存，几乎不占计算线程——**但它有个硬限制：不支持按索引离散 Gather。** Triton `fused_moe` 靠 CUDA 线程逐行算地址发离散访存，在小 Batch 时省一次拷贝很划算，但在 **大 Batch + FP8** 场景下根本喂不饱 `WGMMA`。
2. **为什么重排并不“亏”？**
   - **单卡 / 本地场景**：调用 DeepGEMM 前本来就要把 BF16 激活值动态量化为 FP8，框架直接把 **「Token 重排（Permute）+ FP8 量化」融进同一个 Kernel**，读一次 BF16、写出排好序的 FP8，重排开销几乎是“顺手免费送的”。
   - **多卡 EP 场景（配合 DeepEP）**：Token 本来就要过一遍 **DeepEP `Dispatch`** 跨卡收发；DeepEP 收到发来的 FP8 Token 落盘写入本地显存时，**直接按专家编号放进了对应的连续槽位里**（无论是 Prefill 的 Contiguous 还是 Decode 的 Masked 布局），**原封不动就能直接喂给 DeepGEMM，中间压根不需要再跑一次额外重排**。

| 路线 | 是否需要 Token 物理重排 | 背后的工程权衡 |
| :--- | :---: | :--- |
| **Triton `fused_moe`** | **不需要**（只排索引，GEMM 1 里隐式 Gather） | 省掉重排拷贝和额外显存，适合中小 Batch、通用 GPU 或非 TMA 路径 |
| **DeepGEMM（及 CUTLASS / TRT-LLM）** | **需要**输入按专家连续排好（常与 **FP8 量化** 或 **DeepEP 收包** 合二为一） | 换取完全连续的 2D 内存布局，解锁 **TMA + WGMMA** 极致算力，在大 Batch 及 EP+FP8 场景下总耗时更低 |

---

## 六、DeepEP：补齐多卡 / 多机 MoE 的通信拼图

前面三节解决的都是单卡内“算得快”，而当模型规模超出单卡/单机显存、进入**专家并行（EP）**时，瓶颈就转移到了跨卡的 **Dispatch 与 Combine `All-to-All` 通信**。

### 6.1 为什么传统 NCCL 在 MoE 场景力不从心？

通用 NCCL 偏向均匀、大块的集合通信，面对 MoE 存在四个明显短板：
1. **负载动态不规则**：每个 Token 路由到的专家极不均匀，传统路径需要额外的元数据同步与显式重排；
2. **Decode 小包延迟过高**：Decode 阶段单包极小，经过 CPU 调度的通信路径固定延迟占主导；
3. **SM 资源抢占**：通信 Kernel 会霸占 GPU 计算单元（SM），拖慢并行计算任务；
4. **混合拓扑利用不足**：难以精细利用“机内 NVLink + 机间 RDMA”的非对称带宽结构。

### 6.2 DeepEP 的两套专用内核与原生 FP8 通信

针对训练/Prefill 与推理 Decode 的迥异特征，DeepEP 设计了两套专用内核：
- **高吞吐内核（训练 & 推理 Prefill）**：协同利用机内 **NVLink** 与机间 **RDMA（InfiniBand）** 进行高效分层转发（详情见前文《[Expert Parallelism 原理与推理实践](/2026/12/09/expert-parallelism/)》），并支持精细控制通信占用的 SM 数量，方便与计算重叠。
- **低延迟内核（推理 Decode）**：采用基于 **NVSHMEM / IBGDA** 的纯 RDMA 路径，**由 GPU 直接发起网络读写、绕过 CPU 瓶颈**，大幅压低小包延迟；同时提供基于 **Hook 的异步通信-计算重叠机制**，在后台收发数据时几乎不占 GPU SM（可配合双微批次交替执行，一个批次通信时另一个批次全速计算）。
- **原生低精度通信（FP8）**：分发 Token 时直接以 **FP8** 格式附带 scaling factor 传输，通信字节数直接减半，与 FP8 量化计算无缝衔接。

### 6.3 端到端闭环：DeepEP + DeepGEMM 在 Decode 阶段的配合

把全文串起来，现代大规模 FP8 MoE 推理（如 vLLM / SGLang 部署 DeepSeek-V3/R1）在 Decode 阶段的一次前向可以做到极致的**零 CPU 同步 + 零额外重排**：

```text
DeepEP Low-Latency Dispatch（纯 RDMA 收发 FP8 Token，直接落入静态槽位并写入 masked_m）
        │  （无需重排、无需拷回 CPU）
        ▼
DeepGEMM Masked Grouped GEMM 1（Gate + Up，SM 自读 masked_m 跳过无效 Tile）
        │
        ▼
SwiGLU 激活 + FP8 动态量化
        │
        ▼
DeepGEMM Masked Grouped GEMM 2（Down，复用 masked_m）
        │
        ▼
DeepEP Low-Latency Combine（纯 RDMA 退回源 GPU 并加权聚合）
```

整条链路既兼容 CUDA Graph，又同时吃到了 FP8 减半通信量、TMA+WGMMA 满血算力和零无效计算的红利。

---

## 小结

1. **边界清晰**：**Fused MoE** 底层是纯单卡融合计算层，**Grouped GEMM** 是它依赖的变长矩阵乘引擎，**DeepGEMM** 是面向 Hopper / 细粒度 FP8 的硬件特化 Grouped GEMM，而 **DeepEP** 负责跨卡/跨机的 `Dispatch` 与 `Combine` 通信。
2. **核心痛点**：MoE 动态路由导致各专家 Token 数极不均匀；强行套用 **Batched GEMM** 按最大值补零会造成高达 68%～90%+ 的无效计算与更致命的 **HBM 权重带宽浪费**。**Grouped GEMM** 通过将变长矩阵切成统一标准 **Tile**，配合 `Persistent Kernel` 常驻工人循环抢单，实现了高并行度、零空专家开销与跨组预取。
3. **融合细节**：经典 Triton `fused_moe` 靠 `moe_align_block_size` 只排轻量索引，利用 `idx // K` 在 GEMM 1 里隐式 Gather，并将反量化与乘 `topk_weights` 融进主循环和 Epilogue，避免中间张量反复落盘 HBM。
4. **硬件取舍**：**DeepGEMM** 之所以要求输入物理有序，是为了解锁 **TMA 连续 2D 异步搬运**；工程中通过把「重排 + FP8 动态量化」合二为一，或直接复用 **DeepEP Dispatch** 天然有序的接收缓冲区，把重排代价降到了接近于零，并与 **Masked Layout** 一起打通了 Decode + CUDA Graph 的完整闭环。
