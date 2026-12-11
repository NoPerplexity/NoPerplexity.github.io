---
title: "深入理解 Mooncake：以 KVCache 为中心的 PD 分离架构、Conductor 调度、Mooncake Store 与 Transfer Engine"
date: 2026-12-10 21:30:00
tags:
  - Mooncake
  - PD Disaggregation
  - KV Cache
  - RDMA
  - Distributed Inference
  - vLLM
  - SGLang
categories:
  - Distributed Inference
  - GPU Kernel
---

在《[PD 分离（Prefill-Decode Disaggregation）原理与工程实践](/2026/12/09/pd-disaggregation/)》中，我们看到把 Prefill 和 Decode 拆到独立集群，能够有效消除两者的算力/访存干扰与并行拓扑冲突。但在超长上下文（32K～128K+）、多轮对话、高并发洪峰的真实生产环境中，**只做 P→D 点对点直传还远远不够**。

月之暗面（Moonshot AI）与清华大学 MADSys 实验室为 Kimi 打造的推理平台 **Mooncake**（USENIX FAST'25 Best Paper），给出了更具颠覆性的范式演进——**从“以算力为中心”转向“以 KVCache 为中心（KVCache-centric）”**，核心思想一句话概括：**以存换算（Trading More Storage for Less Computation）**。本文系统拆解 Mooncake 的整体架构、Prefill 池创新（CPP 与逐层显存释放）、Conductor 全局调度与过载早拒算法，以及开源版 `Mooncake Transfer Engine` 与 `Mooncake Store` 的工程实现。

<!-- more -->

- 论文：*Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving* ([arXiv:2407.00079](https://arxiv.org/abs/2407.00079) / USENIX FAST'25 Best Paper)
- 开源仓库：[kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake)
- 前置阅读：《[PD 分离原理与工程实践](/2026/12/09/pd-disaggregation/)》、《[GPU 集群机内与跨机通信底座](/2026/12/09/gpu-interconnect-networking/)》、《[Context Parallelism](/2026/12/09/context-parallelism/)》

---

## 1. 为什么单纯 PD 分离还不够？——“以存换算”的提出

在 Kimi 这类主打超长上下文（长文档解析、多轮对话、Agent 工具调用）的线上服务中，传统的 PD 分离架构（如早期 DistServe / Splitwise 思路）会撞上三堵硬墙：

1. **HBM 容量极度稀缺，留不住历史前缀**：单台 8 卡 H800/H100 节点总 HBM 仅 640 GB，扣除模型权重与激活后，能留给历史 Prefix Cache 的显存微乎其微。一条 128K 上下文的 70B GQA 模型 KV Cache 就高达 **~40 GB**，几条请求就会把高价值的 System Prompt 和多轮对话历史从 HBM 里挤掉，导致大量重复 Prefill 计算。
2. **缓存亲和与负载均衡死锁**：如果只依赖单机本地缓存，热点前缀（如共享 System Prompt 或热门文档）只落在某一台 P 节点上。把所有请求全路由过去会把该节点打爆、TTFT 飙升；散给其他节点又全部 Cache Miss、每台重算一遍。
3. **集群周边硬件极度闲置**：现代 8 卡 GPU 服务器除了昂贵的 GPU，还插着 **1～2 TB CPU DRAM**、**几十 TB NVMe SSD** 以及高达 **8×400 Gbps 的 RDMA 网卡**。纯 GPU 推理时，这些海量的内存、硬盘与网卡带宽几乎全部在空转。

Mooncake 的破局点非常直接：**把整个 GPU 集群里闲置的 CPU DRAM、NVMe SSD 和 RDMA 网卡全部池化起来，建成一个 PB 级、近 GPU 的分布式共享 KVCache 池（Mooncake Store）**。

> **核心收益（论文与生产实测）**：在长上下文真实 trace 评测中，Mooncake 在严格满足 TTFT/TBT SLO 的前提下，将有效吞吐（Goodput）提升了 **59%～498%**（模拟长文本场景最高达 **525%**）；在 Kimi 线上 A800 / H800 千卡集群中，实际承载的请求量提升了 **75%～115%**。

---

## 2. 整体架构：三明治分层与请求全生命周期

Mooncake 将整个推理集群抽象为清晰的三层“三明治”结构（**Scheduling – Compute – Storage**）：

```mermaid
flowchart TB
    subgraph TOP["顶层：全局调度层（Control Plane）"]
        C["Mooncake Conductor（全局调度器）<br/>前缀哈希索引 · 缓存感知路由 · 热点迁移 · 预测式早拒"]
    end

    subgraph MID["中层：解耦计算层（Compute Plane，如 vLLM / SGLang）"]
        direction LR
        P["Prefill 节点池（P Pool）<br/>支持 CPP 跨机流水线<br/>逐层计算 + 逐层异步卸载 KV"]
        D["Decode 节点池（D Pool）<br/>Continuous Batching<br/>严格守住 TBT SLO 与 HBM 上限"]
    end

    subgraph BOT["底层：分布式存储与数据面（Storage & Data Plane）"]
        S["Mooncake Store<br/>池化全局 CPU DRAM / NVMe SSD / VRAM<br/>Master 元数据管理 + Client 贡献存储"]
        TE["Mooncake Transfer Engine<br/>端到端零拷贝 · 拓扑感知路由 · 多 NIC 聚合 RDMA"]
        S --- TE
    end

    C -->|"1. 路由决策与 Block ID 分配"| P
    C -->|"预选 D 节点与负载准入"| D
    P <-->|"2. 异步拉取命中前缀 / 写回增量 KV"| TE
    P -->|"3. 逐层流式 RDMA 推送至 D 侧 DRAM"| D
    TE <-->|"4. 跨机高速搬运（高达 8×400Gbps）"| D
```

### 一次请求的 4 步生命周期

Mooncake 按固定 Token 块（论文典型配置为 **512 tokens/block**）将 Prompt 切分，并为每块计算**链式前缀哈希**：

$$\text{Hash}_i = \text{Hash}(\text{Hash}_{i-1} \parallel \text{Tokens}_i)$$

这样只要前缀一致，无论来自哪个用户或哪轮对话，都能在全局索引中精确匹配到同一批 KVCache Block（类似于把 SGLang 的单机 RadixAttention 扩展到了全集群）。当一条新请求到达时，按 4 步流水执行：

```mermaid
flowchart LR
    S1["1. KVCache Reuse<br/>Conductor 按前缀哈希查表<br/>P 节点从远端 DRAM 异步拉取命中块"] --> S2["2. Incremental Prefill<br/>仅计算未命中的后缀 Token<br/>超长后缀触发 CPP 跨机流水"]
    S2 --> S3["3. Layer-wise Transfer<br/>Transfer Engine 逐层流式推送<br/>将完整 KV 写入 D 节点 DRAM 与 Store"]
    S3 --> S4["4. Continuous Decoding<br/>D 节点收齐全部 KV 后<br/>并入 Decode Batch 连续生成"]
```

1. **KVCache Reuse（前缀复用）**：Conductor 下发原始 Prompt、可复用的前缀 Block ID 列表以及新分配的完整 Block ID 列表。选中的 Prefill 节点通过 Transfer Engine 将远端 CPU DRAM 中的前缀 KV 异步加载到 GPU，跳过这部分重算。
2. **Incremental Prefill（增量预填充）**：仅对未命中的后缀做前向计算，并将新生成的 KV 写回分布式缓存池。若未命中 Token 数超过阈值 `prefill_chunk`（通常 $> 1000$ tokens，用于吃满单机算力），则切块进入 **Chunked Pipeline Parallelism（CPP）** 流水执行。
3. **Layer-wise Async Transfer（逐层异步传输）**：每个节点运行传输引擎（论文早期称为 Messenger，开源后演进为 Transfer Engine），在 Prefill 每算完一层时立刻异步把该层 KV 流式推送到目标 Decode 节点的 CPU DRAM，将网络传输时间完全掩盖在 Prefill 计算之后。
4. **Continuous Decoding（连续解码）**：Decode 节点收齐整条请求的 KV 后，将请求并入下一个 Decode Iteration 的 Continuous Batch。Decode 本地调度器在正式接入前会**二次校验（Double-check）**当前负载，确保不击穿 TBT SLO。

---

## 3. Prefill 池的工程创新：为什么用 CPP 而不是跨机 TP / SP？

很多人会问：既然 Chunked Prefill 已经可以把长 Prompt 切块塞进 Decode 节点混跑，或者 Prefill 节点可以直接开跨机 TP/SP 加速超长文本，为什么 Mooncake 还要专门设计一个独立的 Prefill 池并引入 **CPP（Chunked Pipeline Parallelism）**？

### 3.1 跨机并行方案的硬伤

对于 128K 级别的超长 Prompt，单台 8 卡机算完一次 Prefill 可能需要数秒甚至十几秒，必须跨多台 Prefill 机器并行加速。但传统并行在推理阶段都很别扭：

- **跨机 Tensor Parallelism（TP > 8）**：每层需要 2 次跨机 RDMA AllReduce，通信延迟直接拖垮 Prefill 的 MFU；
- **跨机 Sequence / Context Parallelism（SP / CP）**：虽然减少了权重通信，但每层 Attention 仍需跨机传递 KV（如 Ring Attention），不仅实现复杂，还会**和 KVCache 跨机搬运抢夺宝贵的 RDMA 网络带宽**；
- **动态重切拓扑成本高**：线上请求长度分布极不均匀（从几百 Token 到几十万 Token 混在一起），为不同长度动态重构 TP/SP 通信组几乎不可行。

### 3.2 Chunked Pipeline Parallelism（CPP）

Mooncake 巧妙地利用了 Decoder-only Transformer 的因果特性，将训练领域的流水线并行搬到了长上下文 Prefill 推理中：

- **静态分组**：将 Prefill 集群中每 $X$ 台节点编为一个流水线组（Stage $0 \to 1 \to \dots \to X-1$，每个节点负责连续若干层）。
- **按 Chunk 切分流水**：当未命中前缀的输入长度超过 `prefill_chunk` 时，将其切分为多个不超过 `prefill_chunk` 的微块（Chunk 0, Chunk 1, ...），依次送入流水线。不同节点同时计算同一请求的不同 Chunk。

```mermaid
flowchart LR
    subgraph N0["Stage 0 (Layers 0..L/2-1)"]
        direction TB
        C0A["t1: Chunk 0"] --> C1A["t2: Chunk 1"] --> C2A["t3: Chunk 2"]
    end
    subgraph N1["Stage 1 (Layers L/2..L-1)"]
        direction TB
        B0["t1: Idle"] --> C0B["t2: Chunk 0"] --> C1B["t3: Chunk 1"] --> C2B["t4: Chunk 2"]
    end
    C0A -.->|"仅传激活值"| C0B
    C1A -.->|"仅传激活值"| C1B
    C2A -.->|"仅传激活值"| C2B
```

CPP 带来了两个极佳的工程特性：
1. **极低的跨机通信**：只在 Pipeline Stage 边界传递当前 Chunk 的隐藏状态（Activation），极易与前向计算完全重叠，**高 MFU 且几乎不与 KVCache RDMA 抢带宽**；
2. **天然兼容长短文本**：短请求（$\le$ `prefill_chunk`）只走单个 Chunk，无额外切分开销；长请求自动享受 $X$ 节点并行加速，无需动态调整节点分组。

### 3.3 逐层流式卸载：彻底解放 Prefill 的 GPU 显存

因为 Prefill 是典型的 **Compute-bound** 阶段，GPU 算一层的耗时远大于通过 PCIe / RDMA 读写一层 KV Cache 的耗时。Mooncake 在 Prefill 节点上实现了**逐层异步加载与卸载**：

- 计算第 $l$ 层时，后台 CUDA Stream / Transfer Engine **同步预取**第 $l+1$ 层命中的历史前缀 KV 到 GPU；
- 第 $l$ 层算完后，立刻**异步写出**该层新生成的 KV 到本机 CPU DRAM（并流式推给 D 节点），随后**立刻释放第 $l$ 层占用的 GPU HBM**。

这一设计让 Prefill 节点的显存占用与上下文长度彻底脱钩——只要 Host DRAM 够大，Prefill 节点就不会因为长文本 OOM，大幅提升了并发调度弹性。

---

## 4. Conductor 全局调度：缓存亲和、负载均衡与热点自动迁移

有了全局分布式 KVCache 池，调度器 **Conductor** 面临一个核心权衡：
- 如果死盯**最高前缀命中率**，热门前缀所在节点会排起长队，TTFT 爆炸；
- 如果死盯**最短队列负载均衡**，请求会被散到没有缓存的节点，白白重算或承受高额跨机拉取开销。

### 4.1 缓存感知的 Prefill 路由（Cache-aware Global Scheduling）

Conductor 为每条到达的请求 $r$ 遍历候选 Prefill 节点 $p \in \mathcal{P}$，直接以**预估端到端首字时间**作为统一标尺进行打分：

$$\widehat{\text{TTFT}}(r, p) = T_{\text{queue}}(p) + T_{\text{transfer}}(r, p) + T_{\text{prefill}}\bigl(L_{\text{total}} - L_{\text{hit}}(r, p)\bigr)$$

其中：
- $T_{\text{queue}}(p)$：节点 $p$ 当前排队等待时间（负载项）；
- $T_{\text{transfer}}(r, p)$：从远端或本地 DRAM 加载复用前缀所需的传输时间（若前缀就在本机 DRAM，则远小于跨机拉取）；
- $T_{\text{prefill}}(L_{\text{uncached}})$：仅计算未命中后缀所需的 Prefill 算力耗时（缓存收益项）。

Conductor 优先挑选能满足 TTFT SLO 且 $\widehat{\text{TTFT}}(r, p)$ 最小的节点，从而在同一物理量纲（时间）下自动统一了“缓存命中”与“算力均衡”。

### 4.2 启发式热点自动迁移（Heuristic-based Automated Hot-Spot Migration）

线上流量存在极强的偏斜（Skew）：全平台通用的 System Prompt 每秒被访问成百上千次，而普通用户上传的私人 PDF 可能一小时只访问两次。精准预测每个 Block 未来的访问频率既困难又容易过拟合。

Mooncake 给出了一个非常优雅的**零预测、按需被动扩散**方案：

1. 假设热点前缀目前只在节点 $p_1$ 上有缓存，当并发请求激增导致 $p_1$ 排队过长（$\widehat{\text{TTFT}}(r, p_1)$ 超过阈值或不如空闲节点）；
2. Conductor 会将该请求调度给一个**空闲的节点 $p_2$**；
3. 如果远端 $p_1$ 的可复用前缀长度显著优于 $p_2$ 本地已有命中长度（超过设定阈值），$p_2$ 会通过 RDMA **直接从 $p_1$ 拉取这些 KVCache 块，并顺手保留一份副本在 $p_2$ 本地 DRAM**。

这套机制的妙处在于**自平衡的正反馈**：
- **越热的 Block**，原节点越容易过载 → 越频繁触发跨机拉取 → 自然在集群中扩散出更多副本，承载更高并发；
- **冷门 Block** 永远不会被挤到其他节点，天然只存 1 份，不浪费内存，随后被 LRU 自动淘汰。

---

## 5. 过载场景的杀手锏：Prediction-based Early Rejection

学术界早期推理系统大多假设“集群资源充足、所有请求都会被处理”。但 Kimi 面临的是真实互联网流量洪峰——GPU 卡数短期无法无限扩容，系统经常处于**持续过载（Overload）**状态。

在过载场景下，Mooncake 重新定义了优化目标 **Effective Goodput**：**只有同时满足 TTFT 与 TBT SLO 并完整跑完输出的请求才计入有效吞吐**；任何中途因超时或过载被丢弃的请求，它之前消耗的所有 Prefill 算力都是纯浪费。

### 5.1 为什么朴素 Early Rejection 会引发“反相震荡”？

- **没有提前拒绝时**：请求在 P 节点花 5 秒算完 128K Prefill，交接给 D 节点时，D 节点发现当前 Batch 已满、再加进来会击穿 TBT SLO，于是将其拒收 → **5 秒 Prefill 算力全部白费**。
- **朴素 Early Rejection**：既然如此，在请求刚到达、尚未开始 Prefill 时，Conductor 就提前检查 $\max(\text{Load}_P, \text{Load}_D)$，只要 D 节点已经高负载就直接拒绝。

听起来很合理，但 Mooncake 团队在真实集群中观测到了一个极其反直觉的现象——**P 与 D 的负载剧烈反相震荡（Anti-phase Load Oscillation）**：

```mermaid
flowchart LR
    S1["Stage 1<br/>P、D 当前都空闲<br/>Conductor 大量放行请求<br/>P 迅速打满"] --> S2["Stage 2<br/>几秒后这批 Prefill 同时完成<br/>瞬间涌入 D 节点<br/>D 负载飙升至过载"]
    S2 --> S3["Stage 3<br/>Conductor 看到 D 过载<br/>疯狂拒收新请求<br/>P 节点瞬间空转"]
    S3 --> S4["Stage 4<br/>无新请求进入 D<br/>D 消化完后突然变空<br/>Conductor 再次开闸泄洪"]
    S4 --> S1
```

**根本原因**：从请求被 Conductor 放行，到它真正完成 Prefill 进入 Decode 节点，中间存在长达数秒的 **TTFT 时间滞后（Time Lag）**。在控制论里，用“当前时刻 $t$ 的观测值（$\text{Load}_D(t)$）”去控制“$t + \Delta t$ 时刻才生效的输入”，必然产生剧烈的过冲与震荡，导致 P 和 D 交替空转，集群整体利用率暴跌。

### 5.2 基于预测的提前拒绝（Prediction-based Early Rejection）

解决办法是把“在途请求（In-flight Requests）”纳入控制回路：
- Conductor 在判断时刻 $t$ 是否接纳新请求时，不再只看 D 节点**当前**的负载，而是结合**正在 Prefill 队列中执行的在途请求**、预计完成的时刻以及预测的生成长度（Output Length Prediction），推算未来短期窗口 $t + \widehat{\text{TTFT}}$ 时 D 节点的**预测负载 $\widehat{\text{Load}}_D(t + \Delta t)$**；
- 一旦预测未来 D 节点将被占满，立刻在入口处平滑限流/早拒（或按请求优先级调度），绝不让注定被 D 拒收的请求白耗 P 的算力。

论文在 8P + 8D 集群上以 **2× 速率回放 23,000 条真实请求**模拟严重过载，结果非常直观：

| 过载控制策略 | 被拒绝的请求数（越少代表 Goodput 越高） | 核心表现 |
| --- | :---: | --- |
| Baseline（无提前拒绝，D 侧拒收） | 4,183 | 大量长文本算完 Prefill 后被 D 丢弃，算力严重空耗 |
| 朴素 Early Rejection | 3,771（-9.9%） | 减少了无效 Prefill，但 P/D 负载严重反相震荡 |
| **Prediction-based Early Rejection** | **3,589（-14.2%）** | 消除负载震荡，P/D 双池均保持平滑高水位运行 |

---

## 6. 开源底座拆解（一）：Mooncake Transfer Engine

在开源项目 [`kvcache-ai/Mooncake`](https://github.com/kvcache-ai/Mooncake) 中，**Transfer Engine（TE）** 是整个数据面的心脏——也是目前被 SGLang、vLLM 等框架独立集成最广泛的组件。它要解决的核心工程难题是：**如何在单机高达 8×400 Gbps（理论 400 GB/s，逼近 DRAM 带宽）的多网卡异构服务器上，把离散 Paged KVCache 以接近线速的零拷贝方式跨机搬运出去？**

### 6.1 两大核心抽象：`Segment` 与 `BatchTransfer`

Transfer Engine 对上层屏蔽了底层 RDMA Verbs / PCIe / NVMe-oF 的复杂性，只暴露两个极简抽象：

- **`Segment`**：一段已注册、可被远端直接读写的连续地址空间。
  - **RAM Segment**：易失性内存，涵盖 CPU DRAM 或 GPU VRAM（支持 GPUDirect RDMA）；
  - **NVMe-oF Segment**：持久化高速块存储空间。
- **`BatchTransfer`**：封装一次批量异步同步请求，支持将本机一个 Segment 中**一组非连续的内存地址切片**，一次性读写到远端多个 Segment 的对应位置（支持双向 Read/Write）。从语义上看，它就像一个**异步、无锁、支持任意离散拓扑的 `AllScatter / AllGather`**，完美匹配 PagedAttention 离散页表的内存布局。

### 6.2 四大核心性能黑科技

1. **端到端零拷贝（Zero-Copy）**：所有参与传输的 DRAM/VRAM 预先注册为 RDMA Memory Region（MR），数据经单边 RDMA Read/Write 直达远端内存/显存，全程绕过内核协议栈与 CPU 拷贝。
2. **拓扑感知路径选择（Topology-aware Path Selection）**：
   现代 8 卡服务器通常有双路 CPU（NUMA 0 / NUMA 1）、多颗 PCIe Switch 与 4～8 张 RDMA 网卡。如果 `cuda:0` 的显存选了挂在另一个 CPU Socket 上的网卡，流量就会被迫横穿 QPI/UPI 总线，带宽腰斩。Transfer Engine 在初始化时自动发现（或通过 JSON 声明）设备亲和拓扑矩阵，优先走同 PCIe Switch / 同 NUMA 的本地网卡，本地满载或故障时再回退次选网卡：

   ```json
   {
     "cpu:0": [["mlx5_0", "mlx5_1"], ["mlx5_2", "mlx5_3"]],
     "cpu:1": [["mlx5_2", "mlx5_3"], ["mlx5_0", "mlx5_1"]],
     "cuda:0": [["mlx5_0"], ["mlx5_1", "mlx5_2", "mlx5_3"]]
   }
   ```
   *(列表中第一组为最高优先级本地亲和网卡，第二组为跨拓扑备选网卡)*

3. **多网卡聚合与条带化（Multi-NIC Aggregation）**：面对单次几十 GB 的长上下文 KVCache，单张网卡会立刻成为瓶颈。TE 自动将大批量传输任务切片，并行分发到多张 RDMA NIC 上并发传输，并配合 **Endpoint Pooling** 复用 RDMA QP 连接，消除建连开销。
   - **官方实测（40 GB KV，相当于 LLaMA3-70B 128K 上下文）**：在 `4×200 Gbps` RoCE 集群下实测吞吐达 **87 GB/s**（TCP 的 **2.4×**）；在 `8×400 Gbps` RoCE 集群下实测吞吐高达 **190 GB/s**（TCP 的 **4.6×**）。
4. **多协议统一与自动故障切换（Failover）**：同一套 API 统一支持 RDMA（InfiniBand / RoCEv2）、TCP、NVLink、NVMe-oF 等多种传输后端；当某条 RDMA 链路出现短暂拥塞或报错时，引擎自动透明切换至备选网卡路径重试，保障大规模集群稳定性。

---

## 7. 开源底座拆解（二）：Mooncake Store

如果说 Transfer Engine 是负责搬砖的“高速物流网”，那么 **Mooncake Store** 就是建在它之上的**面向 LLM 推理的分布式 KV 对象存储引擎**。

### 7.1 控制面与数据面彻底解耦

Mooncake Store 采用极简的高性能架构，主要由 **Master Service** 与 **Client** 组成（外加 Transfer Engine 所需的独立元数据注册中心，如 etcd / Redis / HTTP）：

```mermaid
flowchart TB
    subgraph CP["控制面（Control Plane · 亚毫秒级 RPC）"]
        M["Mooncake Master Service（支持 HA）<br/>全局空间池编排 · 对象元数据 · 副本放置<br/>租约（Lease）管理 · 淘汰策略 · 多租户配额"]
        ETCD["TE Metadata Service<br/>(etcd / Redis / HTTP)<br/>维护 Segment 地址与 RDMA rkey"]
    end

    subgraph DP["数据面（Data Plane · 彻底绕过 Master）"]
        C1["Client A（推理节点 / 独立存储节点）<br/>发起 Put / Get + 贡献本地 DRAM/SSD Segment"]
        C2["Client B（推理节点 / 独立存储节点）<br/>发起 Put / Get + 贡献本地 DRAM/SSD Segment"]
        C1 <-->|"Transfer Engine 零拷贝 P2P RDMA 直传"| C2
    end

    C1 <-->|"RPC: 分配空间 / 查位置 / 续租约"| M
    C2 <-->|"RPC: 分配空间 / 查位置 / 续租约"| M
    C1 -.->|"注册/发现 Segment"| ETCD
    C2 -.->|"注册/发现 Segment"| ETCD
```

这个设计有两个极其精妙的工程特点：

1. **Client 身兼两职（去中心化存储贡献）**：代码中只有统一的 `Client` 角色——对上层推理引擎而言，它是发起 `Put` / `Get` 请求的客户端；对集群而言，它同时把本机空闲的一段连续 DRAM（或 SSD）注册成存储 Segment 贡献进全局池。
2. **数据面完全绕过 Master**：`Put` / `Get` 时，Client 只向 Master 请求亚毫秒级的元信息（“写到哪个 Client 的哪段偏移”或“去哪个 Client 读”），随后**所有几十 GB 的 KV 字节流全部由 Client-to-Client 通过 Transfer Engine 点对点 RDMA 零拷贝直传**，Master 永远不会成为带宽瓶颈。

### 7.2 专为 LLM 打造的存储语义

相比 Redis / Memcached / 传统对象存储，Mooncake Store 针对 LLM 推理做了深度定制：

- **多级异构介质池化**：统一管理 GPU VRAM、CPU DRAM、CXL 内存、本地 NVMe SSD 乃至分布式文件系统；支持按高水位线（`eviction_high_watermark_ratio`）触发批量淘汰与 **SSD Offload-on-Evict**，把热点留内存、温数据沉硬盘。
- **租约保护（Lease）与精细化 Pin 控制**：
  - 分布式缓存最怕“A 节点正在 RDMA 读一块 KV，Master 却因为空间满把它淘汰覆写了”。Mooncake Store 通过对象级 **Lease（租约）**保证处于有效租约期内的对象绝不会被淘汰；
  - 支持单对象粒度的策略控制：副本数（Replica Count）、首选节点（Preferred Segments）、`soft pin` 与 `hard pin`（防止核心 System Prompt 或关键权重被误驱逐），并支持多租户配额隔离（Tenant Quota）。
- **与推理引擎解耦的弹性生命周期**：KVCache 的生命周期独立于单个 vLLM / SGLang 进程——推理节点重启、扩缩容或版本升级时，缓存在外部独立 Client 节点或池中的海量历史 KV 依然完好无损。

---

## 8. 开源生态演进：Mooncake 如何接入 vLLM / SGLang 与多模态/RL？

今天的开源 `kvcache-ai/Mooncake` 早已不只是 Kimi 的内部方案，而是成为了开源分布式推理事实上的标准组件之一，典型落地模式包括：

1. **PD 分离直传后端**：SGLang、vLLM（以及云原生推理编排项目 `llm-d`）均可直接将 **Mooncake Transfer Engine** 作为 PD 分离的 KV 传输后端（与 NVIDIA NIXL 处于同一生态位），跑通高带宽跨机直写。
2. **L3 分布式 KV Cache 池化**：
   - **SGLang HiCache + Mooncake Store**：构建 `GPU HBM (L1) → Host DRAM (L2) → Mooncake 全局分布式池 (L3)` 三级缓存体系；
   - **vLLM V1 `MooncakeStoreConnector`**：通过 vLLM V1 Connector API，将 vLLM 的内容寻址 KV Block Hash 直接映射为 Mooncake Store 对象 Key，实现跨实例前缀共享，无需部署昂贵的共享并行文件系统。
3. **超越文本 KVCache 的泛化场景**：
   - **多模态 EPD 分离（Encode–Prefill–Decode）**：将计算密集的视觉编码器（ViT）独立拆出，通过 Mooncake Transfer Engine 把大体积图像 Embedding 高速传给 LLM Prefill 节点（如 SGLang EPD、SGLang-Omni 多阶段跨组件传 Tensor）；
   - **分布式强化学习（RL）权重热更新**：利用 Mooncake Transfer Engine 做千卡级 RDMA P2P 零拷贝模型权重同步，同时 Mooncake Store 也已支持将 Model Weights 作为一等公民进行统一托管与快速拉起。

### 选型速查：什么时候该用 Mooncake 的哪一层？

| 业务特征与集群规模 | 推荐架构 | 核心理由 |
| --- | --- | --- |
| 单机 8 卡、短上下文、低复用 | 单引擎本地 Prefix Cache（如 RadixAttention）+ Chunked Prefill | 无需跨机网络开销，单机性价比最高 |
| 多机集群、长文本、低前缀复用、有 RDMA | **PD 分离 + Mooncake Transfer Engine** | 消除 P/D 干扰，走 TE 零拷贝多网卡直传即可 |
| 多机集群、长上下文 + 高前缀复用（多轮对话 / Agent / RAG）、有 RDMA | **PD 分离 + Mooncake Store（L3 全局 KV 池）+ 缓存感知调度** | 充分利用集群闲置 DRAM/SSD，大幅削减重复 Prefill 算力 |
| 超大规模持续高负载洪峰（MaaS 平台） | 上述全套 + **CPP + Prediction-based Early Rejection** | 守住长文本 TTFT 与过载下的 Effective Goodput |

---

## 小结

1. **核心范式转变**：Mooncake 用“**以存换算**”把 GPU 集群里闲置的 CPU DRAM、NVMe SSD 和 8×400G RDMA 网卡拧成了一张全局共享的分布式 KVCache 池，解决了 HBM 装不下、缓存孤岛与算力浪费三大难题。
2. **Prefill 与调度双引擎**：Prefill 池用 **CPP** 替代跨机 TP/SP 解决超长上下文加速，用**逐层卸载**彻底解放显存；**Conductor** 以预估 TTFT 统一权衡缓存命中与排队负载，并用“过载时被空闲节点拉走顺手留副本”的启发式策略实现**热点自动扩散**。
3. **直面真实过载**：揭示了朴素提前拒绝因 TTFT 滞后引发的 **P/D 反相震荡**，通过把在途请求计入未来解码负载预测（**Prediction-based Early Rejection**），在资源受限时最大化有效 Goodput。
4. **可插拔的开源工程底座**：**Transfer Engine**（`Segment` + `BatchTransfer`、拓扑感知、多 NIC 条带零拷贝）与 **Mooncake Store**（控制/数据面分离、租约保护、多级存储）已深度融入 vLLM / SGLang 生态，成为超大规模分布式推理与多模态/RL 数据搬运的核心基础设施。
