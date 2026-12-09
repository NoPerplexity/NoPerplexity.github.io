---
title: "PD 分离（Prefill-Decode Disaggregation）原理与工程实践：KV 传输建模、异构重排、池化与 RDMA 网络"
date: 2026-12-09 16:00:00
tags:
  - GPU
  - PD Disaggregation
  - KV Cache
  - RDMA
  - Mooncake
  - Distributed Inference
categories:
  - Distributed Inference
  - GPU Kernel
---

在大规模 LLM 在线推理中，Prefill（计算密集）与 Decode（访存密集）混部在同一组 GPU 上，不仅会造成严重的延迟抖动，还会让 TP、EP、CP 等并行策略陷入“两头不讨好”的死锁。**PD 分离（Prefill–Decode Disaggregation）** 将两个阶段解耦到独立集群，把此前各自独立的并行维度真正串成了一套生产级分布式推理架构。

本文按「**为什么必须拆开 → 完整请求生命周期 → KV 传输量与带宽建模 → P/D 异构拓扑下 KV 如何零拷贝重排 → 分布式 KV Cache 池化（Mooncake）→ 跨机 RDMA 网络底座**」六个维度系统拆解 PD 分离。

<!-- more -->

> 约定：单请求序列长度为 $L$，模型层数为 $N_L$，KV Head 数为 $H_{KV}$，单头维度为 $d$。前置通信与并行基础参见《[NCCL 常用 Collective API](/2026/12/09/nccl-collective-api/)》、《[Tensor Parallelism](/2026/12/09/tensor-parallelism/)》、《[Expert Parallelism](/2026/12/09/expert-parallelism/)》与《[Context Parallelism](/2026/12/09/context-parallelism/)》。

---

## 1. 为什么一定要把 Prefill 和 Decode 拆开？

LLM 推理的两个阶段在硬件瓶颈上几乎完全相反：

| 维度 | Prefill（预填充） | Decode（解码） |
| --- | --- | --- |
| **计算形态** | 一次处理 $L$ 个 Token，大矩阵乘（GEMM） | 每次仅生成 1 个 Token，向量-矩阵乘（GEMV / 小 GEMM） |
| **硬件瓶颈** | **Compute-bound**（算力受限） | **Memory-bound**（HBM 带宽受限） |
| **核心 SLO 指标** | **TTFT**（首字延迟） | **TPOT / ITL**（每 Token 生成延迟）与吞吐 |
| **理想并行策略** | **小 DP + 大 TP / CP**（吃满算力、压低长序列 TTFT） | **大 DP Attention + 大 EP**（拉大 Batch 摊薄权重访存） |

当两者**混部（Colocated）**在同一组 GPU 上时，会产生三个结构性矛盾：

1. **计算与延迟互相干扰（Interference）**：只要插进来一个长 Prompt 的 Prefill，同卡上正在 Decode 的所有请求就会被卡住数百毫秒，TPOT 出现剧烈毛刺。即便用 **Chunked Prefill** 把长 Prompt 切块交错执行，本质上也只是“把大卡顿拆成小抖动”，且每次切块都会导致历史 KV Cache 被反复读取。
2. **并行拓扑冲突**：混部被迫共用同一套并行策略——为了压低长 Prompt 的 TTFT 开大 TP/CP，Decode 阶段的跨卡通信占比会飙升；为了提升 Decode 吞吐切大 DP+EP，长输入的首字延迟又会直接击穿 SLO。
3. **资源配比僵化**：RAG / Agent 场景输入极长、输出极短；深度思考（CoT）模型输入很短、输出上万 Token。混部无法按业务特征独立扩缩容 P 和 D，也无法针对性混用异构卡（例如高算力卡跑 P、高带宽/大显存卡跑 D）。

---

## 2. PD 分离的完整生命周期与逐层流水线

把集群拆成 **Prefill 池（P 节点）** 和 **Decode 池（D 节点）** 后，一次请求按 5 步流转：

```mermaid
flowchart LR
    R["1. Router 智能路由<br/>感知 Prefix 命中与负载"] --> H["2. Handshake 预留显存<br/>D 分配 Paged Block<br/>返回物理地址与 RDMA rkey"]
    H --> T["3. Prefill + 逐层流式传输<br/>算第 l+1 层同时<br/>RDMA 异步写第 l 层 KV"]
    T --> F["4. 吐出首字 (TTFT)<br/>P 返回第 1 个 Token<br/>发完成信号给 D"]
    F --> D["5. D 节点无缝接管<br/>直接并入 Decode Batch<br/>开始自回归生成"]
```

核心在于第 3 步的 **逐层流式传输（Layer-wise Streaming Transfer）**：$P_i$ 算完第 $l$ 层的 KV Cache 后，**不等整网全部算完**，立刻通过 RDMA 单边写（One-sided RDMA Write）把第 $l$ 层 KV 异步推送到 $D_j$ 预留好的显存页中，与此同时 GPU 继续计算第 $l+1$ 层，从而把跨机通信隐藏在 Prefill 计算背后。

---

## 3. 算一笔账：KV Cache 跨机传输到底有多重？

PD 分离的代价，是把原本留在本地 HBM 的 KV Cache **跨网络搬运一次**。能不能藏住这笔开销，决定架构成败。

### 3.1 单 Token KV Cache 体积对比

- **标准 GQA（以 70B 级模型为例：$N_L=80, H_{KV}=8, d=128$, BF16）**：
  $$\text{KV}_{\text{GQA}} = 2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327{,}680\text{ B} \approx 320\text{ KB/token}$$
  - $L = 32\text{K}$ 上下文 → 总 KV 约 **10 GB**
- **MLA（以 DeepSeek-V3 为例：$N_L=61$, 压缩潜向量维度 $d_c + d_r = 512 + 64 = 576$, BF16）**：
  $$\text{KV}_{\text{MLA}} = 61 \times 576 \times 2\text{ B} \approx 70\text{ KB/token}$$
  - $L = 32\text{K}$ 上下文 → 总 KV 仅 **2.2 GB**（比同级 GQA 缩小近 **5 倍**）

### 3.2 带宽核算与流水线隐藏条件

假设集群为每张 GPU 配一张 **400 Gbps（50 GB/s）** RDMA 网卡（8 卡机整机 400 GB/s）：

- 传输 32K GQA 的 10 GB KV（若按 TP8 分摊到每卡 1.25 GB），理论纯传输时间仅约 **25 ms**；
- 传输 32K MLA 的 2.2 GB KV，单卡仅需 **~44 ms**（若多卡按层分片并行传，可压缩至 **< 10 ms**）；
- 而 32K 上下文的 Prefill 纯计算时间通常在数百毫秒量级。

只要满足流水线隐藏条件：
$$T_{\text{transfer}}(\text{layer } l) \le T_{\text{compute}}(\text{layer } l+1)$$

**除最后一层外，几乎全部 KV 传输时间都能被完全藏进 Prefill 计算里**，暴露在 TTFT 上的额外延迟仅有最后一层的几毫秒。这也解释了为什么 **MLA + FP8 KV Cache** 与 PD 分离是天作之合——每 Token KV 体积压到几十 KB 后，跨机带宽压力瞬间减轻一个数量级。

---

## 4. P/D 异构拓扑下，KV Cache 怎么重排？

PD 分离的一大核心红利是**允许 P 和 D 采用完全不同的并行拓扑**（例如 P 用 `TP8` 或 `CP4`，D 用 `DP Attention + EP`）。此时 KV Cache 的跨机传输与对齐，本质上是解决三个维度的映射问题：**Head 维（TP 异构）**、**序列维（CP 异构）** 与 **显存 Layout 维**。

### 4.1 Head 维重排：TP 度不同（GQA vs MLA）

#### ① GQA 模型（以 $H_{KV}=8$ 为例）

- **P 的 TP 大、D 的 TP 小（最常见）**：
  - `P = TP8 → D = TP4`（**多对一聚合 / Many-to-One**）：$P_0, P_1$ 各算了 $h_0, h_1$，共同 RDMA Write 给需要 2 个 Head 的 $D_0$；其余卡同理。
  - `P = TP8 → D = DP Attention (TP1)`（**8 对 1 汇聚**）：某条请求在 D 侧只落在单卡 $D_k$ 上，8 张 P 卡同时向 $D_k$ 写入 8 个 Head。工程上需重点防范 **Incast 网络拥塞**（8 路齐打 1 张网卡），通常通过交错层发送与拥塞控制平滑流量。
- **P 的 TP 小、D 的 TP 大**：
  - `P = TP2 → D = TP8`（**一对多拆分 / One-to-Many**）：$P_0$ 将本地的 $h_0 \sim h_3$ 分别发给 $D_0 \sim D_3$。
  - 若 D 侧出现 $TP > H_{KV}$ 的 KV Head 冗余副本（如 $H_{KV}=8, TP=16$），**不要跨机发两份**：P 只跨 RDMA 发给 D 的 1 张卡，D 机内再走高带宽 NVLink 本地拷贝给配对卡，直接省一半跨机带宽。

#### ② MLA 模型（$H_{KV}=1$）——按层分片打满多网卡

在 MLA 下，所有 TP 卡存的都是同一份完整的压缩潜向量 $(c_{KV}, k_R)$。因此 `P = TP8 → D = TP1` 时**完全不需要拼接 Head**，反而可以做**按层分片传输（Layer-sharded Transfer）**：
- $P_0$ 负责传第 $0, 8, 16, \dots$ 层；
- $P_1$ 负责传第 $1, 9, 17, \dots$ 层；……
- 8 张 P 卡的网卡**同时并行打满带宽**，既不传任何重复数据，又零 Head 重排开销。

### 4.2 序列维重排：P 开 CP，D 不开 CP（如 `ZigZag CP4 → DP1`）

以 128K 长 Prompt 为例，P 侧开 **ZigZag Ring CP = 4**：
- $P_0$ 持有 `[Chunk 0, Chunk 7]`，$P_1$ 持有 `[Chunk 1, Chunk 6]`，$P_2$ 持有 `[Chunk 2, Chunk 5]`，$P_3$ 持有 `[Chunk 3, Chunk 4]`。

到了 D 侧，若单卡（DP1）装得下整条 128K KV，**不需要额外做序列重排拷贝**——直接靠 PagedAttention 页表定址“一步写到位”：
1. D 节点按逻辑顺序预分配好物理页表 `[Page 0, Page 1, ..., Page N-1]`，并将地址表发给 $P_0 \sim P_3$；
2. $P_0$ 直接将 `Chunk 0` 写入前 $1/8$ 物理页、将 `Chunk 7` 写入最后 $1/8$ 物理页；$P_1 \sim P_3$ 同步并行写入中间物理页；
3. **ZigZag 的首尾乱序在 RDMA 落地瞬间自动归位**，全程零额外搬运。

### 4.3 最容易踩的暗坑：显存 Layout 决定能不能“零拷贝 RDMA”

假设单个 KV Block 存 $B$ 个 Token、$H$ 个 Head、每头维度 $d$，在 `P = TP8 (H=1) → D = TP4 (H=2)` 时，两种内存排布的性能天差地别：

- **Token-first（`[B, H, d]`，NHD）——跨步写地狱**：
  D 卡显存里排列为 `[tok0_h0, tok0_h1, tok1_h0, tok1_h1, ...]`。$P_0$ 传来的 `h0` 在 D 卡里每隔几百字节就得跳过 `h1`，变成极度细碎的 **Strided Write**，RDMA 网卡 IOPS 瞬间被打爆、带宽暴跌；被迫额外起 GPU Kernel 先做 `Transpose/Pack` 到临时 Staging Buffer 再传输。
- **Head-first（`[H, B, d]`，HND）+ Layer-first——零拷贝满速**：
  显存按 `[Num_Layers, 2, H, Num_Blocks, B, d]` 组织：同一层的同一个 Head 连续成一大块。$P_0$ 一发大包 RDMA Write 直接填满 `h0` 切片，$P_1$ 直接填满 `h1` 切片——**0 次 GPU Transpose、0 次 Staging Buffer 拷贝**，直接打满 400Gbps 线速。

```mermaid
flowchart LR
    TP["TP 异构（Head 维）<br/>GQA: HND 连续切片直写<br/>MLA: 按层分片打满多网卡"] --> ENGINE["异步传输引擎<br/>Mooncake TE / NVIDIA NIXL<br/>Batch Scatter-Gather 下发"]
    CP["CP 异构（序列维）<br/>PagedAttention 页表定址<br/>ZigZag 落地即自动归位"] --> ENGINE
    ENGINE --> GOAL["目标 D 节点 HBM<br/>全程 0 GPU Transpose<br/>0 CPU 参与 · 零拷贝落地"]
```

---

## 5. 进阶：为什么需要分布式 KV Cache Pool（Mooncake 架构）？

如果只做 **P → D 点对点直传**，在多轮对话、Agent、长 System Prompt 等前缀高度复用的场景下，系统依然会被迫大量重算 Prefill。核心原因有三堵墙：

1. **HBM 容量太小、生命周期极短（留不住）**：D 节点在请求吐完（EOS）后必须立刻释放 HBM 给下一个 Decode Batch；P 节点扣掉权重和激活后能留给历史缓存的 HBM 余量极少（几十 GB 级），几条 32K 请求就把旧缓存 LRU 挤掉了。
2. **缓存与计算强绑定（命中率与负载均衡死锁）**：若某份 32K System Prompt 只缓存在 $P_1$ 的 HBM 里，20 个并发请求全路由给 $P_1$ 会把 $P_1$ 打爆而其他 P 节点空转；散给其他 P 节点则全部未命中、每台重算一遍。
3. **机箱里的海量内存白白闲置**：一台 8 卡 GPU 服务器除了 HBM，通常还插着 **1~2 TB CPU DRAM** 和 **几十 TB NVMe SSD**，纯 GPU 推理时几乎空转。

以 **Mooncake** 为代表的 **KVCache-Centric（以 KV Cache 为中心）架构**，将集群闲置的 CPU DRAM / NVMe SSD 通过 RDMA 池化成**全局共享的分布式 KV Cache Store**：

```mermaid
flowchart TB
    POOL["全局分布式 KV Cache Pool<br/>集群闲置 CPU DRAM + NVMe SSD<br/>（数十~上百 TB · 按前缀 Hash 全局索引）"]
    P["Prefill 集群（P 节点）<br/>命中则 RDMA 拉取跳过重算<br/>未命中则计算并异步写入 Pool"]
    D["Decode 集群（D 节点）<br/>接收完整 KV 执行大 Batch Decode"]

    POOL <-->|"RDMA 读写（400Gbps）"| P
    P -->|"逐层流式 RDMA Write"| D
    POOL -.->|"全命中时直拉 KV"| D
```

池化带来三个质变：
- **容量放大 1~2 个数量级**：多轮对话和 Agent 上下文可跨分钟甚至跨小时留存，大幅拉高 Prefix Cache 命中率；
- **缓存与计算彻底解耦**：任意空闲 P 节点均可按前缀 Hash 从全局 Pool 拉取 KV，彻底打破路由孤岛；
- **“拉”远比“算”便宜**：走 400Gbps RDMA 拉取 32K 上下文 KV 仅需 40~200 ms 且不占 Tensor Core，省下的算力全部服务于真正未命中的新请求。

---

## 6. 跨机网络底座：为什么不是普通以太网？

PD 分离对跨机带宽与延迟极其敏感，真实 AI 推理集群的互联通常分为 4 个层级：

| 互联方案 | 物理介质 / 协议 | 单卡常见带宽 | GPUDirect RDMA | 适用性与特点 |
| --- | --- | --- | --- | --- |
| **普通 TCP/IP 以太网** | 通用数据中心网络 | 10~100 Gbps（常整机共享） | ❌（经 CPU 与内核拷贝） | **不适合 PD 分离**：带宽不足且 CPU 跑协议栈先被打满 |
| **高速以太网 + RoCEv2** | 开放以太网（200G / 400G / 800GbE） | 400 Gbps（50 GB/s，每卡 1 网卡） | ✅（UDP/IP 封装 RDMA） | **云厂商与国内大厂主流**（如 Spectrum-X），性价比高，需配无损流控 |
| **InfiniBand（IB）** | 专用 HPC/AI 网络（Quantum-2 / X800） | 400~800 Gbps（50~100 GB/s） | ✅（原生硬件无损 RDMA） | 延迟最低、原生无损、开箱即用，但成本高且厂商绑定强 |
| **NVLink 超节点（如 NVL72）** | 跨刀片机 NVLink Switch | **1.8 TB/s** 双向 | ✅（直接显存 Load/Store） | 72 卡域内跨机直接走 NVLink 搬 KV，几乎零感知开销 |

### 6.1 为什么必须上 GPUDirect RDMA？

- **普通 TCP/IP 的拷贝地狱**：`GPU HBM → PCIe → CPU 内存 → OS 内核 Socket Buffer → NIC`，传 10 GB KV Cache 会触发海量拷贝与 CPU 软中断，网卡未满 CPU 已先 100% 过载。
- **GPUDirect RDMA（IB 与 RoCEv2 均支持）**：`P-GPU HBM → PCIe Switch → P-NIC → 交换机 → D-NIC → PCIe Switch → D-GPU HBM`，全程**绕过双方 CPU 和操作系统内核**，零拷贝、微秒级延迟。

### 6.2 以太网 RoCEv2 如何抗住 Incast？

面对 `P = TP8 → D = TP1` 这种多打一的 Incast 流量，IB 依靠硬件 Credit 流控原生无损；而传统以太网一旦交换机缓存打满丢包，RoCEv2 触发重传会导致吞吐断崖式下跌。因此工业界在以太网集群上普遍组合使用：
- **底层网络**：PFC（优先级流控）+ ECN / DCQCN（显式拥塞通知）+ **Packet Spraying（多路径包喷洒）**（如 NVIDIA Spectrum-X、AWS EFA、Google Falcon）；
- **软件传输层**：Mooncake TE / NIXL 的层间交错调度与发送速率平滑。

---

## 7. 工业界配比经验与使用边界

### 7.1 典型异构配比（以 DeepSeek-V3 级大规模 MoE 为例）

- **Prefill 节点**：较小并行度（如 `DP4 + EP32`，超长文本叠 `CP`），把单机算力打满，稳住 TTFT；
- **Decode 节点**：超大并行度（如 `DP32 + EP144/320`），每卡仅放极少专家权重，塞进超大 Batch 吃满 HBM 带宽，压低 TPOT；
- **P : D 节点数量比**随业务输入输出长度动态调整：
  - 长输入、短输出（RAG / 代码补全 / 文档总结）：如 **3P : 1D**；
  - 短输入、长输出（深度思考 CoT 推理模型）：如 **1P : 3D**。

### 7.2 什么时候**不该**用 PD 分离？

1. **小规模集群 / 低并发（如单机 8 卡）**：硬拆成 P 和 D 会导致显存与算力碎片化浪费，直接单集群开 **Chunked Prefill** 混部性价比更高。
2. **缺乏高速 RDMA 网络**：仅有 10G / 25GbE 普通以太网时，KV 传输时间远超 Prefill 计算本身，拆完 TTFT 不降反升。

---

## 小结

1. **架构本质**：PD 分离解耦了 **Prefill（Compute-bound）** 与 **Decode（Memory-bound）**，让双方独立选择最优并行拓扑（P 侧大 TP/CP，D 侧大 DP+EP）与机器配比，彻底消除混部延迟毛刺。
2. **传输与重排**：借助 **GPUDirect RDMA（IB / RoCEv2）** 与 **逐层流式传输**，可将绝大部分 KV 传输藏进计算中；通过 **HND Layout（解决 TP 异构）**、**Paged 页表定址（解决 CP 异构）** 与 **MLA 按层分片**，实现异构拓扑下的零拷贝落地。
3. **演进终局**：在 PD 分离之上进一步池化集群闲置 CPU DRAM / SSD（Mooncake 架构），实现**计算、访存、历史缓存**三层解耦，是当前超大规模长上下文在线推理的标准范式。
