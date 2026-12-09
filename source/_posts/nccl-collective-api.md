---
title: "NCCL 常用 Collective API：语义、通信量公式、算法协议与大模型并行实践"
date: 2026-12-09 10:20:00
tags:
  - GPU
  - NCCL
  - Distributed Inference
categories:
  - GPU Kernel
  - Distributed Inference
---

NCCL（NVIDIA Collective Communications Library）是 GPU 间集合通信的事实标准。在大模型分布式训练与推理中，TP（Tensor Parallel）、SP（Sequence Parallel）、EP（Expert Parallel）和 DP/ZeRO 的通信瓶颈本质上都落到少数几个 Collective 原语上。

本文按「**逻辑语义 + API 签名 + 单卡通信量公式 + 底层算法/协议 + 大模型并行落点**」五个维度梳理 NCCL 常用 Collective API，并补充 `All-to-Allv` 分组实现、Prefill/Decode 延迟差异以及计算通信重叠等工程细节。

<!-- more -->

> 约定：通信组（Communicator）内 GPU 数量记为 $N$；逻辑数据流图示用于表达输入/输出语义，不代表 NCCL 内部固定采用中心节点或单一 Ring/Tree 算法。

---

## 1. 全景速查：常用 Collective 语义与通信量

记 $S$ 为**完整张量的字节数**（对于 All-Gather 指拼接后的总大小；对于 All-to-All 指单卡发出的总大小），在 $N$ 张 GPU 的经典环形（Ring）通信下界下，各原语的核心对比如下：

| Collective | NCCL API | 规约 | 输出分布 | 单卡收发通信量（Ring 下界） | 大模型典型场景 |
| --- | --- | --- | --- | --- | --- |
| **All-Reduce** | `ncclAllReduce` | 有 | 每卡拿完整规约结果 | $\frac{2(N-1)}{N} S$ | TP（Row Parallel 输出）、DP 梯度同步 |
| **Reduce-Scatter** | `ncclReduceScatter` | 有 | 每卡拿 $1/N$ 规约分片 | $\frac{N-1}{N} S$ | TP+SP、ZeRO-2/3 梯度分片规约 |
| **All-Gather** | `ncclAllGather` | 无 | 每卡拿完整拼接结果 | $\frac{N-1}{N} S$ | TP+SP 激活恢复、ZeRO-3/FSDP 参数收集 |
| **Broadcast** | `ncclBroadcast` | 无 | 每卡拿 Root 相同副本 | $S$（Tree 延迟 $O(\log N)$） | 权重初始化同步、控制面广播 |
| **Reduce** | `ncclReduce` | 有 | 仅 Root 拿完整规约结果 | $S$（Tree 延迟 $O(\log N)$） | 指标汇总、中心节点聚合 |
| **All-to-All / v** | `ncclAlltoAll` / `Group+Send/Recv` | 无 | 每卡按目的 rank 交换分片 | $\frac{N-1}{N} S$（均匀负载） | MoE EP Token Dispatch / Combine |

看懂表格里的通信量系数，就能立刻明白工程中常见的 **Algorithm Bandwidth（`algbw`）与 Bus Bandwidth（`busbw`）换算**：

- `algbw` $= S / t$：按「有效数据规模 / 耗时」算出的逻辑带宽；
- `busbw`：按每卡实际经过硬件链路的字节数换算出的有效总线带宽，用来和 NVLink / IB 物理带宽对比。例如 All-Reduce 的 `busbw` $= \frac{2(N-1)}{N} \cdot \text{algbw}$，而 Reduce-Scatter / All-Gather 为 $\frac{N-1}{N} \cdot \text{algbw}$。

---

## 2. All-Reduce：全员规约并同步完整结果

### 2.1 语义与数据流

通信组内所有 GPU 持有相同形状的本地张量，All-Reduce 对相同位置元素执行规约（如 `ncclSum`、`ncclAvg`、`ncclMax`、`ncclMin`、`ncclProd`），并让每张 GPU 都拿到完整的规约结果。

以 4 卡 `SUM` 为例：

```text
输入：                           输出（每张 GPU 均持有完整结果）：
GPU0: [   1,    2,    3,    4]   GPU0: [1111, 2222, 3333, 4444]
GPU1: [  10,   20,   30,   40]   GPU1: [1111, 2222, 3333, 4444]
GPU2: [ 100,  200,  300,  400]   GPU2: [1111, 2222, 3333, 4444]
GPU3: [1000, 2000, 3000, 4000]   GPU3: [1111, 2222, 3333, 4444]
```

```mermaid
flowchart TB
    A["GPU 0<br/>[1, 2, 3, 4]"]
    B["GPU 1<br/>[10, 20, 30, 40]"]
    C["GPU 2<br/>[100, 200, 300, 400]"]
    D["GPU 3<br/>[1000, 2000, 3000, 4000]"]
    R["Element-wise SUM Reduce"]
    O["[1111, 2222, 3333, 4444]"]
    A --> R
    B --> R
    C --> R
    D --> R
    R --> O
    O --> O0["GPU 0：完整结果"]
    O --> O1["GPU 1：完整结果"]
    O --> O2["GPU 2：完整结果"]
    O --> O3["GPU 3：完整结果"]
```

### 2.2 NCCL API 与 In-place 说明

```cpp
ncclResult_t ncclAllReduce(
    const void* sendbuff,
    void* recvbuff,
    size_t count,
    ncclDataType_t datatype,
    ncclRedOp_t op,
    ncclComm_t comm,
    cudaStream_t stream
);
```

- 支持 **In-place**：当 `sendbuff == recvbuff` 时直接原地覆写，省一份显存；
- 典型 TP 用途：Row Parallel Linear（如 Attention 的 $W_O$ 或 FFN 的 $W_{\text{down}}$）按输入维切分权重，每张卡算出局部部分和 $\text{partial\_}Y_i = X_i W_i$，再通过 All-Reduce 求和还原完整隐藏状态：

$$
Y = \sum_{i=0}^{N-1} X_i W_i
$$

---

## 3. Reduce-Scatter 与 All-Gather：拆解 All-Reduce 的两半

### 3.1 Reduce-Scatter：规约并切分下发

与 All-Reduce 同样对所有卡的对应元素做规约，但规约后的完整张量按 rank 切成 $N$ 份，**每张 GPU 只保留属于自己的那 $1/N$ 分片**：

```text
规约后逻辑结果：[1111, 2222, 3333, 4444]
分片结果：GPU0 <- [1111], GPU1 <- [2222], GPU2 <- [3333], GPU3 <- [4444]
```

```mermaid
flowchart TB
    A["GPU 0 输入"]
    B["GPU 1 输入"]
    C["GPU 2 输入"]
    D["GPU 3 输入"]
    R["Reduce：按元素规约"]
    S["Scatter：切分给各 Rank"]
    A --> R
    B --> R
    C --> R
    D --> R
    R --> S
    S --> O0["GPU 0：Chunk 0"]
    S --> O1["GPU 1：Chunk 1"]
    S --> O2["GPU 2：Chunk 2"]
    S --> O3["GPU 3：Chunk 3"]
```

```cpp
ncclResult_t ncclReduceScatter(
    const void* sendbuff,
    void* recvbuff,
    size_t recvcount,        // 注意：是单卡“接收”的元素数，发送 buffer 需含 nranks * recvcount
    ncclDataType_t datatype,
    ncclRedOp_t op,
    ncclComm_t comm,
    cudaStream_t stream
);
```

- 支持 In-place：当 `recvbuff == (char*)sendbuff + rank * recvcount * sizeof(T)` 时可原地写入。

### 3.2 All-Gather：收集分片并全员拼接

每张 GPU 贡献自己持有的 $1/N$ 分片（`A / B / C / D`），All-Gather 后所有 GPU 都得到按 rank 顺序拼接好的完整张量 `[A, B, C, D]`：

```mermaid
flowchart TB
    A["GPU 0：A"]
    B["GPU 1：B"]
    C["GPU 2：C"]
    D["GPU 3：D"]
    G["All-Gather：按 Rank 顺序拼接"]
    A --> G
    B --> G
    C --> G
    D --> G
    G --> O0["GPU 0：[A, B, C, D]"]
    G --> O1["GPU 1：[A, B, C, D]"]
    G --> O2["GPU 2：[A, B, C, D]"]
    G --> O3["GPU 3：[A, B, C, D]"]
```

```cpp
ncclResult_t ncclAllGather(
    const void* sendbuff,
    void* recvbuff,
    size_t sendcount,        // 注意：是单卡“发送”的元素数，接收 buffer 需含 nranks * sendcount
    ncclDataType_t datatype,
    ncclComm_t comm,
    cudaStream_t stream
);
```

- 支持 In-place：当 `sendbuff == (char*)recvbuff + rank * sendcount * sizeof(T)` 时可直接复用目标切片位置。

### 3.3 为什么拆成 `Reduce-Scatter + All-Gather` 不增加通信量？

从数学语义和 Ring 通信量看，一次 `All-Reduce` 本来就由「前半步 Reduce-Scatter + 后半步 All-Gather」两阶段组成：

$$
\text{All-Reduce}\;\equiv\;\text{Reduce-Scatter} + \text{All-Gather}
$$

$$
\underbrace{\frac{N-1}{N} S}_{\text{Reduce-Scatter}} + \underbrace{\frac{N-1}{N} S}_{\text{All-Gather}} = \underbrace{\frac{2(N-1)}{N} S}_{\text{All-Reduce}}
$$

手动拆分并不是“多做一次通信”，而是把原本连在一起的两个半步从中间掰开，往中间塞进逐 Token 计算——这就是 **TP + Sequence Parallel（SP）** 的核心技巧：

```mermaid
flowchart LR
    I["Row Parallel 部分和<br/>每卡完整序列长度 L"]
    RS["Reduce-Scatter<br/>通信量 (N-1)/N · S"]
    SP["RMSNorm / Residual / Dropout<br/>每卡只算 L/N 分片"]
    AG["All-Gather<br/>通信量 (N-1)/N · S"]
    O["进入下一层 Column Parallel<br/>每卡恢复完整序列 L"]
    I --> RS --> SP --> AG --> O
```

**用具体例子对比一下张量形状**：看 Transformer 层里 **Attention 输出投影 $W_O \to$ RMSNorm / Residual $\to$ FFN 入口** 这一段，假设 **4 卡 TP、序列长度 4 个 Token（`t0, t1, t2, t3`）、隐藏维度 $H = 4096$**，完整张量大小为 $S$：

- **做法 A：纯 TP（直接做 1 次 `All-Reduce`）**
  1. $W_O$ 算完后，4 张卡各有 `[4, 4096]` 的局部部分和；
  2. 执行 1 次 `All-Reduce`（单卡传 $\frac{6}{4}S$）$\to$ 4 张卡都拿到了**完全相同**的 `[4, 4096]`；
  3. 执行 RMSNorm / Residual / Dropout：4 张卡把一模一样的 4 个 Token 各自重复算一遍、重复存 4 份激活，白白浪费 $4\times$ 激活显存与算力；
  4. 进入下一层 FFN（Column Parallel 需要完整 `[4, 4096]`）。

- **做法 B：TP + SP（拆成 `Reduce-Scatter` $\to$ 中间计算 $\to$ `All-Gather`）**
  1. $W_O$ 算完后，4 张卡同样各有 `[4, 4096]` 的局部部分和；
  2. 先只做前半步 **`Reduce-Scatter`**（沿序列维切分，单卡传 $\frac{3}{4}S$）：
     - GPU 0 只拿到 `t0` 的最终求和结果：`[1, 4096]`
     - GPU 1 只拿到 `t1` 的最终求和结果：`[1, 4096]`
     - GPU 2 只拿到 `t2` 的最终求和结果：`[1, 4096]`
     - GPU 3 只拿到 `t3` 的最终求和结果：`[1, 4096]`
  3. **趁着每张卡只拿着 $1/4$ 个序列，立刻执行 RMSNorm / Residual / Dropout**：这些算子只在每个 Token 内部的 4096 维上独立运算、Token 之间互不依赖，4 张卡各算各的 1 个 Token——**零重复计算，激活显存直接降为 $1/4$**；
  4. 准备进入下一层 FFN（需要全部 4 个 Token），再补上后半步 **`All-Gather`**（单卡传 $\frac{3}{4}S$），把 4 张卡算完 Norm 的 `[1, 4096]` 重新拼回完整的 `[4, 4096]`。

对比总账：做法 B 的总通信量是 $\frac{3}{4}S + \frac{3}{4}S = \frac{6}{4}S$，**与单次 `All-Reduce` 一字节不差**，却把中间逐 Token 算子的重复计算和激活显存白省掉了 $N$ 倍。

> 注意：在内部实现上，`ncclAllReduce` 并非简单调用两个公开 API，且由于浮点加法的非结合性，分步 `Reduce-Scatter + All-Gather` 与单次 `All-Reduce` 可能存在微小舍入差异。

---

## 4. Broadcast、Reduce 与 All-to-All

### 4.1 Broadcast 与 Reduce（Root 中心语义）

- **`ncclBroadcast`**：Root 将数据发给组内所有 rank（所有 rank 均须传入一致的 `root`）；
- **`ncclReduce`**：所有 rank 参与规约，但最终结果只写回 `root` 的 `recvbuff`（其他 rank 不消费输出）。

```mermaid
flowchart LR
    subgraph BC["Broadcast (Root = GPU 0)"]
      direction TB
      BR["GPU 0 (Root): X"] --> B1["GPU 1: X"]
      BR --> B2["GPU 2: X"]
      BR --> B3["GPU 3: X"]
    end
    subgraph RD["Reduce (Root = GPU 0)"]
      direction TB
      R0["GPU 0: X0"] --> ROP["SUM"]
      R1["GPU 1: X1"] --> ROP
      R2["GPU 2: X2"] --> ROP
      R3["GPU 3: X3"] --> ROP
      ROP --> RO["GPU 0 (Root): ΣXi"]
    end
```

```cpp
// Broadcast：仅 root 的 sendbuff 有效，所有 rank 的 recvbuff 收到副本
ncclBroadcast(sendbuff, recvbuff, count, datatype, root, comm, stream);

// Reduce：仅 root 的 recvbuff 有效，保存完整规约结果
ncclReduce(sendbuff, recvbuff, count, datatype, op, root, comm, stream);
```

### 4.2 All-to-All / All-to-Allv（MoE Expert Parallel 核心）

不要把 **All-Gather** 和 **All-to-All** 混为一谈：All-Gather 是把同一份全局数据拼给所有人，而 **All-to-All 是矩阵转置式的按目的地重排**——GPU $i$ 将第 $j$ 块数据 $A_{ij}$ 发送给 GPU $j$，完成后 GPU $j$ 收到所有卡发给自己的 $[A_{0j}, A_{1j}, \dots, A_{(N-1)j}]$：

```mermaid
flowchart LR
    subgraph S["发送端（按目标 Expert/GPU 分桶）"]
      S0["GPU 0: A00 A01 A02 A03"]
      S1["GPU 1: A10 A11 A12 A13"]
      S2["GPU 2: A20 A21 A22 A23"]
      S3["GPU 3: A30 A31 A32 A33"]
    end
    X["All-to-All 交换"]
    subgraph D["接收端（按本地 Expert 汇总）"]
      D0["GPU 0: A00 A10 A20 A30"]
      D1["GPU 1: A01 A11 A21 A31"]
      D2["GPU 2: A02 A12 A22 A32"]
      D3["GPU 3: A03 A13 A23 A33"]
    end
    S0 --> X
    S1 --> X
    S2 --> X
    S3 --> X
    X --> D0
    X --> D1
    X --> D2
    X --> D3
```

在 MoE EP 中，每个 Expert 分到的 Token 数是动态不均匀的（变长 **All-to-Allv**）。在通用 NCCL 版本中，标准写法是用 `ncclGroupStart() / ncclGroupEnd()` 批量合并点对点 `ncclSend / ncclRecv`（新版 NCCL 2.28+ 也开始提供原生 `ncclAlltoAll` 用于定长场景）：

```cpp
// 变长 All-to-Allv（MoE Dispatch / Combine 常见写法）
ncclGroupStart();
for (int r = 0; r < nranks; ++r) {
    if (send_counts[r] > 0) {
        ncclSend(sendbuff + send_offsets[r], send_counts[r], datatype, r, comm, stream);
    }
    if (recv_counts[r] > 0) {
        ncclRecv(recvbuff + recv_offsets[r], recv_counts[r], datatype, r, comm, stream);
    }
}
ncclGroupEnd();
```

`ncclGroupStart / End` 至关重要：不加 Group 包裹逐个调用 `ncclSend/ncclRecv` 不仅会退化成串行甚至死锁，还会产生 $2N$ 次独立通信启动开销；放入同一个 Group 后，NCCL 会把整组点对点收发融合调度。

---

## 5. 底层算法、协议与 LLM Prefill / Decode 性能特征

理解 NCCL 性能不能只看理论通信量，还要区分 **Bandwidth-bound（大消息）** 和 **Latency-bound（小消息）**：

| 阶段 / 负载特征 | 瓶颈类型 | NCCL 典型算法与协议 | 工程优化关注点 |
| --- | --- | --- | --- |
| **Prefill / 训练梯度同步**（MB ～ GB 级） | 带宽受限（Bandwidth-bound） | **Ring 算法** + **Simple 协议**（零额外 flag 带宽损耗，跑满双向环） | 尽量合并小张量（Bucket / Fusion），通过计算与通信 Overlap 隐藏耗时 |
| **Decode（TP 小 Batch）**（几 KB ～ 几十 KB） | 延迟受限（Latency-bound） | **Tree 算法**（跳数 $O(\log N)$）+ **LL / LL128 协议**（数据与同步标志打包，极低延迟） | 单机 NVLink/NVSwitch 常用自定义 **One-shot / Two-shot P2P AllReduce** 或 **NVLS（NVLink SHARP）** 规避 NCCL 调度开销 |
| **MoE EP Dispatch / Combine** | 延迟 + 尾延迟（长尾不均衡） | `Group + Send/Recv`（或专用低延迟 EP 库如 DeepEP / NVSHMEM） | 跨节点 RDMA 小包延迟、热点 Expert 负载均衡、双微批（Micro-batch）通信计算掩盖 |

一句话区分 **Ring vs Tree**：

- **Ring** 需要 $2(N-1)$ 步，但每步都在满带宽流水传输，大消息吞吐最优；
- **Tree** 只需 $O(\log N)$ 步，显著降低多机/多卡的步数延迟，小消息延迟最优；
- 配合 **NVSwitch + NVLS（Multimem 硬件规约）** 时，单机内规约可以直接下沉到 NVSwitch 硬件侧完成，进一步把带宽需求和延迟打下来。

---

## 6. 大模型并行策略映射与工程避坑

### 6.1 四种并行的通信落点

- **TP（Tensor Parallel）**：每层 Attention 的 $W_O$ 和 FFN 的 $W_{\text{down}}$（Row Parallel）后各做一次 `All-Reduce`；全层共 2 次 All-Reduce。
- **TP + SP（Sequence Parallel）**：把上述每次 `All-Reduce` 拆成 `Reduce-Scatter`（进 RMSNorm/Residual）+ `All-Gather`（进下一层 Column Parallel），总通信量不变，但激活显存与逐点算子计算均降至 $1/N$。
- **EP（Expert Parallel）**：Router 路由后通过变长 `All-to-Allv` 做 **Token Dispatch**，各卡执行本地 Expert GEMM，再做一次 `All-to-Allv` **Combine** 回原卡。
- **DP / ZeRO / FSDP**：训练期 DP 用 `All-Reduce` 同步梯度，ZeRO-2/3 与 FSDP 用 `Reduce-Scatter` 分片规约梯度、`All-Gather` 按需收集分片权重；纯推理 DP 副本间无需同步梯度。

### 6.2 工程实践中的关键注意事项

1. **严格一致的调用顺序**：Communicator 内所有 rank 必须以完全相同的顺序、匹配的 `count / datatype / op / root` 调用 Collective，否则必然 hang 死。
2. **异步 Stream 语义与 Overlap**：NCCL API 只是把通信 Kernel 异步入队到 `cudaStream_t`。要做 **Compute-Communication Overlap**（如将 GEMM 沿 K/M 维切块，边算后一块边对前一块做 Reduce-Scatter/All-Gather），需要独立通信 Stream 配合 `cudaEventRecord` + `cudaStreamWaitEvent` 精确表达依赖，避免用粗暴的 `cudaDeviceSynchronize()` 串行化流水线。
3. **CUDA Graph 兼容**：推理框架（vLLM / SGLang / TensorRT-LLM）在 Decode 阶段大量使用 CUDA Graph 捕获整步前向；捕获 NCCL 调用时要保证通信 buffer 地址固定、不触发动态分配或 host 侧同步。
4. **Buffer 容量核对**：`ncclAllGather` 传的是单卡 `sendcount`，接收端必须准备 `nranks * sendcount`；`ncclReduceScatter` 传的是单卡 `recvcount`，发送端必须准备 `nranks * recvcount`——这两个参数最容易写反导致越界。

---

## 参考资料

1. [NCCL User Guide: Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)
2. [NCCL API Reference: Collective Communication Functions](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/colls.html)
3. [NCCL User Guide: Group Calls (`ncclGroupStart` / `ncclGroupEnd`)](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/groups.html)
4. [NCCL Tests: Bus Bandwidth vs Algorithm Bandwidth](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)
5. [NCCL 官方 GitHub 仓库](https://github.com/NVIDIA/nccl)
