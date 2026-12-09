---
title: NCCL 常用 Collective API：原理、数据流与示意图
date: 2026-12-09 10:30:00
tags:
  - GPU
  - NCCL
  - Distributed Inference
categories:
  - GPU Kernel
  - Distributed Inference
---

# NCCL 常用 Collective API：原理、数据流与示意图

NCCL（NVIDIA Collective Communications Library）提供 GPU 间集合通信原语（Collective Communication）。在大模型分布式训练和推理中，TP、DP、EP 等并行策略都离不开这些通信操作。

本文从**每个 Collective 的输入、输出和数据流**出发，介绍常用 API，并结合 TP 场景解释它们的用途。

> 本文中的 GPU 数量记为 (N)。示意图中的数据块用 A、B、C、D 表示；图示用于说明逻辑数据流，不代表 NCCL 内部固定采用某一种 Ring/Tree 算法。

## 1. Collective Communication 是什么？

Collective Communication 指一个通信组（communicator）内的多个 GPU 按照相同的通信顺序共同执行的操作。与点对点 Send/Recv 不同，Collective 通信通常由整个 communicator 参与。

常见操作：

| 操作 | 核心作用 | 每个 GPU 最终拿到什么 |
|---|---|---|
| All-Reduce | 对所有 GPU 的对应元素做规约，并广播规约结果 | 完整规约结果 |
| Reduce | 对所有 GPU 的数据做规约，结果只交给 Root | Root 拿到完整结果 |
| Reduce-Scatter | 先按元素规约，再把规约结果切块分发 | 每个 GPU 拿到一块规约结果 |
| All-Gather | 收集每个 GPU 的数据块，并让所有 GPU 得到完整拼接结果 | 完整拼接结果 |
| Broadcast | 将 Root 的数据发送给所有 GPU | 每个 GPU 拿到 Root 的数据 |
| All-to-All | 每个 GPU 向组内每个 GPU 发送各自对应的数据块 | 每个 GPU 收到来自所有 GPU 的目标数据块 |

## 2. All-Reduce：规约后让所有 GPU 都拿到结果

### 2.1 定义

假设通信组中有 4 张 GPU，每张 GPU 都持有一个长度为 4 的向量：

```text
GPU0: [  1,   2,   3,   4]
GPU1: [ 10,  20,  30,  40]
GPU2: [100, 200, 300, 400]
GPU3: [1000,2000,3000,4000]
```

All-Reduce（以 SUM 为例）对相同位置的元素求和：

```text
result = GPU0 + GPU1 + GPU2 + GPU3
       = [1111, 2222, 3333, 4444]
```

**执行完成后，每张 GPU 都持有完整的 result。**

### 2.2 数据流示意图

```mermaid
flowchart TB
    A["GPU 0<br/>[1, 2, 3, 4]"]
    B["GPU 1<br/>[10, 20, 30, 40]"]
    C["GPU 2<br/>[100, 200, 300, 400]"]
    D["GPU 3<br/>[1000, 2000, 3000, 4000]"]
    R["按元素 SUM Reduce"]
    O["[1111, 2222, 3333, 4444]"]
    A --> R
    B --> R
    C --> R
    D --> R
    R --> O
    O --> O0["GPU 0 得到完整结果"]
    O --> O1["GPU 1 得到完整结果"]
    O --> O2["GPU 2 得到完整结果"]
    O --> O3["GPU 3 得到完整结果"]
```

上图表达的是逻辑语义。实际通信实现可能采用 Ring、Tree 或其他算法，并不一定真的存在一个中心 GPU 执行 Reduce。

### 2.3 NCCL API

```cpp
ncclAllReduce(
    const void* sendbuff,
    void* recvbuff,
    size_t count,
    ncclDataType_t datatype,
    ncclRedOp_t op,
    ncclComm_t comm,
    cudaStream_t stream
);
```

示例（每张 GPU 都执行同样的 Collective 调用，传入各自的本地 buffer）：

```cpp
ncclAllReduce(
    sendbuff,
    recvbuff,
    count,
    ncclFloat,
    ncclSum,
    comm,
    stream
);
```

常见规约操作包括 `ncclSum`、`ncclProd`、`ncclMin`、`ncclMax`、`ncclAvg`（具体支持范围与 NCCL 版本及数据类型有关）。

### 2.4 在 TP 中的用途

以 Attention 的输出投影 Wo 为例，Wo 按输入维度切成多个分片。每张 GPU 计算一个局部结果：

```text
GPU i: partial_Y_i = Attention_i @ Wo_i
```

完整输出为：

```math
Y = \sum_{i=0}^{N-1} partial\_Y_i
```

如果后续每张 GPU 都需要完整的 Hidden State，就可以使用 All-Reduce。

## 3. Reduce-Scatter：规约后只把结果的一部分交给每张 GPU

### 3.1 定义

Reduce-Scatter 同样先对所有 GPU 的对应元素做规约，但与 All-Reduce 不同：规约后的完整结果会被切成 N 份，每张 GPU 只接收其中一份。

继续使用前面的例子：

```text
规约后的完整向量：[1111, 2222, 3333, 4444]
```

按元素块切分后：

```text
GPU0 <- [1111]
GPU1 <- [2222]
GPU2 <- [3333]
GPU3 <- [4444]
```

### 3.2 数据流示意图

```mermaid
flowchart TB
    A["GPU 0 输入向量"]
    B["GPU 1 输入向量"]
    C["GPU 2 输入向量"]
    D["GPU 3 输入向量"]
    R["Reduce：对应元素求和"]
    S["Scatter：切分规约结果"]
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

### 3.3 NCCL API

```cpp
ncclReduceScatter(
    const void* sendbuff,
    void* recvbuff,
    size_t recvcount,
    ncclDataType_t datatype,
    ncclRedOp_t op,
    ncclComm_t comm,
    cudaStream_t stream
);
```

注意：`recvcount` 是**每张 GPU 接收的元素数量**。在常见等分场景下，每张 GPU 的输入 buffer 至少包含 `nranks * recvcount` 个元素，输出 buffer 包含 `recvcount` 个元素。各 rank 的输入按相同的块布局参与规约。

## 4. All-Gather：收集各 GPU 的分片，并让每张 GPU 得到完整数据

### 4.1 定义

假设每张 GPU 各持有一个数据块：

```text
GPU0: [A]
GPU1: [B]
GPU2: [C]
GPU3: [D]
```

All-Gather 后，每张 GPU 都获得按 rank 顺序拼接的完整结果：

```text
GPU0: [A, B, C, D]
GPU1: [A, B, C, D]
GPU2: [A, B, C, D]
GPU3: [A, B, C, D]
```

### 4.2 数据流示意图

```mermaid
flowchart TB
    A["GPU 0：A"]
    B["GPU 1：B"]
    C["GPU 2：C"]
    D["GPU 3：D"]
    G["All-Gather：收集并拼接"]
    A --> G
    B --> G
    C --> G
    D --> G
    G --> O0["GPU 0：[A, B, C, D]"]
    G --> O1["GPU 1：[A, B, C, D]"]
    G --> O2["GPU 2：[A, B, C, D]"]
    G --> O3["GPU 3：[A, B, C, D]"]
```

### 4.3 NCCL API

```cpp
ncclAllGather(
    const void* sendbuff,
    void* recvbuff,
    size_t sendcount,
    ncclDataType_t datatype,
    ncclComm_t comm,
    cudaStream_t stream
);
```

其中 `sendcount` 是每张 GPU 发送的元素数量；接收 buffer 的容量应能容纳 `nranks * sendcount` 个元素。

## 5. All-Reduce 与 Reduce-Scatter + All-Gather 的关系

在数学语义上：

```text
All-Reduce
    ≡ Reduce-Scatter
      +
      All-Gather
```

仍以 4 张 GPU 为例：

1. **Reduce-Scatter**：所有 GPU 的向量先按元素求和，然后每张 GPU 只保留规约结果的一个分片。
2. **All-Gather**：每张 GPU 把自己持有的分片分享给整个通信组，最终每张 GPU 都恢复完整规约结果。

```mermaid
flowchart TB
    I["每张 GPU 都有本地输入向量"]
    RS["ncclReduceScatter<br/>规约 + 分片"]
    P["每张 GPU 持有规约结果的一个 Chunk"]
    AG["ncclAllGather<br/>收集所有 Chunk"]
    O["每张 GPU 得到完整 Reduce 结果"]
    I --> RS --> P --> AG --> O
```

因此，对应的 NCCL 调用可以写成：

```cpp
// 每个 rank 都调用；recvcount 是每个 rank 接收的元素数
ncclReduceScatter(
    sendbuff, shard_buff, recvcount,
    ncclFloat, ncclSum, comm, stream
);

// 每个 rank 把自己的 shard 贡献给所有 rank
ncclAllGather(
    shard_buff, full_buff, recvcount,
    ncclFloat, comm, stream
);
```

这两次调用在相同 communicator 和正确的 stream 顺序下，逻辑结果等价于一次 SUM All-Reduce（忽略浮点规约顺序可能带来的舍入差异）。

**重要区别：** 这不是“先在某一张 GPU 上完成完整 Reduce，再执行 Scatter”。Reduce-Scatter 是一个集合通信原语，NCCL 可以通过分布式算法融合规约与分发；上面的两阶段表达的是逻辑语义。

## 6. Broadcast：从一个 Root GPU 广播数据

### 6.1 定义

假设 GPU 0 是 Root，持有数据 X。Broadcast 后，通信组内所有 GPU 都获得 X。

```mermaid
flowchart TB
    R["GPU 0（Root）：X"]
    R --> A["GPU 1：X"]
    R --> B["GPU 2：X"]
    R --> C["GPU 3：X"]
```

### 6.2 NCCL API

```cpp
ncclBroadcast(
    const void* sendbuff,
    void* recvbuff,
    size_t count,
    ncclDataType_t datatype,
    int root,
    ncclComm_t comm,
    cudaStream_t stream
);
```

所有 rank 都需要参与调用，并传入相同的 `root`。Root rank 提供要广播的数据。

## 7. Reduce：规约结果只保留在 Root GPU

### 7.1 定义

Reduce 与 All-Reduce 一样，会对所有 GPU 的对应元素执行规约；区别是结果只交给指定 Root，而不是复制给所有 GPU。

```mermaid
flowchart TB
    A["GPU 0：X0"]
    B["GPU 1：X1"]
    C["GPU 2：X2"]
    D["GPU 3：X3"]
    R["Reduce：X0 + X1 + X2 + X3"]
    O["GPU 0（Root）：完整规约结果"]
    A --> R
    B --> R
    C --> R
    D --> R
    R --> O
```

### 7.2 NCCL API

```cpp
ncclReduce(
    const void* sendbuff,
    void* recvbuff,
    size_t count,
    ncclDataType_t datatype,
    ncclRedOp_t op,
    int root,
    ncclComm_t comm,
    cudaStream_t stream
);
```

只有 Root rank 需要有效的接收 buffer；其他 rank 的接收 buffer 不用于保存规约结果。

## 8. All-to-All：每张 GPU 向每张 GPU 交换数据

All-to-All 常见于 MoE 的 Expert Parallel（EP）Token Dispatch / Combine。

假设 4 张 GPU，每张 GPU 都将自己的输入分成 4 个目的地数据块：

- GPU 0 将 A00、A01、A02、A03 分别发给 GPU 0、1、2、3。
- GPU 1 将 A10、A11、A12、A13 分别发给 GPU 0、1、2、3。
- 其他 GPU 同理。

完成后，每张 GPU 都收到来自所有 GPU、发给自己的数据块。

```mermaid
flowchart LR
    subgraph S["发送端"]
      S0["GPU 0"]
      S1["GPU 1"]
      S2["GPU 2"]
      S3["GPU 3"]
    end
    X["All-to-All 交换"]
    subgraph D["接收端"]
      D0["GPU 0 收到 A00 A10 A20 A30"]
      D1["GPU 1 收到 A01 A11 A21 A31"]
      D2["GPU 2 收到 A02 A12 A22 A32"]
      D3["GPU 3 收到 A03 A13 A23 A33"]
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

NCCL 的 All-to-All API 名称、参数形式和可用性与所使用的 NCCL 版本有关。使用前应查阅当前版本官方文档；对于不提供原生 All-to-All 的版本或不规则 Token 数量场景，常见做法是用 All-to-Allv 能力（若版本支持）或基于 Send/Recv 等原语实现。不要把 All-Gather 与 All-to-All 混为一谈：All-Gather 是所有 rank 收集相同的一组分片；All-to-All 是按目的 rank 重新分发数据。

## 9. NCCL API 对照表

| NCCL API | 规约 | 数据分发 | 输出分布 |
|---|---|---|---|
| `ncclAllReduce` | 有 | 全员获得完整结果 | 每张 GPU 完整结果 |
| `ncclReduce` | 有 | 只给 Root | Root 有完整结果 |
| `ncclReduceScatter` | 有 | 分片给各 rank | 每张 GPU 一个结果分片 |
| `ncclAllGather` | 无 | 收集所有 rank 的输入 | 每张 GPU 完整拼接结果 |
| `ncclBroadcast` | 无 | Root 发给所有 rank | 每张 GPU 都有 Root 数据 |
| All-to-All | 无 | 每个 rank 按目的地交换 | 每张 GPU 收到各 rank 发给自己的数据 |

## 10. 放到大模型并行中怎么理解？

### 10.1 Tensor Parallel（TP）

典型的 Row Parallel Linear 会产生各 rank 的局部部分和：

```text
partial_Y_i = X_i @ W_i
Y = SUM(partial_Y_i)
```

如果后续每张 GPU 都需要完整 Y，使用 All-Reduce；如果后续计算可以直接消费分片结果，则可以考虑 Reduce-Scatter，避免立即复制完整结果。

### 10.2 Sequence Parallel（SP）

Sequence Parallel 常与 TP 组合使用。典型思路是在需要分片激活时使用 Reduce-Scatter，在后续需要完整 Hidden/Sequence 布局时使用 All-Gather。具体通信位置取决于模型算子和张量布局，不能简单认为所有 SP 都只有固定的一组通信。

### 10.3 Expert Parallel（EP）

MoE 中 Router 将 Token 分配给不同 Expert 所在 GPU，通常需要将 Token 按目的 GPU 重新分发，再将 Expert 输出发回。这个数据重排过程对应 All-to-All 类通信，而不是 All-Reduce。

### 10.4 Data Parallel（DP）

训练中的 DP 通常需要同步不同副本的梯度，常见操作是 All-Reduce；也可以使用 Reduce-Scatter + All-Gather 等分布式优化策略。推理 DP 的副本之间通常不需要像训练那样同步梯度。

## 11. 使用 Collective API 时的注意事项

1. **所有 rank 必须按一致顺序参与 Collective。** 某个 rank 漏调、调用顺序不一致或参数不匹配，都可能导致 hang 或错误。
2. **检查 buffer 大小。** 例如 All-Gather 的接收 buffer 至少需要容纳 `nranks * sendcount` 个元素；Reduce-Scatter 的接收 buffer 至少容纳 `recvcount` 个元素。
3. **注意 stream 语义。** NCCL 操作通常异步入队到指定 CUDA stream；需要正确处理计算与通信 stream 之间的依赖，不能仅凭 API 返回就认为 GPU 工作已经完成。
4. **不要把逻辑分解等同于内部实现。** `ncclAllReduce` 不保证内部一定调用 `ncclReduceScatter` 和 `ncclAllGather` 两个公开 API。NCCL 会根据拓扑、消息大小、算法和协议选择实现。
5. **浮点结果可能存在微小差异。** 不同规约顺序可能产生不同舍入结果，因此分两次调用的结果不一定逐 bit 等于单次 All-Reduce。
6. **性能取决于拓扑与消息大小。** GPU 间 NVLink/NVSwitch、PCIe、跨节点网络，以及 Ring/Tree 等算法选择，都会影响 Collective 的延迟和带宽。

## 12. 总结

可以用一句话记住常见 Collective：

- **All-Reduce：所有人贡献，所有人拿完整规约结果。**
- **Reduce：所有人贡献，只有 Root 拿规约结果。**
- **Reduce-Scatter：所有人贡献，每个人拿规约结果的一部分。**
- **All-Gather：每个人贡献一部分，所有人拿完整拼接结果。**
- **Broadcast：Root 贡献，所有人拿同一份数据。**
- **All-to-All：每个人都按目的地重新分发数据。**

在大模型推理中，TP 重点关注 All-Reduce / Reduce-Scatter / All-Gather；MoE EP 重点关注 All-to-All。理解每种操作的**输入布局、输出布局和通信域**，比单纯记 API 名称更重要。

## 参考资料

- [NCCL Collective Operations 官方文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)
- [NCCL Collective API Reference](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/colls.html)
- [NCCL 官方 GitHub 仓库](https://github.com/NVIDIA/nccl)
