---
title: "Tensor Parallelism（张量并行）原理与工程实践：切分策略、通信建模、TP+SP 与推理优化"
date: 2026-12-09 10:50:00
tags:
  - GPU
  - Tensor Parallelism
  - Distributed Inference
  - Megatron-LM
categories:
  - Distributed Inference
  - GPU Kernel
---

当单个大模型权重超过单卡显存容量，或单卡 HBM 带宽无法满足低延迟推理（TPOT）要求时，最核心的**节点内（Intra-node）**并行手段就是 **Tensor Parallelism（TP，张量并行）**。与数据并行（DP）复制权重、流水线并行（PP）按层切分不同，TP 直接把**单个算子（GEMM）的权重矩阵沿行或列切分到 $N$ 张 GPU 上**，让多张卡合力完成同一次矩阵乘法。

本文从**推理视角**出发，按「**Column / Row Parallel 数学基础 → Transformer 层切分全景 → 通信与延迟定量建模 → TP+SP 与 Async TP 重叠 → 推理工程优化与常见坑**」五个维度系统拆解 TP。

<!-- more -->

> 约定：TP 通信组内 GPU 数量记为 $N$（通常取 $2, 4, 8$）；Batch Size 为 $B$，序列长度为 $L$，隐藏层维度为 $H$，中间层维度为 $H_{\text{ffn}}$。集合通信语义与单卡通信量下界参见前文《[NCCL 常用 Collective API](/2026/12/09/nccl-collective-api/)》。

---

## 1. 核心基石：Column Parallel 与 Row Parallel

LLM 绝大部分参数和计算量都集中在线性层 $Y = XW + b$，其中输入 $X \in \mathbb{R}^{B \times L \times H_{\text{in}}}$，权重 $W \in \mathbb{R}^{H_{\text{in}} \times H_{\text{out}}}$。TP 将 $W$ 切分到 $N$ 张 GPU 上，共有两种基本切法：

### 1.1 Column Parallel（按列切分）

将权重矩阵 $W$ 沿**输出维度（列）**均分为 $N$ 块，第 $i$ 张卡持有 $W_i \in \mathbb{R}^{H_{\text{in}} \times (H_{\text{out}}/N)}$：

$$
W = \begin{bmatrix} W_0 & W_1 & \cdots & W_{N-1} \end{bmatrix}
$$

- **输入**：每张 GPU 持有**相同且完整**的输入 $X$；
- **计算**：各卡独立计算 $Y_i = X W_i + b_i$（Bias $b$ 同样按列切分）；
- **输出**：完整结果按列自然分布在各卡上 $Y = [Y_0, Y_1, \dots, Y_{N-1}]$，**本层前向零通信**。

**关键性质**：如果该线性层后接**逐元素算子**（GeLU、SiLU、SwiGLU 门控相乘等），由于每个通道互不依赖，可以直接在切分状态下本地计算 $\sigma(Y_i) = \sigma(XW_i)$，无需先 All-Gather 拼回完整张量。

### 1.2 Row Parallel（按行切分）

将权重矩阵 $W$ 沿**输入维度（行）**均分为 $N$ 块，第 $i$ 张卡持有 $W_i \in \mathbb{R}^{(H_{\text{in}}/N) \times H_{\text{out}}}$：

$$
W = \begin{bmatrix} W_0 \\ W_1 \\ \vdots \\ W_{N-1} \end{bmatrix}, \quad X = \begin{bmatrix} X_0 & X_1 & \cdots & X_{N-1} \end{bmatrix}
$$

- **输入**：输入 $X$ 必须按列切分（**正好无缝承接上一层 Column Parallel 的切分输出**）；
- **计算**：各卡计算完整形状但数值不完整的**局部部分和** $\text{partial\_}Y_i = X_i W_i \in \mathbb{R}^{B \times L \times H_{\text{out}}}$；
- **通信**：执行 1 次 **`All-Reduce (SUM)`**，得到所有卡一致的完整输出：

$$
Y = \sum_{i=0}^{N-1} X_i W_i + b
$$

> **Bias 工程细节**：Row Parallel 的偏置项 $b$ **不能**在每张卡局部 GEMM 时直接加上，否则 `All-Reduce (SUM)` 后会变成 $N \cdot b$。正确做法是在 All-Reduce **之后**再加 $b$，或仅在 Rank 0 上加 $b$ 后参与规约。

### 1.3 Column → Row 配对：两层 GEMM 只做一次通信

Megatron-LM 最经典的设计，就是把 Transformer 中成对出现的两层线性变换配成 **「Column Parallel → 局部非线性 → Row Parallel → All-Reduce」**：

```mermaid
flowchart LR
    X["完整输入 X<br/>[B, L, H]"]
    subgraph GPU0["GPU 0"]
      direction LR
      C0["Column GEMM<br/>X · W_col,0"] --> A0["局部激活<br/>GeLU / SiLU"] --> R0["Row GEMM<br/>Z_0 · W_row,0"]
    end
    subgraph GPU1["GPU 1"]
      direction LR
      C1["Column GEMM<br/>X · W_col,1"] --> A1["局部激活<br/>GeLU / SiLU"] --> R1["Row GEMM<br/>Z_1 · W_row,1"]
    end
    AR["All-Reduce (SUM)<br/>同步完整输出"]
    Y["完整输出 Y<br/>[B, L, H]"]
    X --> C0
    X --> C1
    R0 --> AR
    R1 --> AR
    AR --> Y
```

整个子块内部零通信，只在 Row Parallel 出口做 **1 次 `All-Reduce`**。

---

## 2. Transformer 层切分全景

把上述配对模式套用到标准 Decoder-only Transformer，可以完整覆盖 MLP、Self-Attention 以及词表层。

### 2.1 MLP / SwiGLU 切分

现代 LLM（Llama、Qwen、DeepSeek Dense 等）普遍采用带门控的 **SwiGLU**：

$$
Y = \bigl(\operatorname{SiLU}(X W_{\text{gate}}) \odot (X W_{\text{up}})\bigr) W_{\text{down}}
$$

- $W_{\text{gate}}$ 和 $W_{\text{up}}$：**均按列切分**到 $N$ 张卡，每卡产出 $[B, L, H_{\text{ffn}}/N]$；
- 激活与门控乘法：完全在各卡本地完成，无通信；
- $W_{\text{down}}$：**按行切分**，每卡产出 $[B, L, H]$ 的部分和，最后做 **1 次 `All-Reduce`**。

> **融合权重切片陷阱**：推理引擎（如 vLLM、SGLang）常把 $W_{\text{gate}}$ 与 $W_{\text{up}}$ 沿列拼成一个大矩阵 `gate_up_proj` 以提高 GEMM 利用率。做 TP 权重加载时，必须**分别对 `gate` 和 `up` 按列切分再各自在本地拼接**，切忌直接把拼接后的大矩阵按列均分（否则前半部分卡只有 `gate`、后半部分卡只有 `up`）。

### 2.2 Self-Attention（MHA / GQA / MQA）切分

多头注意力的每个 Head 独立执行 RoPE、$QK^T / \sqrt{d_k}$、Softmax 与 $PV$，**Head 之间零数据依赖**，因此 Attention 天然按 **Head 维度**切分：

- **$W_Q, W_K, W_V$（Column Parallel）**：等价于将 $H_Q$ 个 Query Head 和 $H_{KV}$ 个 KV Head 均分到 $N$ 张卡；每张卡只需维护本地 $H_{KV}/N$ 个 Head 的 **KV Cache**，KV 显存与访存带宽同步缩减为 $1/N$；
- **FlashAttention / PagedAttention**：各卡在本地独立完成，零通信；
- **$W_O$（Row Parallel）**：按输入维（即拼接后的本地 Head 输出维）按行切分，算完局部 $[B, L, H]$ 后做 **1 次 `All-Reduce`**。

```mermaid
flowchart TB
    subgraph ATT_BLK["Self-Attention 子层（1 次 All-Reduce）"]
      direction LR
      X["输入 X<br/>[B, L, H]"] --> QKV["W_Q / W_K / W_V<br/>Column Parallel"] --> ATT["本地 Attention<br/>+ KV Cache"] --> WO["W_O<br/>Row Parallel"] --> AR1["All-Reduce #1"]
    end
    NORM["Residual + RMSNorm"]
    subgraph MLP_BLK["MLP / SwiGLU 子层（1 次 All-Reduce）"]
      direction LR
      GU["W_gate / W_up<br/>Column Parallel"] --> ACT["本地 SiLU ⊙ Up"] --> WD["W_down<br/>Row Parallel"] --> AR2["All-Reduce #2"] --> OUT["Layer 输出<br/>[B, L, H]"]
    end
    AR1 --> NORM --> GU
```

**GQA / MQA 的边界条件**：当 $N > H_{KV}$ 时（例如 $H_{KV} = 8$ 但需要跑 $\text{TP}=16$，或某些小模型 $H_{KV}=2$ 跑到 $\text{TP}=4/8$），KV Head 无法再整除切分。工程上通常采用 **KV Head 复制**（多张卡存同一份 KV Head，分别服务不同的 Q Head 组），代价是超出 $H_{KV}$ 后 KV Cache 显存不再继续缩减。

**结论**：每个标准 Transformer Decoder Layer 前向仅需 **2 次 `All-Reduce`**（Attention 出口 1 次 + MLP 出口 1 次）。

### 2.3 词表并行：VocabParallelEmbedding 与 Parallel LM Head

现代模型词表规模 $V$ 常达 $128\text{k} \sim 256\text{k}$。当 $V = 256\text{k}, H = 4096$ 时，仅一张 Embedding 表（BF16）就占 **2 GB**（加上非共享 LM Head 就是 4 GB），因此通常需要做 **Vocab Parallel**（沿词表维 $V$ 均分，第 $i$ 张卡持有区间 $[V_i^{\text{start}}, V_i^{\text{end}})$）：

- **VocabParallelEmbedding**：每张卡收到完整 Token ID 序列，构造本地掩码，仅对落在 $[V_i^{\text{start}}, V_i^{\text{end}})$ 内的 Token 查表，其余位置置 `0`，最后执行 1 次 **`All-Reduce (SUM)`** 即可拼出完整 Embedding；
- **Parallel LM Head**：权重按列（词表维）切分，每卡输出局部 Logits $[B, L, V/N]$。在推理采样阶段，不需要对整个序列做全词表同步，只需针对最后一个位置（$[B, 1, V/N]$）执行 `All-Gather` 收集完整 Logits 再采样，或先在本地筛选 Top-$k$ 进一步压缩通信量。

---

## 3. 性能与通信建模：为什么 TP 几乎只跑在节点内？

结合 Ring All-Reduce 的单卡通信量下界 $\frac{2(N-1)}{N} S$，我们可以直接写出单个 Transformer Layer 在 TP 下的计算时间与通信时间模型。

### 3.1 计算/通信比推导

记单次 All-Reduce 的完整激活张量大小为 $S = B L H \cdot b_{\text{elem}}$（BF16 下 $b_{\text{elem}} = 2$ Bytes）。每层 2 次 All-Reduce，单卡每层总收发通信量为：

$$
V_{\text{comm/layer}} = 2 \times \frac{2(N-1)}{N} S = \frac{4(N-1)}{N} B L H \cdot b_{\text{elem}}
$$

对于标准隐藏维 $H$、中间维 $H_{\text{ffn}} \approx 4H$ 的 Transformer 层，线性投影总计算量约为 $24 B L H^2$ FLOPs，分摊到 $N$ 张卡后，单卡计算量为 $\frac{24 B L H^2}{N}$。于是单卡的**计算通信比（Arithmetic-to-Comm Intensity）**为：

$$
\frac{\text{FLOPs/GPU}}{\text{Bytes/GPU}} = \frac{24 B L H^2 / N}{\frac{4(N-1)}{N} B L H \cdot b_{\text{elem}}} = \frac{6 H}{(N-1) \cdot b_{\text{elem}}}
$$

这个简洁的公式直接揭示了 TP 扩展性的两条铁律：

1. **只与模型宽度 $H$ 和并行度 $N$ 有关，与 Batch Size $B$、序列长度 $L$ 无关**（在带宽受限区）：增大 $B$ 或 $L$ 同时放大计算和通信，**无法**靠攒大 Batch 摊薄带宽占比；
2. **$H$ 越大越适合 TP，$N$ 越大通信占比越高**：单卡计算时间按 $1/N$ 缩减，而 Ring 通信量系数 $\frac{N-1}{N}$ 随 $N$ 增大单调趋近于 $1$，一旦超过链路带宽阈值就会撞上通信墙。

### 3.2 算一笔具体账：Llama-3 70B 在 8×H100 上的 Prefill vs Decode

以典型配置 **$H = 8192$、80 层、BF16（$b_{\text{elem}}=2$）、$\text{TP}=8$** 为例，对比推理的两个阶段：

| 阶段 | 典型 Token 数 ($B \times L$) | 单次 All-Reduce 张量大小 $S$ | 单卡单次通信量 $\frac{2(N-1)}{N}S$ | 瓶颈类型 | 80 层（160 次 AR）估算通信耗时 |
| --- | --- | --- | --- | --- | --- |
| **Prefill（大 Prompt）** | $4096$ | $64\text{ MB}$ | $112\text{ MB}$ | **Bandwidth-bound**（链路带宽主导） | NVLink（~350 GB/s 实测 busbw）：~51 ms<br/>IB 跨机（~50 GB/s）：**~358 ms** |
| **Decode（小 Batch）** | $1 \sim 16$ | $16\text{ KB} \sim 256\text{ KB}$ | $28\text{ KB} \sim 448\text{ KB}$ | **Latency-bound**（固定延迟 $\alpha$ 主导） | 通用 NCCL（~12 μs/次）：~1.9 ms<br/>Custom P2P / NVLS（~4 μs/次）：~0.64 ms |

从数字可以一眼看出两个关键工程结论：

- **为什么 TP 几乎严格限制在单机 NVLink 域内（TP ≤ 8）？** 跨节点走 InfiniBand / RoCE 时，带宽从 ~350–450 GB/s 骤降到 50–100 GB/s，延迟也放大数倍，Prefill 和 Decode 都会被通信直接拖垮。因此多机推理集群普遍采用 **节点内 TP + 节点间 PP / DP / EP** 的混合并行。
- **为什么 Decode 阶段对 All-Reduce 固定延迟极其敏感？** 80 层模型每生成一个 Token 要做 **160 次强同步 All-Reduce**。如果单卡权重读取时间在 8 卡上已压到 4~5 ms，通用 NCCL 的 2 ms 通信开销就会直接吃掉 30%~40% 的 TPOT。

---

## 4. 进阶演进：TP + SP 与计算通信重叠（Async TP）

### 4.1 TP + SP（Sequence Parallel）：省掉 $N$ 倍非 TP 激活冗余

在纯 TP 中，Attention 与 MLP 之外的 **RMSNorm、Residual Add** 都在每张卡上拿着完整 $[B, L, H]$ 重复计算并保存 $N$ 份完全相同的激活，在长上下文 Prefill 下会带来明显的显存与逐 Token 算力浪费。

**Sequence Parallel（SP）** 利用数学恒等式：

$$
\text{All-Reduce} \;\equiv\; \text{Reduce-Scatter} + \text{All-Gather}
$$

把每层 2 次 `All-Reduce` 拆开，中间插入沿**序列维 $L$ 切分**的非 TP 区域（每卡只处理 $[B, L/N, H]$）：

```mermaid
flowchart LR
    ATT["Attention W_O<br/>Row Parallel<br/>输出 [B, L, H] 部分和"]
    RS["Reduce-Scatter<br/>沿序列维 L 切分"]
    SP["RMSNorm / Residual Add<br/>每卡仅算 [B, L/N, H]"]
    AG["All-Gather<br/>恢复完整 [B, L, H]"]
    MLP["MLP W_gate / W_up<br/>Column Parallel"]
    ATT --> RS --> SP --> AG --> MLP
```

- **总通信量一字节不变**：$\frac{N-1}{N}S + \frac{N-1}{N}S = \frac{2(N-1)}{N}S$，与原 `All-Reduce` 完全相等；
- **激活显存与逐 Token 算力直降为 $1/N$**：且因为 `Reduce-Scatter` 和 `All-Gather` 可以分别与相邻的 GEMM 做流水重叠，还为下一步的 **Async TP** 铺平了道路。

### 4.2 计算与通信重叠（Async TP / Micro-batch Pipelining）

传统 TP 的最大短板在于 **GEMM 与集合通信强串行依赖**：通信跑在 NVLink 上时，GPU 的 Tensor Core 大量闲置。在启用 TP+SP 后，可将通信与 GEMM 拆成细粒度微块（Chunk / Tile）并行流水：

1. **All-Gather + Column GEMM 重叠**：将输入沿序列/Batch 切成 $K$ 块，当 `All-Gather` 刚收齐第 $k$ 块数据时，立刻启动第 $k$ 块的 Column GEMM，同时后台继续传输第 $k+1$ 块；
2. **Row GEMM + Reduce-Scatter 重叠**：将 Row GEMM 的输出沿序列/Batch 切成 $K$ 块，算完第 $k$ 块立刻发往 `Reduce-Scatter`，同时计算第 $k+1$ 块；
3. **Kernel 级融合（Flux / Triton-distributed / NVSHMEM）**：更进一步，直接在 GEMM Epilogue 中借助 **NVSHMEM / TMA / NVLink SHARP（Multimem）** 将每个输出 Tile 写往对端 GPU 或硬件规约引擎，消除独立集合通信 Kernel 的 Launch 与同步气泡。

---

## 5. 推理工程实战细节与常见坑

### 5.1 Decode 小包优化：Custom AllReduce 与 CUDA Graph

在 Decode 阶段（张量几 KB ~ 几百 KB），通用 NCCL 的 Ring/Tree 调度开销偏高。主流推理框架（vLLM、SGLang、TensorRT-LLM）普遍内置了 **Custom AllReduce**：

- **1-shot / 2-shot P2P 算法**：当卡间支持 NVLink P2P Direct Access 时，通过 CUDA IPC 共享显存指针，在一个自定义 CUDA Kernel 内直接由各卡并行读取其他所有卡的局部部分和并求和（1-shot，单步完成，延迟最低，适合极小张量；中等张量切换为 2-shot，即先本地规约分片再广播，减少链路流量）；
- **NVLink SHARP（Multimem）**：Hopper / Blackwell 配合 NVSwitch 支持硬件多播规约指令（`multimem.ld_reduce` / `multimem.st`），把规约计算直接卸载到 NVSwitch 交换芯片中，进一步压缩流量与延迟；
- **CUDA Graph 友好**：Custom AllReduce 固定使用预分配的对称 Workspace 地址，可直接被 **CUDA Graph** 捕获，彻底消除 160 次通信的 CPU Kernel Launch 开销。

### 5.2 量化与低精度下的 TP 约束

- **高精度规约**：采用 W8A8（FP8 / INT8）或 W4A16（AWQ / GPTQ）量化时，Row Parallel GEMM 必须在 Kernel 内部反量化为 **BF16 / FP16 / FP32** 后再做 `All-Reduce`，不能直接对低精度量化整数做跨卡求和（会溢出或因各卡 Scale 不同导致语义错误）；
- **Group Size 对齐**：细粒度分组量化（如 `group_size = 128`）要求切分后的局部维度 $H_{\text{in}} / N$ 必须是 `group_size` 的整数倍，否则量化 Scale 无法整除对齐。

### 5.3 MoE 模型中的 TP 定位：TP vs EP

在稀疏混合专家模型（MoE，如 DeepSeek-V3、Qwen3/4 MoE）中，对所有层无脑开大 TP 往往适得其反：

- 单个 Expert 的中间维度 $H_{\text{ffn, expert}}$ 通常远小于稠密模型（例如只有 1024 或 2048），对其做 $\text{TP}=8$ 会把权重切得过瘦（每卡仅 128~256 维），导致 GEMM 算力利用率暴跌且仍要承受全量 All-Reduce；
- 因此现代 MoE 推理普遍采用 **Attention 层用 TP（或 DP Attention）+ MoE 层用 EP（Expert Parallel，配合 `All-to-All`）** 的混合策略。

### 5.4 速查：推理场景下 TP 与其他并行维度的定位对比

| 并行策略 | 切分维度 | 核心通信原语 | 显存摊薄（权重 / 激活 / KV） | 典型部署域 |
| --- | --- | --- | --- | --- |
| **TP（张量并行）** | 矩阵行/列、Attention Head | `All-Reduce` | 权重 ✓ / 激活部分 ✓ / KV ✓ | **单机节点内（NVLink）** |
| **TP + SP** | 矩阵 + 非 TP 区序列维 $L$ | `Reduce-Scatter` + `All-Gather` | 权重 ✓ / 激活 ✓ / KV ✓ | **单机节点内（NVLink）** |
| **PP（流水线并行）** | Transformer 层数 | `P2P Send/Recv` | 权重 ✓ / 激活 ✓ / KV ✓ | 跨节点（带宽要求低，有 Bubble） |
| **DP（数据并行）** | 请求 / Batch 维 | 无（多副本独立推理） | 无（每副本存完整权重，KV 按请求分散） | 跨节点高吞吐扩展 |
| **CP（上下文并行）** | 长序列维 $L$（含 Attention） | `Ring P2P` / `All-to-All` | 激活 ✓ / KV ✓（权重不摊薄） | 超长上下文 Prefill（128K~1M） |
| **EP（专家并行）** | MoE 路由专家数 | `All-to-All` / `All-to-Allv` | MoE 权重 ✓ | 节点内或高速 IB 跨节点 |

---

## 小结

1. **设计本质**：TP 通过 **Column Parallel → 局部非线性 → Row Parallel → All-Reduce** 的配对结构，把每个 Transformer 层的通信压到 **2 次 All-Reduce**，同时均分模型权重与 KV Cache。
2. **物理边界**：计算通信比 $\propto H / (N-1)$ 决定了 TP 强依赖高带宽、低延迟互联，**几乎只在单机 NVLink 域内（TP=2/4/8）收益最高**。
3. **推理优化重点**：长上下文 Prefill 可结合 **TP+SP** 与 **Async TP** 消除非 TP 区域冗余并掩盖通信；低延迟 Decode 则依赖 **Custom P2P / NVLS AllReduce + CUDA Graph** 压榨微秒级小包延迟，在 MoE 场景中则与 **EP** 分工协作。
