---
title: "FlashAttention 深度解析：从 GPU 存储层级到四代架构演进"
date: 2026-12-22 00:30:00
categories:
  - GPU Kernel
  - LLM Inference
tags:
  - FlashAttention
  - Flash-Decoding
  - GPU
  - CUDA
  - Attention
  - LLM Inference
---

标准 Transformer 注意力机制（Attention）在长序列场景下长期面临显存瓶颈与访存延迟的双重制约。原因在于，标准实现需要在 GPU 高带宽显存（HBM）中反复读写规模高达 $O(N^2)$ 的中间注意力矩阵，使得算子整体处于**显存带宽受限（Memory-bound）**状态，而不是算力受限状态。

由 Tri Dao 等人提出的 **FlashAttention** 是一系列 **IO 感知（IO-Aware）的精确注意力算法**。它不通过近似计算牺牲数学精度，而是从 GPU 片上高速缓存（SRAM）与片外显存（HBM）之间的速度鸿沟出发，通过**分块计算（Tiling）**与**反向重计算（Recomputation）**大幅降低 HBM 读写次数。从 2022 年到 2026 年，FlashAttention 紧跟 NVIDIA GPU 架构演进，已迭代出四代版本，并衍生出面向推理解码的 **Flash-Decoding** 等关键变体。

本文按“底层硬件 → 核心算法 → 微架构进化 → 推理扩展 → 全景演进”的脉络展开：

1. **硬件基石**：厘清 GPU 存储层级、SRAM 隔离真相与 DRAM 延迟来源。
2. **FlashAttention-1 拆解**：还原三层张量视角、分块公式中的“4”、双层循环、多 Batch / 变长映射，以及标准实现与 FlashAttention 的 HBM IO 定量对比。
3. **FlashAttention-2 进化**：剖析延迟归一化、循环翻转、序列维度并行与 Split-Q Warp 分工如何使算力利用率翻倍。
4. **Flash-Decoding 与现代推理融合**：探讨长上下文 Decode 瓶颈、Split-KV 权衡，以及 GQA 打包、Paged KV Cache、DeepSeek MLA 等工程融合。
5. **四代全景演进（2022–2026）**：梳理从 Ampere、Hopper 到 Blackwell 的算法与硬件协同设计历程。

<!-- more -->

---

## 一、硬件基石：GPU 存储层级、带宽与延迟真相

理解 FlashAttention 的设计动机，必须先纠正两个常见误解：一是“Shared Memory 是所有 Block 共享的”，二是“HBM 的单次访问延迟比普通内存快”。

### 1.1 打破常见误解：Shared Memory（SRAM）并非所有 Block 共享

在 CUDA 编程模型中，“Shared Memory（共享内存）”这个名字很容易引起歧义——它共享的对象是**同一个 Thread Block 内部的所有线程**，而不是 GPU 上的所有 Thread Block。

- **物理层面（按 SM 隔离）**：GPU 并非拥有一整块统一的片上 SRAM，而是由数十到上百个独立的流多处理器（SM）构成（例如 A100 有 108 个 SM）。每个 SM 内部都有自己专属的片上 SRAM（由 Shared Memory 和 L1 Cache 组成，A100 上每 SM 为 192 KB）。运行在不同 SM 上的 Thread Block 物理上无法访问对方的 SRAM。
- **逻辑层面（同 SM 内按 Block 隔离）**：即使同一个 SM 上并发调度了 2 个或更多 Thread Block，硬件也会将该 SM 的物理 SRAM 切分为互不重叠的区域。Block A 无法读写 Block B 的 Shared Memory，只有 Block A 内部的线程与 Warp 才能通过它交换数据。

> **补充特例**：从 NVIDIA Hopper（H100）架构开始，引入了 **Thread Block Cluster** 特性，允许同一个 Cluster 内的少量相邻 Block 通过 Distributed Shared Memory 互相访问。但这是架构级新特性，FlashAttention V1 与 V2 均未涉及。

```mermaid
flowchart TD
    REG["Register 寄存器 (~1 周期) | 单 Thread 独享 | 编译器分配"]
    SMEM["Shared Memory / L1 Cache (片上 SRAM, ~20–30 周期) | 单 Thread Block 内共享 | 程序员可显式控制 (A100: ~19 TB/s)"]
    L2["L2 Cache (片上 SRAM, ~100–200 周期) | 所有 SM / Block 共享 | 硬件自动缓存"]
    HBM["HBM / Global Memory (片外 DRAM, ~200–450 周期) | 所有 SM / Block 共享 | 程序员可显式控制 (A100: 1.55–2.0 TB/s)"]

    REG <-->|"FlashAttention 累加器 Oᵢ 常驻"| SMEM
    SMEM <-->|"按 Tile 搬运 Qᵢ, Kⱼ, Vⱼ"| L2
    L2 <-->|"减少片外读写次数是核心目标"| HBM
```

| 存储层级 | 物理介质 | 共享范围 | 程序员能否直接控制 | 典型访问延迟 |
| :--- | :--- | :--- | :--- | :--- |
| **Register（寄存器）** | 片上 | 单个 Thread 独享 | 编译器分配 | ~1 周期 |
| **Shared Memory** | 片上 SRAM | **单个 Thread Block 内共享**（Block 间隔离） | **可以**（FlashAttention 核心操作对象） | ~20–30 周期 |
| **L2 Cache** | 片上 SRAM | **所有 SM / 所有 Block 共享** | 不能直接分配（硬件自动缓存） | ~100–200 周期 |
| **HBM（Global Memory）** | 片外 DRAM | **所有 SM / 所有 Block 共享** | **可以** | ~200–450 周期 |

所以，FlashAttention 论文中反复提及的“SRAM”，特指 **SM 内部的 Shared Memory**——每个 Thread Block 独享分配给自己的那一份空间，用来存放当前正在计算的矩阵块。

### 1.2 速度鸿沟：HBM 与 SRAM 的带宽与延迟对比

在现代数据中心 GPU 上，片上 SRAM（Shared Memory）的聚合访问带宽通常是片外 HBM 显存的 **8–12 倍**，而访问延迟只有 HBM 的约 **1/10**。这种悬殊差距，正是 FlashAttention 宁愿多做重计算也要极力减少 HBM 读写的根本原因。

| GPU 型号 | 存储层级 | 容量 | 理论峰值带宽 | 典型访问延迟 |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA A100 (40GB / 80GB)** | **SRAM** (Shared Mem) | ~20 MB (192 KB × 108 SM) | **~19 TB/s** | ~20–30 周期 (~15–20 ns) |
| **NVIDIA A100 (40GB / 80GB)** | **HBM2e** | 40 GB / 80 GB | **1.55 / 2.0 TB/s** | ~200–400 周期 (~150–300 ns) |
| **NVIDIA H100 (SXM5)** | **SRAM** (Shared Mem) | ~33 MB (256 KB × 132 SM) | **~33 TB/s** | ~20–30 周期 (~10–15 ns) |
| **NVIDIA H100 (SXM5)** | **HBM3** | 80 GB | **3.35 TB/s** | ~200–400 周期 (~150–250 ns) |
| **NVIDIA B200** | **SRAM** (Shared Mem) | ~38–40 MB 级别 | **~60+ TB/s** | ~20–30 周期 |
| **NVIDIA B200** | **HBM3e** | 192 GB | **8.0 TB/s** | ~200–400 周期 |

> **注**：FlashAttention 原论文中最常被引用的经典基准是 A100 40GB：**SRAM 19 TB/s vs HBM 1.5 TB/s**，带宽相差约 12.6 倍。

**SRAM 的“十几到几十 TB/s”是如何算出来的？**

HBM 带宽是芯片外部显存接口的总带宽；而 SRAM 带宽是**全芯片所有 SM 并行读写各自 Shared Memory 的聚合带宽**。以 A100 为例：

- 单个 SM 的 Shared Memory 拥有 32 个 Bank，无 Bank Conflict 时每时钟周期最多提供 `32 × 4 Bytes = 128 Bytes`。
- A100 拥有 108 个 SM，核心频率约 1.41 GHz。
- 聚合峰值带宽为：

$$128\text{ B/cycle} \times 108\text{ SM} \times 1.41\text{ GHz} \approx 19.5\text{ TB/s}$$

再往上一层看，**寄存器（Register）** 的访问延迟仅约 1 个时钟周期，全芯片聚合带宽可达上百 TB/s，是 GPU 中最快的存储层级。

**从算术强度看问题本质**：

对比 A100 的计算速度（FP16 Tensor Core **312 TFLOPs**）与 HBM 带宽（**2.0 TB/s**）：

- 硬件每从 HBM 搬运 1 字节数据，算力单元需要完成约 **156 次**浮点运算才能跑满计算能力（算术强度阈值）。
- 标准 Attention 中的 Softmax、Mask 等逐元素操作，每搬运 1 字节只能做寥寥几次运算，因此计算单元 **90% 以上的时间都在空等 HBM 传数据**。
- FlashAttention 将数据切块搬进 ~19 TB/s 的 SRAM 中反复复用，把性能瓶颈从慢速 HBM 转移至片上高速存储，从而释放 Tensor Core 算力。

### 1.3 深挖 DRAM 延迟：为什么一次访存需要 200–400 周期？

当最后一级缓存发生 Miss、必须真正访问片外内存时，一次完整的 DRAM 访问通常需要 **200 到 400 个时钟周期**；在高频处理器或总线拥塞的情况下甚至可达 **500+ 周期**。

| 场景 | 典型 DRAM 类型 | 绝对延迟（纳秒） | 等效核心时钟周期 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| **GPU 显存 (Global Mem)** | HBM2e / HBM3 / GDDR6X | **~150 – 300 ns** | **~200 – 450 周期** | GPU 核心频率较低（~1.4–2.0 GHz），片上互连与显存控制器路径较长 |
| **CPU 内存 (Main Mem)** | DDR4 / DDR5 | **~60 – 100 ns** | **~200 – 400 周期** | CPU 主频高（~3.0–5.0 GHz），绝对时间更短但换算成周期数与 GPU 相近 |

> **常见误区**：HBM 本质上仍然是 DRAM。它依靠极宽的位宽（如 4096-bit / 5120-bit）将**吞吐带宽**做到极致，但它的**单次访问延迟**并没有比普通 GDDR 或 DDR 更快。

实测中 DRAM 延迟波动较大，主要受以下 4 个因素影响：

1. **Row Buffer 命中情况（最核心物理因素）**：DRAM 内部是“行（Row）× 列（Column）”二维阵列。
   - **Row Hit（行命中）**：目标数据恰在当前打开的 Row Buffer 中，只需等待列选通延迟（`tCL`），处于区间下限。
   - **Row Miss / Conflict（行冲突）**：需先关闭旧行（Precharge，`tRP`），再激活新行（Activate，`tRCD`），最后读列（`tCL`），延迟显著拉高。
2. **核心频率差异**：DRAM 物理响应时间（ns）相对固定，而“周期数 = 物理时间 × 处理器频率”。同一根 80 ns 内存条，在 3 GHz CPU 上是 240 周期，在 5 GHz CPU 上则是 400 周期。
3. **TLB Miss（页表缺失）**：上述 200–400 周期假设虚拟地址翻译命中。若同时触发 TLB Miss，硬件需多次访存查询多级页表，实际延迟飙升至 **600 – 1000+ 周期**。
4. **并发排队延迟（Queuing Delay）**：GPU 高并发场景下，数十上百个 SM 同时向显存控制器发起请求，带宽打满时的排队会让实测延迟轻松超过 **500 – 800 周期**。

*(注：内存条规格中常见的 CL16、CL36 指的是 **DRAM 自身接口时钟**下的列选通周期，只占整个访存链路的一小部分，并非 CPU/GPU 核心时钟周期。)*

---

## 二、FlashAttention V1 深度拆解：分块循环、维度映射与片上预算

2022 年 5 月，Tri Dao 等人在 NeurIPS 2022 提出 FlashAttention (v1)，首次从 HBM 与 SRAM 的硬件层级差异出发重构注意力计算。在深入伪代码之前，先厘清两个最容易混淆的基础概念：张量维度和分块大小公式中的“4”。

### 2.1 三层视角看张量维度：$Q$ 到底包不包含 Batch？

在单个 Thread Block 的视角下，**$Q$ 不包含 `Batch`，也不包含 `Num_Heads`，只包含 `Seq_Len` 和 `Head_Dim`**。拆成三个层级来看最清晰：

1. **HBM 中的全局张量 $Q$（4 维）**：完整输入形状为 `[Batch, Num_Heads, Seq_Len, Head_Dim]`（即 `[B, H, N, d]`）。
2. **单个 Thread Block 看到的 $Q$（2 维）**：每个 Thread Block 在调度时已被固定分配了某个 `batch` 和某个 `head`，因此在它内部循环中看到的只是 2 维切片 **`[Seq_Len, Head_Dim]`**（即 $N \times d$）。
3. **加载到 SRAM 里的分块 $Q_i$（2 维）**：沿 `Seq_Len` 维度进一步切分后，每次搬入 SRAM 的 $Q_i$ 形状为 **`[B_r, Head_Dim]`**（即 $B_r \times d$）。

同时，要精确区分“数据块（Data Tile）”与“线程块（CUDA Thread Block）”两层含义：

- **数据切分角度（Tile）**：$Q_i$ 指从 `[Seq_Len, Head_Dim]` 中切出的一个 $B_r \times d$ 矩阵块。
- **CUDA 线程块角度（Thread Block）**：
  - **在 V1 中**：一个 Thread Block 负责**整个** `[Seq_Len, Head_Dim]`，在内循环里依次将不同的 $Q_i$ 搬入自己独享的 Shared Memory 计算。
  - **在 V2 中**：一个 Thread Block 固定**只负责一个** $Q_i$ 块（搬入片上后不再更换），在内循环里依次读取不同的 $K_j, V_j$。

因此，无论是 V1 还是 V2，**单个 Thread Block 在同一时刻的 SRAM 里，都只存放一个大小为 $B_r \times d$ 的 $Q_i$ 块**。

### 2.2 分块公式中的“4”从何而来？

假设输入 $Q, K, V \in \mathbb{R}^{N \times d}$，单个 Block 可用的 SRAM 容量为 $M$，V1 论文给出的分块公式为：

$$B_c = \left\lceil \frac{M}{4d} \right\rceil, \qquad B_r = \min\left(\left\lceil \frac{M}{4d} \right\rceil, d\right)$$

这里的 **4** 来源于最内层循环计算时，SRAM 中需要**同时驻留 4 个核心矩阵块**：$Q_i$、$K_j$、$V_j$ 和 $O_i$。为了把它们都装进容量为 $M$ 的 SRAM，论文将 $M$ **均分成 4 份**，每份容量为 $\frac{M}{4}$。由于每块的列数均为头维度 $d$，因此每块能容纳的最大行数就是：

$$\frac{M / 4}{d} = \frac{M}{4d}$$

**那么局部注意力分数矩阵 $S_{ij} = Q_i K_j^T$ 放哪？**

除上述 4 个块外，片上还需存放大小为 $B_r \times B_c$ 的 $S_{ij}$（后续的 $\tilde{P}_{ij}$ 可以原地覆盖 $S_{ij}$）。这正是 $B_r$ 公式中多出 $\min(\dots, d)$ 的原因：

- 限制 $B_r \le d$ 后，$S_{ij}$ 占用的空间满足 $B_r \times B_c \le d \times B_c \approx \frac{M}{4}$，避免 $S_{ij}$ 膨胀撑爆片上存储。

**理论公式与实际 CUDA 实现的差异**：

若把 $Q_i, K_j, V_j, O_i, S_{ij}$ 五个块严格相加，总占用最高可达 $\frac{5}{4}M$。论文取 4 主要是为了在理论推导中简洁地证明 HBM 访存复杂度为 $O\left(\frac{N^2 d^2}{M}\right)$。在实际 CUDA Kernel 中：

- 累加器 $O_i$（及部分中间状态）通常直接驻留在**寄存器（Registers）**中，不完全占用 Shared Memory。
- 真实的 $B_r, B_c$ 不会按该公式动态计算，而是根据具体 GPU 架构的 Shared Memory 容量与 Tensor Core 指令尺寸，**硬编码并调优为 2 的幂次常数**（如 A100 上常见的 `128×64` 或 `64×64`）。

### 2.3 V1 双层循环（外循环 $K, V$，内循环 $Q, O$）与 Online Softmax

在进入循环前，V1 在 HBM 中初始化输出矩阵 $O = \mathbf{0}_{N \times d}$，以及用于 Online Softmax 的两个统计向量：行指数和 $l = \mathbf{0}_N$、行最大值 $m = (-\infty)_N$。随后执行“**外循环遍历 $K, V$，内循环遍历 $Q, O$**”的双层分块循环（共 $T_c = \lceil N / B_c \rceil$ 个列块、$T_r = \lceil N / B_r \rceil$ 个行块）：

```python
# 外循环：按列块遍历 K 和 V (共 T_c 次)
for j in range(1, T_c + 1):
    # [HBM -> SRAM] 加载当前块的 K_j 和 V_j (大小为 B_c × d)
    load K_j, V_j from HBM to SRAM

    # 内循环：按行块遍历 Q 和 O (共 T_r 次)
    for i in range(1, T_r + 1):
        # [HBM -> SRAM] 加载当前块的 Q_i、历史输出 O_i 及统计量 l_i, m_i
        load Q_i, O_i, l_i, m_i from HBM to SRAM

        # 1. 片上计算局部注意力分数 (大小为 B_r × B_c)
        S_ij = Q_i @ K_j.T

        # 2. 片上计算当前块的局部统计量 (Local Softmax)
        m_tilde_ij = rowmax(S_ij)
        P_tilde_ij = exp(S_ij - m_tilde_ij)
        l_tilde_ij = rowsum(P_tilde_ij)

        # 3. 结合历史统计量，更新全局统计量 (Online Softmax)
        m_i_new = max(m_i, m_tilde_ij)
        l_i_new = exp(m_i - m_i_new) * l_i + exp(m_tilde_ij - m_i_new) * l_tilde_ij

        # 4. 用新的归一化因子修正历史 O_i，并累加当前块的贡献
        O_i = (1 / l_i_new) * (
            l_i * exp(m_i - m_i_new) * O_i
            + exp(m_tilde_ij - m_i_new) * (P_tilde_ij @ V_j)
        )

        # [SRAM -> HBM] 将更新后的 O_i, l_i_new, m_i_new 写回 HBM
        write O_i, l_i_new, m_i_new to HBM
```

**直观网格视角**：将 $N \times N$ 注意力矩阵想象成二维网格——外循环按“列”固定一块 $K_j, V_j$ 放进 SRAM 不动，内循环按“行”从上到下依次搬入 $Q_1, Q_2, \dots, Q_{T_r}$ 计算局部注意力，并根据新发现的行最大值 $m_i^{\text{new}}$ 将之前写回 HBM 的 $O_i$ 读回来重新缩放（Rescale）累加后再写回。

**反向传播重计算（Recomputation）**：为了避免在显存中存储庞大的 $N \times N$ 中间注意力矩阵，V1 仅保存 Softmax 归一化因子，在反向传播阶段利用 SRAM 现场重新计算所需的注意力块，从而将显存复杂度从 $O(N^2)$ 降至 **$O(N)$**。

```mermaid
flowchart LR
    subgraph V1["FlashAttention V1: 外循环 Kⱼ, Vⱼ | 内循环 Qᵢ, Oᵢ"]
        direction TB
        V1_OUT["外层: 加载 Kⱼ, Vⱼ 到 SRAM (仅读 1 次)"]
        V1_IN["内层: 遍历 Qᵢ, 并从 HBM 读回 Oᵢ, lᵢ, mᵢ"]
        V1_RW["计算更新后, 将 Oᵢ, lᵢ, mᵢ 写回 HBM (共读写 T_c 次)"]
        V1_OUT --> V1_IN --> V1_RW
    end

    subgraph V2["FlashAttention V2: 外循环 Qᵢ | 内循环 Kⱼ, Vⱼ"]
        direction TB
        V2_OUT["外层: 固定 Qᵢ (每个 Block 负责一块)"]
        V2_IN["内层: 遍历 Kⱼ, Vⱼ, 未归一化 Õᵢ 全程驻留寄存器"]
        V2_RW["循环结束: 统一除以 l 归一化, Oᵢ 仅写回 HBM 1 次"]
        V2_OUT --> V2_IN --> V2_RW
    end

    V1 -.->|"翻转循环 + 延迟归一化"| V2
```

### 2.4 多 Batch 并行与变长序列（Varlen）工程实现

在 FlashAttention V1 中，多 Batch 和多 Head **不是在双层循环外再套两层 `for` 循环**，而是直接通过 **GPU 的 Thread Block 级并行**来映射到硬件：启动一个二维 CUDA Grid，共分配 `Batch_Size × Num_Heads` 个独立 Thread Block，每个 Block 只负责某个样本的某个注意力头。

```python
# 由 GPU 硬件并行启动 B × H 个 Thread Block
parallel_for b in range(Batch_Size):
    parallel_for h in range(Num_Heads):
        # 定位当前 Block 专属的 2D 显存切片 [N, d]
        Q_bh, K_bh, V_bh, O_bh = Q[b, h], K[b, h], V[b, h], O[b, h]

        # 每个 Block 内部独立执行 V1 的双层分块循环
        for j in range(1, T_c + 1):
            load K_bh[j], V_bh[j] to SRAM
            for i in range(1, T_r + 1):
                # ... 计算局部 Softmax 并更新 O_bh[i] ...
```

这种二维并行策略直接决定了 V1 在不同 Batch 下的利用率表现（以拥有 108 个 SM 的 A100 为例）：

- **大 Batch（例如 `B=16, H=16`）**：共启动 256 个 Thread Block，远超 108 个 SM，能够轻松打满 GPU。
- **小 Batch（例如长序列迫使 `B=1, H=32`）**：仅启动 32 个 Thread Block，即使单个 Block 算得再快，仍有超过 **70% 的 SM 处于闲置状态**。

**工程细节：变长序列（Varlen）模式**

同一 Batch 中不同样本长度往往不同。为了避免 `<PAD>` 补齐导致的无效计算，FlashAttention 提供了 **varlen（Variable Length）** 模式：

- 将所有样本的有效 token 紧密拼接成一个一维连续张量（`Total_Tokens` 维度），去掉全部 Padding。
- 传入记录各样本起止位置的累积偏移数组 `cu_seqlens`（Cumulative Sequence Lengths）。
- 仍然启动 `B × H` 个 Thread Block，但第 `b` 个样本对应的 Block 通过 `cu_seqlens[b]` 与 `cu_seqlens[b+1]` 确定自己专属的序列片段与循环次数 $T_r, T_c$，逻辑上仍是单样本的 2 维矩阵，做到零 Padding 浪费。

### 2.5 V1 循环的访存硬伤

从 V1 双层循环伪代码中可以一眼看出其访存短板：

- **对于 $K_j, V_j$**：整个前向过程只需从 HBM **读取 1 次**。
- **对于 $Q_i, O_i, l_i, m_i$**：因为位于内循环中，外循环每迭代一次，它们就要被**完整地从 HBM 读出并写回一次**（共读写 $T_c$ 次）。

尤其是中间输出 $O_i$ 的反复往返读写，带来了大量本可避免的 HBM 访存开销，这直接催生了 FlashAttention-2 的结构性重构。

### 2.6 定量对比：标准 Attention vs FlashAttention 的 HBM IO 账本

前面定性说明了分块能减少 HBM 读写，现在把账彻底算清楚。以**单样本、单注意力头、前向传播**为例，先按**元素个数**统计理论 HBM 读写量：

- **标准 Attention（即使最精简的 3-Kernel 实现，不含独立 Mask/Dropout 往返）**：
  1. 计算 $S = QK^T$：读 $Q, K$（$2Nd$），写 $S$（$N^2$）；
  2. 计算 $P = \operatorname{softmax}(S)$：读 $S$（$N^2$），写 $P$（$N^2$）；
  3. 计算 $O = PV$：读 $P, V$（$N^2 + Nd$），写 $O$（$Nd$）。

  合计总访存量为：

  $$4Nd + 4N^2 = \Theta(Nd + N^2)$$

  若是在未融合的原生 PyTorch 实现中（再叠加独立的 Causal Mask 与 Dropout 读写往返），$N^2$ 项会进一步膨胀至 $6N^2 \sim 8N^2$。

- **FlashAttention（令 $M$ 为片上 SRAM 可容纳的元素数）**：
  - **V1**：外循环按 $B_c = \left\lceil \frac{M}{4d} \right\rceil$ 切分 $K, V$（共 $T_c = \lceil N / B_c \rceil$ 块），$K, V$ 仅读 1 次（$2Nd$）；内循环每次遍历需读 $Q$ 并读写 $O$（约 $3Nd$），合计总访存为：

    $$2Nd + 3 T_c Nd = 2Nd + 3\left\lceil \frac{N}{B_c} \right\rceil Nd = \Theta\!\left(\frac{N^2 d^2}{M}\right)$$

  - **V2**：翻转循环后 $Q_i$ 仅读 1 次、$O_i$ 常驻寄存器仅写 1 次，仅需重复读 $K, V$（共 $T_r = \lceil N / B_r \rceil$ 次），常数因子进一步收敛至 $2Nd + 2 T_r Nd$；配合 Causal Mask 跳过上三角块后，实际遍历块数再直接减半。

**代入真实规格算一笔账**：设序列长度 $N = 16\text{K} = 16384$、头维度 $d = 128$、精度 **FP16（2 Bytes）**，硬件取 **A100（每 SM SRAM 192 KB）**：

- 单个输入/输出矩阵（$Q, K, V, O$ 之一）：$16384 \times 128 \times 2\text{ B} = \mathbf{4\text{ MiB}}$；
- 单个 $N \times N$ 中间注意力矩阵（$S$ 或 $P$）：$16384^2 \times 2\text{ B} = \mathbf{512\text{ MiB}}$；
- A100 每 SM 可容纳的 FP16 元素数：$M = 196{,}608 / 2 = \mathbf{98{,}304}$。

| 方案 | 公式与参数代入（$N=16384, d=128$, FP16） | 单头前向 HBM 读写量 | 相对标准精简版 IO 缩减 |
| :--- | :--- | :--- | :--- |
| **标准 Attention（原生 PyTorch 含独立 Mask+Dropout）** | $4Nd + 8N^2 = 16 + 4096\text{ MiB}$ | **4,112 MiB (~4.02 GiB)** | 0.5×（基准的 2 倍） |
| **标准 Attention（精简 3-Kernel：Matmul+Softmax+Matmul）** | $4Nd + 4N^2 = 16 + 2048\text{ MiB}$ | **2,064 MiB (~2.02 GiB)** | **1×（基准）** |
| **FlashAttention-1（理论分块 $B_c = \lceil M/(4d) \rceil = 192, T_c = 86$）** | $2Nd + 3 T_c Nd = 8 + 1032\text{ MiB}$ | **1,040 MiB (~1.02 GiB)** | **~2.0×**（相对原生 ~4.0×） |
| **FlashAttention-2（工程分块 $B_r = 128, T_r = 128$，全注意力）** | $2Nd + 2 T_r Nd = 8 + 1024\text{ MiB}$ | **1,032 MiB (~1.01 GiB)** | **~2.0×**（相对原生 ~4.0×） |
| **FlashAttention-2（工程分块 $B_r = 128$ + Causal Mask 剪枝）** | $2Nd + T_r Nd \approx 8 + 512\text{ MiB}$ | **~520 MiB** | **~4.0×**（相对原生 **~7.9×**） |

> **两个容易被忽略的关键洞察**：
>
> 1. **$d^2 / M$ 的敏感性**：从 $\Theta\!\left(\frac{N^2 d^2}{M}\right)$ 可以看出，FlashAttention 的 IO 与 $d^2$ 成正比。如果 $d = 64$（如 GPT-2），$d^2$ 缩小 4 倍，单头流量骤降至约 **260 MiB**（相对标准实现约 **8×–16×** 缩减）；而当 $d$ 增大到 128、256 甚至 DeepSeek MLA 的 **576** 时，片上 SRAM 压力急剧上升，这正是 4.4 节大维度专用内核必须重构分块的根源。
> 2. **L2 Cache 的工程红利**：上表是“每次读都穿透到 HBM”的最坏上界。实际上单头 $K + V$ 仅占 **8 MiB**，远小于 A100 的 **40 MB L2 Cache**。并发访问时大量 $K, V$ 块直接命中片上 L2，真实 HBM 流量还会远低于上表估算，同时峰值显存直接省下了整整 GB 级的中间矩阵 $S$ 与 $P$。

---

## 三、FlashAttention V2 的五大核心进化：算力利用率翻倍的秘密

2023 年 7 月发布的 **FlashAttention-2（V2）** 在数学上与 V1 完全等价，但在 A100 上的理论算力利用率从 V1 的 **25%–40%** 跃升至 **50%–73%**（端到端提速约 **2 倍**）。其核心突破集中在以下五个层面：

### 3.1 算法微调：延迟归一化（Deferred Rescaling）与反向状态压缩

现代 GPU（如 A100）的 Tensor Core（FP16 矩阵乘 **312 TFLOPs**）与普通 CUDA Core（FP32 标量/向量运算 **~19.5 TFLOPs**）算力相差高达 **16 倍**。因此，即使非矩阵乘法（Non-Matmul，如缩放、求最大值、指数与除法）的 FLOPs 占比很小，也会拖慢整体流水线。

标准注意力输出本质上是一个分数：

$$O = \frac{\text{分子（加权和）}}{\text{分母（指数和 } l \text{）}}$$

- **V1 的做法（每步先除后乘）**：在第 $j$ 步结尾将累加结果**除以**当前分母 $l^{(j)}$ 得到 $O^{(j)}$；到第 $j+1$ 步开头，因为新数据使分母变大，V1 不得不先把 $O^{(j)}$ **再乘以** $l^{(j)}$ 还原回去，加上新块贡献后，**再除以**新的 $l^{(j+1)}$。如果序列切了 100 块，这种“除完又乘回”的冗余标量操作就要在循环内白白执行 100 次。
- **V2 的做法（延迟归一化 / Deferred Rescaling）**：内循环全程**不碰分母 $l$**，只维护未归一化的分子 $\tilde{O}^{(j)}$：

$$\tilde{O}^{(j)} = \operatorname{diag}\left(e^{m^{(j-1)} - m^{(j)}}\right)\tilde{O}^{(j-1)} + \tilde{P}^{(j)} V^{(j)}$$

直到**整个内循环全部结束**，拿到最终的全局分母 $l^{(\text{last})}$ 后，才统一执行**这一次除法**：

$$O = \operatorname{diag}\left(l^{(\text{last})}\right)^{-1}\tilde{O}^{(\text{last})} = \frac{\tilde{O}^{(\text{last})}}{l^{(\text{last})}}$$

- **反向传播状态压缩**：V1 前向需向 HBM 保存 $m$ 和 $l$ 两个向量供反向重计算；V2 改为只保存单个合并后的 **logsumexp** 向量：

$$L = m + \log(l)$$

既减少了 HBM 读写量，又将反向传播中的注意力权重恢复简化为 $P = \exp(S - L)$。

### 3.2 循环顺序翻转：外循环 $Q$，内循环 $K, V$

V2 将 V1 的内外循环直接对调：

- 每次固定一块 $Q_i$ 在片上，遍历所有的 $K_j, V_j$。
- 对应的未归一化输出块 $\tilde{O}_i$ 全程驻留在**片上寄存器**中累加，直至内循环完全结束后才**一次性写回 HBM**，彻底消除中间结果 $O_i$ 的反复 HBM 读写。
- 更关键的是，不同 $Q_i$ 块的计算彼此完全独立，这直接为“序列长度维度并行”扫清了障碍。

### 3.3 Thread Block 级并行：引入序列长度维度

针对 V1 在长序列、小 Batch 下（如 `batch=1, heads=32` 只启动 32 个 Block，A100 超过 70% SM 闲置）的痛点：

- **前向传播**：Grid 维度由 `Batch × Heads` 扩展为 **`Batch × Heads × T_r`**（新增 $Q$ 的序列分块数维度）。
- **反向传播**：同样在序列长度维度（$K, V$ 的分块数维度）上展开并行。

即使 `batch_size = 1`，也能生成充足的 Thread Block 打满 GPU 所有 SM。

### 3.4 Thread Block 内部微架构：Warp 分工从 Split-K 改为 Split-Q

这是 V2 最核心的底层 CUDA 微架构优化。在单个 Thread Block 内（通常含 4 或 8 个 Warp）：

- **V1 的做法（Split-K）**：将 $K, V$ 切分给不同 Warp，所有 Warp 共享同一块完整的 $Q$。每个 Warp 只能算出 $S = QK^T$ 的部分列并乘以各自负责的 $V$，得到输出 $O$ 的**部分和（Partial Sum）**。汇总时所有 Warp 必须将中间结果写回 Shared Memory，执行 `__syncthreads()` 同步后再归约相加，带来高昂的共享内存读写与同步开销。
- **V2 的做法（Split-Q）**：将 $Q$ 按行切分给不同 Warp，所有 Warp 共享完整的 $K$ 和 $V$。每个 Warp 可直接算出对应行的**完整 Softmax** 并乘以完整的 $V$，一步到位得出 $O$ 对应行的最终结果——**Warp 之间完全不需要通信和归约**。

> **注**：反向传播中由于梯度依赖关系复杂，V2 同样重构了 Warp 划分以尽可能减少 Split-K 同步，但无法像前向传播一样做到完全零通信。

### 3.5 Causal Masking 剪枝与特性扩展

针对 Decoder-only 模型（如 GPT / Llama）的下三角因果掩码，V2 进行了更精细的调度剪枝：

- **跳过上方块**：完全位于主对角线上方的块直接跳过计算。
- **免除下方块判断**：完全位于主对角线下方的块不再执行任何 Mask 判断和赋值指令。
- **仅处理对角线块**：仅对跨越主对角线的块应用 Causal Mask。

此外，V1 主要针对 Head Dim 64/128 优化，V2 扩展支持至 **256**，并原生高效支持 **MQA（Multi-Query Attention）** 与 **GQA（Grouped-Query Attention）**。

### 3.6 V1 vs V2 核心对比总结表

| 对比维度 | FlashAttention-1 (V1) | FlashAttention-2 (V2) | 核心收益 |
| :--- | :--- | :--- | :--- |
| **Online Softmax** | 每次内循环都用 $l$ 进行缩放归一化 | 内循环保持未归一化，结束时统一缩放 | 减少昂贵的 Non-Matmul 标量指令 |
| **反向保存统计量** | 保存行最大值 $m$ 和指数和 $l$ | 仅保存合并后的 `logsumexp` ($L$) | 减少 HBM 读写与反向重计算量 |
| **内外循环顺序** | 外循环 $K, V$，内循环 $Q$ | 外循环 $Q$，内循环 $K, V$ | 消除中间结果 $O$ 的反复 HBM 读写 |
| **Block 级并行** | 仅 `Batch × Heads` 维度 | 增加 `Sequence Length` 维度 | 解决长序列、小 Batch 下 SM 利用率低 |
| **Warp 级分工** | **Split-K**（切分 $K, V$，共享 $Q$） | **Split-Q**（切分 $Q$，共享 $K, V$） | 消除前向 Warp 间的 Shared Memory 归约与同步 |
| **A100 算力利用率** | 25% – 40% | **50% – 73%** | 整体端到端提速约 2 倍 |

---

## 四、推理加速延伸：Flash-Decoding 与 Split-KV 的架构权衡

### 4.1 为什么 FlashAttention-2 在 Decode 阶段不够快？

大模型推理分为 **Prefill（预填充）** 和 **Decode（逐词解码）** 两个阶段：

- **Prefill 阶段**：输入 $Q$ 序列很长，FlashAttention-2 可在 `Batch × Heads × Q_seq_len` 三个维度启动大量 Thread Block，轻松打满 SM。
- **Decode 阶段**：每次仅生成 1 个新 token，导致 **$N_q = 1$**（$Q$ 退化为单个向量，而 $K, V$ 是长达数万 token 的 KV Cache）。此时 `Q_seq_len` 维度失去并行能力，总 Block 数骤降至 `Batch × Heads`。

当 `Batch = 1`、注意力头数为 32（使用 GQA 时更少）时，GPU 上只能启动 32 个 Thread Block。对于拥有 108 个 SM 的 A100 或 132 个 SM 的 H100 而言，**超过 70% 的硬件资源处于闲置状态**，甚至连 HBM 带宽都无法跑满。

### 4.2 Flash-Decoding 三步走（Split-KV）

2023 年 10 月，Tri Dao 团队基于 FlashAttention-2 提出 **Flash-Decoding**（常简称 FlashDecode）。思路非常直接：既然 $Q$ 长度只有 1 切无可切，那就**沿 KV Cache 的序列长度维度切分（Split-KV）**，让更多 SM 并行分担读取与计算。

```mermaid
flowchart TD
    Q["当前查询向量 Q (长度 N_q = 1)"]
    KV["长上下文 KV Cache (长度为数万 tokens)"]

    subgraph Splits["阶段 1 & 2: Split-KV 并行计算 (Grid = Batch × Heads × Num_Splits)"]
        S1["Split 1 (Block 1) -> 输出 O₁, L₁"]
        S2["Split 2 (Block 2) -> 输出 O₂, L₂"]
        SK["Split S (Block S) -> 输出 Oₛ, Lₛ"]
    end

    RED["阶段 3: 轻量级全局 Reduction Kernel (用各子块 logsumexp Lᵢ 重新缩放并累加)"]
    OUT["最终精确输出 O (与全局 Softmax 数学完全等价)"]

    Q --> S1
    Q --> S2
    Q --> SK
    KV -->|"切分为 S 份"| S1
    KV -->|"切分为 S 份"| S2
    KV -->|"切分为 S 份"| SK
    S1 --> RED
    S2 --> RED
    SK --> RED
    RED --> OUT
```

整个流程包含三步：

1. **切分 KV（Split-KV）**：将长序列的 $K, V$ 均匀切分为 $S$ 个子块并分配独立 Thread Block，并行度从 `Batch × Heads` 放大至 `Batch × Heads × Num_Splits`。
2. **并行局部计算**：所有 Block 共享同一个 $Q$，各自运行标准 FlashAttention，输出对应 KV 子块的局部注意力结果 $O_i$ 及该子块的 `logsumexp` 统计量 $L_i$。
3. **全局归约合并（Reduction）**：启动轻量级归约 Kernel，用各子块的 $L_i$ 对 $O_i$ 重新缩放累加，得到与全局精确 Softmax 数学完全等价的最终输出 $O$。

| 对比维度 | FlashAttention-2 | Flash-Decoding |
| :--- | :--- | :--- |
| **主要适用阶段** | 训练 & 推理 Prefill 阶段（长 $Q$） | 推理 Decode 阶段（$N_q = 1$，长 KV Cache） |
| **Block 并行维度** | `Batch × Heads × Q_seq_len` | `Batch × Heads × KV_splits` |
| **核心解决的问题** | HBM 读写过多、Tensor Core 利用率低 | 小 Batch 长序列下 SM 闲置、HBM 带宽吃不满 |
| **额外开销** | 无额外归约步骤 | 需要一次极轻量的全局 Reduction Kernel |

**实际收益与生态位置**：

- 在长上下文（如 32K–64K）、小 Batch 推理场景下，Flash-Decoding 可将注意力计算加速最高 **8 倍**，使生成延迟不再随上下文长度剧烈恶化。
- 它直接内置于官方 FlashAttention 库中（如 `flash_attn_with_kvcache` 接口），其 Split-KV 思想已被 **vLLM、TensorRT-LLM、SGLang** 等主流推理引擎广泛吸收，常与 **PagedAttention** 结合使用。

### 4.3 深度思辨：既然 V1 外循环是 KV，为什么不直接在 V1 上做 Split-KV？

从算法逻辑上讲，V1 的外层 KV 循环**确实可以**拆分成 Split-KV 并行，但它在 Decode 与 Prefill/训练两个阶段的性价比截然不同：

- **在 Decode 阶段（$N_q = 1$）：完全可行，且与 Flash-Decoding 殊途同归**
  - 此时 V1 的内循环（遍历 $Q$）退化为仅执行 1 次，整个算法只剩遍历 $K, V$ 的单层循环。切分外层 KV 并增加 Reduction Kernel 在并行结构上等价于 Flash-Decoding。
  - **官方基于 V2 而非 V1 构建的原因**在于继承 V2 单 Block 内部的微架构红利：① 仅传递单个 `logsumexp` 标量 $L_i$（而非 V1 的 $m_i, l_i$ 两个向量），归约更轻量；② 延迟归一化减少内循环标量除法；③ 原生优化了 Decode 阶段普遍采用的 GQA/MQA。
- **在 Prefill / 训练阶段（长 $Q$）：能做，但 HBM 代价太大**
  - 若在长 $Q$ 下强行把 KV 切分 $S$ 份，每个 Split 都必须遍历全部 $Q_i$，并将一份完整的局部输出 $O^{(s)}$（形状 `[B, H, N_q, d]`）写回 HBM。这会导致 HBM 中额外暴涨 **$S$ 倍**于输出矩阵的中间显存，最后还要启动昂贵的第二阶段 Reduction Kernel 把这 $S$ 份大矩阵全部读出合并。（对比之下，Decode 阶段因 $N_q = 1$，局部输出极小，该开销几乎可忽略。）
  - 反观 V2 的 Split-Q，不同 Thread Block 之间**完全没有数据依赖**，无需中间显存，也无需第二阶段归约。

> **一句话总结**：Split-KV 是“为了并行度，用额外的 HBM 归约开销做交换”。当 $Q$ 很长时，V2 的 Split-Q 是**零归约开销**的最优解；只有当 $Q$ 短到切无可切（Decode 阶段 $N_q = 1$）时，Split-KV 才处于最精确的生态位。

### 4.4 现代推理引擎的工程融合：GQA 打包、Paged KV Cache 与 MLA 非对称维度

在真实的生产级推理引擎（vLLM、SGLang、TensorRT-LLM）中，Flash-Decoding 并不是独立调用一个连续内存的 MHA Kernel，而是与三项关键工程特性深度融合，才能同时压榨显存利用率与 Tensor Core 算力。

#### 1. GQA 打包：把 Decode 从纯访存受限的 GEMV 变成小 GEMM

传统 MHA Decode 阶段，每个头只有一个查询向量 $Q$（形状 `[1, d]`），与 $K^T$（`[d, N]`）相乘本质上是向量-矩阵乘（**GEMV**）：

- FP16 精度下，每从 HBM 读取 2 字节 KV 元素仅做 2 次浮点乘加，算术强度仅约 **1 FLOP/Byte**，远低于 A100 跑满算力所需的 156 FLOPs/Byte 阈值。
- 更尴尬的是，GPU 的 Tensor Core 指令最小矩阵维度通常要求 $m \ge 8$ 或 $16$（如 Ampere 的 `mma.sync.m16n8k16` 与 Hopper 的 `wgmma`）。如果只喂 1 行向量，硬件矩阵计算通道会被大幅浪费。

现代大模型（如 Llama-3 70B、Qwen2.5-72B）普遍采用 **GQA（Grouped-Query Attention）**，每组有 $G$ 个 Query Head（常见 $G = 8$）共享同一份 KV Head。FlashAttention / Flash-Decoding 的工程做法是**把 Head Group 维度 $G$ 折叠进 $Q$ 的行维度**：不再为每个 Q Head 单独启动 Kernel 重复读 KV，而是将共享同一组 KV 的 $G$ 个查询向量打包成一个 **`[G, d]`** 的小矩阵 Tile（若叠加投机解码一次验证 $q_{\text{len}}$ 个 token，则进一步扩大为 `[G × q_len, d]`）。

这一改动带来双重收益：① HBM 中 KV Cache 的读取量直接降为 **$1/G$**；② 算术强度提升 $G$ 倍，把低效的 GEMV 转化为能直接喂进 **Tensor Core** 的小 GEMM。

#### 2. Paged KV Cache（PagedAttention）融合：内核内 `block_table` 间接寻址

在在线服务中，按最大序列长度预分配连续 KV Cache 会导致严重的显存碎片。**PagedAttention** 借鉴操作系统虚拟内存分页机制，将 KV Cache 切分为固定大小的物理页（Page / Block，常见 `page_size = 16` 或 `64` tokens）放入全局物理块池，每条请求仅维护一张轻量级映射表 `block_table[seq_id]`（逻辑页号 → 物理页号）。

早期朴素实现需要先用拷贝 Kernel 把离散页拼成连续张量再调用 Attention，白白消耗 HBM 带宽。现代融合接口（如 `flash_attn_with_kvcache(..., block_table=...)` 以及 FlashInfer 等）直接将分页寻址**融进 FlashAttention / Flash-Decoding 的内循环**：

- **分块与物理页对齐**：将 KV 分块大小 $B_c$ 设为 `page_size` 的整数倍（或相等，例如 `page_size = 64` 时 1 个物理页恰好对应 1 个 Tile；`page_size = 16, B_c = 64` 时每个 Tile 查 4 个物理页）。
- **片上间接加载**：内循环遍历逻辑块 $j$ 时，不再做连续地址步进 `kv_base + j * B_c`，而是先查表得到 `phys_id = block_table[logical_page]`，再按物理页地址直接将 $K_j, V_j$ 异步搬入 SRAM。

最终在**单个融合 Kernel** 内同时达成零额外拷贝、低显存碎片、Split-KV 高并行与 Tensor Core 高利用。

#### 3. DeepSeek MLA 与非对称头维度（$d_{qk} \neq d_v$）：FlashMLA 的设计启发

DeepSeek-V2 / V3 提出的 **MLA（Multi-head Latent Attention）** 将每个 token 的 KV 压缩为一个共享的低秩潜在向量 $c_t^{KV} \in \mathbb{R}^{512}$ 和一个共享的解耦 RoPE 向量 $k_t^R \in \mathbb{R}^{64}$。在推理 Decode 的 **Absorb（矩阵吸收）模式**下，升维投影矩阵 $W^{UK}, W^{UV}$ 分别被吸收到 Query 与 Output 侧，注意力内核直接在压缩后的潜在缓存上计算：

- 参与 $QK^T$ 点积的头维度为 $d_{qk} = 512 + 64 = \mathbf{576}$；
- 参与 $PV$ 加权求和的头维度为 $d_v = \mathbf{512}$，且 **$V$ 正好就是 $K = [c_t^{KV}; k_t^R]$ 的前 512 维**；
- 全部 Query Head（例如 DeepSeek-V3 的 128 个头）共享同一份潜在缓存，形态上等价于 **$G = 128$ 的极致 MQA**，把 GQA 打包的算术强度收益推到极致。

这对传统 FlashAttention 内核提出了两个新挑战，并直接催生了 **FlashMLA**（以及 FlashAttention-3 对 `headdim_qk != headdim_v` 的原生支持）：

- **非对称超大维度冲击 SRAM 预算**：传统 FA2 模板假设 $d_q = d_k = d_v \in \{64, 128, 256\}$。结合 2.6 节的 $\Theta\!\left(\frac{N^2 d^2}{M}\right)$ 可知，当维度飙升至 576/512 时，若仍按传统方式在 SRAM 分别缓存 $K_j$ 和 $V_j$，片上存储与寄存器压力会骤增，必须重新设计 Tile 切分与流水线调度。
- **单次加载、就地复用（$V \subset K$）**：既然 $V_j$ 就是 $K_j$ 的前 512 维，FlashMLA 不再将 $K, V$ 视为两份独立矩阵读取两次，而是每个 Tile **只从 HBM 加载一次 576 维潜在块进 SRAM**；算完 $S_{ij} = Q_i K_j^T$（可拆分为 512 维 NoPE 与 64 维 RoPE 子块以对齐 Tensor Core 指令步长）后，直接就地复用片上已有的前 512 维计算 $P_{ij} V_j$，将 HBM 读取量与片上 KV 占用同时砍半。

```mermaid
flowchart TB
    subgraph INPUTS["输入侧（HBM）"]
        direction LR
        Q["打包查询 Tile: Q_group (G × d_qk)"]
        BT["block_table (逻辑页 -> 物理页)"]
        POOL["非连续物理 KV 块池 (Paged KV Cache)"]
    end

    subgraph KERNEL["单融合 Decode Kernel (Split-KV Thread Blocks)"]
        direction TB
        LOAD["1. 查表异步加载物理页 Tile 到 SRAM (MLA 仅读一次 576 维)"]
        MMA["2. Tensor Core 小 GEMM: S = Q_group × Kᵀ (GQA G=8 / MLA G=128)"]
        SM["3. Online Softmax + 就地复用 V (MLA 取 K 前 512 维) 计算 P × V"]
        OUT_S["4. 输出当前 Split 局部结果 Oₛ 与 logsumexp Lₛ"]
        LOAD --> MMA --> SM --> OUT_S
    end

    RED["5. 轻量级全局 Reduction Kernel (按 Lₛ 重缩放并合并各 Split)"]
    FINAL["最终精确输出 O"]

    BT -->|"间接寻址"| LOAD
    POOL -->|"按 phys_id 读取"| LOAD
    Q -->|"多头打包复用 KV"| MMA
    OUT_S --> RED --> FINAL
```

| 架构类型 | Q/KV 共享比 $G$ | 有效头维度 ($d_{qk} / d_v$) | Decode 计算形态 | 内核核心优化点 |
| :--- | :--- | :--- | :--- | :--- |
| **MHA（传统多头）** | $G = 1$ | 对称（常见 128 / 128） | 纯 GEMV（访存极度受限） | Split-KV 吃满 HBM 带宽 |
| **GQA（分组查询）** | $G = 4 \sim 8$ | 对称（常见 128 / 128） | 小 GEMM（`[G, d]`） | Q Head 打包进 Tensor Core + `block_table` 融合 |
| **MLA（Absorb 模式）** | $G = 128$（等价 MQA） | 非对称（**576 / 512**） | 饱满 GEMM（高算术强度） | 单次加载共享前 512 维 ($V \subset K$) + 专用分块（FlashMLA） |

---

## 五、四代全景演进：从 Ampere 到 Blackwell（2022–2026）

把视角拉长至四年演进史，FlashAttention 每一代的核心创新都精准对应着当时最新一代 NVIDIA GPU 的硬件红利与新增瓶颈。

### 5.1 四代核心迭代脉络

- **2022 年 5 月 · FlashAttention (v1)：奠定 IO-Aware 范式（Ampere / A100）**
  首次从 HBM 与 SRAM 速度差异出发重构注意力，以 **Tiling + Online Softmax + Recomputation** 将显存复杂度从 $O(N^2)$ 降至 $O(N)$，大幅减少片外访存。
- **2023 年 7 月 · FlashAttention-2：优化并行度与 Warp 分工（Ampere / A100）**
  针对 V1 仅达到 25%–40% 理论算力的痛点，通过延迟归一化减少非矩阵乘操作、翻转循环顺序、引入序列长度并行以及将 Warp 分工改为 Split-Q，在 A100 上实现约 2 倍加速。
- **2024 年 7 月 · FlashAttention-3：释放 Hopper 异步与 FP8 潜力（Hopper / H100）**
  面向 H100 架构量身定制，突破同步执行的瓶颈：
  - **生产者-消费者异步流水线**：利用 Hopper 新增的 **TMA（张量内存加速器）** 与 **WGMMA** 异步指令，通过 **Warp 专职化（Warp Specialization）** 将数据搬运与矩阵计算解耦并重叠执行。
  - **GEMM 与 Softmax 异步重叠**：在计算当前块的 Softmax 时异步执行下一块的矩阵乘法，隐藏非矩阵计算延迟。
  - **原生 FP8 低精度支持**：结合块量化与**非相干处理（Incoherent Processing）**，在不显著损失精度的前提下大幅提升 H100 吞吐量。
- **2026 年 3 月 · FlashAttention-4：应对 Blackwell 非对称硬件缩放（Blackwell / B200 / SM100）**
  核心思想是**算法与内核流水线的协同设计**：
  - **解决非对称缩放瓶颈**：Blackwell 的 Tensor Core 算力相比 Hopper 翻倍，但共享内存带宽和特殊函数单元（如指数运算）并未同比例增长。FA4 通过更深度的异步流水线与算子融合，防止 Softmax 成为新的性能瓶颈。
  - **CuTeDSL 重写与生态融合**：底层采用 **CuTeDSL** 实现，支持更精细的张量内存调度与块缩放低精度（如 **MXFP8**），并与 PyTorch **FlexAttention** 深度集成，兼顾极致性能与自定义掩码的灵活性。

### 5.2 FlashAttention V1–V4 四代核心对比表

| 版本 | 发布时间 | 主要适配架构 | 解决的核心瓶颈 | 关键技术突破 |
| :--- | :--- | :--- | :--- | :--- |
| **FlashAttention-1** | 2022 年 5 月 | Ampere (A100) | HBM 访存带宽与 $O(N^2)$ 显存占用 | 分块计算（Tiling）、Online Softmax、反向重计算 |
| **FlashAttention-2** | 2023 年 7 月 | Ampere (A100) | GPU 算力利用率低、长序列并行不足 | 序列维度并行、延迟归一化减少非 GEMM 计算、Split-Q Warp 分工 |
| **FlashAttention-3** | 2024 年 7 月 | Hopper (H100) | 同步执行延迟、未利用新硬件指令 | TMA/WGMMA 异步重叠、Warp 专职化、FP8 量化与非相干处理 |
| **FlashAttention-4** | 2026 年 3 月 | Blackwell (B200) | 算力与访存/指数计算单元的非对称缩放 | 算法与流水线协同设计、CuTeDSL、MXFP8 支持、FlexAttention 集成 |

---

## 结语与衍生生态

除了四代主线迭代，FlashAttention 生态也衍生出了面向特定场景的关键方案，例如前文详述的推理 Decode 加速算法 **Flash-Decoding**，以及面向超长上下文多卡分布式计算的 **Ring Attention**。纵观 2022–2026 年的发展轨迹，**FlashAttention 的演进史本质上是一部大模型算法与 GPU 底层硬件特性深度耦合的进化史**——每一次算力跃升，都建立在对内存层级、并行粒度与异步流水线的极致压榨之上。

---

## 参考资料

- [GitHub — Dao-AILab/flash-attention](https://github.com/dao-ailab/flash-attention)
- [7.4 Flash Attention 1, 2, 3 | Foundation Model Engineering](https://sungeuns.github.io/foundation-model-engineering/chapter-7/flash-attention/)
- [FlashAttention 1/2/3: Transformer attention optimizations — ALLPCB](https://www.allpcb.com/allelectrohub/flashattention-123-transformer-attention-optimizations)
- [FlashAttention-4 on GPU Cloud: Blackwell Inference Guide (2026)](https://www.spheron.network/blog/flashattention-4-blackwell-gpu-cloud-guide/)
- [\[Investigation\] FlashAttention-4 — Zenn](https://zenn.dev/tosshi/scraps/375d258bcdf176)
