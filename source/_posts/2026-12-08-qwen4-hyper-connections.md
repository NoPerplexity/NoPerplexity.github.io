---
title: "拆解 Qwen4-35B-A3B 核心架构：N-gram 多头哈希、3:1 混合注意力与 Hyper-Connections"
date: 2026-12-08 23:00:00
categories:
  - 大模型
  - 模型架构
tags:
  - Qwen4
  - Engram
  - N-gram
  - Gated DeltaNet
  - Sparse Attention
  - MoE
  - Hyper-Connections
---

Qwen4-35B-A3B 的文本解码器并不是常规的「全注意力 + MoE」堆叠，而是在 40 层主干中引入了三项值得重点拆解的架构设计：**第 2 层注入的 20B N-gram 多头哈希查表（Engram / PLE）**、**3:1 混合的 Gated DeltaNet 与 Qwen Sparse Attention（QSA）**，以及**贯穿全部 80 个子层的四流 Gated Residual（Hyper-Connections）**。

本文跳过常规基础概念，直接梳理这三项设计的具体配置、工程取舍，以及 Qwen4 Gated Residual 的完整数学形式。

<!-- more -->

> 说明：架构参数与 Gated Residual 数学结构依据 Qwen4-35B-A3B 公开模型卡、Transformers 文档与 vLLM 实现说明整理。

---

## 1. 核心配置与前向数据流

| 项目 | Qwen4-35B-A3B 公开配置 |
| --- | --- |
| 主模型总参数 / 每 Token 激活参数 | 约 35B / 约 3B |
| 额外模块参数 | N-gram Embedding 约 20B；MTP 约 2B（1 层） |
| 文本解码器层数 | 40 层（30 层 Gated DeltaNet + 10 层 QSA） |
| Hidden Dimension / 词表（Padded） | 2048 / 248,320 |
| 原生上下文长度 | 1,048,576 Tokens（1M） |
| MoE 配置 | 256 路由专家（Top-8 激活）+ 1 共享专家 |
| Gated Residual / Hyper-Connections | 4 条残差流，低秩门控 Bottleneck Rank = 256 |

参数口径上，主干 MoE 每次仅激活约 3B 参数，20B 的 N-gram Embedding 属于纯稀疏查表（占内存/显存但 FLOPs 极低，可做主机内存 Offload 与预取），均不与 35B 稠密算力等同。

完整前向数据流如下：

```text
Token IDs ──► Token Embedding（2048 维）──► 扩展为 4 条残差流 X ∈ R^(4 × 2048)
                                                      │
          ┌───────────────────────────────────────────┤
          ▼                                           ▼
  N-gram / PLE（第 2 层注入）                 40 层混合解码器主干（重复 10 次）
  8 路 Bigram + 8 路 Trigram                    ├── 3 × (Gated DeltaNet → MoE)
  门控变换 + 短卷积                              └── 1 × (QSA → MoE)
          │                                           │  每个子层外围执行：
          └──────────────► 注入残差流 ◄───────────────┤  Read(4→1) → Compute → Write(1→4)
                                                      ▼
                                         最终 Mixer（仅 Read：4→1，2048 维）
                                                      │
                                                      ▼
                                                   LM Head
```

---

## 2. N-gram Embedding（Engram / PLE）：用多头哈希卸载局部记忆

为了把高频固定短语、专有名词和代码惯用法从注意力与 FFN 的动态计算中卸载出来，Qwen4 在**第 2 个解码器层**引入了约 20B 参数的 N-gram Embedding。

### 2.1 为什么只做 2-gram 和 3-gram？

Qwen4 采用 **Bigram（2-gram）** 与 **Trigram（3-gram）** 两种阶数，背后是典型的容量与稀疏度权衡：

- **不做 1-gram**：单 Token 映射已由入口的普通 Token Embedding 精确覆盖。
- **2-gram / 3-gram 收益最高**：BPE 分词后，大量中文多字词、专有实体与高频代码片段正好落在 2～3 个连续 Token 内，训练语料中的出现频次足以充分更新表项。
- **不做 4-gram 及以上**：词表 $V \approx 2.5 \times 10^5$ 时，4-gram 理论组合空间高达 $V^4 \approx 3.9 \times 10^{21}$，极度稀疏且泛化收益递减，只会稀释有限的表容量和查表带宽；更长跨度的组合交由短卷积与注意力层动态建模。

### 2.2 为什么每类做 8 次哈希查表（Hash Head）？

对当前位置 $t_i$，模型基于 $(t_{i-1}, t_i)$ 和 $(t_{i-2}, t_{i-1}, t_i)$ 分别做 **8 次 Bigram 哈希查表**和 **8 次 Trigram 哈希查表**，合计每 Token 读取 **16 个条目**。

- **这里的 8 是 8 个 Hash Head，而非 Attention Head**：多头哈希（Multi-head Hashing）用 8 个相互独立的哈希函数 $h_1 \sim h_8$ 分别查询 8 张独立子表，各取出一段低维子向量再拼接组合，与注意力头数没有绑定关系。
- **核心目的是压低哈希冲突**：仅 2-gram 的理论组合数就有 $2.5 \times 10^5 \times 2.5 \times 10^5 \approx 625$ 亿，哈希取模必然撞车。单表查找下两个无关短语冲突就会互相污染；8 路独立哈希（类似布隆过滤器）使两个无关短语在 8 张表**同时**冲突的概率趋近于零。
- **为什么选 8**：在冲突率、单段子向量维度与随机访存开销之间的工程甜点（2 的幂次，利于并行 gather 与异步预取）。

### 2.3 融合路径与推理约束

查出的 16 段子向量不会直接求和，而是先组合、经门控变换与短卷积混合邻近上下文后，再注入第 2 层残差流（后续 38 层直接复用，不再重复查表）。此外，**N-gram 阶数与哈希规则在训练期即已锁定**，属于权重语义的一部分，推理时不可更改。

---

## 3. 3:1 混合注意力：Gated DeltaNet 与 Qwen Sparse Attention（QSA）

为在原生 **1M（1,048,576）** 上下文下同时控住计算量、HBM 访存带宽与 KV Cache 显存容量，Qwen4-35B-A3B 的 40 层解码器按 `10 × Block` 堆叠，每个 Block 为 **3 层 Gated DeltaNet + 1 层 Qwen Sparse Attention（QSA）**（每层后接 MoE）：

| 维度 | Gated DeltaNet（30 层，每 4 层前 3 层） | Qwen Sparse Attention（10 层，每 4 层第 4 层） |
| --- | --- | --- |
| 公开头配置 | 32 V Heads / 16 QK Heads，Head Dim = 128 | 16 Q Heads / 2 KV Heads，Head Dim = 256（RoPE 64） |
| 历史访问方式 | 递归更新固定大小的压缩状态 $S_t = \operatorname{Update}(S_{t-1}, x_t)$ | 通过轻量 Indexer 筛选 Top-512 块后显式精确检索 |
| 显存随长度 $L$ 增长 | 否（状态大小恒定） | 是（仅这 10 层保存随 $L$ 增长的 KV Cache） |

Gated DeltaNet 负责低开销的持续状态记忆，而 QSA 负责周期性地从百万级历史中精准回查关键位置。下面重点拆解 QSA 的工作机制以及它究竟省掉了多少算力和访存。

### 3.1 QSA 工作机制：4-Token 微块分组 + MQA Indexer

Qwen4-35B-A3B 模型卡给出的 QSA 完整参数为：

- **主注意力（GQA）**：$H_Q = 16$，$H_{KV} = 2$，$D = 256$；
- **轻量 Indexer（MQA）**：$H_{Q,\text{idx}} = 4$，$H_{K,\text{idx}} = 1$（共享单个 Key Head，不存 Value），$D_{\text{idx}} = 128$；
- **选择粒度与预算**：微块大小 $B = 4$ 个 Token，每个 Query 最多选择 **512 个完整微块**（即最多 $512 \times 4 = 2{,}048$ 个历史 Token），再加上序列末尾尚未凑满 4 个 Token 的当前因果尾部。

具体执行分三步：

1. **按 4-Token 微块池化构建索引 Key**：对历史前缀每 4 个连续 Token 分成 1 组，将块内 Key 均值池化、归一化并施加块首位置的 RoPE，得到长度为 $L/4$ 的压缩索引键序列 $K_{\text{idx}}$：
   ```text
   [t1, t2, t3, t4]   [t5, t6, t7, t8]   [t9, t10, t11, t12]  ...  [末尾 < 4 tokens]
        Block 1            Block 2             Block 3                直接保留（因果尾部）
   ```
2. **Indexer 粗筛打分**：用当前 Query 的 4 个 Indexer Head 对全部 $L/4$ 个块计算相似度并取 Top-512 块；
3. **展开并执行稀疏主注意力**：把选中的 512 个块展开回对应的 2,048 个原始 Token 位置（加因果尾部），只在这批 Token 上跑 16Q / 2KV、$D = 256$ 的主注意力计算。

### 3.2 算力（FLOPs）节约了多少？

以单个 QSA 层在上下文长度 $L$ 下的**单步 Decode** 为例（Prefill 阶段长序列下比例同理）：

- **同等配置 Full Attention**（$H_Q = 16, D = 256$，对全部 $L$ 个位置做 $QK^\top$ 与 $PV$）：
  $$
  \text{FLOPs}_{\text{full}}(L) = 4 H_Q D L = 4 \times 16 \times 256 \times L = 16{,}384\, L
  $$
- **QSA**（Indexer 扫 $L/4$ 个块做 $Q_{\text{idx}} K_{\text{idx}}^\top$ + 主注意力固定只算 $M = 2{,}048$ 个 Token）：
  $$
  \text{FLOPs}_{\text{idx}}(L) = 2 H_{Q,\text{idx}} D_{\text{idx}} \cdot \frac{L}{4} = 2 \times 4 \times 128 \times \frac{L}{4} = 256\, L
  $$
  $$
  \text{FLOPs}_{\text{main}} = 4 \times 16 \times 256 \times 2{,}048 \approx 33.55\text{ MFLOPs（常数）}
  $$
  $$
  \text{FLOPs}_{\text{QSA}}(L) = 256\, L + 33.55\text{M}
  $$

可以看到，随着 $L$ 增长，QSA 的线性项只有 Full Attention 的 **$256 / 16{,}384 = 1/64$（约 1.56%）**，主注意力则被封顶在常数 33.55 MFLOPs：

| 上下文长度 $L$ | Full Attention（每层/Token） | QSA（Indexer + 主注意力） | 算力压缩比 / 节约比例 |
| --- | ---: | ---: | ---: |
| **128K** ($131{,}072$) | $2.15\text{ GFLOPs}$ | $33.55\text{M} + 33.55\text{M} = \mathbf{67.1\text{ MFLOPs}}$ | **$32.0\times$**（省 **96.9%**） |
| **1M** ($1{,}048{,}576$) | $17.18\text{ GFLOPs}$ | $268.4\text{M} + 33.55\text{M} = \mathbf{302.0\text{ MFLOPs}}$ | **$56.9\times$**（省 **98.2%**） |

### 3.3 访存（HBM 带宽）节约了多少？

LLM Decode 阶段本质上是 **Memory-Bandwidth Bound**，真正卡住生成速度的不是 FLOPs，而是每生成一个 Token 要从 HBM 扫多少字节的 KV Cache：

- **主 KV Cache 每 Token 大小**（BF16 = 2B，$H_{KV} = 2$，K/V 各一份，$D = 256$）：
  $$
  2 \text{ (K\&V)} \times 2 \times 256 \times 2\text{ B} = 2{,}048\text{ B} = 2\text{ KiB / Token / Layer}
  $$
- **Indexer Key Cache 每 Token 均摊大小**（每 4 个 Token 仅存 1 个 $H_{K,\text{idx}}=1, D_{\text{idx}}=128$ 的块级 Key）：
  - BF16 索引缓存：$128 \times 2 / 4 = 64\text{ B / Token}$；
  - FP8 索引缓存（vLLM 推荐配置 `--attention-config.indexer_kv_dtype fp8`）：$128 \times 1 / 4 = \mathbf{32\text{ B / Token}}$。

对比每步 Decode **单 QSA 层**的 HBM 读取量：

- **Full Attention**：必须扫描全部 $L$ 个 Token 的主 KV，即 $2{,}048\, L\text{ B}$；
- **QSA**：先顺序扫描 $L/4$ 个块的 Indexer Key，再只读取选中的 512 块（固定 $2{,}048 \times 2\text{ KiB} = \mathbf{4\text{ MiB}}$）主 KV：

| 上下文长度 $L$ | Full Attention 访存（每层） | QSA 访存（BF16 索引） | QSA 访存（FP8 索引） | FP8 索引下访存压缩比 |
| --- | ---: | ---: | ---: | ---: |
| **128K** | $256\text{ MiB}$ | $8 + 4 = \mathbf{12\text{ MiB}}$（$21.3\times$） | $4 + 4 = \mathbf{8\text{ MiB}}$ | **$32.0\times$**（省 **96.9%**） |
| **1M** | $2{,}048\text{ MiB}$（$2\text{ GiB}$） | $64 + 4 = \mathbf{68\text{ MiB}}$（$30.1\times$） | $32 + 4 = \mathbf{36\text{ MiB}}$ | **$56.9\times$**（省 **98.2%**） |

换算到全模型 **10 层 QSA**：在 **1M 上下文**下，单步 Decode 的注意力 KV 读取量从 Full Attention 的 **20 GiB / Token** 直接降到 **360 MiB / Token**（FP8 索引）。这也是 Qwen 团队在 1M 长度下能够测得注意力算子最高 **10.2× Prefill** 与 **6.6× Decode** 实测加速的根本原因（实际加速受 Kernel 调度、Top-K 排序与固定开销影响，会低于纯理论带宽比，但长序列收益依然非常可观）。

### 3.4 容易混淆的一点：显存容量 vs 访存带宽，以及与 DSA 的差异

1. **区分「KV 存储容量」与「KV 读取带宽」**：
   - **QSA 省的是读取带宽和算力，不减少本层的 KV 存储容量**——因为未来任意一步都可能选中历史任意位置，所以 10 层 QSA 仍需保存全部 $L$ 个 Token 的主 KV，外加极小的 Indexer Key Cache（FP8 下仅额外增加 $32 / 2{,}048 = \mathbf{1.56\%}$）。
   - **全模型显存容量大减（省 75%）靠的是 3:1 混合架构**：40 层里只有 10 层 QSA 需要按长度增长 KV Cache，另外 30 层 Gated DeltaNet 状态大小恒定。在 1M 长度、BF16 主 KV 下，10 层 QSA 总 KV 存储约 **20 GiB**（加 FP8 Indexer 仅约 **20.31 GiB**），而同等 40 层全注意力则需要 **80 GiB**。
2. **为什么选 4-Token 微块，而不是像 DeepSeek Sparse Attention（DSA）那样逐 Token 选择？**
   - 相比 DSA 对每个单独 Token 建索引并选 Top-2,048 位置，QSA 的 4-Token 块级选择把 **Indexer 序列长度、打分 FLOPs 和 Indexer 缓存体积直接再砍 4 倍**；
   - Top-K 筛选与元数据维护的规模也缩小 4 倍（选 512 块而非 2,048 个散点）；
   - 在 GPU 访存上，每次拉取 4 个连续 Token 的 KV 切片比随机单 Token Gather 更容易做到 **Memory Coalescing（合并访存）**，显著提高长序列稀疏注意力的实际带宽利用率。

---

## 4. Hyper-Connections（Gated Residual）的真实数学原理

Qwen4 的 **Gated Residual（GR）** 不是给残差加一个标量系数，而是融合了两种设计：

- **Hyper-Connections（HC）**：将单条残差流扩展为 $C = 4$ 条并行隐藏状态流；
- **GatedNorm**：在读取多条残差流时引入基于低秩映射的逐维动态门控。

对应公开配置：隐藏维度 $d = 2048$，分支数 $C = 4$，低秩瓶颈维度 $r = 256$。

### 4.1 四条并行残差流

传统残差连接 $H_{l+1} = H_l + F_l(H_l)$ 让所有层的更新持续叠加在单一 2048 维流上。Qwen4 将每个 Token 的残差状态扩展为 4 条独立流（入口处由初始表示 $H_0$ 逻辑扩展为 4 份相同起点）：

$$
X_l = \begin{bmatrix} X_l^{(1)} \\ X_l^{(2)} \\ X_l^{(3)} \\ X_l^{(4)} \end{bmatrix} \in \mathbb{R}^{4 \times 2048}
$$

虽然总状态包含 $4 \times 2048 = 8192$ 个元素，但 Attention 和 MoE 的计算宽度仍保持 2048——模型通过围绕每个子层的 **Read → Compute → Write** 完成 4 流与 2048 维子层之间的交互。

### 4.2 Read：Grouped RMSNorm + 低秩门控融合

Read 阶段解决的核心问题是：**对于每一个隐藏维度，4 条残差流各自应该向当前子层贡献多少信息？** 整个过程由三步组成。

#### 1）Grouped RMSNorm（分流独立归一化）

与传统 RMSNorm 不同，Qwen4 不是把 4 条流展平成一个 8192 维向量后做全局归一化，而是对 4 条流**分别**计算 RMSNorm：

$$
N_i = \frac{X_i}{\sqrt{\frac{1}{d}\sum_{j=1}^{d} X_{i,j}^2 + \epsilon}} \odot (1 + \gamma_i), \qquad i \in \{1, 2, 3, 4\}
$$

其中 $d = 2048$，$\gamma_i \in \mathbb{R}^{2048}$ 是第 $i$ 条流独立的可学习缩放参数，最终得到归一化后的四流状态 $N \in \mathbb{R}^{4 \times 2048}$。

分流独立归一化的意义在于保持四条残差流的尺度解耦——避免某一条范数偏大的流在归一化时把其余三条流的相对幅值压扁。

#### 2）低秩动态门控网络（$8192 \to 256 \to 8192$）

要为 $4 \times 2048 = 8192$ 个位置逐维生成门控权重，如果直接用一层全连接 $8192 \to 8192$，单个子模块就要 $8192 \times 8192 \approx 67\text{M}$ 参数，全网 80 个子模块加起来会超过 5.3B 参数。

Qwen4 因此引入了一个瓶颈维度 $r = 256$ 的低秩映射，把单层门控参数压缩到 $2 \times (8192 \times 256) \approx 4.2\text{M}$（缩减约 16 倍），同时仍允许门控基于全部 4 条流的联合状态做决策。将 $N$ 展平为 $\operatorname{vec}(N) \in \mathbb{R}^{8192}$ 后，计算分四步：

1. **降维投影**（$W_{\text{down}} \in \mathbb{R}^{256 \times 8192}$，$8192 \to 256$）：
   $$
   Z = W_{\text{down}}\,\operatorname{vec}(N) \in \mathbb{R}^{256}
   $$
2. **缩放与非线性激活**（除以分支数 $C = 4$ 稳定四流拼接后的幅值尺度）：
   $$
   Z' = \operatorname{SiLU}\!\left(\frac{Z}{4}\right) \in \mathbb{R}^{256}
   $$
3. **升维映射**（$W_{\text{up}} \in \mathbb{R}^{8192 \times 256}$，$256 \to 8192$）：
   $$
   G = W_{\text{up}} Z' \in \mathbb{R}^{8192}
   $$
4. **Sigmoid 门控与重排**（得到 4 条流各自的逐维权重）：
   $$
   A = \operatorname{reshape}_{4 \times 2048}\!\big(\sigma(G)\big) \in (0, 1)^{4 \times 2048}
   $$

```text
4 条流经 Grouped RMSNorm（4 × 2048 → 展平 8192）
    │
    ▼
Down Projection：W_down（8192 → 256）
    │
    ▼
SiLU(Z / 4)
    │
    ▼
Up Projection：W_up（256 → 8192）
    │
    ▼
Sigmoid + Reshape ──► 逐维门控权重 A ∈ (0, 1)^(4 × 2048)
```

#### 3）逐维门控加权融合

拿到归一化状态 $N \in \mathbb{R}^{4 \times 2048}$ 与逐维门控 $A \in \mathbb{R}^{4 \times 2048}$ 后，对每条流逐元素相乘，再沿分支维度求平均，压回标准子层宽度 2048：

$$
H_{\text{in}} = \frac{1}{4}\sum_{i=1}^{4} A_i \odot N_i \in \mathbb{R}^{2048}
$$

这里的关键在于门控是 **element-wise（逐维细粒度）** 的：同一个 Token 在不同隐藏维度上可以从不同残差流按不同比例读取信息，既保留了多流信息选择的灵活性，又确保送入 Attention / MoE 的仍然是单个 2048 维输入。

### 4.3 Compute 与 Write：单次计算、独立注入系数写回

**Compute**：当前子层（Gated DeltaNet、QSA 或 MoE）只在融合后的 2048 维输入上执行**一次**计算：

$$
Y = F(H_{\text{in}}) \in \mathbb{R}^{2048}
$$

**Write**：通过另一组投影 $W_{\text{inject}} \in \mathbb{R}^{4 \times 8192}$ 为每条流计算独立的动态注入系数：

$$
I_i = 2\sigma\!\left(\frac{W_{\text{inject}, i}\, N}{4}\right) \in (0, 2), \qquad X_i' = X_i + I_i Y
$$

前缀系数 $2$ 使注入强度落在 $(0, 2)$，既可衰减也可放大。同一个子层输出 $Y$ 以不同的 $I_i$ 写回 4 条流，这正是初始相同的 4 条流随着层数加深自然分化出不同信息历史的原因。

合起来，单个子层的完整映射就是：

$$
X \xrightarrow{\;\text{Read}\;} H_{\text{in}} \xrightarrow{\;F\;} Y \xrightarrow{\;\text{Write}\;} X'
$$

### 4.4 全网 80 个子模块与末端 Mixer

在 40 层解码器中，**每个 Attention 子层和每个 MoE 子层都拥有各自独立的 Gated Residual 参数**（互不共享）：

| 组件 | 每层数量 | 40 层总计 | 说明 |
| --- | --- | --- | --- |
| Attention Hyper-Connection | 1 | 40 | 围绕 DeltaNet / QSA 执行 Read → Compute → Write |
| MoE Hyper-Connection | 1 | 40 | 围绕 MoE 执行 Read → Compute → Write |
| 最终输出 Mixer | — | 1 | 40 层结束后仅做 Read，将 4 条流融合为 2048 维送入 LM Head |

```text
4 条残差流 ──► [Attention GR: Read → DeltaNet/QSA → Write] ──► [MoE GR: Read → MoE → Write] ──► 下一层
```

相比直接把 Hidden Dimension 扩大 4 倍到 8192，Hyper-Connections 把残差通道扩宽了 4 倍，同时将昂贵的 Attention 与 MoE 计算宽度稳定在 2048，在表达容量和计算代价之间取得了非常干净的平衡。

---

## 参考资料

1. [Qwen4-35B-A3B 官方模型卡（Hugging Face）](https://huggingface.co/Qwen/Qwen4-35B-A3B)
2. [Qwen4 官方 GitHub 仓库](https://github.com/QwenLM/Qwen4)
3. [Hugging Face 博客：Welcome Qwen 4](https://huggingface.co/blog/qwen4)
4. [Hugging Face Transformers：Qwen4-Exp 架构说明](https://github.com/huggingface/transformers/blob/main/docs/source/en/model_doc/qwen4_exp.md)
5. [NVIDIA NeMo：Qwen4-35B-A3B 架构与实现说明](https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/qwen/Qwen4-35B-A3B)
6. [vLLM：Qwen4-35B-A3B 架构说明](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-12-04-qwen4-35b-a3b.md)
7. [vLLM：Qwen4 Gated Residual / Hyper-Connections 实现说明](https://docs.vllm.ai/en/latest/api/vllm/models/qwen4_exp/nvidia/hyperconnection/)
8. [Qwen4 Hyper-Connections 参考实现代码（qwen4_exp.py）](https://huggingface.co/pipenetwork/Qwen3.8-Flash-Next-MLX-8bit/blob/main/qwen4_exp.py)
