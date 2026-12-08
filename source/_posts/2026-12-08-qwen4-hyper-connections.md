---
title: "从输入到输出，Step by Step 拆解 Qwen4-35B-A3B：Engram、稀疏注意力、MoE 与 Hyper-Connections"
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
  - GGUF
---

读完 Qwen4-35B-A3B 的公开架构资料后，最容易让人眼花缭乱的不是某一个单独概念，而是它同时引入了好几套机制：线性注意力（Gated DeltaNet）、稀疏注意力（QSA）、256 选 8 的 MoE、20B 规模的 N-gram Embedding（Engram / PLE）、四条残差流的 Hyper-Connections，以及用于解码加速的 MTP。

把这些名词孤立地背下来意义不大，真正能把它们串起来的线索只有一条：**一个 Token 进入模型之后，信息究竟如何被读取、计算，并在 40 层解码器中一步步传递到最终输出？**

这篇文章就沿着一次完整前向计算的数据流，逐步拆解 Qwen4-35B-A3B 的核心架构设计，并重点理清 N-gram 多头哈希、混合注意力分工与四流残差连接等容易混淆的细节。

<!-- more -->

> 说明：本文架构参数以 Qwen4-35B-A3B 公开模型卡和社区实现说明为依据。为了便于理解数据流，部分公式（如状态更新、专家融合与门控写回）采用概念抽象表示，不等同于官方源码中的逐项算子实现。

---

## 1. 整体印象：Qwen4-35B-A3B 的组件与配置

Qwen4-35B-A3B 是一个原生多模态 MoE 模型。它的文本解码器打破了传统「每层都是标准全注意力 + 稠密 FFN」的单一范式，而是让多种机制各司其职：

- **Gated DeltaNet**：线性注意力 / 状态式记忆层，以固定大小的状态压缩上下文，降低长序列缓存开销。
- **Qwen Sparse Attention（QSA）**：先从长上下文中筛选高相关历史分组，再做显式注意力计算。
- **MoE（Mixture of Experts）**：每个 Token 仅路由激活少数专家，兼顾大容量与低计算量。
- **N-gram Embedding（Engram / PLE）**：在第 2 个解码器层引入多头哈希查表，直接补充局部 Token 组合模式。
- **Gated Residual / Hyper-Connections**：将单一残差主干扩展为四条残差流，通过可学习门控动态读写。
- **MTP（Multi-Token Prediction）**：辅助预测模块，用于推理阶段的多 Token 草稿预测加速。
- **Vision Encoder**：将图像等视觉输入编码为文本解码器可处理的特征序列。

### 关键配置一览

| 项目 | Qwen4-35B-A3B 公开配置 |
| --- | --- |
| 主模型总参数量 | 约 35B |
| 每 Token 激活主模型参数 | 约 3B |
| 额外 N-gram Embedding | 约 20B |
| MTP 模块 | 约 2B |
| 文本解码器层数 | 40 层 |
| Hidden Dimension | 2048 |
| 词表大小（Padded） | 248,320 |
| 原生上下文长度 | 1,048,576 Tokens（1M） |
| MoE 路由专家数 | 256 个 |
| 每 Token 激活专家 | 8 个路由专家 + 1 个共享专家 |
| Hyper-Connections 残差流 | 4 条（Bottleneck Rank = 256） |

读这张表时要注意参数口径：35B、20B、2B 不能简单相加后理解成“每个 Token 都要做 57B 参数的矩阵乘”。MoE 每次只激活约 3B 主干参数，而 20B 的 N-gram Embedding 本质上是稀疏查表（Lookup），内存占用大但计算量极小，访问模式与稠密层完全不同。

---

## 2. 输入层：文本如何变成初始隐藏状态

假设模型收到一句输入文本：`大模型是如何工作的？`

第一步与标准语言模型一致：Tokenizer 先把文本切分成一串离散的 Token ID，再通过词表 Embedding 矩阵把每个 ID 映射为稠密向量。

```text
输入文本
  │
  ▼
Tokenizer ──► [token_id_1, token_id_2, ..., token_id_L]
  │
  ▼
Token Embedding（248,320 × 2048）
  │
  ▼
初始隐藏状态 H ∈ R^(L × 2048)
```

到这里，每个 Token 都拿到了一组 2048 维的初始表示，它只表达“当前 Token 自身是什么”。接下来，模型既要捕捉相邻几个 Token 组成的固定搭配，也要在长达百万 Token 的上下文中建立远距离依赖。

---

## 3. 局部模式记忆：Engram / N-gram Embedding

标准 Transformer 完全依靠注意力层从零学习所有词组关系，包括大量反复出现的固定短语、专有名词和代码惯用法。为了把这部分高频静态记忆从昂贵的注意力与 FFN 计算中卸载出来，Qwen4 引入了 N-gram Embedding（也常结合 Engram 或 Per-Layer Embedding，即 PLE 的思路来理解）。

### 3.1 什么是 N-gram Embedding，为什么选 2-gram 和 3-gram？

**N-gram** 指的是连续 N 个 Token 构成的片段，其中的 **N 是组合的阶数（连续 Token 的个数）**，既不是隐藏层维度，也不是注意力头数。例如对于序列 `我 / 喜欢 / 学习 / 大模型`：

- **Unigram（1-gram）**：`我`、`喜欢`、`学习`、`大模型`
- **Bigram（2-gram）**：`我喜欢`、`喜欢学习`、`学习大模型`
- **Trigram（3-gram）**：`我喜欢学习`、`喜欢学习大模型`

Qwen4-35B-A3B 的公开架构同时使用了 **Bigram（2-gram）** 和 **Trigram（3-gram）** 两类组合，而不是 1-gram 或更高阶的 4-gram / 5-gram，背后的权衡很直接：

- **不需要 1-gram**：1-gram 就是单个 Token 自身，入口处的普通 Token Embedding 已经做了精确的一对一查表，重复引入没有增量信息。
- **2-gram 和 3-gram 性价比最高**：经过 BPE 分词后，大量中文多字词、英文专有名词、固定短语以及代码中的常见符号组合，恰好落在 2～3 个连续 Token 的跨度内；它们在预训练语料中出现频次足够高，表项能够被充分训练。
- **不继续堆 4-gram / 5-gram**：组合空间随词表大小 V（约 25 万）呈指数爆炸——4-gram 的理论组合数高达 `V^4 ≈ 3.9 × 10^21`。绝大多数高阶组合过于稀疏，训练中几乎见不到几次，不仅泛化收益递减，还会挤占有限的表容量和查表带宽。更长跨度的语义组合，本来就更适合交给短卷积与后续注意力层动态构建。

### 3.2 多头哈希查表：为什么每类查 8 次？

在具体查表时，Qwen4 对每个 Token 会执行：

- **8 次 Bigram 哈希查表**（基于 `(t_(i-1), t_i)`）
- **8 次 Trigram 哈希查表**（基于 `(t_(i-2), t_(i-1), t_i)`）

合起来每个 Token 总共读取 **16 个 N-gram Embedding 条目**。这里的 `8` 并不是 N，而是 **8 个哈希头（Hash Head）**，也就是 **多头哈希（Multi-head Hashing）** 的路数：

- **与 Attention Head 不是一回事**：这里借用 “head” 表示把一次大查表拆成 8 路并行的独立查找——对同一个 Bigram（或 Trigram），用 8 个相互独立的哈希函数 `h_1 ~ h_8` 分别映射并查询 8 张独立的子表，各取出一段较短的子向量后再拼接组合。它与注意力层的 Query/Key/Value Head 没有绑定关系。
- **核心目的是缓解哈希冲突（Hash Collision）**：哪怕只是 2-gram，理论组合数也高达 `250,000 × 250,000 ≈ 625 亿` 种，远超实际 Embedding 表的行数，哈希取模必然发生碰撞。如果只查 1 张表，两个毫不相干的词组一旦撞到同一行就会互相污染；改成 8 路独立哈希（思路类似布隆过滤器）后，两个无关短语在 8 张表里**同时**撞车的概率几乎为零，从而在可控的总表规模下大幅压低冲突噪声。
- **为什么刚好选 8**：这是冲突率、单头子向量维度与访存延迟之间的工程甜点值（2 的幂次，便于并行 gather 与内存预取）。头数太少（如 1～2）压不住冲突；头数太多（如 32）会让随机访存次数翻倍，单段维度也切得过细。

### 3.3 查表后的融合、注入时机与推理约束

查出的 16 个子向量并不是简单相加后直接塞进主干，而是会先组合、经过门控变换，再通过短卷积混合邻近位置的特征，最后注入残差流：

```text
当前 Token 及其前序 Token
    │
    ├──► 8 路 Bigram Hash ──► 8 个 Bigram 子向量 ──┐
    │                                              ├──► 拼接 / 门控变换 ──► 短卷积混合 ──► 注入残差流
    └──► 8 路 Trigram Hash ─► 8 个 Trigram 子向量 ─┘
```

关于这套机制，还有三个容易误解的工程细节：

1. **并非每层都查表**：公开资料指出，Qwen4 在**第 2 个解码器层**引入这套 N-gram Embedding（PLE）。局部组合特征在这一层注入残差流之后，后续 38 层都可以直接复用。
2. **N 在训练时锁定，推理时不可修改**：Embedding 表里的每一行都是在特定阶数（2-gram / 3-gram）和特定哈希规则下学出来的。推理时如果强行改成 4-gram，哈希索引就会彻底错位，查出来的向量毫无意义。
3. **与普通 Token Embedding 的定位区分**：

| 维度 | 普通 Token Embedding | N-gram Embedding（PLE） |
| --- | --- | --- |
| 查表键 | 单个 Token ID | 连续 2 / 3 个 Token 的多头哈希索引 |
| 表达内容 | 当前 Token 自身的基础语义 | 局部 Token 组合模式与高频搭配 |
| 引入位置 | 模型输入端 | 第 2 个解码器层 |
| 参数与计算特征 | 常规词表查表 | 约 20B 大表稀疏查表，算力开销极低 |

---

## 4. 40 层混合解码器：Gated DeltaNet 与 QSA 的分工

完成基础输入表示后，Token 进入 40 层文本解码器。原生支持 1M（1,048,576）上下文的难点在于：如果 40 层全部使用标准全注意力，无论是注意力计算量还是 KV Cache 显存都会随序列长度急剧膨胀。

### 4.1 3:1 混合堆叠结构

Qwen4 的解法是把 40 层拆成 **10 个结构相同的 4 层模块（Block）**，每个 Block 内部按 `3 : 1` 交替排列：

```text
重复 10 次（共 40 层）：
  Layer 1: Gated DeltaNet ──► MoE
  Layer 2: Gated DeltaNet ──► MoE
  Layer 3: Gated DeltaNet ──► MoE
  Layer 4: Qwen Sparse Attention (QSA) ──► MoE
```

也就是说，全网共有 **30 层 Gated DeltaNet** 和 **10 层 Qwen Sparse Attention**，且每一层的注意力子层后面都紧跟一个 MoE 层。

### 4.2 Gated DeltaNet：固定大小的状态式记忆

Gated DeltaNet 属于线性注意力 / 状态式记忆路线。它不为每个历史 Token 保留不断增长的 K/V 列表，而是维护一个**固定大小的状态矩阵**，每来一个新 Token 就通过门控规则对状态做一次增量读写：

```text
当前输入 x_t ──► 计算 Q / K / V 与门控 ──► 更新状态 S_t = Update(S_(t-1), x_t)
                                                  │
                                                  ▼
                                        读取输出 y_t = Read(S_t, x_t)
```

这种递归更新让它在百万级上下文下依然保持恒定的状态缓存开销，大幅减轻显存带宽压力。不过，任何固定大小的压缩状态在需要“精准回查几十万字之前某一句原文”时，天然不如显式检索历史 Token 那样直接——这正是每 4 层穿插 1 层 QSA 的原因。

### 4.3 Qwen Sparse Attention（QSA）：先筛选分组，再做注意力

QSA 保留了显式访问具体历史 Token 的能力，但不对全序列做暴力计算，而是分成“粗筛分组 → 精算注意力”两步：

1. **按块分组**：索引器将历史序列每 **4 个 Token** 划分为 1 组。
2. **轻量 Indexer 筛选**：用当前 Query 对所有历史分组快速打分，最多选出 **512 个相关分组**（对应最多约 `512 × 4 = 2,048` 个历史 Token），再加上序列末尾尚未凑满一组的因果尾部 Token。
3. **稀疏主注意力计算**：只在选出的这批历史 Token 上执行真正的注意力计算（主注意力配置为 16 个 Query Heads、2 个 KV Heads）。

```text
长上下文序列 ──► 每 4 个 Token 一组 ──► Indexer 打分筛选（最多 512 组 ≈ 2,048 Tokens）──► 显式注意力计算 ──► 输出
```

### 4.4 两种注意力机制如何互补

| 对比维度 | Gated DeltaNet（30 层） | Qwen Sparse Attention（10 层） |
| --- | --- | --- |
| 核心机制 | 递归更新固定大小的压缩状态 | 先按组筛选历史 Token，再做注意力 |
| 历史访问方式 | 隐式压缩记忆 | 显式精准检索 |
| 主要优势 | 缓存大小与上下文长度无关，推理成本低 | 保留长距离精确回忆与拷贝能力 |
| 在每 4 层中的位置 | 第 1、2、3 层 | 第 4 层 |

两者不是替代关系，而是“低开销持续记忆 + 周期性精准回看”的协同组合。

---

## 5. 稀疏前馈网络：MoE 与 35B-A3B 的含义

在每一层的注意力模块之后，Token 都会进入一个 **MoE（Mixture of Experts，专家混合）** 模块。

### 5.1 256 选 8 + 1 个共享专家

传统稠密 FFN 让所有 Token 走同一套庞大的前馈参数；MoE 则把 FFN 拆分成许多小专家，由一个轻量的 Router 根据当前 Token 的隐藏状态动态挑选最匹配的少数专家执行计算。

在 Qwen4-35B-A3B 中，每层 MoE 包含 **256 个路由专家（Routed Experts）** 和 **1 个共享专家（Shared Expert）**。每个 Token 前向时只激活 **8 个路由专家 + 1 个共享专家**，而不是运行全部 256 个：

```text
当前 Token 隐藏状态 H
        │
        ├──► Router ──► 选出 Top-8 路由专家 ──► 加权求和 ──┐
        │                                                 ├──► MoE 输出 Y
        └──────────────► Shared Expert（始终激活）────────┘
```

概念上可以写成：

```text
Y = Σ(i ∈ Top-8) w_i · Expert_i(H) + SharedExpert(H)
```

共享专家负责承接所有 Token 通用的基础变换，8 个动态路由专家则负责细分领域或特定模式的处理。

### 5.2 如何正确理解 35B-A3B 与额外参数

模型命名中的 **35B-A3B** 正是由 MoE 决定的：

- **35B**：主干网络（40 层解码器中的注意力、全部 MoE 专家及基础组件）总参数量约 350 亿；
- **A3B**：处理单个 Token 时，主干中实际参与计算的参数（Active Parameters）只有约 30 亿。

这也是 MoE 能把“大知识容量”和“低单步计算量”结合起来的原因。同时别忘了模型卡单独列出的约 20B N-gram Embedding 和约 2B MTP 参数，它们各自承担静态查表与草稿预测，不计入主干 35B / A3B 的口径。

---

## 6. 多流残差架构：Hyper-Connections 详解

除了注意力和 MoE，Qwen4 在残差连接上也做了显著演进：用 **4 条残差流的 Gated Residual / Hyper-Connections** 取代了传统的单主干残差连接。

### 6.1 从单条残差流到四条残差流

传统 Transformer 的残差结构只有一条宽度为 2048 的主干流：子层从它读取 `H`，算完 `F(H)` 后再直接加回同一条流，即 `H' = H + F(H)`。

Qwen4 把这条单流扩展成了 **4 条并行残差流**，每条流宽度依然是 2048，因此单个 Token 在网络内部维护的残差状态形状是 `X ∈ R^(4 × 2048)`。在解码器入口处，逻辑上可以把初始 Token 表示 `H_0` 复制成 4 份相同的起点（底层实现未必做 4 次独立物理拷贝，但数据流语义等价于 4 条初始一致的流）：

```text
X_0 = [H_0, H_0, H_0, H_0]  ∈ R^(4 × 2048)
```

既然起点完全相同，四条流为什么不会一路保持一模一样？关键在于**可学习门控的差异化写回**。每次子层产生输出 `Y` 后，Hyper-Connections 会为 4 条流分别计算不同的写入权重（概念示意如下）：

```text
X'_i = X_i + g_i ⊙ Y    (i = 1, 2, 3, 4)
```

由于各条流的门控 `g_i` 不同，它们吸收同一个子层输出的强度与侧重点也不同。经过几十个子层的反复读写，四条流就会自然分化出各自承载的信息特征。

### 6.2 Read → Compute → Write：四条流如何与子层交互

四条残差流贯穿整个 40 层解码器，围绕**每一个 Attention 子层和每一个 MoE 子层**执行相同的三步操作——**Read、Compute、Write**：

```text
          四条残差流 [X_1, X_2, X_3, X_4]
                        │
                        ▼
           Read：按门控融合为单个 2048 维输入 H_in
                        │
                        ▼
           Compute：送入 Attention 或 MoE 算一次，得到输出 Y
                        │
                        ▼
           Write：按不同门控将 Y 分别写回四条流
               ┌──────┬──────┬──────┐
               ▼      ▼      ▼      ▼
             更新流1 更新流2 更新流3 更新流4
```

因此，单个解码器层内部的实际执行节奏是：

```text
Attention 子层：Read(4→1) ──► DeltaNet / QSA ──► Write(1→4)
MoE 子层：      Read(4→1) ──► MoE            ──► Write(1→4)
```

直到全部 40 层结束、准备预测下一个 Token 时，模型会通过一个可学习的**最终 Read**，将四条流重新融合为一个 2048 维向量，再交给 LM Head 输出词表概率。四条流只是模型内部更宽裕的信息通道，并不是四个独立的预测头。

### 6.3 三个常见误区

1. **四条流不是四个独立模型**：Attention 和 MoE 并不会跑四遍；它们每次只在 Read 融合后的 2048 维输入上计算一遍，再通过 Write 更新四条流。
2. **不是把 Hidden Dimension 扩大到了 8192**：虽然四条流合起来包含 `4 × 2048 = 8192` 个状态元素，但真正送入 Attention 和 MoE 的子层输入宽度依然是 2048（这也是它比直接把模型变宽 4 倍省算力的原因）：

| 对比项 | 传统单流残差 | 四流 Hyper-Connections |
| --- | --- | --- |
| 残差流数量 | 1 | 4 |
| 单条流宽度 | 2048 | 2048 |
| 残差总状态元素 | 2048 | 4 × 2048 |
| 子层计算输入宽度 | 2048 | Read 融合后仍为 2048 |

3. **Hyper-Connections 不是 FFN**：四类核心组件各管一摊——Attention / DeltaNet 负责跨位置读取上下文，MoE / FFN 负责特征变换，而 Hyper-Connections 负责管理多条残差流之间的信息读写与传递。

---

## 7. 推理加速与部署：MTP 与 GGUF

理解完主干前向计算后，再看两个在推理部署时经常碰到的概念。

### 7.1 MTP（Multi-Token Prediction）：用草稿预测加速解码

标准自回归解码一次只能吐出 1 个 Token，再把它拼回输入去算下一个，受限于显存带宽（Memory-bound），单步利用率往往不高。

Qwen4-35B-A3B 额外配备了 1 层约 2B 参数的 **MTP 辅助预测模块**（注意它不属于 40 层主干解码器）。训练时它学习同时预测后续多个位置的 Token；推理时可配合 Speculative Decoding（投机解码）机制：由 MTP 提前起草多个候选 Token，主模型一次前向并行验证。只要草稿命中率高，就能在不改变主模型输出分布的前提下显著降低逐 Token 解码开销。

### 7.2 GGUF 与量化：文件格式不会改变模型架构

在 Hugging Face 上经常能看到 `Qwen4-35B-A3B-GGUF` 以及 `Q4_K_M`、`Q8_0` 等文件名。这里需要把**模型架构**和**文件/量化格式**区分开：

- **模型架构**定义的是“内部怎么算”（40 层 3:1 混合结构、256 选 8 MoE、4 条残差流、2/3-gram 查表规则等）；
- **GGUF** 是面向 `llama.cpp` 等推理引擎的封装格式，`Q4_K_M` / `Q8_0` 代表权重的量化精度，它改变的是磁盘体积、显存/内存占用、吞吐速度与数值精度，并不会把模型变成另一种架构。

不过在实际落地上，不同版本转换出的 GGUF 文件和推理引擎，对 Vision Encoder、MTP、N-gram 大表卸载（CPU Offload）等特性的支持进度可能不同，部署前仍需核对对应仓库说明与引擎版本。

---

## 8. 串联全貌：一个 Token 的完整前向数据流

把前面拆解的所有模块重新放回同一张全景图，Qwen4-35B-A3B 的一次前向计算就非常清晰了：

```text
                      输入文本
                         │
                         ▼
               Tokenizer → Token IDs
                         │
                         ▼
            普通 Token Embedding（2048 维）
                         │
                         ▼
               扩展为 4 条残差流（4 × 2048）
                         │
          ┌──────────────┴──────────────┐
          │                             │
          ▼                             ▼
  N-gram / PLE（第 2 层注入）      40 层混合解码器主干
  8 路 Bigram + 8 路 Trigram            │
  门控融合 + 短卷积                     ├── 每 4 层为一个 Block（重复 10 次）：
          │                             │     3 × (Gated DeltaNet → MoE)
          │                             │     1 × (Qwen Sparse Attention → MoE)
          │                             │
          └─────────► 注入残差流 ◄──────┤
                                        │   每个 Attention / MoE 外围均执行：
                                        │   Read(4→1) → Compute → Write(1→4)
                                        │
                                        ▼
                            最终 Read：融合四条流（2048 维）
                                        │
                                        ▼
                                     LM Head
                                        │
                                        ▼
                                  预测下一个 Token
                         （推理时可配合 MTP 做多 Token 草稿加速）
```

归根结底，Qwen4-35B-A3B 并不是简单地“把 Transformer 放大再套个 MoE”，而是在计算、存储与表达能力之间做了一整套精细分工：

- 用 **N-gram 多头哈希** 承接高频局部静态记忆；
- 用 **Gated DeltaNet + QSA** 的 3:1 混合层兼顾百万上下文的低缓存开销与精准回查；
- 用 **256 选 8 MoE** 把 35B 总容量压缩到 3B 激活算力；
- 用 **4 流 Hyper-Connections** 在不扩大子层计算宽度的前提下拓宽残差信息通道；
- 再用 **MTP** 为自回归解码补上吞吐加速。

把这些模块放回 Token 的完整数据流中，每一项设计解决的瓶颈和彼此之间的配合就一目了然了。

---

## 参考资料

1. [Qwen4-35B-A3B 官方模型卡（Hugging Face）](https://huggingface.co/Qwen/Qwen4-35B-A3B)
2. [Qwen4 官方 GitHub 仓库](https://github.com/QwenLM/Qwen4)
3. [Hugging Face 博客：Welcome Qwen 4](https://huggingface.co/blog/qwen4)
4. [NVIDIA NeMo：Qwen4-35B-A3B 架构与实现说明](https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/qwen/Qwen4-35B-A3B)
5. [vLLM：Qwen4-35B-A3B 架构说明](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-12-04-qwen4-35b-a3b.md)
6. [GGUF 模型仓库：Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)
