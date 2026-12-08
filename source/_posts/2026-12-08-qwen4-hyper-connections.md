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



# 从输入到输出，Step by Step 拆解 Qwen4-35B-A3B

最近我围绕 Qwen4-35B-A3B 连续研究了几个问题：

- Qwen4 为什么同时使用线性注意力和稀疏注意力？
- Engram / N-gram Embedding 到底是什么？每个 Token 会查几次表？
- N-gram 里的 N 是什么？训练时确定后，推理时能不能修改？
- MoE 的 35B-A3B 是什么意思？
- Gated Residual / Hyper-Connections 是 FFN 吗？每一层都有吗？
- 四条残差流是不是把初始 Embedding 复制成四份？它们后来又是如何分化的？

这些问题看起来分散，其实都指向同一件事：**一个 Token 进入 Qwen4 之后，模型究竟如何读取信息、计算信息，并把信息传递到后续层？**

这篇文章按照一次前向计算的顺序，把这些概念串起来。重点不是罗列名词，而是一步一步理解数据流。

<!-- more -->

> 说明：本文以 Qwen4-35B-A3B 的公开模型卡和架构资料为依据。为了方便理解，部分公式采用抽象表示；这些公式不应被误认为官方代码中的逐项精确实现。涉及门控内部细节时，会明确区分已知配置与概念示意。

---

## 0. 先建立整体印象：Qwen4 到底由什么组成？

Qwen4-35B-A3B 是一个多模态 MoE 模型。它的文本解码器不是传统的“每层都使用标准全注意力”的结构，而是把多种机制组合在一起：

1. **Gated DeltaNet**：线性注意力 / 状态式记忆机制。
2. **Qwen Sparse Attention（QSA）**：从长上下文中挑选一部分重要位置，再进行注意力计算。
3. **MoE**：每个 Token 只激活部分专家，而不是运行所有专家。
4. **N-gram Embedding（也可从 PLE，即 Per-Layer Embedding 的角度理解）**：通过哈希查表，补充局部 Token 组合信息。
5. **Gated Residual / Hyper-Connections**：维护四条残差流，并通过门控进行读取和写回。
6. **MTP（Multi-Token Prediction）**：辅助模型在推理时进行多 Token 草稿预测。
7. **Vision Encoder**：负责把图像等视觉输入转换成文本模型能够处理的视觉特征。

### 关键配置一览

| 项目 | Qwen4-35B-A3B 公开配置 |
| --- | --- |
| 主模型参数量 | 约 35B |
| 每 Token 激活的主模型参数 | 约 3B |
| 额外 N-gram Embedding | 约 20B |
| MTP 模块 | 约 2B |
| 文本解码器层数 | 40 |
| Hidden Dimension | 2048 |
| 原生上下文长度 | 1,048,576 Tokens |
| MoE 专家 | 256 个路由专家 |
| 每 Token 激活专家 | 8 个路由专家 + 1 个共享专家 |
| Hyper-Connections | 4 条残差流 |
| Hyper-Connections Bottleneck Rank | 256 |

这里的 35B、3B、20B 和 2B 不能简单相加后理解为每个 Token 都会执行这么多参数。尤其是 MoE 和 N-gram Embedding，它们的参数访问方式与普通稠密网络不同。

---

## 1. Step 1：输入文本先变成 Token

假设输入一句话：

```text
大模型是如何工作的？
```

Tokenizer 会把文本切分成 Token，并将每个 Token 映射为一个整数 ID：

```text
文本
  │
  ▼
Tokenizer
  │
  ▼
[token_id_1, token_id_2, ..., token_id_n]
```

每个 Token ID 都可以从词表 Embedding 矩阵中查到一个向量。

Qwen4-35B-A3B 的 Hidden Dimension 是 2048，词表采用 padded size 248,320。因此，普通 Token Embedding 可以抽象为：

```text
Embedding[token_id] → 2048 维向量
```

对于长度为 L 的文本，初始隐藏状态可以看作：

```text
H ∈ R^(L × 2048)
```

也就是说，每个 Token 对应一个 2048 维向量。

到这里，我们只得到了 Token 自身的初始表示。接下来，模型还需要理解 Token 之间的关系、局部组合以及长距离上下文。

---

## 2. Step 2：先理解 N-gram / Engram——让模型快速读取局部组合信息

这是我们之前花了不少时间讨论的部分。

### 2.1 什么是 N-gram？

N-gram 可以理解为连续 N 个 Token 组成的片段。

例如，假设 Token 序列是：

```text
我 / 喜欢 / 学习 / 大模型
```

那么：

- Unigram（1-gram）：我、喜欢、学习、大模型
- Bigram（2-gram）：我喜欢、喜欢学习、学习大模型
- Trigram（3-gram）：我喜欢学习、喜欢学习大模型

因此，**N 表示组合中连续 Token 的数量，也就是 N-gram 的阶数**。

它不是隐藏层维度，也不是 Attention Head 的数量。

### 2.2 为什么要引入 N-gram Embedding？

Transformer 可以通过注意力机制学习 Token 之间的关系，但模型也可能需要反复学习一些常见的局部组合。

例如：

- 某些固定短语；
- 常见词组；
- 代码中的常见符号组合；
- 高频的局部 Token 模式。

N-gram Embedding 提供了一条额外的信息通道：把连续 Token 的组合映射到一个哈希索引，再从 Embedding 表中直接查出向量。

可以把它理解成：

```text
连续 Token
    │
    ▼
N-gram 组合
    │
    ▼
Hash 哈希
    │
    ▼
查找 Embedding Table
    │
    ▼
局部组合向量
```

它不是让模型完全不用 Attention，而是为模型补充一种读取局部模式的方式。

### 2.3 Qwen4 中的 N 到底是多少？

Qwen4-35B-A3B 的公开架构资料明确给出了两种组合：

- Bigram：2-gram；
- Trigram：3-gram。

更具体地说，每个 Token 会进行：

- 8 次 Bigram 哈希查表；
- 8 次 Trigram 哈希查表。

所以每个 Token 总共读取 **16 个 N-gram Embedding 条目**。

注意：这里的 8 是哈希表 / 哈希函数相关的查表数量，不是 N。N 仍然表示 2 或 3。

**为什么只选 2-gram 和 3-gram，而不是 1-gram 或 4-gram？**

- **不需要 1-gram**：1-gram 就是单个 Token 自身，入口处的普通 Token Embedding 已经做过精确的一对一查表，没必要重复。
- **2-gram / 3-gram 性价比最高**：BPE 分词后，大量中文多字词、专有名词、固定短语和代码惯用法恰好落在 2～3 个连续 Token 内，出现频率高，表项在训练中能被充分更新。
- **不继续做 4-gram / 5-gram**：组合空间随词表大小 V（约 25 万）呈指数爆炸（4-gram 理论空间高达 V^4 ≈ 3.9 × 10^21），绝大多数高阶组合极其稀疏、泛化收益递减，且会挤占有限的表容量与查表带宽；更长距离的语义组合更适合交给短卷积和后面的注意力层动态处理。

**为什么每类 N-gram 要做 8 次哈希查表？这里的 8 是“8 个 Head”吗？**

- **是的，但它指的是 8 个“哈希头（Hash Head）”，不是 Attention 里的注意力头。** 这里借用 multi-head（多头哈希，Multi-head Hashing）表示把一次大查表拆成 8 路并行的独立查找：对同一个 Bigram（或 Trigram），用 8 个相互独立的哈希函数（h_1 ~ h_8）分别查询 8 张独立的子表，各取出一段较短的子向量后再拼接组合，与注意力层的 Attention Head 没有绑定关系。
- **核心目的：缓解哈希冲突（Hash Collision）。** 哪怕只是 2-gram，理论组合数也有 250,000 × 250,000 ≈ 625 亿种，远大于实际 Embedding 表行数，哈希取模必然发生冲突。如果只查 1 次，两个无关短语撞到同一行就会互相污染；改成 8 路独立哈希（类似布隆过滤器思路）后，两个无关短语在 8 张表里同时撞车的概率几乎为零，从而用可控的总表规模压低冲突噪声。
- **为什么刚好选 8**：是冲突率、子向量维度与访存开销之间的工程折中（2 的幂次，并行 gather 友好）。头数太少（如 1～2）冲突压不下来；头数太多（如 32）随机访存次数翻倍且单段维度过窄，延迟不划算。

### 2.4 每个 Token 都要查 Embedding 吗？

对于进入该 N-gram 模块处理的 Token，模型会根据当前 Token 及其前面的 Token 构造 Bigram、Trigram 哈希索引，再查表获取对应向量。

例如当前 Token 是 (t_i)，可以抽象地理解为：

```text
Bigram:  (t_(i-1), t_i)
Trigram: (t_(i-2), t_(i-1), t_i)
```

Qwen4 使用多组哈希映射，因此不是只查一条 Bigram 和一条 Trigram，而是分别通过多组哈希索引读取多个向量。

### 2.5 16 个向量查出来后，是直接相加吗？

不能简单理解成“16 个向量无条件相加”。

公开架构介绍说明，这些查表得到的向量会被组合，并通过门控方式注入残差流；此外还会使用短卷积混合附近的模式。

可以用下面的概念流程理解：

```text
8 个 Bigram Embedding ──┐
                        ├──► 组合 / 融合
8 个 Trigram Embedding ─┘
                              │
                              ▼
                         门控与变换
                              │
                              ▼
                         短卷积混合
                              │
                              ▼
                         注入残差流
```

这意味着 N-gram 查表不是独立完成任务，而是把局部组合信息提供给主干网络。

### 2.6 N 是不是训练时确定，推理时不能改？

这个问题非常关键。

**是的，N-gram 的阶数属于模型结构和参数定义的一部分。**

假设一个模型训练时建立了 Bigram 和 Trigram 两类查表参数，那么：

- 训练时，模型学习的是对应 Bigram / Trigram 哈希空间中的 Embedding；
- 推理时，也必须按照同样的规则构造 Bigram / Trigram 索引；
- 不能随意把它改成 4-gram，并期待原来的模型自动具备 4-gram 的参数。

为什么？

因为训练得到的 Embedding 表，是针对特定的哈希规则和索引空间学习出来的。推理时改变 N，就相当于改变了查表规则，查到的行不再对应训练时学到的语义。

可以记住：

> N-gram 的 N 不是推理时随手调整的超参数。模型训练时使用什么阶数，推理时就必须遵循相同的结构和查表规则。

### 2.7 N-gram 在 Qwen4 的哪一层使用？

公开资料指出，Qwen4 在 **第 2 个解码器层**引入这一层级的 N-gram Embedding（PLE）。

它不是每一层都重新做一遍完整的 N-gram 查表。查出的局部信息在指定位置经过组合、门控和卷积后注入模型的残差流，后续层便可以继续处理这部分信息。

### 2.8 N-gram 和普通 Token Embedding 有什么区别？

| 对比 | 普通 Token Embedding | N-gram Embedding |
| --- | --- | --- |
| 输入 | 单个 Token ID | 连续 Token 组合的哈希索引 |
| 表示内容 | Token 自身 | 局部 Token 组合模式 |
| 查表方式 | 根据 Token ID 查表 | 根据 N-gram 哈希查表 |
| Qwen4 中的使用 | 输入阶段 | 第 2 个解码器层引入 |
| 作用 | 提供基础 Token 表示 | 补充局部组合信息 |

可以把普通 Token Embedding 理解为“这个 Token 是什么”，而 N-gram Embedding 更像是“这个 Token 与附近 Token 组合起来是什么模式”。

---

## 3. Step 3：进入 40 层混合式解码器

完成输入表示后，Token 进入文本解码器。

Qwen4 的 40 层并不是 40 层完全相同的标准 Transformer Attention，而是按照下面的模式重复 10 次：

```text
3 × (Gated DeltaNet → MoE)
1 × (Qwen Sparse Attention → MoE)
```

也就是：

- 30 个 Gated DeltaNet 层；
- 10 个 Qwen Sparse Attention 层；
- 每个层后面都接 MoE。

整体可以画成：

```text
Block 1:
  Gated DeltaNet → MoE
  Gated DeltaNet → MoE
  Gated DeltaNet → MoE
  Qwen Sparse Attention → MoE

Block 2:
  Gated DeltaNet → MoE
  Gated DeltaNet → MoE
  Gated DeltaNet → MoE
  Qwen Sparse Attention → MoE

...

Block 10:
  Gated DeltaNet → MoE
  Gated DeltaNet → MoE
  Gated DeltaNet → MoE
  Qwen Sparse Attention → MoE
```

为什么要这样设计？

因为长上下文模型面临一个现实问题：如果每一层都对所有历史 Token 做完整注意力计算，计算量和 KV Cache 都会很大。

Qwen4 采用混合结构，让不同类型的层承担不同任务：

- Gated DeltaNet：以固定大小的状态持续更新上下文信息；
- QSA：在需要显式访问历史 Token 时，从长上下文中挑选相关位置做注意力。

---

## 4. Step 4：Gated DeltaNet——用固定大小的状态记忆上下文

先看 Gated DeltaNet。

标准全注意力需要保存历史 Token 的 Key 和 Value，以便后续 Token 查询。上下文越长，KV Cache 通常也越大。

Gated DeltaNet 属于线性注意力 / 状态式记忆路线。它不是让每个新 Token 都必须和全部历史 Token 进行标准全注意力计算，而是通过递归更新一个固定结构的状态。

可以用简化流程表示：

```text
当前 Token
    │
    ▼
生成 Query / Key / Value 等信息
    │
    ▼
读取已有状态
    │
    ▼
根据门控与更新规则修改状态
    │
    ▼
得到新的状态与当前输出
```

抽象地写：

```text
S_t = Update(S_(t-1), x_t)
y_t = Read(S_t, x_t)
```

其中：

- (S_{t-1})：上一个 Token 处理后的状态；
- (x_t)：当前 Token 的表示；
- (S_t)：更新后的状态；
- (y_t)：当前 Token 得到的输出。

这不是 Gated DeltaNet 的完整数学定义，只是为了说明它具有“读取状态、更新状态”的递归特征。

### 为什么它适合长上下文？

因为它不需要像标准全注意力那样为每个历史 Token 都保留完整的 K/V 条目。它把历史信息压缩进固定大小的状态中，因而可以显著降低长序列场景下的缓存压力。

但状态压缩也意味着：它和全注意力访问历史信息的方式并不相同。某些任务可能仍然需要显式访问具体历史 Token，这就引出了 QSA。

---

## 5. Step 5：Qwen Sparse Attention（QSA）——从长上下文中挑选值得看的位置

Qwen4 并没有完全放弃标准注意力，而是设计了 Qwen Sparse Attention（QSA）。

它的关键思路是：

> 不必让当前 Token 对整个历史序列中的每一个 Token 都做完整注意力计算，可以先筛选出更值得关注的历史区域，再对这些区域中的 Token 做注意力。

### 5.1 先把历史 Token 分组

QSA 的索引器会把 Token 按每组 4 个进行组织，并计算用于筛选的索引信息。

```text
Token 序列：
[t1, t2, t3, t4] [t5, t6, t7, t8] [t9, t10, t11, t12] ...
       Group 1          Group 2             Group 3
```

### 5.2 Indexer 负责挑选相关分组

当前 Query 会通过一个较轻量的 Indexer 对历史分组进行打分，然后挑选相关分组。

Qwen4 的公开配置中，预算为：

- 最多选择 512 个分组；
- 每组 4 个 Token；
- 因而最多对应约 2,048 个被选中的历史 Token；
- 还会处理当前序列末尾尚未凑满一组的因果尾部 Token。

所以它不是只保留 512 个 Token，而是最多选择 512 组，每组 4 个 Token。

### 5.3 对选中的 Token 做真正的注意力

```text
长上下文
   │
   ▼
按 4 个 Token 分组
   │
   ▼
Indexer 计算相关性
   │
   ▼
选择最多 512 组
   │
   ▼
取出这些组中的 Token
   │
   ▼
对选中的 Token 做注意力计算
   │
   ▼
得到当前 Token 的注意力输出
```

QSA 的主注意力配置包括 16 个 Query Heads 和 2 个 Key/Value Heads。

### 5.4 Gated DeltaNet 和 QSA 的分工

| 对比 | Gated DeltaNet | Qwen Sparse Attention |
| --- | --- | --- |
| 核心思路 | 递归更新固定大小状态 | 选择历史 Token 后做注意力 |
| 历史信息访问 | 通过压缩状态 | 显式访问选中的 Token |
| 主要优势 | 状态缓存开销较低 | 保留对具体历史位置的访问能力 |
| 在 Qwen4 中 | 每 4 层中的前 3 层 | 每 4 层中的第 4 层 |

两者并不是谁取代谁，而是互相补充。

这也是 Qwen4 能够支持原生 1M Token 上下文的重要架构思路之一。

---

## 6. Step 6：MoE——每个 Token 不需要运行全部专家

在每个注意力模块之后，Qwen4 都会经过一个 MoE 模块。

MoE 全称 Mixture of Experts，即专家混合模型。

传统稠密 FFN 可以理解为：每个 Token 都经过同一套前馈网络。

MoE 则把 FFN 部分拆成多个专家网络，并使用 Router 为当前 Token 选择一部分专家。

### 6.1 Qwen4 有多少专家？

Qwen4-35B-A3B 的配置为：

- 256 个 Routed Experts；
- 每个 Token 选择 8 个 Routed Experts；
- 另外还有 1 个 Shared Expert。

因此，一个 Token 不需要执行全部 256 个路由专家，而是执行被选中的 8 个路由专家以及共享专家。

### 6.2 MoE 的数据流

```text
当前 Token 隐藏状态
       │
       ▼
     Router
       │
       ▼
选择 Top-8 Routed Experts
       │
       ├────► Expert 1
       ├────► Expert 2
       ├────► ...
       ├────► Expert 8
       │
       └────► Shared Expert
                    │
                    ▼
             专家输出加权融合
                    │
                    ▼
                MoE 输出
```

可以抽象为：

```text
Y = Σ router_weight_i × Expert_i(H) + SharedExpert(H)
```

这里是概念示意，具体融合细节以模型实现为准。

### 6.3 35B-A3B 是什么意思？

- 35B：主模型的参数规模约为 350 亿；
- A3B：每个 Token 前向计算时，主模型中大约激活 30 亿参数。

这就是 MoE 的重要特点：模型可以拥有很多专家参数，但单个 Token 只调用其中一部分。

需要注意，Qwen4 还有额外的 N-gram Embedding 和 MTP 参数。模型卡将它们单独列出，因此不能把“35B 主模型参数”和“每 Token 激活参数”混为一谈。

---

## 7. Step 7：Hyper-Connections——四条残差流究竟是什么？

这是我们讨论最多的部分。

先看传统 Transformer 的残差连接。

### 7.1 传统残差连接只有一条主干流

普通子层可以抽象为：

```text
H' = H + F(H)
```

其中：

- H：进入子层的隐藏状态；
- F(H)：Attention 或 FFN 等子层计算结果；
- H'：残差相加后的新状态。

它的特点是：子层从一条残差流读取信息，再把结果加回同一条流。

### 7.2 Qwen4 把一条流扩展成四条流

Qwen4 的 Gated Residual / Hyper-Connections 使用 4 条分支，每条分支的宽度仍然是 2048。

假设一个 Token 的初始表示是：

```text
H₀ ∈ R^2048
```

可以先把初始化理解为逻辑复制 4 份：

```text
X₀(1) = H₀
X₀(2) = H₀
X₀(3) = H₀
X₀(4) = H₀
```

整体状态形状可以写成：

```text
X₀ ∈ R^(4 × 2048)
```

所以我们之前问的“是不是复制成 4 份，再进入 4 个流”，答案是：

**从逻辑数据流角度，可以这样理解：初始表示扩展为四条数值相同的流。** 但不必推断底层实现一定进行了四次独立的物理内存复制。

### 7.3 四条流是不是四个独立模型？

不是。

它们不是四套独立的 Transformer，也不是四份独立的 Attention 和 MoE。

四条流是同一个模型内部维护的四组隐藏状态。Attention 和 MoE 子层仍然处理融合后的标准宽度输入。

### 7.4 为什么初始相同，后面会变得不同？

这是关键。

如果四条流开始完全一样，为什么不会一直一样？

因为每次子层输出写回时，Hyper-Connections 会通过可学习门控，为不同流分配不同的写入强度。

用概念示意公式表示：

```text
X'ᵢ = Xᵢ + gᵢ ⊙ Y
```

其中：

- Xᵢ：第 i 条流原来的状态；
- Y：当前 Attention 或 MoE 的输出；
- gᵢ：写入第 i 条流的门控；
- ⊙：逐元素乘法。

如果不同流的门控值不同，那么它们吸收同一个子层输出的程度也不同。随着多层反复更新，四条流就会逐渐分化。

注意：这只是解释“为什么会分化”的简化公式，不是 Qwen4 内部门控网络的完整实现公式。

### 7.5 Read：先从四条流中读取信息

四条流并不是分别进入四套 Attention。

在子层计算之前，Hyper-Connections 会读取四条流，并将它们混合成一个标准宽度的输入。

```text
残差流 1 ───┐
残差流 2 ───┤
残差流 3 ───┼──► Read / 混合 ──► 2048 维输入
残差流 4 ───┘
```

可以抽象写成：

```text
H_in = Read(X₁, X₂, X₃, X₄)
```

这里的 H_in 仍然是 2048 维。

### 7.6 Compute：Attention 或 MoE 正常计算

融合后的输入进入当前子层：

```text
Y = F(H_in)
```

例如：

- 当前子层是 Gated DeltaNet；
- 或者当前子层是 Qwen Sparse Attention；
- 或者当前子层是 MoE。

四条流并不意味着这些模块都要执行四遍。

### 7.7 Write：把同一个输出分别写回四条流

子层输出 Y 产生后，Hyper-Connections 再根据门控将它写回四条流：

```text
                   子层输出 Y
                       │
                 Write / 门控
              ┌────────┼────────┐
              ▼        ▼        ▼
            更新流1  更新流2  更新流3  更新流4
```

可以抽象表示为：

```text
X'ᵢ = Xᵢ + Writeᵢ(X, Y)
```

所以整个过程就是：

```text
四条流
  │
  ▼
Read：读取、融合
  │
  ▼
单个 2048 维子层输入
  │
  ▼
Attention / MoE
  │
  ▼
得到一个子层输出
  │
  ▼
Write：按门控写回
  │
  ▼
更新后的四条流
```

### 7.8 每一层都有四条流吗？

是的。公开架构资料说明，四条 Hyper-Connection 流贯穿解码器，并围绕每一个 Attention 和 MoE 子层进行读取与写回。

因此，Qwen4 的一个解码器层中：

```text
Attention 子层：Read → Attention → Write
MoE 子层：      Read → MoE       → Write
```

这意味着一层中 Attention 和 MoE 都与四条残差流交互。

### 7.9 为什么不是把 Hidden Dimension 变成 8192？

这是另一个容易混淆的点。

| 对比 | 传统残差流 | 四流 Hyper-Connections |
| --- | --- | --- |
| 流数量 | 1 | 4 |
| 每条流宽度 | 2048 | 2048 |
| 状态总元素数 | 2048 | 4 × 2048 |
| 子层输入宽度 | 2048 | Read 后仍为 2048 |
| 子层输出写回 | 1 条流 | 4 条流 |

四条流合起来有 8192 个状态元素，但普通子层的输入宽度仍然是 2048。

所以：

> 四条流的总状态规模是 4 × 2048，不代表 Attention 的 Hidden Dimension 变成了 8192。

### 7.10 Hyper-Connections 是 FFN 吗？

不是。

| 机制 | 主要解决的问题 |
| --- | --- |
| Attention / Gated DeltaNet | 如何读取上下文信息 |
| FFN / MoE | 如何进行特征变换和计算 |
| Residual Connection | 如何保留并传递原始信息 |
| Hyper-Connections | 如何从多条残差流读取信息、并把子层输出写回多条流 |

MoE 主要决定“调用哪些计算专家”；Hyper-Connections 主要决定“信息如何在不同残差流之间读取和传递”。

### 7.11 最后四条流会一直保持分开吗？

不会一直以四条独立输出的形式交给语言模型头。

在输出阶段，模型会通过一个学习得到的最终 Read，将四条流融合为最终隐藏表示，再送入语言模型输出头。

因此，四条流是模型内部的信息状态结构，不是四个独立的预测头。

---

## 8. Step 8：把所有模块放到同一条数据流里

现在把前面学到的机制串起来。

对于一个 Token，模型的处理过程可以概括为：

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
扩展为 4 条残差流
   │
   ▼
进入 40 层混合式解码器
   │
   ├── 第 2 层：N-gram / PLE 提供局部组合信息
   │
   ├── 前 3 个子层：Gated DeltaNet → MoE
   │
   ├── 第 4 个子层：QSA → MoE
   │
   └── 上述四层模式重复 10 次
   │
   ▼
每个 Attention / MoE 子层外围：
Read 四条流 → 子层计算 → Write 回四条流
   │
   ▼
最终 Read：融合四条流
   │
   ▼
LM Head
   │
   ▼
预测下一个 Token
```

要注意，N-gram / PLE 是在指定层加入的一条辅助信息路径；Hyper-Connections 则贯穿解码器中的 Attention 和 MoE 子层。它们不是同一种机制。

---

## 9. Step 9：MTP——为什么模型还需要 Multi-Token Prediction？

MTP 是 Multi-Token Prediction，中文可以理解为多 Token 预测。

普通自回归生成通常是：

```text
预测 Token 1
   │
   ▼
把 Token 1 接回输入
   │
   ▼
预测 Token 2
   │
   ▼
把 Token 2 接回输入
   │
   ▼
预测 Token 3
```

也就是每次生成一个 Token，再继续下一步。

MTP 训练一个辅助预测模块，让模型具备预测后续多个 Token 的能力。在推理系统中，它可以配合验证机制，用于加速生成。

可以先把它理解成：

- 主模型负责可靠地进行预测和验证；
- 辅助预测模块尝试提前提出后续 Token；
- 如果草稿 Token 通过验证，就有机会减少逐 Token 解码的开销。

Qwen4-35B-A3B 的公开配置包含 1 层 MTP 模块。它属于辅助预测路径，不应误认为主干 40 层解码器中的普通一层。

---

## 10. Step 10：GGUF 是什么？它会改变模型架构吗？

我们最初研究的是 Hugging Face 上的 Qwen4-35B-A3B-GGUF 仓库。

这里需要区分两个概念：

- **模型架构**：模型由哪些层、模块、专家、残差流组成，以及它们如何连接；
- **模型文件格式 / 量化格式**：权重如何保存、以什么精度表示，以及推理引擎如何加载。

GGUF 是一种面向推理生态的模型文件格式，常用于 llama.cpp 等工具链。Q4_K_M、Q8_0 等名称代表不同的量化方案或量化精度配置。

量化通常会影响：

- 权重占用的磁盘空间；
- 加载后的内存 / 显存占用；
- 推理速度；
- 数值精度和模型效果。

但量化文件本身并不意味着模型的 40 层结构、MoE 专家数量、四条残差流或 N-gram 阶数就发生了变化。

可以记住：

> GGUF 主要回答“模型权重怎样存储和运行”；模型架构回答“模型内部怎样计算”。

此外，具体 GGUF 转换版本是否完整支持 Vision、MTP、N-gram 表等组件，需要检查对应仓库的文件说明和推理引擎版本，不能只看文件扩展名就默认所有功能都已支持。

---

## 11. 最后用 8 个问题检查自己是否真正理解了

### Q1：Qwen4 为什么叫 35B-A3B？

主模型参数规模约 35B，但每个 Token 只激活其中约 3B 参数。MoE 让模型拥有较多专家参数，同时避免每个 Token 都执行所有专家。

### Q2：N-gram 中的 N 是什么？

N 表示连续 Token 组合的长度。Qwen4 使用 Bigram（N=2）和 Trigram（N=3）。

### Q3：每个 Token 会读取多少个 N-gram Embedding？

公开资料给出的配置是 8 次 Bigram 查表 + 8 次 Trigram 查表，共 16 个条目。

### Q4：训练时使用 Bigram / Trigram，推理时能不能改成 4-gram？

不能随意修改。训练好的哈希规则和 Embedding 参数与原来的 N-gram 结构对应，推理时必须保持兼容。

### Q5：Gated DeltaNet 和 QSA 有什么区别？

Gated DeltaNet 通过递归更新固定大小的状态来处理上下文；QSA 则先选择相关历史 Token，再对选中的 Token 做注意力计算。

### Q6：MoE 有 256 个专家，是不是每个 Token 都执行 256 个？

不是。每个 Token 激活 8 个路由专家和 1 个共享专家。

### Q7：Hyper-Connections 的四条流是不是复制四份？

从逻辑上可以这么理解：初始四条流都来自同一个 2048 维表示。后续通过可学习的门控读写，四条流逐渐形成不同状态。

### Q8：四条流是不是把 Hidden Dimension 扩大到 8192？

不是。每条流仍是 2048 维，四条流合计有 4 × 2048 个状态元素；Read 后送入 Attention / MoE 的仍是标准宽度输入。

---

## 12. 总结：把 Qwen4 看成一个协同工作的系统

Qwen4 的设计不是简单地把某一种模块做得更大，而是把不同机制组合起来：

- **Token Embedding**：提供 Token 的基础表示；
- **N-gram / PLE**：补充局部 Token 组合信息；
- **Gated DeltaNet**：用固定大小状态处理上下文；
- **Qwen Sparse Attention**：从长上下文中挑选相关位置做注意力；
- **MoE**：根据 Token 内容选择部分专家计算；
- **Hyper-Connections**：维护四条残差流，学习如何读取和写回信息；
- **MTP**：辅助多 Token 草稿预测，加速生成；
- **Vision Encoder**：将视觉内容转换为模型可处理的特征。

如果只记住一张图，可以记住：

```text
                    输入 Token
                        │
                        ▼
                 Token Embedding
                        │
                        ▼
                  四条残差流
                        │
          ┌─────────────┴─────────────┐
          │                           │
          ▼                           ▼
     N-gram / PLE                解码器主干
     （第 2 层加入）                  │
          │                 3 × (Gated DeltaNet → MoE)
          │                 1 × (QSA → MoE)
          │                     重复 10 次
          │                           │
          └──────────► 信息融合 ◄─────┘
                                      │
                                      ▼
                           最终 Read：融合四条流
                                      │
                                      ▼
                                   LM Head
                                      │
                                      ▼
                                 下一个 Token

                  MTP：辅助后续 Token 草稿预测
```

最核心的理解是：

**Qwen4 不只是一个“使用 MoE 的 Transformer”。它把局部模式查表、状态式线性注意力、稀疏注意力、专家路由和多流残差连接组合成一个混合架构。**

当我们把这些模块放回 Token 的完整数据流中，就能理解它们各自解决什么问题，以及它们为什么要一起出现。

---

## 参考资料

1. [Qwen4-35B-A3B 官方模型卡（Hugging Face）](https://huggingface.co/Qwen/Qwen4-35B-A3B)
2. [Qwen4 官方 GitHub 仓库](https://github.com/QwenLM/Qwen4)
3. [Hugging Face 博客：Welcome Qwen 4](https://huggingface.co/blog/qwen4)
4. [NVIDIA NeMo：Qwen4-35B-A3B 架构与实现说明](https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/qwen/Qwen4-35B-A3B)
5. [vLLM：Qwen4-35B-A3B 架构说明](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-12-04-qwen4-35b-a3b.md)
6. [GGUF 模型仓库：Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)

> 说明：架构参数以公开模型卡为准；N-gram 查表流程、Gated DeltaNet 状态更新和 Hyper-Connections 的部分公式采用概念示意，目的是解释数据流，不等同于官方实现的全部算子细节。不同推理框架的算子实现、量化支持和缓存管理也可能不同。
