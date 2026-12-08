---
layout: post
title: "深入理解大模型 Engram：N-gram 记忆检索、Hash、Gate 与推理融合"
date: 2026-12-08 23:55:00 +0800
categories: [大模型, 模型架构]
tags: [LLM, Engram, N-gram, DeepSeek, MoE, GPU推理]
---

# 深入理解大模型 Engram

> 本文根据论文 *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models* 整理，重点解释 Engram 的 N-gram 构造、哈希检索、Embedding 拼接、上下文门控、残差融合，以及训练和推理时配置的一致性。

- 论文：<https://arxiv.org/abs/2601.07372>
- 官方代码：<https://github.com/deepseek-ai/Engram>

## 1. Engram 要解决什么问题？

Transformer 擅长通过 Attention 和 FFN/MoE 处理动态上下文与复杂推理，但一些语言模式是局部、稳定且重复的，例如实体名称、固定短语和常见搭配。

传统 Transformer 需要通过多层计算逐步识别这些模式。Engram 引入一种**条件记忆（Conditional Memory）**：用局部 Token 序列作为地址，从大规模可训练 Embedding Table 中直接读取记忆向量，再根据当前 Hidden State 判断这些记忆是否适合当前上下文。

可以把两种稀疏方式区分为：

| 机制 | 稀疏对象 | 核心操作 |
|---|---|---|
| MoE | 神经网络计算参数 | Router 选择 Expert 并执行计算 |
| Engram | 记忆参数 | N-gram Hash 后查表读取 Embedding |

Engram 不是 RAG，也不是 KV Cache。它是模型内部经过训练的、可寻址的记忆模块。

## 2. N-gram 是什么？

N-gram 指连续 N 个 Token 构成的序列。假设 Tokenizer 把一句话切成：

```text
I / love / machine / learning
```

在当前位置 `learning`，可以构造 suffix N-gram：

| 阶数 | 以当前位置结尾的 N-gram |
|---|---|
| 2-gram | machine learning |
| 3-gram | love machine learning |
| 4-gram | I love machine learning |

这里的 suffix 表示 N-gram 以当前位置 Token 结尾，只使用当前位置及其之前的 Token，不读取未来 Token。

### 2.1 为什么所有 N-gram 不能直接建立完整 Embedding 表？

假设词表大小为 (V)，长度为 N 的有序 Token 序列理论上有：

[
V^N
]

种组合。若 (V=100,000=10^5)：

| 阶数 | 理论组合数 |
|---|---:|
| 2-gram | (10^{10}) |
| 3-gram | (10^{15}) |
| 4-gram | (10^{20}) |

这是组合空间上界，不代表语料里真的出现了这么多种 N-gram。即使只存其中很小一部分，直接为每种组合分配独立向量也难以扩展。

因此 Engram 不直接枚举所有 N-gram，而是使用确定性 Hash 把 N-gram 映射到固定容量的 Embedding Table。

## 3. Engram 的检索阶段

### 3.1 Tokenizer Compression

不同 Token ID 可能对应规范化后相同或等价的文本形式。Engram 先通过映射函数把原始 Token ID 映射到规范 ID：

[
x'_t=mathcal{P}(x_t)
]

论文提到规范化会考虑 NFKC、大小写等文本等价规则。这样可以减少重复的检索空间，提高有效词表密度。

### 3.2 Multi-Head Hashing

对当前位置 t 和 N-gram 阶数 n，构造：

[
g_{t,n}=(x'_{t-n+1},ldots,x'_t)
]

每个 N-gram 阶数使用 K 个不同的 Hash Head。第 k 个 Head 计算索引：

[
z_{t,n,k}=arphi_{n,k}(g_{t,n})
]

再从对应 Embedding Table 读取：

[
e_{t,n,k}=E_{n,k}[z_{t,n,k}]
]

其中：

- (arphi_{n,k})：确定性的 Hash 函数；
- (E_{n,k})：该阶数、该 Head 对应的可训练 Embedding Table；
- (K)：每个 N-gram 阶数使用的 Hash Head 数量。

**Hash 负责寻址，Embedding 向量本身通过训练学习。** 不同 N-gram 可能映射到同一行，这就是 Hash Collision。多个独立 Hash Head 可以降低单一冲突造成的信息损失。

### 3.3 多阶 N-gram 是拼接，不是直接相加

所有检索到的向量会沿特征维度拼接：

[
e_t=
mathop{Vert}_{n=2}^{N}
mathop{Vert}_{k=1}^{K}e_{t,n,k}
]

这里的 (Vert) 表示 Concatenation（拼接），不是逐元素 Addition（相加）。

例如，若最大阶数 (N=3)，就使用 2-gram 和 3-gram 两个阶数；若每阶有 K=8 个 Hash Head，那么每个位置会读取 (2	imes8=16) 个 Embedding 行，再把这些向量拼接起来。

注意：论文公式中的 N-gram 检索从 n=2 开始，并不是默认包含 1-gram。

## 4. Context-aware Gating：让上下文决定是否使用记忆

Hash 检索得到的是静态记忆，它本身并不知道当前上下文。例如同一个词串可能有歧义，也可能因 Hash Collision 读到不完全相关的向量。

Engram 使用当前层 Hidden State 作为动态 Query，并从检索向量生成 Key 和 Value：

[
k_t=W_K e_t,qquad v_t=W_V e_t
]

然后计算标量 Gate：

[
alpha_t=
sigmaleft(
rac{
operatorname{RMSNorm}(h_t)^	op
operatorname{RMSNorm}(k_t)
}{
sqrt d
}
ight)
]

其中：

- (h_t)：当前 Engram 插入位置的 Hidden State；
- (k_t)：记忆向量经过 Key Projection 后的结果；
- (v_t)：记忆向量经过 Value Projection 后的结果；
- (sigma)：Sigmoid，令 Gate 位于 (0,1)。

门控后的记忆为：

[
	ilde v_t=alpha_t v_t
]

可以直观理解为：当前上下文与记忆匹配程度较高时，Gate 倾向于保留更多记忆；匹配程度较低时，Gate 会抑制这部分记忆。它不是重新执行一次完整 Attention，而是一个由 Hidden State 和记忆 Key 相似度控制的标量门控。

## 5. Depthwise Causal Conv1D 与残差融合

门控后的序列记忆向量还会经过轻量级因果深度卷积：

[
Y=
operatorname{SiLU}left(
operatorname{Conv1D}(
operatorname{RMSNorm}(	ilde V)
)
ight)+	ilde V
]

论文给出的卷积设置包括 kernel size = 4，dilation 取最大 N-gram 阶数。Causal 表示当前位置不会访问未来 Token。

最后，Engram 输出通过残差方式注入对应层的 Hidden State：

[
H^{(ell)}leftarrow H^{(ell)}+Y
]

因此完整流程是：

```text
Suffix N-grams
     |
     v
Tokenizer Compression
     |
     v
Multi-Head Hashing
     |
     v
Embedding Lookup
     |
     v
Concatenation (不是直接相加)
     |
     v
Key / Value Projection
     |
     +--------------------- Hidden State
     |                            |
     v                            v
   Value                     Context Gate
     |                            |
     +---------- Gating -----------+
                  |
                  v
          Depthwise Causal Conv1D
                  |
                  v
          Residual Addition
                  |
                  v
        Transformer 后续计算
```

## 6. 是不是每个 Token、每一层都会执行 Engram？

需要区分 Token 位置和 Transformer 层：

- 在一个启用了 Engram 的模块中，会针对序列位置构造对应的 suffix N-gram 并检索记忆。
- Engram 模块只插入模型指定的层，不是每个 Transformer 层都必须执行。
- 论文的 Engram-27B 配置把模块放在第 2 层和第 15 层（论文配置表述的层编号），不是每一层都重复插入。

因此不能把“每个 Token 位置需要若干次 Lookup”误解为“每一层都必然重复同样的 Lookup”。

## 7. N-gram 最大阶数 N：训练和推理必须一致吗？

通常必须一致。最大 N-gram 阶数是模型架构/配置的一部分，会影响：

1. 检索哪些 N-gram 阶数；
2. 拼接后的记忆向量维度；
3. Key/Value Projection 的输入维度；
4. 对应 Hash Table 的组织和参数映射。

例如训练配置最大阶数 N=3，检索阶数为 2 和 3：

[
e_t=e_{t,2,1}VertcdotsVert e_{t,2,K}
Vert e_{t,3,1}VertcdotsVert e_{t,3,K}
]

推理时若擅自改为 N=2，就会少掉 3-gram 分支，输入维度和训练时不一致，通常无法直接使用原来的投影参数，或会造成模型输入分布偏移。

**所以，正常部署应保持训练时的 N、Hash Head 数量、Hash 规则、表结构和投影维度一致。** 若要修改这些结构，通常需要调整模型参数并重新训练或进行专门适配，不能把它当作普通推理参数随意切换。

但这不意味着每个位置都一定能构造出完整长度的 N-gram：在序列开头，历史 Token 不足时，可用的 suffix N-gram 会受已有上下文长度限制。

## 8. 重要勘误：论文配置不是“4 阶、4 个 Head”

为了避免把前面讨论时的示例误当成论文真实配置，特别说明：

- 之前用 1/2/3/4-gram、每阶 4 个 Hash Head，是为了说明概念的假设示例，不应当作 Engram-27B 的实际配置。
- 论文报告的 Engram-27B 配置为最大 N-gram size = 3、Hash Head 数量 = 8、维度 = 1280。
- 其检索公式从 n=2 到 N，因此 N=3 对应 2-gram 和 3-gram 两个阶数。
- 论文还将 Engram 模块放在指定层，而不是所有 Transformer 层。

以上信息可在论文架构章节和实验配置中核对。

## 9. Engram 与 MoE、RAG、KV Cache 的区别

| 机制 | 保存/选择的内容 | 主要用途 |
|---|---|---|
| Engram | 训练得到的 N-gram Embedding | 局部静态模式和记忆检索 |
| MoE | 多个 Expert 参数 | 条件计算、动态特征变换 |
| RAG | 外部文档或知识库 | 检索外部、可更新的知识 |
| KV Cache | 历史 Token 的 Attention Key/Value | 避免自回归生成时重复计算历史状态 |

Engram 的价值不在于替代 Attention 或 MoE，而是把一部分适合查表的局部模式从动态神经网络计算中分离出来，让模型把更多计算资源用于上下文整合和复杂推理。

## 10. 从 GPU 推理优化角度看

Engram 的主要系统特点是：Hash 地址仅依赖输入 Token 序列，因此可以在对应 Hidden State 完成之前预测要访问的记忆地址。

这带来两个阶段：

**可提前执行的阶段**

- Tokenizer Compression；
- N-gram 构造；
- Hash 计算；
- Embedding 预取和数据搬运。

**依赖 Hidden State 的阶段**

- Key/Value Projection（具体实现可结合数据依赖安排）；
- Context-aware Gate；
- Causal Conv；
- Residual Fusion。

这使 Engram 可以尝试把 Host Memory 访问、PCIe 传输与前面 Transformer Block 的计算重叠。实际能隐藏多少延迟，取决于模块放置位置、缓存命中率、内存带宽、批量大小和调度实现。

GPU Kernel 可能的优化方向：

- Hash 与 Gather 融合，减少 Kernel Launch；
- 多 Hash Head 并行访存；
- 热点 Embedding 缓存；
- 优化随机访存和 Memory Coalescing；
- Lookup 与 Projection 融合；
- Host 到 GPU 的异步 Prefetch；
- 计算与通信流水线重叠。

Engram 不是纯粹的 GEMM 负载。Embedding Lookup 常受随机访存和数据搬运影响，因此优化时需要同时考虑带宽、延迟、缓存和并行度。

## 11. 核心结论

1. **N-gram 是检索地址的来源**：当前位置及其历史 Token 组成 suffix N-gram。
2. **Hash 负责定位，Embedding 是可训练参数**：Hash 函数本身不是记忆内容。
3. **多阶、多 Head 的检索结果先拼接**：不是把各阶 Embedding 直接逐元素相加。
4. **Gate 根据当前 Hidden State 调节记忆贡献**：静态记忆因此能够适应动态上下文。
5. **Engram 只插入指定层**：不是每个 Transformer 层都执行。
6. **训练和推理的结构配置要一致**：最大 N、Hash Head、表结构和投影维度不能随意改变。

## 参考资料

1. Xin Cheng et al., *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models*, arXiv:2601.07372. <https://arxiv.org/abs/2601.07372>
2. DeepSeek 官方实现：<https://github.com/deepseek-ai/Engram>
3. 论文重点位置：Section 2（Architecture）、Section 2.5（System Efficiency）、Section 4（Large Scale Pre-training）及附录配置表。
