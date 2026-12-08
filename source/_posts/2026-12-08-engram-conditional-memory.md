---
title: "深入理解大模型 Engram：N-gram 记忆检索、多头哈希、上下文门控与 GPU 推理优化"
date: 2026-12-08 23:55:00
categories:
  - 大模型
  - 模型架构
tags:
  - LLM
  - Engram
  - N-gram
  - DeepSeek
  - MoE
  - GPU推理
---

Transformer 擅长通过 Attention 和 MoE 处理动态上下文与复杂推理，但语言里大量实体名、固定短语和代码搭配属于**局部、静态、高频重复**的模式，反复动用多层稠密计算去重建它们并不划算。

DeepSeek 提出的 **Engram**（*Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models*）引入了与 MoE 正交的第二条稀疏轴——**条件记忆（Conditional Memory）**：用局部 Suffix N-gram 做确定性多头哈希寻址，从大规模可训练 Embedding 表中直接查出静态记忆，再由当前层的 Hidden State 做上下文门控与因果卷积融合。本文拆解其核心数学公式、层间配置约束与 GPU 推理优化机会。

<!-- more -->

- 论文：[Conditional Memory via Scalable Lookup (arXiv:2601.07372)](https://arxiv.org/abs/2601.07372)
- 官方代码：[deepseek-ai/Engram](https://github.com/deepseek-ai/Engram)

---

## 1. 条件记忆的定位：Engram vs MoE / RAG / KV Cache

MoE 稀疏化的是**计算参数**（条件计算），而 Engram 稀疏化的是**记忆参数**（条件寻址查表）。它是端到端联合训练的模型内部模块，与常见的检索或缓存机制定位完全不同：

| 机制 | 存储 / 路由对象 | 核心操作 | 主要职责 |
| --- | --- | --- | --- |
| **Engram** | 可训练的 N-gram Embedding 表 | 确定性 Hash 查表 + 上下文门控 | 卸载局部静态模式与高频记忆 |
| **MoE** | 多个前馈 Expert 权重 | Router 选 Top-k Expert 执行计算 | 条件计算与动态特征变换 |
| **RAG** | 外部文档 / 向量知识库 | 外部语义检索后拼接进 Prompt | 注入外部、可实时更新的知识 |
| **KV Cache** | 当前序列历史 Token 的 K/V 状态 | 缓存并复用 Attention Key/Value | 避免自回归解码阶段重复计算历史 |

Engram 并不替代 Attention 或 MoE，而是把适合 $O(1)$ 查表的静态局部记忆剥离出去，让主干算力集中于跨位置上下文整合与复杂推理。

---

## 2. 寻址与检索：压缩、多头哈希与拼接

### 2.1 Suffix N-gram 与组合空间上界

在序列位置 $t$，Engram 只使用当前 Token 及其历史前缀构造因果 **Suffix N-gram**（以当前位置结尾，绝不读取未来 Token）。例如序列切分为 `I / love / machine / learning`，在当前位置 `learning` 处构造出的 Suffix N-gram 为：

| 阶数 | 以当前位置结尾的 Suffix N-gram |
| --- | --- |
| 2-gram | `machine learning` |
| 3-gram | `love machine learning` |
| 4-gram | `I love machine learning` |

若词表大小为 $V$，长度为 $N$ 的有序组合空间上界为 $V^N$。以 $V = 10^5$ 为例：

| 阶数 | 理论组合上界 $V^N$ |
| --- | ---: |
| 2-gram | $10^{10}$ |
| 3-gram | $10^{15}$ |
| 4-gram | $10^{20}$ |

哪怕语料中实际出现的只是极小比例，直接为每个 N-gram 分配独立 Embedding 行也完全不可扩展。因此 Engram 采用「词表压缩 + 确定性多头哈希」将组合空间映射到固定容量的可训练 Embedding 表中。

### 2.2 Tokenizer Compression

原始词表中往往存在大量语义等价的表面变体（例如 `"Apple"`、`"apple"`、带前导空格的 `" apple"` 或全角 `"ａｐｐｌｅ"` 在原始 Tokenizer 里可能对应不同 Token ID）。Engram 先通过确定性映射函数 $\mathcal{P}$ 将原始 Token ID 规范化为压缩 ID（论文采用 NFKC 规范化与大小写折叠等规则）：

$$
x'_t = \mathcal{P}(x_t)
$$

这一步直接合并了等价词元，压缩了有效词表规模，提升了 N-gram 哈希表的语义密度与命中率。

### 2.3 Multi-Head Hashing 与多阶拼接

对于当前位置 $t$ 和每个阶数 $n \in \{2, \dots, N\}$，先取出规范化后的 Suffix N-gram：

$$
g_{t,n} = (x'_{t-n+1}, \dots, x'_t)
$$

每一阶配备 $K$ 个相互独立的确定性哈希头（Hash Head）。第 $k$ 个头计算桶索引并查对应子表：

$$
z_{t,n,k} = \varphi_{n,k}(g_{t,n}), \qquad e_{t,n,k} = E_{n,k}[z_{t,n,k}]
$$

最后把所有阶数、所有哈希头查出的子向量沿特征维**拼接（Concatenation）**成完整的静态记忆向量 $e_t$（而不是逐元素相加）：

$$
e_t = \mathop{\Vert}_{n=2}^{N} \mathop{\Vert}_{k=1}^{K} e_{t,n,k}
$$

**用 Engram-27B 的真实配置走一遍具体例子**（$N = 3$、每阶 $K = 8$ 个 Hash Head、拼接后总维度 $1280$，即每个头查出 $1280 / 16 = 80$ 维子向量）：

假设规范化后的输入片段是 `[..., I, love, machine, learning]`，当前处理到位置 $t$（`learning`）：

1. **构造 Suffix N-gram**（从 $n=2$ 起步，1-gram 已由主词表 Token Embedding 覆盖）：
   - 2-gram：$g_{t,2} = (\text{machine},\; \text{learning})$
   - 3-gram：$g_{t,3} = (\text{love},\; \text{machine},\; \text{learning})$
2. **多头哈希查表（共 $2 \times 8 = 16$ 次 Lookup）**：
   - 把 `("machine", "learning")` 同时送进 8 个不同的哈希函数 $\varphi_{2,1} \sim \varphi_{2,8}$，分别去查 8 张独立的子表 $E_{2,1} \sim E_{2,8}$，得到 8 段 80 维子向量 $e_{t,2,1} \sim e_{t,2,8}$；
   - 把 `("love", "machine", "learning")` 同样送进另一组 8 个哈希函数 $\varphi_{3,1} \sim \varphi_{3,8}$，查子表 $E_{3,1} \sim E_{3,8}$，再得到 8 段 80 维子向量 $e_{t,3,1} \sim e_{t,3,8}$。
3. **沿特征维拼接为 1280 维**：

```text
2-gram ("machine", "learning")
  ├── φ_(2,1) → E_(2,1)[z] → 80 维 ──┐
  ├── ...                            ├── 8 × 80 = 640 维 ──┐
  └── φ_(2,8) → E_(2,8)[z] → 80 维 ──┘                     │
                                                           ├──► Concat ──► e_t ∈ R^1280
3-gram ("love", "machine", "learning")                     │
  ├── φ_(3,1) → E_(3,1)[z] → 80 维 ──┐                     │
  ├── ...                            ├── 8 × 80 = 640 维 ──┘
  └── φ_(3,8) → E_(3,8)[z] → 80 维 ──┘
```

这个例子同时解释了两个设计细节：

- **为什么需要多 Head 缓解冲突**：哈希函数只负责寻址，不同词组难免撞到同一行（Hash Collision）。哪怕 `("machine", "learning")` 与某个无关短语在子表 $E_{2,1}$ 里碰巧撞车，它们在另外 7 张独立哈希表 $E_{2,2} \sim E_{2,8}$ 里**同时**撞车的概率几乎为零，其余 7 段子向量仍然能把二者清晰区分开。
- **为什么是拼接（Concat）而不是相加（Add）**：直接相加会把 2-gram、3-gram 以及撞车产生的噪声混叠到同一组维度里；拼接则保留了每一阶、每一个哈希头的独立子空间，后续再由线性投影 $W_K, W_V$ 自主学习各路特征的组合权重。

---

## 3. 动态融合：Context-aware Gating 与因果卷积

### 3.1 Context-aware Gating

哈希查表得到的 $e_t$ 是纯静态记忆，既无法感知多义词在当前语境下的真实含义，也可能夹带哈希碰撞引入的噪声。Engram 以当前层的动态 Hidden State $h_t$ 为 Query，对静态记忆 $e_t$ 做 Key / Value 线性投影并计算标量门控：

$$
k_t = W_K e_t, \qquad v_t = W_V e_t
$$

$$
\alpha_t = \sigma\!\left(\frac{\operatorname{RMSNorm}(h_t)^\top \operatorname{RMSNorm}(k_t)}{\sqrt{d}}\right) \in (0, 1)
$$

$$
\tilde{v}_t = \alpha_t v_t
$$

举个直观例子：假设某个 N-gram 记忆了与「苹果公司」强相关的静态特征，当上下文 $h_t$ 正在讨论「发布新款芯片」时，$h_t$ 与 $k_t$ 的归一化内积较高，$\alpha_t$ 趋近 $1$ 从而保留记忆；而当上下文讨论「水果沙拉」或者某路哈希发生碰撞读出无关特征时，$h_t$ 与 $k_t$ 匹配度低，$\alpha_t$ 趋近 $0$ 就会把这份静态记忆抑制掉。整个过程无需对历史序列做完整 Attention，只需一次单点归一化内积即可完成动态过滤。

### 3.2 Depthwise Causal Conv1D 与残差注入

门控后的序列记忆矩阵 $\tilde{V}$ 进一步经过轻量级因果深度卷积（Depthwise Causal Conv1D），用于扩大局部感受野并平滑相邻位置的记忆特征：

$$
Y = \operatorname{SiLU}\!\Big(\operatorname{Conv1D}\big(\operatorname{RMSNorm}(\tilde{V})\big)\Big) + \tilde{V}
$$

论文默认卷积核大小 `kernel_size = 4`，膨胀率 `dilation` 取最大 N-gram 阶数 $N$，并严格保持因果性（不看未来 Token）。最终通过残差连接注入目标层的 Hidden State：

$$
H^{(\ell)} \leftarrow H^{(\ell)} + Y
$$

完整数据流如下：

```text
Input Token IDs
       │
       ▼
Tokenizer Compression: x'_t = P(x_t)
       │
       ▼
Suffix N-grams (n = 2..N) ──► K 路 Multi-Head Hashing ──► Embedding Lookup
                                                                 │
                                                                 ▼
                                                      Concatenation（拼接）
                                                                 │
                                                ┌────────────────┴────────────────┐
                                                ▼                                 ▼
                                           W_V → v_t                         W_K → k_t
                                                │                                 │
                                                │      当前层 Hidden State h_t ───┤
                                                │                                 ▼
                                                │                   Context-aware Gate α_t
                                                └────────────────┬────────────────┘
                                                                 ▼
                                                         ṽ_t = α_t · v_t
                                                                 │
                                                                 ▼
                                                  Depthwise Causal Conv1D + 残差
                                                                 │
                                                                 ▼
                                                      H^(l) ← H^(l) + Y
```

---

## 4. 层间放置与训练/推理一致性

工程落地时需要区分「Token 位置」和「Transformer 层」：

- **仅插入指定层，而非每层重复执行**：在启用 Engram 的层内，每个 Token 位置都会执行完整的 Suffix N-gram 查表；但 Engram 模块只插在少数关键层。例如论文中的 **Engram-27B** 仅在第 **2 层**和第 **15 层**插入模块。
- **训练与推理结构参数必须严格一致**：最大阶数 $N$、Hash Head 数 $K$、规范化映射 $\mathcal{P}$、哈希函数 $\varphi_{n,k}$ 和表尺寸直接决定了拼接向量 $e_t$ 的维度与语义布局，并与 $W_K, W_V$ 的输入权重强绑定。例如训练时采用 $N = 3$：

$$
e_t = e_{t,2,1} \,\|\, \cdots \,\|\, e_{t,2,K} \,\|\, e_{t,3,1} \,\|\, \cdots \,\|\, e_{t,3,K}
$$

推理时若擅自改为 $N = 2$，不仅会缺失 3-gram 分支导致投影维度不匹配，即使强行零填充也会破坏输入分布。因此它们属于固定架构参数，而非推理期可调超参。（仅在序列最开头历史 Token 长度不足 $n$ 时，按边界规则处理前缀不足的 Suffix N-gram。）

---

## 5. 从 GPU 推理与系统优化视角看 Engram

Engram 在推理系统上最具吸引力的特性是 **Deterministic Addressing（确定性寻址）**：N-gram 哈希索引完全由输入 Token ID 决定，**不依赖前面任何 Transformer 层的 Hidden State**。

这意味着整条链路可以天然拆成两个可异步重叠的阶段：

1. **可提前执行的寻址与搬运阶段**（仅依赖 Token ID）
   - Tokenizer Compression → Suffix N-gram 构造 → Multi-Head Hash 计算 → Embedding Lookup 与数据预取（Prefetch）。
2. **依赖当前层 Hidden State 的计算融合阶段**
   - $W_K / W_V$ 投影（按数据依赖也可部分前置）→ Context-aware Gate → Depthwise Causal Conv1D → 残差注入。

在系统调度上，海量 N-gram Embedding 表可以 **Offload 到 Host Memory（CPU 内存）**，在 GPU 计算前面 Transformer Block（例如第 1 层，或第 3～14 层）的同时，通过异步 DMA / PCIe 提前将第 2 层、第 15 层所需的 Embedding 行预取到显存，把 Host 访存与 PCIe 传输延迟隐藏在主干计算后面。

围绕 GPU Kernel 与推理引擎，主要优化抓手包括：

- **Hash + Gather 融合**：把多头哈希计算与索引收集融进单个 Kernel，减少小 Kernel Launch 开销；
- **多 Head 并行访存与合并**：针对 $2 \times 8 = 16$ 路小向量随机读做访存合并（Memory Coalescing）与向量化加载；
- **分层缓存（Hot-tier Caching）**：高频 N-gram 呈现极强 Zipf 分布，将热点表项常驻 GPU HBM，长尾表项放 Host Memory，大幅降低 PCIe 流量；
- **Lookup + Projection 融合**：将查表拼接与 $W_K, W_V$ 投影融合，避免把高维拼接中间张量 $e_t$ 反复写回显存；
- **计算 / 通信双流流水线**：用独立 CUDA Stream 做异步 H2D Prefetch，与前序层的 Attention / MoE GEMM 严格重叠。

与传统 LLM 推理以 GEMM 为主不同，Engram 引入了典型的随机访存 + 数据搬运负载；能否跑满收益，取决于模块放置层号提供的预取窗口、热点缓存命中率以及 H2D 带宽调度。

---

## 参考资料

1. Xin Cheng et al., *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models*, [arXiv:2601.07372](https://arxiv.org/abs/2601.07372)（重点关注 Section 2 Architecture、Section 2.5 System Efficiency、Section 4 Large Scale Pre-training 及附录配置表）。
2. DeepSeek 官方代码实现：[github.com/deepseek-ai/Engram](https://github.com/deepseek-ai/Engram)
