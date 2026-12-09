---
title: "Context Parallelism（上下文并行）原理与推理实践：Ring Attention、ZigZag、Ulysses 与混合 CP"
date: 2026-12-09 15:05:00
tags:
  - GPU
  - Context Parallelism
  - Ring Attention
  - Ulysses
  - Distributed Inference
categories:
  - Distributed Inference
  - GPU Kernel
---

当用户输入 **128K ~ 1M 超长 Prompt** 时，常规的张量并行（TP）会在 KV Cache 显存与 $O(L^2)$ 首字延迟（TTFT）上撞墙。**Context Parallelism（CP，上下文并行）** 直接把整条输入序列沿**长度维 $L$** 切分到 $N$ 张 GPU 上——**连 Self-Attention 计算与 KV Cache 也一起按序列切分**，是超长上下文推理的核心并行维度。

本文从**推理视角**出发，按「**为什么 TP/SP 解决不了长上下文 → Ring Attention 与 ZigZag 负载均衡 → DeepSpeed Ulysses 维度转置 → 混合 CP（USP）→ CP 下的 Decode 阶段**」五个维度系统拆解 CP。

<!-- more -->

> 约定：CP 通信组内 GPU 数量记为 $N$，序列长度为 $L$，Query Head 数为 $H_Q$，KV Head 数为 $H_{KV}$，单头维度为 $d$。前置集合通信与并行基础参见《[NCCL 常用 Collective API](/2026/12/09/nccl-collective-api/)》、《[Tensor Parallelism](/2026/12/09/tensor-parallelism/)》与《[Expert Parallelism](/2026/12/09/expert-parallelism/)》。

---

## 1. 为什么有了 TP 和 SP，还需要 CP？

先区分两个容易混淆的概念：
- **TP + SP（Megatron Sequence Parallel）**：只在 RMSNorm / Residual 等逐 Token 算子上按序列维 $L$ 切分；一进入 Attention，它又通过 `All-Gather` 把完整序列 $L$ 拼回来了——**Attention 和 KV Cache 依然按 Head 切，而不是按序列切**。
- **CP（Context Parallelism）**：直接把整条序列沿长度维 $L$ 切成 $N$ 段，每卡只持有 $L/N$ 个 Token——**连 Attention 与 KV Cache 也一起按序列切分**。

### 1.1 为什么 TP 切不动 GQA / MLA 的 KV Cache？

TP 切 Attention 时，最小不可分割单元是 **1 个完整的 KV Head**（每个 Q Head 必须与对应的完整 KV Head 做点积 $q \cdot k^T$）。以 **$H_Q = 32, H_{KV} = 4$ 的 GQA** 为例（每 8 个 Q Head 共用 1 个 KV Head）：

- **$\text{TP} = 4$（刚好等于 $H_{KV}$）**：4 张卡各分 8 个 Q Head 和 1 个 KV Head，单卡 KV 显存降为 $1/4$；
- **$\text{TP} = 8$（超过 $H_{KV}$）**：`GPU 0`（`Q0~Q3`）与 `GPU 1`（`Q4~Q7`）都需要完整的 `KV0`，两张卡只能**各存一份一模一样的 `KV0` 副本**——卡数翻倍，单卡 KV 显存却一字节都没少！
- **MLA（如 DeepSeek-V3）更极端**：所有 Head 共享同一个 512 维压缩潜向量 $c_{KV}$，等效于 $H_{KV} = 1$；只要用 TP，每张卡都必须复制完整 $c_{KV}$，TP 对 KV 显存的缩减能力为 **0**。

**CP 换了一个维度破局**：哪怕全模型只有 1 个 KV Head，只要序列有 128K~1M 个 Token，CP 照样可以把这批 Token 的 KV 均分给 8、16 甚至 64 张卡，同时把 $O(L^2)$ 的 Prefill 计算摊薄到多卡上大幅降低 TTFT。

---

## 2. Ring Attention：$Q$ 不动，KV 绕环传递

在 Transformer 中，MLP、RMSNorm、RoPE 与 $W_Q/W_K/W_V/W_O$ 线性投影全都是 **Token 独立的**（按序列切分后各卡零通信）。唯一产生跨卡依赖的只有 **Self-Attention**：后面的 $Q$ 必须看到前面所有卡上的 $(K, V)$。

### 2.1 4 卡绕环机制与计算通信重叠

将 4 张 GPU 逻辑上连成一个单向环：`GPU 0 → GPU 1 → GPU 2 → GPU 3 → GPU 0`。每张卡持有自己那段序列的 $(Q_i, K_i, V_i)$，整个 Attention 分 **4 轮（共 $N-1 = 3$ 次 P2P 传递）**：

- **第 0 轮**：每张卡算本地的 $\text{Attn}(Q_i, K_i, V_i)$；**同时异步**通过 P2P `Send/Recv` 将本地 $(K_i, V_i)$ 发给下一张卡（0→1，1→2，2→3，3→0）；
- **第 1 轮**：`GPU 1` 收到刚传来的 $(K_0, V_0)$，用本地 $Q_1$ 算 $\text{Attn}(Q_1, K_0, V_0)$ 并增量合并；**同时**将 $(K_0, V_0)$ 继续发往 `GPU 2`；
- **第 2、3 轮**：依此类推，绕完一圈后每张卡的 $Q_i$ 都见过全部 4 块 KV。

**为什么 Ring Attention 特别擅长藏通信？**
- 单轮 P2P 传输一块 KV 的耗时与块长成**线性关系**：$T_{\text{comm}} \propto \frac{L}{N} H$；
- 单轮 Attention 计算耗时与块长成**平方关系**：$T_{\text{comp}} \propto \left(\frac{L}{N}\right)^2 H$。

只要序列足够长（每块 $L/N$ 达到数千 Token 以上），$T_{\text{comp}} > T_{\text{comm}}$，**每一轮的 KV 传输都会被完美藏在当前轮的 Attention 计算背后**。

### 2.2 Online Softmax：如何边传边算且不存全量 KV？

Softmax 分母 $\sum_j e^{q \cdot k_j}$ 原本需要全量 $K$，Ring Attention 复用 FlashAttention 的 **Online Softmax（增量归约）**技巧解决：
- 每张卡仅维护 3 个极小状态：当前累计输出 $O$、当前最大分数 $m$、当前归一化分母 $l$；
- 每收到一块远程 $(K_j, V_j)$，算出该块的局部 $(O_{\text{new}}, m_{\text{new}}, l_{\text{new}})$，取新全局最大值 $m^* = \max(m, m_{\text{new}})$，按指数比例 $e^{m - m^*}$ 与 $e^{m_{\text{new}} - m^*}$ 精确修正合并即可；
- 数学结果与一次性拿全量 KV 算 Softmax **100% 等价**，且远程传来的 KV 块算完即弃，不额外占用常驻显存。

### 2.3 Causal Mask 负载不均与 ZigZag 切分

Decoder-only 模型存在**因果掩码（Causal Mask）**：每个 Token 只能看自己和之前的 Token。如果按顺序把序列连续切成 4 块分给 4 张卡，实际计算量如下（`■` = 整块计算，`◢` = 仅算下三角一半，`×` = 未来 Token 跳过）：

```text
         K0   K1   K2   K3
Q0(卡0)  ◢    ×    ×    ×    -> 只算 0.5 块（算完干等！）
Q1(卡1)  ■    ◢    ×    ×    -> 算 1.5 块
Q2(卡2)  ■    ■    ◢    ×    -> 算 2.5 块
Q3(卡3)  ■    ■    ■    ◢    -> 算 3.5 块（是卡 0 的 7 倍！）
```

`GPU 3` 的计算量是 `GPU 0` 的 **7 倍**，严重拖慢全局步调。

**一招破局：ZigZag（之字形 / 首尾对称）切分**

把序列切成 **$2N = 8$ 块（`0 ~ 7`）**，前半段从左往右分配，后半段掉头折返从右往左分配（形如折返的 **Zig-Zag** 线）：

```text
GPU 0       GPU 1       GPU 2       GPU 3
 [0] ─────►  [1] ─────►  [2] ─────►  [3]
                                      │
 [7] ◄─────  [6] ◄─────  [5] ◄─────  [4]
```

每张卡各拿“一头一尾”两块，重新统计每张卡的总计算量（第 $c$ 块需计算 $c + 0.5$ 块）：
- **`GPU 0`**（块 0 + 块 7）：$0.5 + 7.5 = \mathbf{8.0}$ 块
- **`GPU 1`**（块 1 + 块 6）：$1.5 + 6.5 = \mathbf{8.0}$ 块
- **`GPU 2`**（块 2 + 块 5）：$2.5 + 5.5 = \mathbf{8.0}$ 块
- **`GPU 3`**（块 3 + 块 4）：$3.5 + 4.5 = \mathbf{8.0}$ 块

仅需 $2N$ 块即可实现 **精确 100% 负载均衡**（相比之下，Striped 条纹切分 `0,4 / 1,5 / 2,6 / 3,7` 在块数少时仍不均衡），因此 **ZigZag Ring Attention** 成为工业界默认实现。

---

## 3. DeepSpeed Ulysses：用 `All-to-All` 临时换成按头切

Ulysses 走了另一条思路：**既然按序列切不好算 Attention，那进 Attention 前做一次 `All-to-All` 维度转置，临时换成“按 Head 切”**，算完再转置回去！

以 **4 张 GPU、序列长度 $L$、8 个 Head（`h0 ~ h7`）** 为例：

```mermaid
flowchart LR
    S1["进 Attention 前<br/>切序列 · 完整头<br/>[L/4, 8, d]"] --> A1["All-to-All #1<br/>对 Q, K, V 维度转置"] --> FA["本地 FlashAttention<br/>完整序列 · 切头<br/>[L, 2, d]（零通信）"] --> A2["All-to-All #2<br/>输出 O 转置回<br/>[L/4, 8, d]"]
```

1. **进 Attention 前**：每卡持有 $L/4$ 序列的全部 8 个头（`[L/4, 8, d]`）；
2. **第 1 次 `All-to-All`（对 $Q, K, V$ 转置）**：所有卡把 `h0, h1` 发给 `GPU 0`、`h2, h3` 发给 `GPU 1`……转置后每卡持有**完整序列 $L$ 的 2 个头**（`[L, 2, d]`）；
3. **本地 FlashAttention（零通信 + 天然均衡）**：每卡拥有完整序列，直接调用原生最高效的 FlashAttention，且每卡 Causal Mask 形状完全相同，**天然 100% 负载均衡，无需 ZigZag**；
4. **第 2 次 `All-to-All`（对输出 $O$ 反向转置）**：恢复为 `[L/4, 8, d]`，无缝进入后续的 $W_O$ 与 MLP。

**Ulysses 的短板**：
- 并行度上限被 **Head 数锁死**（例如 GQA $H_{KV} = 4$ 时最多跑 Ulysses = 4，超了只能复制 KV Head；对 MLA 几乎无法直接扩展）；
- 两次 `All-to-All` 与 Attention 计算是**串行阻塞**的，依赖高带宽互联（NVLink）。

---

## 4. Ring vs Ulysses 对比与混合 CP（USP）

| 维度 | ZigZag Ring Attention | DeepSpeed Ulysses |
| --- | --- | --- |
| 通信原语 | P2P `Send/Recv`（绕环传 KV） | 2 次 `All-to-All`（维度转置） |
| 计算通信重叠 | **极易重叠**（$O(L/N)$ 通信藏进 $O((L/N)^2)$ 计算） | **串行阻塞**（转置完才能算） |
| Head 数限制 | **无限制**（哪怕 MLA $H_{KV}=1$ 也能扩） | **受限于 Head 数**（$N \le H_{KV}$） |
| 负载均衡 | 需 **ZigZag** 首尾切分 | **天然 100% 均衡** |
| 最佳部署域 | **跨节点（RDMA）** | **单机节点内（NVLink）** |

因此工业界超长上下文推理普遍采用 **混合 CP（USP = Ulysses + Ring）**：例如 4 机 × 8 卡（共 32 卡）跑 1M Prefill，**节点内 8 卡走高带宽 NVLink 跑 Ulysses**（低延迟、天然均衡），**节点间 4 机走 RDMA 跑 ZigZag Ring Attention**（突破 Head 上限，同时将跨机 RDMA 藏进 $O(L^2)$ 计算里）：

```mermaid
flowchart LR
    SEQ["1M 长序列<br/>32 卡（4 机 × 8 卡）"] --> INTRA["机内 8 卡（NVLink）<br/>Ulysses All-to-All<br/>低延迟 · 天然均衡"] --> INTER["机间 4 节点（RDMA）<br/>ZigZag Ring Attention<br/>突破 Head 限制 · 隐藏通信"] --> OUT["合并全局 Attention 输出"]
```

---

## 5. Prefill 结束之后：CP 下的 Decode 怎么算？

Prefill 完成后，128K~1M 的历史 KV Cache 分散存在 $N$ 张卡上（每卡各存 $L/N$ 段）。进入 Decode 阶段生成新 Token（$q_{\text{new}}$）时，显然不能把分散的 KV 全部搬回单卡，标准做法是 **Decode CP（跨卡版 FlashDecoding）**：

```mermaid
flowchart LR
    B["广播 1 个新 Token<br/>q_new（仅几 KB）"] --> L["各卡本地扫描<br/>各自 L/N 段 KV Cache<br/>得局部 (O_i, m_i, l_i)"] --> M["跨卡 Online Softmax<br/>合并全局输出（仅几 KB）"] --> A["新 (k_new, v_new)<br/>轮询追加至 1 张卡"]
```

1. **广播 $q_{\text{new}}$**：新 Token 的 Query 只有几 KB，广播给所有 $N$ 张卡；
2. **各卡并行扫本地 KV**：每张卡用 $q_{\text{new}}$ 扫描本地那 $L/N$ 段 KV Cache，算出局部输出 $O_i$ 与局部 Softmax 统计量 $(m_i, l_i)$；
3. **跨卡 Online Softmax 归约**：各卡仅交换这 **1 个 Token** 的 $(O_i, m_i, l_i)$（几 KB 级极小通信），精确合并出全局 Attention 输出；
4. **轮询追加新 KV**：将新生成的 $(k_{\text{new}}, v_{\text{new}})$ 按轮询追加到其中 1 张卡上，保持长期 KV 长度均衡。

---

## 小结

1. **核心定位**：CP 沿**序列长度维 $L$** 切分整层计算与 KV Cache，解决了 TP 在 GQA / MLA 上受限于 $H_{KV}$ 切不动 KV、以及超长 Prompt $O(L^2)$ TTFT 过慢的问题。
2. **两大流派与融合**：**ZigZag Ring Attention** 靠 P2P 绕环传 KV + Online Softmax + 首尾对称切分，突破 Head 数限制并把通信藏进计算；**Ulysses** 靠两次 `All-to-All` 借用原生 FlashAttention；多机部署最佳实践是 **机内 Ulysses + 机间 ZigZag Ring（USP）**。
3. **Decode 无缝衔接**：进入 Decode 后无需搬运海量历史 KV，通过 **Decode CP（跨卡 FlashDecoding）** 仅交换单 Token 级统计量即可精确完成全局注意力计算。
