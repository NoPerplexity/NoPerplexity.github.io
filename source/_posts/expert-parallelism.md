---
title: "Expert Parallelism（专家并行）原理与推理实践：All-to-All、DP Attention、显存通信建模与 DeepEP"
date: 2026-12-09 14:10:00
tags:
  - GPU
  - Expert Parallelism
  - MoE
  - Distributed Inference
  - DeepEP
categories:
  - Distributed Inference
  - GPU Kernel
---

在稀疏混合专家模型（MoE，如 DeepSeek-V3、Qwen3/4 MoE）的大规模推理中，传统的单个大 FFN 被替换为几十甚至上百个小专家（Expert），每个 Token 每次只激活其中 Top-$k$ 个。针对这种稀疏结构，最核心的并行方式是 **Expert Parallelism（EP，专家并行）**：**不切碎单个专家的权重矩阵，而是把不同的完整专家分摊到不同的 GPU 上**，让 Token 通过集合通信去找对应的专家计算。

本文从**推理视角**出发，按「**核心流程与 4 卡推演 → 为什么是 `All-to-All` → DP/TP Attention 与 EP 的衔接 → 显存与通信量定量对比（EP vs TP）→ Shared Expert、EPLB 与 DeepEP 优化**」五个维度系统拆解 EP。

<!-- more -->

> 约定：EP 通信组内 GPU 数量记为 $N$，路由专家总数为 $E$，每个 Token 激活 Top-$k$ 个专家，隐藏层维度为 $H$。集合通信原语与张量并行基础参见前文《[NCCL 常用 Collective API](/2026/12/09/nccl-collective-api/)》与《[Tensor Parallelism（张量并行）原理与工程实践](/2026/12/09/tensor-parallelism/)》。

---

## 1. 为什么 MoE 需要 EP，而不是全用 TP？

对比两种并行思路的本质区别：
- **TP（张量并行）**：把**同一个矩阵切碎**分给 $N$ 张卡，Token 原地不动，大家合力算完部分和再 `All-Reduce`；
- **EP（专家并行）**：把**不同的完整专家**分给 $N$ 张卡，Token 按路由结果坐车去找专家（Dispatch），算完再原路回家（Combine）。

MoE 无法只靠 TP 硬撑，主要有两个硬约束：

1. **单个专家太“瘦”，TP 切不动**：稠密模型的 FFN 中间维度很大（如 $28672$），TP=8 后每卡仍有 $3584$ 维；而 MoE 单个专家很小（如 DeepSeek-V3 仅 $2048$，Qwen MoE 甚至只有 $768 \sim 1536$），再做 TP=8 每卡只剩 $100 \sim 256$ 维，GEMM 形状极瘦、Tensor Core 算力利用率暴跌。
2. **总参数量超出单机，TP 跨不了机**：例如 256 专家、671B 总参数的 MoE 单机 8 卡根本装不下；TP 受限于高带宽互联只能跑在单机 NVLink 内，而 EP 可以跨多机扩展到 $N = 16, 32, 64$ 甚至更多卡。

---

## 2. EP 核心流程与 4 卡完整推演

一次标准 EP MoE 层前向由 **4 个阶段**组成，包含 **2 次 `All-to-Allv`** 通信：

```mermaid
flowchart LR
    R["Step 1<br/>Router 路由打分<br/>选 Top-k 专家"] --> D["Step 2: Dispatch<br/>All-to-Allv<br/>Token 发往专家卡"] --> C["Step 3<br/>本地 Grouped GEMM<br/>计算本地专家"] --> CB["Step 4: Combine<br/>All-to-Allv + 加权求和<br/>结果退回源卡"]
```

### 2.1 4 卡 / 8 专家 / Top-2 实例推演

设定 **4 张 GPU**、**8 个专家（`E0 ~ E7`）**、**Top-2 路由**：
- `GPU 0` 存 `E0, E1`；`GPU 1` 存 `E2, E3`；`GPU 2` 存 `E4, E5`；`GPU 3` 存 `E6, E7`；
- 进入 MoE 前，每张卡各持有 1 个 Token：`GPU 0` 有 `t1`，`GPU 1` 有 `t2`，`GPU 2` 有 `t3`，`GPU 3` 有 `t4`。

**Step 1：Router 路由（本地计算，零通信）**
- `GPU 0` 的 `t1` $\to$ `E2`（0.7，GPU 1）、`E7`（0.3，GPU 3）
- `GPU 1` 的 `t2` $\to$ `E0`（0.6，GPU 0）、`E3`（0.4，GPU 1 本地）
- `GPU 2` 的 `t3` $\to$ `E1`（0.8，GPU 0）、`E2`（0.2，GPU 1）
- `GPU 3` 的 `t4` $\to$ `E4`（0.5，GPU 2）、`E6`（0.5，GPU 3 本地）

**Step 2：Dispatch 打包与第 1 次 `All-to-Allv`**

发送前，各卡按「目标 GPU」把 Token 分桶打包：

```text
发送端      -> 发给 GPU 0 | 发给 GPU 1 | 发给 GPU 2 | 发给 GPU 3
GPU 0 (t1) ->    (空)    |     t1     |    (空)    |     t1
GPU 1 (t2) ->     t2     |     t2     |    (空)    |    (空)
GPU 2 (t3) ->     t3     |     t3     |    (空)    |    (空)
GPU 3 (t4) ->    (空)    |    (空)    |     t4     |     t4
```

执行 `All-to-Allv` 后，各卡收到的包裹等价于将上表**按列读取**：
- `GPU 0` 收到：`t2`（找 `E0`）、`t3`（找 `E1`）$\to$ 共 2 个 Token
- `GPU 1` 收到：`t1`（找 `E2`）、`t2`（找 `E3`）、`t3`（找 `E2`）$\to$ 共 3 个 Token（**负载最重**）
- `GPU 2` 收到：`t4`（找 `E4`）$\to$ 共 1 个 Token（`E5` 本轮空闲）
- `GPU 3` 收到：`t1`（找 `E7`）、`t4`（找 `E6`）$\to$ 共 2 个 Token

> **同卡去重细节**：如果 `t1` 同时选中了 `E2` 和 `E3`（两者都在 `GPU 1` 上），`GPU 0` 在 Dispatch 时只需发 **1 份** `t1` 给 `GPU 1`，到达后再本地同时喂给 `E2` 和 `E3`，省去重复传输。

**Step 3：卡内按专家重排（Local Permute）与 Grouped GEMM（零通信）**

> **单卡多专家的内存排布视角（跨卡看 Rank，卡内看 Expert）**：底层 `All-to-Allv` 只认识目标 Rank、不认识具体专家，一张卡上的多个专家共用同一段收发缓冲区：
> ```text
> 发前 send_buf (按目标卡分桶): [ 发往 GPU 0 | 发往 GPU 1 | 发往 GPU 2 | 发往 GPU 3 ]
> 收后 recv_buf (按来源卡排列): [ 来自 GPU 0 | 来自 GPU 1 | 来自 GPU 2 | 来自 GPU 3 ]  ← 此时给 E0 和 E1 的 Token 混在一起
> Local Permute (按本卡专家归类): [ 所有给 E0 的 Token | 所有给 E1 的 Token ]          ← 交给 Grouped GEMM 单次 Kernel 算完
> ```
> 算完后再按逆映射排回「来源卡」顺序，进入 Step 4 回传。

对应到本例：
- `GPU 0` 算 `E0(t2)`、`E1(t3)`；
- `GPU 1` 批量算 `E2([t1, t3])`、`E3(t2)`；
- `GPU 2` 算 `E4(t4)`（跳过空闲的 `E5`）；
- `GPU 3` 算 `E6(t4)`、`E7(t1)`。

**Step 4：Combine 第 2 次 `All-to-Allv` 与本地加权求和**

各卡把算完的结果按原路退回给源 GPU：

```text
发送端  -> 退回 GPU 0 | 退回 GPU 1 | 退回 GPU 2 | 退回 GPU 3
GPU 0  ->    (空)    |   E0(t2)   |   E1(t3)   |    (空)
GPU 1  ->   E2(t1)   |   E3(t2)   |   E2(t3)   |    (空)
GPU 2  ->    (空)    |    (空)    |    (空)    |   E4(t4)
GPU 3  ->   E7(t1)   |    (空)    |    (空)    |   E6(t4)
```

执行 `All-to-Allv` 后，每张卡收回自己 Token 的 2 份专家输出，并用 Step 1 保存的 Router 权重本地加权求和：

$$
y(t_1) = 0.7 \cdot E_2(t_1) + 0.3 \cdot E_7(t_1)
$$

其余 `GPU 1 ~ 3` 同理拼出 $y(t_2), y(t_3), y(t_4)$，无缝进入下一层。

---

## 3. 为什么 EP 底层必须是 `All-to-All`？

从上面的 4×4 收发表可以看出，Dispatch 本质上是一次**分布式矩阵转置（Transpose）**：**每张卡都要给其他每张卡发送内容不同、长度不同的专属包裹**，Combine 则是反向转置。在集合通信中，这正是变长版 **`All-to-Allv`** 的精确定义。

反证一下为什么不用其他集合通信：
- **为什么不能用 `All-Reduce`？** Dispatch 是把不同 Token 原样搬运到目标卡，而不是对它们求和规约，语义完全不符。
- **为什么不能用 `All-Gather`？** 如果把 64 张卡的所有 Token 全员广播再本地过滤，每张卡要收下全部 64 份数据（其中 95%+ 都是无关 Token），通信量随卡数 $N$ 线性暴涨；而 `All-to-All` 只把每个 Token 精准发给选中的 Top-$k$ 个目标卡，通信量只和 $k$ 有关，几乎不随 $N$ 增长。

> 工程上执行 `All-to-Allv` 之前，各卡通常需要先交换一次极小的元数据（`send_counts`），告知接收方“我要给你发多少个 Token”，以便切分接收缓冲区偏移；在 DeepEP 等低延迟实现中则会用异步原子通知替代显式同步。

---

## 4. Attention 与 EP 如何衔接：DP Attention vs TP Attention

在 MoE 模型里，Attention 权重通常只占整模型参数的 5% 左右，而 MoE 专家占 90%+。因此推理引擎通常在**同一层内部对 Attention 和 MoE 采用不同的并行策略**。

### 4.1 DP Attention + EP（现代大 MoE 推理首选）

**DP Attention** 是指：**在 Attention 这一半跑数据并行（DP）**——每张 GPU 都存一份完整的 Attention 权重，各自处理**完全不同的用户请求**（GPU 0 算请求 A，GPU 1 算请求 B……）；算完 Attention 后，每张卡手里天然拿着互不相同的 Token，直接进入 MoE 的 EP `All-to-All`。

三大核心优势：
1. **Attention 内部零通信**：不需要像 TP Attention 那样在 $W_O$ 后做 `All-Reduce`；
2. **彻底消灭 KV Cache 重复存储（对 MLA / MQA 尤为关键）**：例如 DeepSeek-V3 的 MLA 仅保存 1 个共享压缩潜向量 $c_{KV}$，无法按 Head 切分；若跑 TP=8，8 张卡会存 8 份一模一样的 KV Cache（浪费 8 倍显存）。改用 DP Attention 后，每张卡只存自己那批请求的 KV Cache，**零重复，集群有效 KV 容量与并发 Batch 直接翻 $N$ 倍**；
3. **给 MoE 喂出大 Batch**：总并发请求数放大 $N$ 倍，路由到每个专家的 Token 显著增多，Grouped GEMM 更容易打满算力。

### 4.2 TP Attention + EP 的两种衔接方式

如果出于单请求极低延迟需求（或常规 GQA 的 $H_{KV}$ 足够切分）仍需对 Attention 开 TP，此时所有卡合力计算**同一批 Token**。如果 Attention 出口直接 `All-Reduce` 后再无脑进 EP，每张卡会把同一批 Token 重复算 $N$ 遍。工程上有两种标准解法：

**方式 1：TP+SP 衔接（适合 Prefill / 大 Batch Decode）**

Attention 出口不做 `All-Reduce`，改做沿 Token 维切分的 **`Reduce-Scatter`**（每卡只留 $1/N$ 的 Token 并本地算完 RMSNorm），再进 EP `All-to-All`，最后在进入下一层 TP Attention 前用 **`All-Gather`** 拼回完整序列：

```mermaid
flowchart LR
    WO["TP Attention W_O<br/>输出完整序列部分和"] --> RS["Reduce-Scatter<br/>沿 Token 维切分<br/>+ 本地 RMSNorm"] --> EP["EP MoE<br/>Dispatch → Expert → Combine"] --> AG["All-Gather<br/>恢复完整序列<br/>进入下层 TP Attention"]
```

**方式 2：极小 Batch 衔接（本地过滤 + `All-Reduce`，跳过 `All-to-All`）**

当 Decode 阶段整个 Batch 只有极少 Token（例如只有 1 个 Token `t1`，无法均分到 4 张卡）时：
1. TP Attention 出口正常做 `All-Reduce`，4 张卡都持有完整 `t1`；
2. 各卡本地跑 Router，**跳过 `All-to-All`**，只计算**命中本地专家**的部分并乘以 Router 权重（未命中则输出 `0`）：如 `GPU 1` 算 $0.7 \cdot E_2(t_1)$，`GPU 3` 算 $0.3 \cdot E_7(t_1)$，`GPU 0/2` 输出 `0`；
3. 执行 **1 次 `All-Reduce (SUM)`**，直接将各卡结果求和并广播回所有卡，省去两次 `All-to-All` 同步。

---

## 5. 显存与通信量定量对比：EP vs TP

### 5.1 显存对比：单卡专家权重一样，但扩展上限不同

假设模型共有 $E$ 个专家，每个专家权重占 $M$ 字节，部署在 $N$ 张 GPU 上：
- **纯 TP（$\text{TP} = N$）**：每卡存全部 $E$ 个专家的 $1/N$ 切片，单卡权重显存 $= E \times \frac{M}{N} = \frac{E \cdot M}{N}$；
- **纯 EP（$\text{EP} = N$）**：每卡存 $E/N$ 个完整专家，单卡权重显存 $= \frac{E}{N} \times M = \frac{E \cdot M}{N}$。

**同卡数 $N$、无冗余副本时，两者单卡专家权重显存完全一致**，但工程上有 3 个本质差异：
1. **最大可扩展卡数不同**：TP 受限于单机 NVLink 与单专家宽度（一般 $N \le 8$），权重最多摊薄到 $1/8$；EP 可跨机扩到 $N = 32, 64, 128+$，把单卡权重压到极低，从而腾出海量显存给 KV Cache；
2. **冗余专家开销**：EP 为缓解热点负载不均引入冗余副本（EPLB）时，单卡权重会比理论 $1/N$ 多出约 $10\% \sim 25\%$；
3. **动态缓冲区（Buffer）**：EP 需为 `All-to-Allv` 预留动态收发缓冲区，应对路由突发尖峰。

### 5.2 通信量对比：为什么 EP 理论更小，实操却常觉得更痛？

在**相同全局总 Token 数 $T_{\text{global}}$**、**相同卡数 $N$** 下对比单卡通信量（元素字节数 $b_{\text{elem}}$）：

- **纯 TP（1 次 `All-Reduce`）**：每卡持有全部 $T_{\text{global}}$ 个 Token：
  $$V_{\text{TP}} = \frac{2(N-1)}{N} \cdot T_{\text{global}} \cdot H \cdot b_{\text{elem}}$$
- **DP Attention + EP（2 次 `All-to-All`，Top-$k$ 均匀路由）**：每卡仅持有 $T_{\text{local}} = T_{\text{global}} / N$ 个 Token：
  $$V_{\text{EP}} \approx 2 \times \frac{N-1}{N} \cdot k \cdot \frac{T_{\text{global}}}{N} \cdot H \cdot b_{\text{elem}} = \frac{k}{N} \cdot V_{\text{TP}}$$

这个比值 $\frac{k}{N}$ 揭示了一个反直觉的结论：
- **当 $k < N$ 时（如 Top-8 跑 EP=32/64），相同总 Token 数下 EP 单卡通信量反而只有 TP 的 $k/N$**；即使 $k \ge N$，做完同卡去重后，EP 单卡通信量上限也不会超过 TP。
- **工程中之所以常觉得 EP 通信更痛**，是因为三个现实短板：
  1. **链路带宽差距近 10 倍**：TP 跑在单机 NVLink（~350–450 GB/s），而大 EP 往往跨机走 IB/RDMA（~50 GB/s）；
  2. **同步次数翻倍**：每层 MoE 需要 Dispatch + Combine **2 次同步**，小 Batch Decode 对固定延迟更敏感；
  3. **热点长尾放大**：某张热点卡收到的 Token 数可能是均值的 $2 \sim 3$ 倍，直接拖慢全局同步步调。

---

## 6. 推理工程进阶优化：Shared Expert、EPLB 与 DeepEP

### 6.1 Shared Expert（共享专家）：复制 + 双流重叠

现代 MoE 通常配有 $1 \sim 2$ 个所有 Token 必经的 **Shared Expert**。由于其参数量很小，工程上直接**每卡复制一份完整权重**，并借此免费掩盖路由通信延迟：
- **通信流**：执行路由专家的 `All-to-Allv (Dispatch)`；
- **计算流**：**同时在本地计算 Shared Expert**（不依赖任何跨卡数据）；
- 等 Combine 收回路由专家结果后直接相加：$Y = \text{SharedExpert}(X) + \text{Combine}(\text{RoutedExperts}(X))$。

### 6.2 EPLB（Expert Parallel Load Balancer）：冗余专家削峰

线上流量存在明显领域倾斜，少数热点专家会成为全集群同步的木桶短板。**EPLB** 通过**冗余专家副本**解决：
- 周期性统计各专家的真实路由热度；
- 额外预留一批物理槽位（例如 256 个逻辑专家部署在 320 个物理槽位上），把最热的专家复制多份分散放到不同 GPU；
- 推理时，命中热点逻辑专家的 Token 按轮询或随机均摊到其多个物理副本上，从而拉平各卡的通信量与计算耗时。

> 关于为什么 DP 分流后仍需专家负载均衡、Prefill 1k 真实长尾分布、`linear` vs `round_robin` 放置策略权衡、两级分层 EPLB、副本亲和选择与在线热迁移的完整解析，详见专题文章《[EP 负载均衡（Expert Parallelism Load Balancing）全景解析](/2026/12/29/ep-load-balancing/)》。

### 6.3 DeepEP：双层通信与 Prefill/Decode 异构 Kernel

跨多机部署大 EP 时，通用 NCCL `All-to-All` 往往难以压榨硬件极限。以 DeepSeek 开源的 **DeepEP** 为代表，现代 EP 通信库的核心优化集中在两点：

1. **机间 RDMA + 机内 NVLink 分层转发**：
   当一个 Token 选中的多个专家落在同一台远程节点的不同 GPU 上时，跨机 RDMA **只发 1 份**到该节点，进节点后再通过高速机内 NVLink 复制分发；Combine 回程则**先在远程节点内用 NVLink 局部加权求和成 1 份，再走 RDMA 发回源节点**，将最昂贵的跨机流量砍掉数倍：

```mermaid
flowchart LR
    SRC["源节点 GPU<br/>Token 命中节点 B 4 个专家"] -->|"跨机 RDMA<br/>仅发 1 份"| RELAY["节点 B 中转 GPU"] -->|"机内 NVLink<br/>高速分发 4 份"| EXPS["节点 B 4 张专家 GPU<br/>本地计算"] -->|"机内 NVLink 归约<br/>+ RDMA 回传 1 份"| BACK["返回源节点 GPU"]
```

2. **Prefill 与 Decode 分用两套 Kernel**：
   - **Prefill（高吞吐模式）**：主攻吃满带宽，配合 **Dual-Batch（双微批次乒乓重叠）**——将本卡 Token 拆成 Micro-batch A 和 B，在 A 做 `All-to-All` 通信时算 B 的 Attention / GEMM，把通信时间藏在计算背后；
   - **Decode（低延迟模式）**：小包延迟决定 TPOT，直接在 GPU Kernel 内使用 **IBGDA（InfiniBand GPU Direct Async）** 绕过 CPU 代理线程、由 GPU 直接敲网卡门铃触发 RDMA，将跨机 Decode 通信延迟压至数十微秒级。

---

## 小结

1. **核心机制**：EP 将完整专家分散部署在各 GPU 上，通过 **Router → `All-to-Allv` Dispatch → 本地 Grouped GEMM → `All-to-Allv` Combine** 完成稀疏计算，既保住了小专家的 GEMM 效率，又能突破单机 8 卡显存上限。
2. **最佳实践搭配**：大 MoE 推理首选 **DP Attention + EP**（零 Attention 通信、零 MLA/MQA KV Cache 重复、天然放大 MoE Batch）；若需低延迟 TP Attention，则按 Batch 大小选择 `Reduce-Scatter + EP + All-Gather` 或「本地过滤 + `All-Reduce`」。
3. **性能胜负手**：在相同全局 Token 数下，EP 理论通信量仅为 TP 的 $k/N$；决定实际端到端速度的关键在于 **Shared Expert / Dual-Batch 重叠**、**EPLB 削平热点长尾**，以及 **RDMA + NVLink 分层转发与 IBGDA 低延迟通信**。
