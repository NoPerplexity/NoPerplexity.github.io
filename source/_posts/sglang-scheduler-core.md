---
title: "SGLang 推理引擎调度主干解析：连续批处理、RadixAttention、显存管理与零开销重叠调度"
date: 2026-12-22 14:30:00
categories:
  - LLM Inference
  - Distributed Inference
tags:
  - SGLang
  - Scheduler
  - RadixAttention
  - Continuous Batching
  - KV Cache
  - Overlap Scheduling
  - PD Disaggregation
---

在 LLM 推理引擎中，模型算子决定单步计算的上限，而**调度器（Scheduler）**决定 GPU 究竟有多少时间真正在做有效计算、有多少 KV Cache 可以跨请求复用。SGLang 的推理运行时（SRT, SGLang Runtime）在调度设计上围绕两个核心目标展开：**最大化 KV Cache 前缀复用率（RadixAttention）**，以及**消除 CPU 调度导致的 GPU 空转气泡（Zero-Overhead Overlap Scheduling）**。

本文聚焦 **SGLang 调度的主干骨架**，按以下八个部分系统拆解：

1. **多进程解耦架构与调度主循环**：请求如何流经进程边界，以及调度器内部的队列状态机。
2. **一个请求在 SGLang 中的完整生命周期（端到端追踪）**：跟踪一条多轮请求从 HTTP 接入、入队、前缀匹配、Prefill / Decode 到异常撤回与资源回收的全过程，以及各阶段对应的延迟瓶颈归因。
3. **核心选批逻辑（Prefill-First 连续批处理）**：厘清 `--chunked-prefill-size`、`--enable-mixed-chunk` 与 `--prefill-decode-interval` 三个极易混淆的参数。
4. **RadixAttention 缓存感知与队列排序策略**：前缀匹配、加锁、`lpm` / `dfs-weight` / `fcfs` 以及兄弟请求延迟合并机制。
5. **KV Cache 两层分配机制、准入控制与 OOM 抢占（Retract）**：区分“启动时静态物理显存池”与“运行时动态逻辑槽位索引”，拆解 `PrefillAdder` 与 `retract_decode`。
6. **零开销重叠调度（Zero-Overhead Overlap Scheduler）**：剖析提前一轮流水线与 Future Token“先占坑、后填空”的同步机制。
7. **PD 分离下的主干调度变化**：对比混部与 PD 分离下选批、Chunked Prefill、Mixed Chunk 及 Retract 行为的演变。
8. **源码阅读路线与进阶专题索引**：给出 `python/sglang/srt/` 核心源码入口及后续进阶方向。

<!-- more -->

---

## 一、多进程解耦架构与调度主循环

SGLang 将一次推理请求的生命周期拆解为三个解耦进程，之间通过 ZMQ 异步通信，避免 HTTP 服务、分词/反分词的 Python CPU 开销直接阻塞 GPU 调度：

1. **`TokenizerManager`（主进程）**：承载 HTTP API 服务、执行分词（Tokenize）、维护请求级异步等待事件，并将序列化后的 `TokenizedGenerateReqInput` 推送给调度进程。
2. **`Scheduler`（调度进程，直接持有 GPU）**：整个推理引擎的调度大脑。在张量并行（TP）下，每张卡各自运行一个调度进程；**仅 Rank 0 读取 ZMQ 套接字**，随后通过进程间广播将新请求同步给其他 TP Rank，确保所有卡在每一步都构建完全一致的 Batch。
3. **`DetokenizerManager`（反分词进程）**：接收调度器每一步产出的新 token ID，按双偏移量（处理多字节 UTF-8 字符边界与停止词前缀延迟）完成增量反分词，并推回主进程做流式输出。

> **停止条件判定位置**：Stop String 与 EOS 的检查发生在 `Scheduler` 进程内，而不是在 `DetokenizerManager` 中——因为投机解码等特性可能在单步内接收多个 token，调度器必须第一时间感知结束并释放 KV 资源。

```mermaid
flowchart TB
    CLIENT["客户端 HTTP / SSE 流式请求"]
    TOK["TokenizerManager (主进程)<br/>接收请求 / 分词 / 维护 asyncio Event"]
    SCHED0["Scheduler Rank 0 (持有 GPU)<br/>唯一读取 ZMQ 并向其他 TP Rank 广播"]
    SCHEDN["Scheduler Rank 1..N-1 (TP 对等进程)<br/>与 Rank 0 构建完全一致的 Batch"]
    RUN["ModelRunner<br/>执行 EXTEND / DECODE 前向与采样"]
    DETOK["DetokenizerManager (反分词进程)<br/>增量解码 / 处理多字节字符与停止词边界"]

    CLIENT -->|"JSON Prompt"| TOK
    TOK -->|"ZMQ: TokenizedGenerateReqInput"| SCHED0
    SCHED0 -->|"Broadcast 同步请求"| SCHEDN
    SCHED0 --> RUN
    SCHEDN --> RUN
    RUN -->|"每步产出 token IDs"| DETOK
    DETOK -->|"ZMQ: 完整增量文本"| TOK
    TOK -->|"SSE Stream"| CLIENT
```

### 1.1 调度器核心状态与四步主循环

在 `Scheduler` 内部，最核心的运行时状态由三类对象构成：

- **`waiting_queue`**：已完成分词、等待首次 Prefill（或从 OOM 抢占退回待续算）的 `Req` 请求列表。
- **`running_batch`**：正在执行自回归解码（Decode）的活跃请求批次。
- **`chunked_req`**：如果某个超长 Prompt 在 Chunked Prefill 模式下单轮预算算不完，尚未完成预填充的那条请求会暂存在这里，等待下一轮继续喂入后续 chunk。

每一次迭代都围绕标准的四步主循环推进：

```text
recv_requests()           # 接收新请求并入 waiting_queue
  -> get_next_batch_to_run()  # 按策略选批 (Prefill 优先 or Decode)
  -> run_batch()              # 调用 ModelRunner 执行前向与采样
  -> process_batch_result()   # 检查 EOS/Stop、回传 token ID、更新 RadixCache
```

---

## 二、一个请求在 SGLang 中的完整生命周期（端到端追踪）

在深入每个调度模块之前，先用一条具体的请求把整套系统串起来：**假设客户端发来一条多轮对话请求，Prompt 共 4096 tokens（其中前 3000 tokens 的系统提示词与历史对话已缓存在 RadixCache 中，剩余 1096 tokens 为未命中新内容），要求 `max_new_tokens = 512`。**

下面这张状态流转图完整展示了它从进入 HTTP 服务到资源彻底回收的正常主路径（Happy Path）与两条关键异常分支：

```mermaid
flowchart TB
    S1["1. HTTP 接入与分词 (TokenizerManager)<br/>创建 ReqState / asyncio.Event，Tokenize 为 4096 input_ids"]
    GRAM["可选：结构化输出异步编译 (grammar_queue)<br/>XGrammar 编译 JSON/Regex FSM，完成后放行"]
    S2["2. 调度器收包与入队 (recv_requests)<br/>TP Rank 0 广播同步，各 Rank 构造 Req 放入 waiting_queue"]
    S3["3. 前缀匹配、排序与准入 (SchedulePolicy + PrefillAdder)<br/>match_prefix 命中 3000 tokens，按策略排序<br/>inc_lock_ref 锁住前缀，分配 req_pool_idx 与 1096 个 slot_id"]
    S4["4. Prefill 执行 (ForwardMode.EXTEND)<br/>只计算未命中的 1096 tokens（若超 chunk 预算则暂存 chunked_req）"]
    TTFT["采样首字 Token (TTFT 达成)<br/>推给 DetokenizerManager，请求并入 running_batch"]
    S5["5. 连续 Decode 循环 (running_batch)<br/>每轮动态新分 1 个 slot_id，CUDA Graph / Overlap Future Token 续跑<br/>DetokenizerManager 按双偏移量持续 SSE 推流"]
    RET["异常分支 A：显存耗尽触发 retract_decode<br/>混布：拼回已生成 token 退回 waiting_queue 重算<br/>PD 分离 D 节点：KV offload 至 CPU 内存"]
    ABORT["异常分支 B：客户端断连触发 AbortReq<br/>标记中止，跳过后续计算立即进入资源清理"]
    S6["6. 终止判定 (process_batch_result)<br/>命中 EOS / Stop String / max_new_tokens / Abort<br/>(Overlap 模式下丢弃多算的 1 个多余 token)"]
    S7["7. KV 归树与资源释放<br/>cache_finished_req 写入完整 Prompt+Output KV<br/>dec_lock_ref 解锁前缀，归还 req_pool_idx，关闭 SSE 流"]

    S1 -->|"ZMQ: TokenizedGenerateReqInput"| S2
    S1 -.->|"带 Grammar 约束"| GRAM -.-> S2
    S2 --> S3
    S3 -->|"准入通过"| S4
    S4 -.->|"未完结 Chunk"| S4
    S4 -->|"最后一个 Chunk 完成"| TTFT
    TTFT --> S5
    S5 -->|"未结束，继续下一轮"| S5
    S5 -.->|"KV 槽位不足且无可驱逐叶子"| RET -.-> S2
    S5 -.->|"客户端取消 / 超时"| ABORT --> S7
    S5 -->|"满足停止条件"| S6
    S6 --> S7
```

### 2.1 七个关键阶段逐一拆解

1. **HTTP 接入与分词（`TokenizerManager`）**  
   请求进入主进程后，`TokenizerManager` 为其创建唯一的请求 ID、`ReqState` 状态对象以及用于等待流式结果的 `asyncio.Event`，并将文本 Prompt 分词为长度为 `4096` 的 `input_ids`，通过 ZMQ 发送 `TokenizedGenerateReqInput` 给调度进程。
2. **调度器收包与入队（`recv_requests`）**  
   在 TP 并行部署下，只有 Rank 0 的 `Scheduler` 读取 ZMQ 套接字，然后广播给所有其他 TP Rank。各 Rank 各自创建完全一致的 `Req` 对象并追加到 `waiting_queue`。（如果请求携带了 JSON Schema / Regex 等结构化约束，会先进入异步 `grammar_queue` 编译 FSM，避免几十毫秒的 CPU 语法编译阻塞主循环，编译完才放回 `waiting_queue`。）
3. **前缀匹配、排序与资源准入（`SchedulePolicy` + `PrefillAdder`）**  
   调度器对 `waiting_queue` 执行 `match_prefix`——本例中前 `3000` 个 token 直接命中 RadixCache，未命中后缀仅剩 `1096` 个 token。随后按 `--schedule-policy`（如 `fcfs` / `lpm` / `dfs-weight`）排序，并交由 `PrefillAdder` 校验并发数、单批 token 预算与可用 KV 槽位数。准入通过后完成三件事：
   - 调用 **`inc_lock_ref`** 锁住命中的 `3000` token 前缀树节点，防止本轮被 LRU 淘汰；
   - 从 `ReqToTokenPool` 分配一行页表索引 `req_pool_idx`；
   - 从 `TokenToKVPoolAllocator` 动态划拨 **`1096` 个空闲 `slot_id`**（与命中的 3000 个槽位拼接进该请求的页表）。
4. **Prefill 计算与首字吐出（达成 TTFT）**  
   调度器将该请求编入 `ForwardMode.EXTEND` 批次送入 `ModelRunner`。
   - 若 `1096` 未超过 `--chunked-prefill-size`（如 4096/8192），一轮即可算完；若遇到超长 Prompt（如 32K）超过单批预算，则本轮只算一个 chunk 并将请求暂存 `chunked_req`（**中间 chunk 不做采样、不吐字**），下一轮继续喂入后续 chunk。
   - 最后一个 chunk 计算完成后，模型对末尾位置做采样产出第 1 个输出 token，调度器将其发往 `DetokenizerManager` 推送首字——**用户侧感知的 TTFT 就在此刻达成**——同时将该请求合并入 `running_batch`。
5. **连续 Decode 与流式输出（决定 ITL / TPOT）**  
   请求进入 `running_batch` 后，每一轮迭代只需动态新划拨 **1 个 `slot_id`** 并写入页表，GPU 通过回放 CUDA Graph 执行单步自回归解码（在默认 Overlap 模式下，CPU 会提前用 Future Token 占坑，GPU 原地替换填空无缝启动下一轮）。每步产出的 token ID 异步发往 `DetokenizerManager`，由其按双偏移量处理多字节 UTF-8 字符边界与停止词前缀缓冲后，再通过 ZMQ 回调主进程唤醒 `asyncio.Event` 完成 SSE 推流。
6. **运行期异常分支（`retract_decode` 抢占 & `AbortReq` 取消）**  
   请求在 Decode 期间并非总能一帆风顺地跑到终点：
   - **显存耗尽抢占（`retract_decode`）**：若某一步全批都需要 `+1` 槽位且 RadixCache 无可驱逐叶子节点，该请求可能被选中撤回。混布模式下，它**已生成的 output token 会被拼回原始 prompt 末尾**并解锁释放 KV，重新塞回 `waiting_queue` 等待后续重新 Prefill；而在 PD 分离的纯 Decode 节点上，则会把 KV Cache 卸载到 CPU 内存稍后加载恢复。
   - **客户端中途断连（`AbortReq`）**：主进程感知连接断开后发送中止消息，调度器标记该请求终止，跳过后续计算并直接进入清理阶段释放显存。
7. **终止判定、KV 归树与资源释放（`process_batch_result`）**  
   `Scheduler` 在每步后处理中优先检查 Stop String 与 EOS（以及是否达到 `max_new_tokens = 512` 或收到 `AbortReq`）。一旦确认终止：
   - 若 Overlap 流水线已经顺手多算了 1 个多余 token，直接丢弃并回收该槽位；
   - 调用 **`cache_finished_req`** 将完整 **「4096 Prompt + 实际 Output」** 的 KV 槽位索引插入 RadixCache（后续同前缀多轮对话即可直接命中复用）；
   - 调用 **`dec_lock_ref`** 解除先前锁住的前缀引用计数（此时这些节点在无人复用后变为可被 LRU 淘汰）；
   - 归还页表行 `req_pool_idx`，向 `DetokenizerManager` 发送终态标识并关闭 SSE 流。

### 2.2 生命周期各阶段与核心延迟指标映射

把生命周期拉通后，线上排查性能抖动时就能精准定位到具体阶段和参数：

| 生命周期阶段 | 直接影响的 SLO 指标 | 典型瓶颈 / Prometheus 信号 | 关键调优旋钮 |
| :--- | :--- | :--- | :--- |
| **1. HTTP 接入与分词** | TTFT | 主进程 CPU 饱和、超大 Prompt 分词耗时、Grammar 编译慢 | 异步 Tokenizer、并发连接上限、检查 `grammar_queue` 堆积 |
| **2. 排队等待（`waiting_queue`）** | TTFT | `sglang:num_queue_reqs` 飙升、`sglang:queue_time_seconds` 变长 | `--schedule-policy`（`lpm` / `dfs-weight` / `shortest-prefill-first`）、扩容实例 |
| **3. 前缀匹配与 Prefill** | TTFT（混部下还会拖慢他人 ITL） | `sglang:cache_hit_rate` 偏低、长 Prompt 单批计算过重 | `--schedule-policy lpm`、Router 缓存亲和路由、`--chunked-prefill-size`、PD 分离 |
| **4. 连续 Decode 循环** | ITL / TPOT、吞吐 | Batch 过小受权重访存限制、或被混部 Prefill 频繁阻塞 | `--enable-mixed-chunk`、`--prefill-decode-interval`、`--max-running-requests`、CUDA Graph |
| **5. 异常 Retract 抢占** | P99 ITL 与 E2E 尾延迟 | `sglang:token_usage` 长期贴近 100%、Retract 次数持续上涨 | 调大 `--schedule-conservativeness`、调低 `--max-running-requests`、开启 HiCache |
| **6. 结束归树与释放** | 后续请求 TTFT、显存稳定性 | 引用计数未释放导致的显存泄漏、PD 分离 P 侧 `inflight_queue` 积压 | 检查客户端断连取消链路、监控 RadixCache 驱逐与可回收比例 |

---

## 三、核心选批逻辑：Prefill-First 连续批处理与三大易混参数

SGLang 采用**连续批处理（Continuous Batching）**，即允许请求在每次迭代粒度上动态加入或退出 Batch。而在每一轮 `get_next_batch_to_run()` 中，SGLang 默认遵循 **Prefill-First（预填充优先）** 策略：

```python
# scheduler.py::get_next_batch_to_run() 简化伪代码
new_batch = self.get_new_batch_prefill()
if new_batch is not None:
    # 只要能构造出新的 Prefill（或未完结 chunk）批次，就优先跑 Prefill
    ret = new_batch
else:
    # 否则对所有活跃请求执行一步 Decode（优先复用 CUDA Graph）
    if not self.running_batch.is_empty():
        ret = self.running_batch
```

执行完一个 Prefill 批次（`ForwardMode.EXTEND`）后，刚刚完成全部 Prompt 预填充的请求会被合并进 `running_batch`；当没有新的 Prefill 批次可组时，调度器才对 `running_batch` 发起一步自回归解码（`ForwardMode.DECODE`），并优先回放预先捕获好的 CUDA Graph 以压低 kernel 启动开销。

### 3.1 三个极易混淆的 Prefill / Decode 控制参数

很多工程师在调优时容易把“开启了 Chunked Prefill”等同于“长 Prompt 会自动让正在 Decode 的请求插队”。实际上，在 SGLang 的默认行为下**并非如此**——以下三个参数各司其职：

| 参数 | 默认状态 | 真实作用与调度行为 |
| :--- | :--- | :--- |
| **`--chunked-prefill-size`** | **默认开启**（按显存自动选取，如 2K–16K tokens；设为 `-1` 关闭） | **本质是显存控制特性**。它将超长 Prompt 切成固定 token 上限的 chunk 分步执行，防止单次前向激活值显存（Activation Memory）爆掉 OOM。但在默认 **Prefill-First** 且未开混合批次时，长请求的各个 chunk 仍会**连续霸占 GPU 直到全部算完**，期间 `running_batch` 中的 Decode 请求仍然要等。 |
| **`--enable-mixed-chunk`** | **默认关闭** | **真正的混合批处理（延迟平滑）开关**。开启后，调度器在构造 Prefill chunk 批次时会调用 `mix_with_running()`，将当前 `running_batch` 中每个活跃 Decode 请求（各贡献 `extend_input_len = 1`）**混入同一个 `EXTEND` 批次**一起前向计算。这样每个 chunk 周期内 Decode 都能推进 1 个 token，既摊薄 Decode 访存开销，又避免尾延迟毛刺。注意：遇到请求需要 `logprobs` 或部分投机解码模式时会自动回退/关闭。 |
| **`--prefill-decode-interval`** | 默认关闭（部分机型/VLM 默认开启） | **显式 Decode 轮数保障**。规定每执行一次 Prefill 批次后，**强制连续执行 $N$ 轮纯 Decode** 再允许接入下一批 Prefill（若当前 `running_batch` 为空则跳过），用于在强流式延迟 SLO 场景下保护 ITL / TPOT。 |

> **小结**：如果你看到“开了 Chunked Prefill，长请求进来时其他流式输出依然卡顿”，先确认有没有开启 `--enable-mixed-chunk` 或配置 `--prefill-decode-interval`——不要把 `--chunked-prefill-size` 当作现成的延迟隔离旋钮。

---

## 四、RadixAttention 缓存感知与等待队列排序策略

SGLang 最具辨识度的设计，是调度器与底层 **RadixCache（基数树 KV Cache）** 的深度联动。

### 4.1 前缀匹配与引用计数加锁

在给等待队列排序和组批前，调度器会对待调度请求执行一次树检索：

1. **`match_prefix`**：沿 Radix Tree 按 token 序列逐段匹配，找出已缓存的最长前缀，得到可复用的 KV 槽位列表与剩余未命中的后缀长度。
2. **`inc_lock_ref` / `dec_lock_ref`（加锁与解锁对称生命周期）**：一旦请求准入并决定复用某条前缀路径，调度器必须调用 `inc_lock_ref` 把对应树节点及其祖先的引用计数加一（只有引用计数为 `0` 的节点才属于“可驱逐（evictable）”范围，防止本轮刚决定复用的前缀在分配新槽位时被 LRU 误删）。等到请求在生命周期末尾**正常完成、`retract_decode` 撤回或 `AbortReq` 取消**时，再调用 `dec_lock_ref` 成对释放锁——此时刚刚通过 `cache_finished_req` 插入树中的完整「Prompt + Output」节点就会立刻可供后续请求命中复用，或在显存紧张时作为合法叶子节点参与 LRU 淘汰。
3. **仅计算未命中后缀**：真正需要分配新 KV 槽位并投入 Prefill 计算的，只有 `extend_input_len = prompt_len - cached_prefix_len` 这部分增量 token。

### 4.2 等待队列排序策略（`--schedule-policy`）

排序策略直接决定了缓存命中率与排队公平性：

- **`fcfs`（First-Come-First-Served，默认）**：先来先服务，CPU 排序开销最低，适合前缀重合度不高或高并发长队列场景。
- **`lpm`（Longest Prefix Match，最长前缀匹配）**：按请求在 Radix Tree 中的已命中前缀长度降序排列，优先调度命中率高的请求。对于包含相同系统提示词、多轮对话历史或 Few-shot 模板的负载，`lpm` 能显著提高缓存复用并降低 TTFT。
  - **防 CPU 退化保护**：每轮为等待队列所有请求做前缀匹配和排序的时间复杂度为 $O(N \times L)$（$N$ 为队列长度，$L$ 为序列长度）。因此当 `waiting_queue` 长度超过 **128** 时，SGLang 会自动退化回 `fcfs`，避免调度 CPU 开销反噬吞吐。
  - 若禁用了 Radix Cache，则强制使用 `fcfs`。
- **`dfs-weight`（深度优先权重排序）**：遍历 Radix Tree，以每个节点子树下挂起的等待请求数量作为权重，优先沿着权重更高的分支做 DFS 调度。非常契合 Tree-of-Thought、多分支并行采样、Agent 探索等共享树状上下文的工作负载。
- **其他可选策略**：还包括 `lof`（最长输出优先）、`shortest-prefill-first`（短 Prefill 优先以压低短请求 TTFT）、`hrrn`（最高响应比优先）、`random` 以及面向 Agent 场景的 `--enable-priority-scheduling`（基于请求优先级字段排序）。

### 4.3 兄弟请求的公共前缀延后合并（Shared Prefix Holdback）

生产中常见一种并发突发：同一时刻有两条新请求同时到达 `waiting_queue`，它们共享一段很长（例如 ≥ 32 tokens）但**尚未写入 Radix Tree** 的新前缀。如果同一轮把两者一起放进 Prefill，两者都会把这段前缀重复算一遍。

SGLang 在准入时会识别这种“未缓存公共前缀兄弟请求”：先放行第一个请求去计算并把前缀写入 Radix Tree，同时将其余兄弟请求**短暂延后一轮**；等到下一轮时，它们就能直接命中刚刚生成的缓存节点，避免冗余计算。

---

## 五、KV Cache 两层分配机制、准入控制与 OOM 抢占（Retract）

理解 SGLang 的显存调度，必须先破除一个常见混淆：**物理显存是启动时静态预分配好的，而逻辑槽位编号（`slot_id`）是运行时每步动态分配的。**

### 5.1 静态物理池 vs 动态逻辑槽位

| 层面 | 对应组件 | 发生时机 | 具体操作 | 形象类比 |
| :--- | :--- | :--- | :--- | :--- |
| **物理显存池** | `TokenToKVPool` + `ReqToTokenPool` | **服务启动时**一次性申请 | 按 `--mem-fraction-static` 算出可用显存，静态分配大块连续 K/V 张量池与请求页表；**运行期不做动态 `cudaMalloc`**，避免碎片与系统调用抖动。 | 开业前一次性盖好拥有 10 万个房间的酒店大楼 |
| **逻辑槽位索引** | `TokenToKVPoolAllocator` | **运行时每一步调度** | 在 CPU 侧维护空闲槽位编号表。Prefill 阶段按未命中后缀长度一次性划拨一组 `slot_id`；Decode 阶段每步只为每个活跃请求新划拨 **1 个 `slot_id`**，写入页表和本轮 `out_cache_loc` 张量，告诉 GPU 把新算出的 K/V 写进大显存池的哪个格子。 | 客人每多住一天，前台动态发一张空房间号房卡 |

系统之所以不在请求到达时按 `max_tokens` 一次性划光所有槽位，是因为很多请求可能生成几十个 token 就提前结束；按步动态划拨逻辑槽位，才能把显存利用率压到极限。

### 5.2 `PrefillAdder` 显存准入控制

在决定本轮能放多少新请求进入 Prefill 时，`PrefillAdder` 会同时校验三道边界：

1. **并发请求数上限**：不超过 `max_running_requests`。
2. **单批计算预算**：不超过 `max_prefill_tokens` / `chunked_prefill_size`。
3. **可用 KV Cache 预算**：
   $$\text{可用槽位} = \text{当前空闲槽位数} + \text{RadixCache 中未加锁可驱逐叶子槽位数}$$
   同时调度器会乘以 **`--schedule-conservativeness`** 保守系数，主动为正在 Decode 的老请求未来继续增长留出余量，尽量避免“新请求放进来后很快把大家一起顶爆”。

### 5.3 Decode 显存耗尽时的两级防线

即便有准入保守系数，由于模型输出长度不可预知，高并发 Decode 阶段仍可能出现剩余槽位不足的情况。此时触发两级处理：

1. **第一级：RadixCache 叶子节点淘汰（Evict）**  
   按 **LRU**（或开启 `--radix-eviction-policy priority` 时按优先级）从基数树**引用计数为 0 的叶子节点**开始逐层向上释放，把已结束历史请求留下的空闲槽位重新放回空闲池。（如果开启了 HiCache，可先异步/同步下沉至 Host CPU 内存或外部存储。）
2. **第二级：`retract_decode`（撤回 / 抢占）**  
   若驱逐完所有可释放缓存仍不够支撑本轮 Decode 的 `+1` 槽位，调度器会从 `running_batch` 中挑选部分请求强行撤回：
   - 释放这些请求当前占用的 KV Cache 槽位，把显存腾给剩余请求继续顺利解码；
   - 在 PD 混布模式下，将被撤回请求**已经生成的 output token 拼接回原始 prompt 末尾**，重新塞回 `waiting_queue`；
   - 等后续显存宽裕时，该请求会再次经历 Prefill（重算/命中部分前缀）继续生成；同时调度器会临时调高保守系数，抑制频繁的“准入 → 爆显存 → 撤回”抖动。

---

## 六、零开销重叠调度（Zero-Overhead Overlap Scheduler）

在传统串行调度循环中，每一轮都必须严格等待上一轮结果返回 CPU：

```text
GPU: [=== Forward t ===]  (空转等待!)  [=== Forward t+1 ===]
CPU:                    [检查EOS/更新树/分槽位/打包Metadata]
```

模型越小时、TP 并行度越大时，单步 GPU Forward 可能只有几毫秒，而 CPU 上的采样检查、Radix Tree 更新、槽位记账、张量打包开销同样可达毫秒级——GPU 会出现肉眼可见的空泡。

### 6.1 One-Batch-Ahead 异步流水线

SGLang 默认开启 **Overlap Scheduler（`event_loop_overlap`）**，将 CPU 调度与 GPU 计算做成**提前一轮（One-Batch-Ahead）**的流水线：

```mermaid
sequenceDiagram
    participant CPU as CPU 调度线程 (Scheduler)
    participant GPU as GPU 计算流 (CUDA Stream)

    Note over CPU,GPU: 提前一轮流水线：用 Future Token 解开数据依赖
    par Step t 执行中
        GPU->>GPU: 执行 Batch t Forward + 采样 (写入 GPU 显存结果表)
    and 同步进行
        CPU->>CPU: 乐观假设 Batch t 未结束，填入 Future Token (-1)
        CPU->>CPU: 提前完成 Batch t+1 槽位分配、元数据构建并下发指令
    end
    GPU-->>GPU: CUDA Event 同步：原地用 Batch t 真实 token 覆盖占位符 -1
    par Step t+1 执行中
        GPU->>GPU: 零停顿启动 Batch t+1 Forward
    and 同步进行
        CPU->>CPU: 异步后处理 Batch t 结果 (检 EOS/Stop、更新 RadixCache)
        CPU->>CPU: 同时调度 Batch t+2
    end
```

### 6.2 核心技巧：Future Token（“先占坑、后填空”）

提前一轮调度面临两个看似“鸡生蛋”的依赖矛盾：
1. **不知道下一轮输入词是什么**：Batch $t$ 还在 GPU 上算着，CPU 不知道最新产出的 token ID；
2. **不知道请求结没结束**：万一 Batch $t$ 刚好吐出 EOS 或触发 Stop String，理论上不该再算 Batch $t+1$。

SGLang 的突破点在于：**CPU 在准备下一轮调度时，其实根本不需要知道具体是哪个词。** 无论上一轮吐出的是 `"好"` 还是 `"坏"`：
- 序列长度一定都是 `+1`；
- 需要新划拨的 KV Cache 槽位数（1 个 `slot_id`）和地址完全一致；
- Attention 算子需要的页表元数据形状完全一致。

因此流程拆成了两段极简配合：

1. **CPU 端先“占坑”**：乐观假设 Batch $t$ 还没结束，在 Batch $t+1$ 的输入张量里写入特殊负数占位符（**Future Token**，例如 `-1`，编码指向 Batch $t$ 的结果索引），照常完成逻辑槽位 `slot_id` 分配、RadixCache 元数据准备，并把计算任务提前提交给 GPU 队列。
2. **GPU 端原地“填空”**：Batch $t$ 算完后，真实 token ID 直接留在 GPU 显存的结果缓冲区里，**不经过 CPU 往返**。借助 CUDA Stream / Event 同步，GPU 在启动 Batch $t+1$ 前执行一个极轻量的原地解析内核，把占位符 `-1` 直接替换为刚算好的真实 token ID，随即无缝启动下一轮计算。
3. **停止条件的延迟清理**：当 Batch $t$ 的结果随后异步传回 CPU，如果 CPU 发现某条请求其实已经在 Batch $t$ 触发了 EOS 或 Stop String，它只需把 GPU 多算的那 **1 个多余 token 丢弃不发给用户**，并正常回收槽位即可。

一句话总结：**用请求结束时最多白算 1 个 token 的极小代价，换取整个生成过程成百上千步里 GPU 几乎零等待。**

---

## 七、切换到 PD 分离后，主干调度机制哪些变了？

在另一篇文章《[PD 分离（Prefill-Decode Disaggregation）原理与工程实践](/2026/12/09/pd-disaggregation/)》中，我们讨论了为什么要把 Prefill 和 Decode 拆到独立集群，以及跨机 KV 传输与异构重排。如果回到调度器视角，开启 `--disaggregation-mode prefill / decode` 后，前文提到的主干机制会发生如下变化：

| 机制 / 参数 | PD 混布模式（默认） | PD 分离 - Prefill 节点 | PD 分离 - Decode 节点 |
| :--- | :--- | :--- | :--- |
| **连续批处理 (Continuous Batching)** | 有（P/D 交替执行） | **有**（纯 P 动态进出） | **有**（纯 D 动态并入/退出） |
| **Prefill-First 优先级仲裁** | 有 | **无**（只有 P） | **无**（只有 D） |
| **`--chunked-prefill-size`** | 有效（控单批显存峰值） | **依然有效**（防长 Prompt 激活值 OOM / 支持 PP 流水线切分） | 无效（不跑 Prefill） |
| **`--enable-mixed-chunk`** | 可选开启（降 Decode 尾延迟） | **无意义**（无 Decode 请求可混） | **无意义**（无 Prefill 请求可混） |
| **`--prefill-decode-interval`** | 可选开启（保 Decode ITL） | **无意义** | **无意义** |
| **OOM 抢占（`retract_decode`）** | 丢弃 KV，回退队列重新 Prefill | 不涉及 Decode | **Offload KV 到 CPU 内存**（`offload_kv_cache`），显存缓解后 `load_kv_cache` 恢复 |

两点最容易被误解的细节值得特别强调：

1. **`--chunked-prefill-size` 在纯 Prefill 节点上依然有用**：正因为它本质上是防激活值 OOM 的显存保护开关，哪怕没有 Decode 竞争，一个 64K / 128K 的超长 Prompt 在 P 节点上仍需要分块执行。
2. **D 节点的 `retract_decode` 不再重算**：由于 SGLang 的纯 Decode 节点没有本地 Prefill 路径，当 D 侧显存吃紧时，不能像混布那样简单地把请求踢回去重做 Prefill，而是会将被撤回请求的 KV Cache **直接卸载至 Host CPU 内存**，待显存释放后再加载回来续算。

---

## 八、源码阅读路线与进阶专题索引

如果你想结合 SGLang 源码（`python/sglang/srt/` 目录）逐行对照本文内容，推荐按以下顺序切入：

| 阅读顺序 | 文件路径 | 关注重点 |
| :--- | :--- | :--- |
| 1 | `managers/scheduler.py` | `event_loop_normal` / `event_loop_overlap` 主循环与 `get_next_batch_to_run` |
| 2 | `managers/schedule_policy.py` | `PrefillAdder` 显存准入、`fcfs` / `lpm` / `dfs-weight` 排序与 `lpm > 128` 退化逻辑 |
| 3 | `managers/schedule_batch.py` | `Req`、`ScheduleBatch` 状态流转、`mix_with_running` 与 `retract_decode` |
| 4 | `managers/tp_worker_overlap_thread.py` | Overlap 异步执行线程、CUDA Stream/Event 同步与 Future Token 原地解析 |
| 5 | `mem_cache/radix_cache.py` | `match_prefix`、引用计数 `inc_lock_ref` / `dec_lock_ref` 与 LRU / Priority 淘汰 |
| 6 | `disaggregation/prefill.py` & `decode.py` | PD 分离多级队列状态机（bootstrap / prealloc / inflight / transfer）与 KV Offload |

### 后续值得继续深挖的进阶调度专题

掌握主干骨架后，生产环境里真正拉开性能差距的往往集中在下面五个方向（后续视情况逐篇展开）：

- **大规模并行协同调度**：DP Attention（DeepSeek MLA + MoE）下的跨 Rank 状态对齐、`--enable-prefill-delayer` 防拖慢机制、TBO 双批次重叠以及 PP 动态分块。
- **PD 分离队列状态机与反压**：P 侧 `inflight_queue` 锁显存反压、D 侧 `prealloc_queue` / `transfer_queue`、客户端断连双端资源回收与 CPU Offload 恢复。
- **高级推理特性耦合**：Speculative Decoding（动态接受长度与多槽位回滚）、XGrammar 异步语法编译队列（`grammar_queue`）、HiCache 多级缓存异步预取、VLM 与 Multi-LoRA 聚合组批。
- **集群路由层调度**：Rust 实现的 `sglang-router` 如何维护近似 Radix Tree，并在缓存亲和与负载均衡阈值之间动态切换。
- **线上调优与可观测指标**：Prometheus 核心指标（`sglang:num_queue_reqs`、`sglang:queue_time_seconds`、`sglang:token_usage`、Retract 次数、`sglang:cache_hit_rate`）与 TTFT / ITL 权衡策略。
