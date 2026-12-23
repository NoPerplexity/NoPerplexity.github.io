---
title: "SGLang 性能压测（Benchmark）深度解析：泊松流量建模、异步发包、数据集构造与核心指标"
date: 2026-12-23 17:00:00
categories:
  - LLM Inference
tags:
  - SGLang
  - Benchmark
  - Poisson Process
  - asyncio
  - aiohttp
  - TTFT
  - TPOT
  - ITL
---

在 LLM 推理工程中，静态算子测速只能告诉你单次前向的理论上限，而线上服务的真实体验取决于**动态请求到达、排队拥塞、连续批处理（Continuous Batching）、前缀缓存复用以及网络流式推流**的综合表现。如果压测方式本身脱离真实流量特征，得出的 TTFT、TPOT 和吞吐数字往往会严重失真。

本文系统拆解 SGLang 的在线服务压测机制（核心为 `sglang.bench_serving`，新版中也整合在 `sglang.benchmark.serving` / `server_traffic` 下），按以下六个部分展开：

1. **SGLang 压测工具全景**：四层基准测试脚本的定位与适用场景。
2. **流量如何建模：泊松分布与指数分布**：为什么压测代码里写的是 `exponential`，以及开环与闭环的本质区别。
3. **单线程高并发发包架构：`asyncio + aiohttp`**：异步事件循环如何驱动 SSE 流式压测、端到端流程图与客户端瓶颈。
4. **请求内容与长度构造**：常见数据集模式、`--random-range-ratio` 与 `ignore_eos` 两个极易踩坑的默认开关。
5. **核心指标拆解**：请求流式时间轴、吞吐指标，以及 TTFT、TPOT 与 ITL 的差异和诊断价值。
6. **实战命令模板与压测避坑 Checklist**：可直接复用的命令与规范化验证清单。

<!-- more -->

---

## 一、SGLang 压测工具全景：四层脚本各测什么

SGLang 仓库内置了四个层级的基准测试入口，从纯 GPU 前向逐步逼近完整的线上 HTTP 服务：

| 脚本名称 | 经过 HTTP / SSE | 包含调度器 | 流量形态 | 典型用途 |
| :--- | :---: | :---: | :--- | :--- |
| **`bench_one_batch`** | 否 | 否 | 单个静态 Batch | 隔离测量纯 GPU 前向（Prefill / Decode）算子与 CUDA Graph 速度 |
| **`bench_one_batch_server`** | 是 | 是 | 单批同时打入 | 测单批静态请求在完整服务端上的端到端表现 |
| **`bench_offline_throughput`** | 否 | 是 | 离线一次性灌入 | 跳过网络协议栈，评估引擎在离线批处理下的极限吞吐 |
| **`bench_serving`**（新版 `sglang.benchmark.serving` / `server_traffic`） | **是** | **是** | **动态异步到达（支持泊松 / 突发 / 限并发）** | **最贴近线上真实流量，评估 TTFT / TPOT / ITL 与吞吐** |

其中 `bench_serving` 本质上是一个基于 Python `asyncio` + `aiohttp` 的**异步压测客户端**，向已经启动的 SGLang Server（`launch_server`）发送真实的 HTTP 流式（SSE）请求。日常做服务端选型、参数调优和 SLA 验证时，最核心的工具就是它。

---

## 二、流量如何建模：泊松分布与指数分布

假设我们要模拟 **100 个请求**打向 SGLang 服务。最直接的疑问是：**这 100 个请求应该按什么时间节奏发出去？**

### 2.1 泊松分布的直觉与公式

现实中大量独立用户随机点击“发送”访问大模型服务时，通常将其建模为**泊松过程（Poisson Process）**。**泊松分布（Poisson Distribution）**回答的是这样一个问题：

> 已知某件事平均每单位时间发生 $\lambda$ 次，且每次发生彼此独立、完全随机，那么在固定的一段时间里，它**实际恰好发生 $k$ 次**的概率是多少？

它特别适合描述在线推理流量，因为只需满足三个很自然的条件：

1. **彼此独立**：用户 A 何时发起提问，不影响用户 B 何时发起提问。
2. **平均速率恒定**：在压测时间窗口内，整体平均到达率 $\lambda$（即 QPS）大致稳定。
3. **非同步扎堆**：大家不是约定在同一毫秒同时发送，而是各自随机到达。

泊松分布只有一个参数 $\lambda$（平均发生次数），在单位时间内恰好到达 $k$ 次（$k = 0, 1, 2, \dots$）的概率质量函数为：

$$P(X = k) = \frac{\lambda^k e^{-\lambda}}{k!}$$

以平均每秒到达 **$\lambda = 5\text{ req/s}$** 的 LLM 服务为例，任意 1 秒内实际涌入的请求数概率分布如下：

- **0 个请求**（短暂空闲）：$P(X=0) \approx 0.7\%$
- **3 个请求**：$P(X=3) \approx 14.0\%$
- **5 个请求**（恰好等于均值）：$P(X=5) \approx 17.5\%$
- **8 个请求**（局部小高峰）：$P(X=8) \approx 6.5\%$
- **10 个及以上请求**（突发拥堵）：$P(X \ge 10) \approx 3.2\%$

泊松分布有一个核心性质：**均值 = 方差 = $\lambda$**（标准差为 $\sqrt{\lambda}$）。这意味着即使平均 QPS 只有 5，流量也**绝不是每秒稳稳来 5 个**，而是天然地忽疏忽密——有时连续几百毫秒冷清，有时 1 秒内突然挤进八九个请求，形成真实的**随机微突发（micro-burst）**。

### 2.2 为什么压测代码里写的是 `exponential`？

翻看 `bench_serving` 源码时，很多人会疑惑：不是说用泊松分布吗，怎么代码里调的是 `np.random.exponential`（**指数分布**）？

答案是：**泊松分布与指数分布是同一个泊松过程的一体两面**，只是观察视角不同：

| 观察视角 | 提出的问题 | 服从的概率分布 | 变量类型 |
| :--- | :--- | :--- | :--- |
| **数个数** | 固定 **1 秒**内，总共到达了几个请求？ | **泊松分布**（均值 $\lambda$） | 离散（$0, 1, 2, \dots$） |
| **量间隔** | 相邻**两个请求之间**，间隔了多少秒？ | **指数分布**（均值 $1/\lambda$） | 连续（如 $0.02\text{ s}, 0.35\text{ s}$） |

数学上这两者严格等价：只要相邻请求的发送间隔独立服从均值为 $1/\lambda$ 的指数分布，把它们画在时间轴上，任意截取 1 秒统计落入的请求数，就严格服从参数为 $\lambda$ 的泊松分布。

在发包逻辑上，只需要每次等待一个指数分布采样出的时间间隔即可：

```python
interval = np.random.exponential(1.0 / request_rate)
await asyncio.sleep(interval)
```

指数分布的概率密度在 0 附近最高、向右指数衰减——**短间隔非常常见，偶尔夹杂较长间隔**。例如当 $\lambda = 5\text{ req/s}$（平均间隔 $0.2\text{ s}$）时，相邻两个请求间隔不足 $0.1\text{ s}$ 的概率高达：

$$P(T < 0.1) = 1 - e^{-5 \times 0.1} = 1 - e^{-0.5} \approx 39.3\%$$

### 2.3 为什么不用“匀速发包”？

如果压测改成每 $0.2\text{ s}$ 精准发 1 个请求（匀速 $5\text{ req/s}$），服务器刚处理完前一个请求的 Prefill 或空闲下来，下一个请求才慢悠悠到达，队列几乎不会堆积。这样测出的 **TTFT 和 P99 延迟会异常好看，但严重脱离线上实际**。

用泊松过程制造微突发，才会真正考验调度器的排队策略、连续批处理（Continuous Batching）以及 Prefill / Decode 之间的抢占与插队行为。

### 2.4 三种经典发包控制模式

SGLang 通过 `--request-rate` 与 `--max-concurrency` 组合出三种常用压测模式：

| 模式 | 参数设置 | 发包特征 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **开环泊松测试**（Open-loop） | `--request-rate <有限值>`（如 `4`） | 按指数间隔持续异步发包，不等待前序请求返回 | 模拟真实线上流量，评估不同 QPS 下的延迟与 SLA 达标率 |
| **突发极限吞吐**（Burst） | `--request-rate inf`（默认） | $t=0$ 时刻把全部请求瞬间发出，直接打满队列 | 测服务端在无节流情况下的最大吞吐能力 |
| **闭环固定并发**（Closed-loop） | `--request-rate inf --max-concurrency N` | 通过信号量维持恰好 $N$ 个在途（in-flight）请求 | 扫描并发档位（如 1 / 8 / 32 / 64），绘制吞吐–延迟权衡曲线 |

---

## 三、单线程高并发发包架构：`asyncio + aiohttp`

确定了发包节奏后，压测客户端需要解决一个工程问题：**如何同时发出几十上百个 HTTP 流式连接，而且在接收 token 的同时不阻塞后续请求的准时发送？**

SGLang 选择了 Python 高并发网络编程的经典组合 **`asyncio + aiohttp`**：

- **`asyncio`（调度总管）**：Python 内置的异步编程框架，基于**单线程事件循环（Event Loop）**与 `async / await` 协程语法。只要某个请求进入 I/O 等待（比如等 `asyncio.sleep(interval)`，或等服务端吐出下一个 SSE chunk），事件循环立刻挂起当前任务并切换到下一个任务，无需为每个请求创建操作系统线程。
- **`aiohttp`（异步 HTTP 客户端）**：区别于同步阻塞的 `requests`，`aiohttp` 原生支持 `asyncio`，能在单线程内同时维持大量长连接，一边按泊松节奏发新包，一边在每一条流式连接吐字时立刻打上高精度时间戳。

打个通俗比方：**同步 `requests`** 像死板的服务员，给 1 号桌下单后必须站在厨房门口死等所有菜上齐，才去服务 2 号桌；想并发 100 桌就得雇 100 个服务员（多线程）。**`asyncio + aiohttp`** 则像一位极熟练的服务员，把单子按节奏陆续递进厨房，哪桌出了一道菜（吐出一个 token）就立刻记下时间并切去盯下一桌，一个人就能稳住上百条并发流。

### 3.1 `bench_serving` 端到端压测流程

```mermaid
flowchart TB
    A["1. 预构造请求池<br/>按 --dataset-name 生成 N 条 Prompt 与目标输出长度"]
    B["2. Warmup 与缓存重置<br/>执行 --warmup-requests 预热 / 可选调用 /flush_cache"]
    C["3. 泊松节拍生成器<br/>exponential(1 / rate) 采样间隔并 await asyncio.sleep"]
    D["4. 并发闸门控制<br/>asyncio.Semaphore(max_concurrency) 限制在途请求数"]
    E["5. 异步流式收包打点<br/>asyncio.create_task + aiohttp 发送 SSE 请求并记录 t0 / t1 / ti / tn"]
    F["6. 指标聚合与报告<br/>汇总吞吐、TTFT、TPOT、ITL、E2E 并可选输出 JSONL"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
```

### 3.2 发包主循环核心伪代码

下面这段精简伪代码展示了泊松生成器、`Semaphore` 并发控制和 `create_task` 异步派发是如何配合工作的：

```python
async def get_request(requests, request_rate):
    for req in requests:
        yield req
        if request_rate == float("inf"):
            continue
        # 从均值为 1 / request_rate 的指数分布采样等待间隔
        interval = np.random.exponential(1.0 / request_rate)
        await asyncio.sleep(interval)


async def benchmark(requests, request_rate, max_concurrency):
    sem = asyncio.Semaphore(max_concurrency) if max_concurrency else None

    async def limited_send(req):
        if sem is None:
            return await send_stream_request(req)
        async with sem:
            return await send_stream_request(req)

    tasks = []
    async for req in get_request(requests, request_rate):
        # 异步丢进事件循环，不等上一个请求完成就继续按节奏发下一个
        tasks.append(asyncio.create_task(limited_send(req)))

    return await asyncio.gather(*tasks)
```

> **工程避坑：注意单进程客户端本身的 CPU 瓶颈**  
> `asyncio + aiohttp` 运行在单核单进程的 Python 事件循环中。如果在超高 QPS、上千并发、高速流式吐字的压测场景下，单进程光是解析 JSON 和处理回调就可能打满 1 个 CPU 核，导致**客户端自己先发生排队阻塞**，报告出来的 TTFT 和 ITL 反而比服务端真实耗时更高。做高强度压测时，务必观察客户端 CPU 使用率；必要时拆分成多个压测进程（各发一半流量）或改用 Go/Rust 压测端做交叉验证。

---

## 四、请求内容与长度构造：数据集模式与常见踩坑

这 100 个请求的输入内容和输入/输出长度，主要由 `--dataset-name` 决定：

| 数据集模式 | 内容来源与特征 | 适用场景 |
| :--- | :--- | :--- |
| **`sharegpt`**（默认） | 从开源 ShareGPT 真实人类–AI 对话抽样，长度呈长尾分布 | 贴近真实通用对话的长度分布评估 |
| **`random`** | 从 ShareGPT 的 token 空间随机抽样拼装文本（避免完全异常的分词） | 可控输入/输出长度的常规性能基准测试 |
| **`random-ids`** | 直接随机生成整数 token ID，**无需下载 ShareGPT** | 内网/离线环境下的可控长度压测 |
| **`generated-shared-prefix`** | 合成 $G$ 组共享长 System Prompt + 各自不同的短问题 | 专门评估 **RadixAttention** 等前缀缓存复用收益 |
| 其他专用模式 | `image` / `mmmu`（多模态）、`speed-bench`（投机解码）、`agentic-trace`（多轮 Agent 回放） | 针对视觉模型、SD 或多轮工具调用场景的专项压测 |

### 4.1 共享前缀缓存与 `--flush-cache`

在《[SGLang 推理引擎调度主干解析](/2026/12/22/sglang-scheduler-core/)》中我们拆解过，SGLang 的核心竞争力之一是 **RadixAttention** 前缀树复用。纯 `random` 请求之间几乎没有公共前缀，无法体现缓存命中带来的 Prefill 加速。

使用 `generated-shared-prefix` 时，可以精确控制组数（`--gsp-num-groups`）、每组请求数（`--gsp-prompts-per-group`）、共享系统提示词长度（`--gsp-system-prompt-len`）、短问题长度（`--gsp-question-len`）和输出长度（`--gsp-output-len`），还能通过 `--gsp-group-distribution` 选择 `uniform`（均匀）或 `zipf`（热点分布，模拟少数高频 Agent/Prompt 吃掉大部分流量）。

另外，如果要做**严格冷缓存对比**（确保不受预热或其他实验残留 KV Cache 影响），可以加上 `--flush-cache`——脚本会在 Warmup 结束后自动调用服务端的 `/flush_cache`（SGLang）或 `/reset_prefix_cache`（vLLM）。

### 4.2 两个最容易让压测结果“失真”的默认开关

#### 坑点一：`--random-range-ratio` 默认为 `0.0`

在 `random` / `random-ids` 模式下，每条请求的实际长度是在区间 $[\lfloor L \times \text{ratio} \rfloor,\ L]$ 内**均匀随机采样**的：

- 如果你只写了 `--random-input-len 1024`，但忘了传 `--random-range-ratio`，在默认值 `0.0` 下，每条请求的输入长度其实是从 $[1, 1024]$ 随机抽的——**100 条请求的平均输入长度只有约 512**，报告里写的却是 `1024`，实际工作量少了一半。
- 若想让 100 条请求**严格固定为 1024 输入、256 输出**，务必显式加上 **`--random-range-ratio 1.0`**。

#### 坑点二：`ignore_eos` 默认开启

合成的 `random` Prompt 往往语义不通，模型如果正常遵循 `<eos>` 结束符，很可能吐出几个 token 就提前结束，导致 Decode 阶段的算力和显存带宽根本测不准。因此 `bench_serving` 默认会向服务端传递 `ignore_eos=True`，强迫每个请求老老实实生成满指定的目标输出长度。只有在刻意模拟真实自然终止分布时，才需要显式加上 `--disable-ignore-eos`。

---

## 五、核心指标拆解：吞吐、TTFT、TPOT 与 ITL

因为 `bench_serving` 采用 SSE 流式请求，客户端可以对每一条请求精确记录四个关键时间点：

```text
发出请求       收到第 1 个 chunk       收到第 i 个 chunk       收到最后 1 个 chunk
   |                  |                      |                       |
   t0 ----------------t1 ---- t2 ---- ... ---ti --- ti+1 --- ... ----tn
   |<----- TTFT ----->|        |<-- ITL -->|
   |<------------------------- E2E Latency ------------------------->|
```

基于这些时间戳与 token 统计，报告输出的核心指标可以分为两类：

| 指标 | 计算口径 | 反映的系统维度 |
| :--- | :--- | :--- |
| **Request Throughput** (`req/s`) | 成功请求总数 / 压测总墙钟时间 | 服务整体 QPS 承载能力 |
| **Input / Output / Total Token Throughput** (`tok/s`) | 对应总 token 数 / 压测总墙钟时间 | 算力（Prefill）与显存带宽（Decode）综合吞吐 |
| **E2E Latency** (`ms`) | $t_n - t_0$ | 单个请求从发出到完全吐完的端到端耗时 |
| **TTFT**（Time to First Token, `ms`） | $t_1 - t_0$ | **排队等待 + Prefill 计算 + 网络往返**耗时（首字体验） |
| **TPOT**（Time per Output Token, `ms`） | $\dfrac{\text{E2E} - \text{TTFT}}{\text{output\_len} - 1}$ | 单个请求除首字外的**平均吐字速度** |
| **ITL**（Inter-Token Latency, `ms`） | 所有相邻流式 chunk 的间隔 $t_{i+1} - t_i$（全量池化） | 逐次吐字的**流畅度与卡顿毛刺** |

### 重点区分：为什么有了 TPOT 还要看 ITL？

- **TPOT 是“请求级平均值”**：假设某个请求生成 256 个 token，前面 255 个 token 每 20 ms 吐一个，但中间被一批超长新请求的 Prefill 插队阻塞了 1.5 秒。摊平到 255 个间隔后，它的 TPOT 只有约 25.8 ms，看起来非常健康。
- **ITL 保留了每一次间隔的原始分布**：同样的卡顿会直接让 **P99 ITL / Max ITL** 飙升到 1500 ms，哪怕 Median ITL 依然是 20 ms。

因此，在调优 `--chunked-prefill-size`、`--enable-mixed-chunk` 或排查显存吃紧引发的 `retract_decode` 抢占时，**P99 / Max ITL 是最敏感的“地震仪”**。

---

## 六、实战命令模板与压测避坑 Checklist

下面给出三条最常用、可直接复制运行的压测命令模板：

### 模板 1：100 个请求，泊松开环到达，严格定长（1024 输入 / 256 输出）

```bash
python3 -m sglang.bench_serving \
  --backend sglang \
  --dataset-name random \
  --num-prompts 100 \
  --random-input-len 1024 \
  --random-output-len 256 \
  --random-range-ratio 1.0 \
  --request-rate 4 \
  --seed 42
```

### 模板 2：闭环固定 16 并发，测满载吞吐与延迟表现

```bash
python3 -m sglang.bench_serving \
  --backend sglang \
  --dataset-name random-ids \
  --num-prompts 256 \
  --random-input-len 1024 \
  --random-output-len 256 \
  --random-range-ratio 1.0 \
  --request-rate inf \
  --max-concurrency 16 \
  --warmup-requests 16 \
  --flush-cache
```

### 模板 3：RadixAttention 共享前缀缓存压测（热点 Zipf 分布）

```bash
python3 -m sglang.bench_serving \
  --backend sglang \
  --dataset-name generated-shared-prefix \
  --gsp-num-groups 16 \
  --gsp-prompts-per-group 8 \
  --gsp-system-prompt-len 2048 \
  --gsp-question-len 128 \
  --gsp-output-len 256 \
  --gsp-group-distribution zipf \
  --gsp-zipf-alpha 1.2 \
  --request-rate 8 \
  --flush-cache
```

### 压测避坑 Checklist

1. **做足 Warmup**：默认的 `--warmup-requests 1` 往往不够覆盖 CUDA Graph、算子 JIT 编译和内存池稳定，建议调大到 `8~16` 条。
2. **明确缓存状态**：冷缓存基准记得加 `--flush-cache`；前缀复用压测则保留预热状态并在报告里写明缓存策略。
3. **固定 `--seed`**：确保多组对照实验（例如对比 SGLang 参数或对比 BF16 vs FP8）跑的是完全一致的长度分布与泊松到达序列。
4. **显式声明 `--random-range-ratio`**：定长测试务必传 `1.0`，或者在报告中同时记录实际的 `Total input tokens` / `Total generated tokens`。
5. **盯紧客户端 CPU**：单进程 `asyncio + aiohttp` 在超高并发下若打满单核，测出的 TTFT / ITL 会被客户端排队污染。
6. **交叉查看服务端日志与 GPU 状态**：高负载压测时关注 GPU 温度与降频（thermal throttling），同时结合服务端日志或 Prometheus 指标确认是否出现队列积压或 OOM `retract_decode` 抢占。
