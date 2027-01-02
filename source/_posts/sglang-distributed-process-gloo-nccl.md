---
title: "SGLang 分布式进程通信全解：Gloo、NCCL 与多进程协同架构"
date: 2027-01-02 11:15:00
categories:
  - LLM Inference
  - Distributed Inference
tags:
  - SGLang
  - Gloo
  - NCCL
  - Distributed
  - Tensor Parallelism
  - PyTorch Distributed
---

在多卡、多机大模型推理引擎中，我们平时聊得最多的是 **NCCL**——NVLink 带宽打了多少、AllReduce 延迟降了几微秒、RDMA 跑满没有。但只要你真正读过 SGLang 源码，或者踩过多机部署启动卡死的坑，就会发现另一个几乎无处不在的名字：**Gloo**。

很多同学在第一次看 SGLang 的 TP（张量并行）实现时都会产生一连串疑问：
- 既然已经有高速的 NCCL 了，为什么还要多维护一套 Gloo？
- 单机 8 卡 TP 启动了 8 个 Scheduler 进程，请求是怎么从 Rank 0 分发到其他 7 张卡的？是谁算 Prefix Cache？
- 为什么代码里搜 `"gloo"` 几乎搜不到，但报错堆栈里却动不动冒出 `third_party/gloo/gloo/transport/tcp/pair.cc`？
- Gloo 底层到底走的什么协议？为什么不能直接用 ZMQ 或共享内存替代？

本文把这些问题一次性讲透，结合 SGLang（`python/sglang/srt/`）的真实工程实现，系统拆解以下五个部分：

1. **Gloo 与 NCCL 的本质关系与底层协议**：两者在分布式系统中的定位分工，以及 Gloo 在 PyTorch/SGLang 中的真实传输协议。
2. **SGLang 分布式进程拓扑（以单机 8 卡 TP 为例）**：剖析 SGLang 独特的“对等确定性多调度器”架构，并与 vLLM 的中心调度器模式做对比。
3. **为什么必须用 Gloo 广播请求？**：从 CPU/GPU 重叠执行、强一致集合语义与跨机扩展三个维度，对比 NCCL、ZMQ 与共享内存（SHM）。
4. **深入源码：`GroupCoordinator` 双后端与建链配合**：梳理 Gloo 如何帮 NCCL / `CustomAllreduce` 完成 Bootstrap，以及最新版源码中请求广播的完整调用链。
5. **多机部署与线上排障指南**：盘点 `GLOO_SOCKET_IFNAME`、`connectFullMesh`、调度分叉导致 NCCL 死锁等高频问题的定位思路。

<!-- more -->

---

## 一、Gloo 与 NCCL 的本质关系与底层协议

在 PyTorch 的 `torch.distributed` 体系里，**Gloo** 和 **NCCL** 是最常用的两个底层集合通信后端（Collective Communication Backend）。

如果用一句话概括它们的关系：
> **在架构上是“并列兄弟”（都提供 Broadcast、AllReduce、AllGather、Barrier 等集合通信原语），但在实际大规模 GPU 系统中是“黄金搭档”（NCCL 管 GPU 高速数据面，Gloo 管 CPU 控制面与初始化建链）。**

### 1.1 核心差异对比

| 维度 | NCCL | Gloo |
| :--- | :--- | :--- |
| **主导方** | NVIDIA | Meta (Facebook) |
| **主战场** | **NVIDIA GPU**（显存间高吞吐张量通信） | **CPU**（内存间控制消息、元数据、Python 对象同步） |
| **硬件加速** | 深度优化 NVLink / NVSwitch / PCIe / GPUDirect RDMA | 常规内核态网络（TCP/IP） |
| **操作系统** | 仅限 Linux | Linux / macOS / Windows |
| **流绑定与容错** | 绑定 CUDA Stream，异常易 Hang 或污染上下文 | 跑在 CPU 侧，超时与异常更容易捕获和隔离 |
| **典型用途** | 模型前向/反向的大张量同步（激活值、梯度、权重） | 调度请求同步、建链握手、配置与异常状态广播 |

### 1.2 Gloo 底层走的什么协议？

在 PyTorch 和 SGLang 的默认部署中，**Gloo 走的是标准的 TCP/IP 协议**（Linux 下基于 `epoll` 驱动的点对点 Socket）。整个生命周期分为两步：

1. **建链阶段（Rendezvous）**：各进程先通过 PyTorch 的 `TCPStore`（监听在 `--dist-init-addr` 或单机随机分配的 `nccl_port`）交换彼此的 IP 和通信端口。
2. **通信阶段（Transport）**：Gloo 在组内 Rank 之间建立点对点的 **TCP 连接**（这也是报错堆栈中高频出现 `gloo/transport/tcp/pair.cc` 的原因）：
   - **单机多卡**：走本机内核态 TCP 协议栈（通过 `127.0.0.1` 或本机网卡 IP 通信，数据不经过物理网线，但仍走内核 Socket 缓冲区）。
   - **多机多卡**：走节点间以太网 TCP/IP（动态高端口），因此需要防火墙放通节点间 TCP 端口，并配置 `GLOO_SOCKET_IFNAME` 绑定互通网卡。

> **补充：Gloo 支持 RDMA 吗？**
> Gloo 开源库本身抽象了三种 Transport：`tcp` / `tcp_tls`（Linux 默认）、`uv`（基于 `libuv` 的 TCP，用于 Windows/macOS）以及 `ibverbs`（InfiniBand / RoCE RDMA）。但 PyTorch 官方发行版默认编译只启用 TCP/libuv——因为高速 RDMA 带宽主要留给 NCCL 跑 GPUDirect RDMA，CPU 控制面小消息走标准 TCP 已经足够快且最稳定。

---

## 二、SGLang 分布式进程拓扑：对等确定性多调度器

理解 SGLang 里 Gloo 和 NCCL 如何配合，最直观的方式就是看**单机 8 卡 TP=8** 下，一条请求到底是怎么穿过各个进程的。

很多人容易下意识以为：*“Rank 0 收到请求后，先算好 Prefix Cache 和 Batch 计划，再用 Gloo 把调度结果发给另外 7 张卡。”*
**注意：这其实是 vLLM 的中心调度器思路，SGLang 的顺序刚好相反！**

在 SGLang 中，每张 GPU 对应一个独立的 `Scheduler` 进程（TP0 ~ TP7），**每个进程内存里都维护着一份完整的 `waiting_queue` 和 `RadixCache`（前缀树）**。TP0 收到新请求后，**先不查缓存、先不组批，而是直接把原始请求广播给 TP1 ~ TP7**，随后 8 个进程各自在本地独立完成确定性调度。

<div style="margin:1.5em 0;border:1px solid #d0d7de;border-radius:8px;background:#ffffff;overflow:hidden;box-shadow:0 1px 3px rgba(16,24,40,0.06);font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Hiragino Sans GB','Microsoft YaHei',sans-serif;">
  <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;padding:10px 16px;background:#f6f8fa;border-bottom:1px solid #d0d7de;">
    <span style="font-size:13.5px;font-weight:600;color:#1f2328;">SGLang 单机 8 卡 TP=8 多进程通信全景（ZMQ + Gloo + NCCL）</span>
    <span style="display:flex;flex-wrap:wrap;gap:12px;font-size:11.5px;color:#57606a;">
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#e0f2fe;border:1px solid #0284c7;display:inline-block;"></span>前端 / IPC (ZMQ)</span>
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#dcfce7;border:1px solid #16a34a;display:inline-block;"></span>控制面 (Gloo / TCP)</span>
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#ffedd5;border:1px solid #ea580c;display:inline-block;"></span>数据面 (NCCL / NVLink)</span>
    </span>
  </div>
  <div style="overflow-x:auto;-webkit-overflow-scrolling:touch;padding:14px 12px 12px 12px;background:#ffffff;">
    <svg viewBox="0 0 920 420" width="100%" style="min-width:720px;display:block;height:auto;" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0284c7"/>
        </marker>
        <marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#16a34a"/>
        </marker>
        <marker id="arr-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#ea580c"/>
        </marker>
        <marker id="arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#64748b"/>
        </marker>
      </defs>

      <!-- Top Row: Frontend & Detokenizer -->
      <rect x="40" y="16" width="260" height="58" rx="8" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.5"/>
      <text x="170" y="38" text-anchor="middle" font-size="13" font-weight="600" fill="#0c4a6e">TokenizerManager（主进程）</text>
      <text x="170" y="58" text-anchor="middle" font-size="11.5" fill="#0369a1">HTTP 接入 / 分词 -&gt; TokenizedReqInput</text>

      <rect x="620" y="16" width="260" height="58" rx="8" fill="#f1f5f9" stroke="#64748b" stroke-width="1.5"/>
      <text x="750" y="38" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b">DetokenizerManager（独立进程）</text>
      <text x="750" y="58" text-anchor="middle" font-size="11.5" fill="#475569">增量反分词 -&gt; 推回主进程流式输出</text>

      <!-- ZMQ arrows -->
      <line x1="170" y1="74" x2="170" y2="122" stroke="#0284c7" stroke-width="2" marker-end="url(#arr-blue)"/>
      <rect x="178" y="84" width="136" height="24" rx="4" fill="#f0f9ff" stroke="#bae6fd" stroke-width="1"/>
      <text x="246" y="100" text-anchor="middle" font-size="11" font-weight="600" fill="#0284c7">ZMQ (仅发给 TP0)</text>

      <path d="M 190 128 C 230 92, 540 92, 620 55" fill="none" stroke="#64748b" stroke-width="1.6" stroke-dasharray="5,3" marker-end="url(#arr-slate)"/>
      <rect x="370" y="72" width="180" height="22" rx="4" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>
      <text x="460" y="87" text-anchor="middle" font-size="11" fill="#475569">仅 TP0 回传采样出的 token_ids</text>

      <!-- Scheduler Rank Boxes -->
      <!-- TP0 -->
      <rect x="40" y="128" width="230" height="156" rx="8" fill="#ffffff" stroke="#16a34a" stroke-width="2"/>
      <rect x="40" y="128" width="230" height="30" rx="8" fill="#dcfce7"/>
      <text x="155" y="148" text-anchor="middle" font-size="12.5" font-weight="700" fill="#14532d">Scheduler TP0 (Rank 0)</text>
      <text x="56" y="178" font-size="11.5" fill="#1f2328">1. 从 ZMQ 拉取原始新请求</text>
      <text x="56" y="198" font-size="11.5" font-weight="600" fill="#15803d">2. broadcast_pyobj (Gloo)</text>
      <text x="56" y="218" font-size="11.5" fill="#1f2328">3. 本地查 RadixCache &amp; 组 Batch</text>
      <text x="56" y="238" font-size="11.5" fill="#1f2328">4. 驱动 GPU 0 执行前向推理</text>
      <text x="56" y="264" font-size="11" fill="#57606a">持有完整队列 + RadixTree 账本</text>

      <!-- TP1 -->
      <rect x="345" y="128" width="230" height="156" rx="8" fill="#ffffff" stroke="#16a34a" stroke-width="1.5"/>
      <rect x="345" y="128" width="230" height="30" rx="8" fill="#f0fdf4"/>
      <text x="460" y="148" text-anchor="middle" font-size="12.5" font-weight="700" fill="#14532d">Scheduler TP1 (Rank 1)</text>
      <text x="361" y="178" font-size="11.5" fill="#64748b">1. 不读 ZMQ，等待广播</text>
      <text x="361" y="198" font-size="11.5" font-weight="600" fill="#15803d">2. 接收原始新请求 (Gloo)</text>
      <text x="361" y="218" font-size="11.5" fill="#1f2328">3. 本地查 RadixCache &amp; 组 Batch</text>
      <text x="361" y="238" font-size="11.5" fill="#1f2328">4. 驱动 GPU 1 执行前向推理</text>
      <text x="361" y="264" font-size="11" fill="#57606a">确定性算出完全一致的 Batch</text>

      <!-- TP7 -->
      <rect x="650" y="128" width="230" height="156" rx="8" fill="#ffffff" stroke="#16a34a" stroke-width="1.5"/>
      <rect x="650" y="128" width="230" height="30" rx="8" fill="#f0fdf4"/>
      <text x="765" y="148" text-anchor="middle" font-size="12.5" font-weight="700" fill="#14532d">Scheduler TP7 (Rank 7)</text>
      <text x="666" y="178" font-size="11.5" fill="#64748b">1. 不读 ZMQ，等待广播</text>
      <text x="666" y="198" font-size="11.5" font-weight="600" fill="#15803d">2. 接收原始新请求 (Gloo)</text>
      <text x="666" y="218" font-size="11.5" fill="#1f2328">3. 本地查 RadixCache &amp; 组 Batch</text>
      <text x="666" y="238" font-size="11.5" fill="#1f2328">4. 驱动 GPU 7 执行前向推理</text>
      <text x="666" y="264" font-size="11" fill="#57606a">确定性算出完全一致的 Batch</text>

      <!-- Gloo broadcast arrows -->
      <line x1="270" y1="194" x2="342" y2="194" stroke="#16a34a" stroke-width="2" marker-end="url(#arr-green)"/>
      <path d="M 270 184 C 360 112, 570 112, 648 184" fill="none" stroke="#16a34a" stroke-width="1.8" marker-end="url(#arr-green)"/>
      <text x="612" y="206" text-anchor="middle" font-size="16" font-weight="700" fill="#94a3b8">...</text>

      <!-- GPU Boxes -->
      <rect x="65" y="330" width="180" height="66" rx="8" fill="#ffedd5" stroke="#ea580c" stroke-width="1.6"/>
      <text x="155" y="355" text-anchor="middle" font-size="13" font-weight="700" fill="#9a3412">GPU 0 (显存分片 0)</text>
      <text x="155" y="376" text-anchor="middle" font-size="11" fill="#c2410c">CUDA Stream / ModelRunner</text>

      <rect x="370" y="330" width="180" height="66" rx="8" fill="#ffedd5" stroke="#ea580c" stroke-width="1.6"/>
      <text x="460" y="355" text-anchor="middle" font-size="13" font-weight="700" fill="#9a3412">GPU 1 (显存分片 1)</text>
      <text x="460" y="376" text-anchor="middle" font-size="11" fill="#c2410c">CUDA Stream / ModelRunner</text>

      <rect x="675" y="330" width="180" height="66" rx="8" fill="#ffedd5" stroke="#ea580c" stroke-width="1.6"/>
      <text x="765" y="355" text-anchor="middle" font-size="13" font-weight="700" fill="#9a3412">GPU 7 (显存分片 7)</text>
      <text x="765" y="376" text-anchor="middle" font-size="11" fill="#c2410c">CUDA Stream / ModelRunner</text>

      <!-- CPU -> GPU Launch arrows -->
      <line x1="155" y1="284" x2="155" y2="326" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-slate)"/>
      <line x1="460" y1="284" x2="460" y2="326" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-slate)"/>
      <line x1="765" y1="284" x2="765" y2="326" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-slate)"/>

      <!-- NCCL Collective bar -->
      <line x1="248" y1="363" x2="367" y2="363" stroke="#ea580c" stroke-width="2.5" marker-start="url(#arr-orange)" marker-end="url(#arr-orange)"/>
      <line x1="553" y1="363" x2="672" y2="363" stroke="#ea580c" stroke-width="2.5" marker-start="url(#arr-orange)" marker-end="url(#arr-orange)"/>
      <rect x="335" y="396" width="250" height="20" rx="4" fill="#fff7ed" stroke="#fdba74" stroke-width="1"/>
      <text x="460" y="410" text-anchor="middle" font-size="11" font-weight="600" fill="#c2410c">NCCL / CustomAllReduce (NVLink &amp; RDMA)</text>
    </svg>
  </div>
</div>

### 2.1 SGLang 与 vLLM 调度广播模式的本质差异

| 维度 | vLLM（中心调度器模式） | SGLang（对等确定性多调度器模式） |
| :--- | :--- | :--- |
| **TP=8 时的调度器数量** | 1 个中心 `EngineCore` | 8 个独立 `Scheduler`（每卡一个） |
| **Prefix Cache / KV 账本** | 仅中心进程持有 1 份 | 8 个进程各自维护 1 份，靠确定性保持一致 |
| **每步广播的内容** | 每轮 Decode/Prefill 都下发完整的 `SchedulerOutput`（Batch 计划、块表映射等） | 仅在有**新请求到达时**广播原始请求对象；纯 Decode 阶段甚至几乎无控制面通信 |
| **架构权衡** | 状态单一权威，容易与外部路由对接；但每步都有调度结果序列化与下发开销 | 省去每步同步庞大调度元数据的开销，极度适合 Overlap Scheduling；但要求 8 个进程的调度逻辑**100% 确定性、零分叉** |

> **确定性红线**：由于 8 个进程各自算调度，任何非确定性因素（例如读取本机墙上时钟做超时判断且未同步、遍历无序 `set` 打破平局、未固定 `PYTHONHASHSEED`）都可能导致某一步 Rank 0 和 Rank 1 组出的 Batch 不一致。一旦分叉，一边进了模型调 NCCL AllReduce，另一边退回主循环等 Gloo 广播，整个服务就会立刻**死锁**，直到 Watchdog 超时杀进程。

---

## 三、为什么必须用 Gloo 广播请求？（对比 NCCL / ZMQ / SHM）

既然只是把 `recv_reqs` 从 TP0 发给 TP1 ~ TP7，为什么 SGLang 偏偏选了 **Gloo**，而不是 NCCL、ZMQ 或共享内存？

### 3.1 为什么不用 NCCL？—— 保护 Overlap Scheduling 与 CUDA Stream
1. **避免无意义的 CPU↔GPU 拷贝**：`recv_reqs` 本身是 CPU 内存里的 Python 对象（含 `rid`、`input_ids`、采样参数、结构化输出约束等）。如果走 NCCL，必须先 `pickle` → 拷到 GPU 显存（H2D）→ NCCL 广播 → 其他 Rank 从显存拷回内存（D2H）→ `unpickle`，平白浪费 PCIe 带宽与显存。
2. **绝不污染 GPU 计算流**：SGLang 的核心性能优势之一是 **Overlap Scheduling**——当 GPU 正在跑 Batch $N$ 的前向计算（占用 CUDA Stream 与 NCCL）时，CPU 侧的 Scheduler 已经在同步拉取并广播 Batch $N+1$ 的新请求。如果控制面广播也走 NCCL，就必须等待 GPU 流或争抢通信通道，直接击穿重叠收益，还极易与 CUDA Graph 产生捕获/回放冲突。

### 3.2 为什么不用 ZMQ PUB/SUB 直接群发？—— 保证强一致集合语义
理论上 TokenizerManager 可以用 ZMQ 直接把请求发给 8 个 Scheduler，但这会引入致命隐患：
- **非阻塞轮询的时间窗口分叉**：在微秒级的网络或内核调度抖动下，完全可能出现“这一轮循环 TP0 从 ZMQ 收到了请求 A 和 B，而 TP1 只收到了 A（B 慢了 2 微秒下一轮才到）”。只要这一轮输入列表差了一条，8 个进程的调度瞬间分叉并死锁。
- **Gloo `broadcast` 天然具备强一致集合语义**：只有 TP0 负责从 ZMQ 拉取请求，然后通过一次 `dist.broadcast(..., group=tp_cpu_group)` 同步给所有人——所有 Rank 在这一轮看到的 `recv_reqs` 列表在**数量、顺序、内容上 100% 一致**。

### 3.3 为什么不用 POSIX 共享内存（`/dev/shm`）？—— 原生兼容多机 TP
- 共享内存只能用于**单机**进程间通信，一旦扩展到**多机 TP**（如 2 机 16 卡部署 DeepSeek-R1/V3）就彻底失效。
- Gloo 直接复用 `torch.distributed` 启动时建好的跨机通信拓扑，**单机和多机共用同一套代码路径**。
- *补充*：针对多模态场景下体积庞大的图像/视频 Tensor，SGLang 单机下确实会通过 `ShmPointerMMData` 把大数组放进 `/dev/shm` 避免反复序列化拷贝，但**传递 SHM 句柄以及回收前的同步 Barrier 依然是靠 Gloo (`tp_cpu_group`) 完成的**。

---

## 四、深入源码：`GroupCoordinator` 双后端与 Bootstrap 建链

很多同学在翻 SGLang 源码时会疑惑：“我怎么在 `scheduler.py` 里搜不到 `gloo`？”
原因有两个：**第一，`"gloo"` 只在 `parallel_state.py` 创建进程组时出现一次**，业务层传的都是 `self.tp_cpu_group`；**第二，新版 SGLang 已将请求接收与广播从 `scheduler.py` 拆分到了独立组件**。

### 4.1 `GroupCoordinator` 的双后端设计与 Bootstrap 流程

在 `python/sglang/srt/distributed/parallel_state.py` 中，SGLang 为每个并行维度（TP、PP、DP、EP、World Group）都实例化了一个 `GroupCoordinator`。它在初始化时会**成对创建两个 PyTorch ProcessGroup**，并利用 **Gloo 给 NCCL 和 `CustomAllreduce` 牵线搭桥（Bootstrap）**：

<div style="margin:1.5em 0;border:1px solid #d0d7de;border-radius:8px;background:#ffffff;overflow:hidden;box-shadow:0 1px 3px rgba(16,24,40,0.06);font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Hiragino Sans GB','Microsoft YaHei',sans-serif;">
  <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;padding:10px 16px;background:#f6f8fa;border-bottom:1px solid #d0d7de;">
    <span style="font-size:13.5px;font-weight:600;color:#1f2328;">GroupCoordinator 初始化：Gloo 如何引导 NCCL 与 CustomAllreduce 建链</span>
    <span style="font-size:11.5px;color:#57606a;">python/sglang/srt/distributed/parallel_state.py</span>
  </div>
  <div style="overflow-x:auto;-webkit-overflow-scrolling:touch;padding:14px 12px 12px 12px;background:#ffffff;">
    <svg viewBox="0 0 920 265" width="100%" style="min-width:720px;display:block;height:auto;" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="boot-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#16a34a"/>
        </marker>
        <marker id="boot-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#ea580c"/>
        </marker>
        <marker id="boot-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#2563eb"/>
        </marker>
      </defs>

      <!-- Step 1: TCPStore -->
      <rect x="24" y="88" width="170" height="86" rx="8" fill="#f1f5f9" stroke="#64748b" stroke-width="1.5"/>
      <text x="109" y="114" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e293b">1. init_process_group</text>
      <text x="109" y="135" text-anchor="middle" font-size="11" fill="#475569">TCPStore 建链</text>
      <text x="109" y="153" text-anchor="middle" font-size="10.5" fill="#64748b">--dist-init-addr / nccl_port</text>

      <!-- Step 2: cpu_group -->
      <rect x="250" y="24" width="215" height="92" rx="8" fill="#dcfce7" stroke="#16a34a" stroke-width="1.8"/>
      <text x="357" y="48" text-anchor="middle" font-size="12.5" font-weight="700" fill="#14532d">2a. cpu_group (Gloo)</text>
      <text x="357" y="69" text-anchor="middle" font-size="11" fill="#166534">new_group(ranks, backend="gloo")</text>
      <text x="357" y="88" text-anchor="middle" font-size="11" fill="#15803d">CPU 侧控制面与握手通道</text>
      <text x="357" y="105" text-anchor="middle" font-size="10.5" fill="#166534">TCP Point-to-Point Socket</text>

      <!-- Step 2b: device_group -->
      <rect x="250" y="152" width="215" height="86" rx="8" fill="#ffedd5" stroke="#ea580c" stroke-width="1.5"/>
      <text x="357" y="176" text-anchor="middle" font-size="12.5" font-weight="700" fill="#9a3412">2b. device_group (NCCL)</text>
      <text x="357" y="197" text-anchor="middle" font-size="11" fill="#c2410c">new_group(ranks, backend="nccl")</text>
      <text x="357" y="216" text-anchor="middle" font-size="10.5" fill="#9a3412">PyTorch 原生 GPU 通信组</text>

      <!-- Step 3a: PyNcclCommunicator -->
      <rect x="570" y="18" width="324" height="104" rx="8" fill="#fff7ed" stroke="#ea580c" stroke-width="1.8"/>
      <text x="732" y="42" text-anchor="middle" font-size="12.5" font-weight="700" fill="#9a3412">3a. PyNcclCommunicator (直调 libnccl.so)</text>
      <text x="586" y="65" font-size="11.5" fill="#1f2328">① Rank 0 生成 ncclUniqueId</text>
      <text x="586" y="84" font-size="11.5" font-weight="600" fill="#15803d">② 通过 cpu_group (Gloo) 广播 UniqueId</text>
      <text x="586" y="103" font-size="11.5" fill="#1f2328">③ 各卡调用 ncclCommInitRank 建立直连通信器</text>

      <!-- Step 3b: CustomAllreduce -->
      <rect x="570" y="144" width="324" height="104" rx="8" fill="#eff6ff" stroke="#2563eb" stroke-width="1.6"/>
      <text x="732" y="168" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e3a8a">3b. CustomAllreduce (机内 P2P / NVLink)</text>
      <text x="586" y="191" font-size="11.5" fill="#1f2328">① 各卡分配对称 IPC Buffer 显存</text>
      <text x="586" y="210" font-size="11.5" font-weight="600" fill="#15803d">② 通过 cpu_group (Gloo) 交换 CUDA IPC Handle</text>
      <text x="586" y="229" font-size="11.5" fill="#1f2328">③ 运行时 GPU 间直写显存，绕过 NCCL 开销</text>

      <!-- Connecting arrows -->
      <path d="M 194 115 L 246 78" fill="none" stroke="#16a34a" stroke-width="1.8" marker-end="url(#boot-green)"/>
      <path d="M 194 148 L 246 188" fill="none" stroke="#ea580c" stroke-width="1.8" marker-end="url(#boot-orange)"/>

      <!-- cpu_group -> PyNccl & CustomAllreduce -->
      <line x1="465" y1="68" x2="566" y2="68" stroke="#16a34a" stroke-width="2" marker-end="url(#boot-green)"/>
      <text x="516" y="58" text-anchor="middle" font-size="10.5" font-weight="600" fill="#15803d">广播 UniqueId</text>

      <path d="M 465 92 C 510 92, 515 194, 566 194" fill="none" stroke="#16a34a" stroke-width="2" marker-end="url(#boot-green)"/>
      <rect x="478" y="132" width="84" height="22" rx="4" fill="#f0fdf4" stroke="#86efac" stroke-width="1"/>
      <text x="520" y="147" text-anchor="middle" font-size="10.5" font-weight="600" fill="#15803d">交换 IPC 句柄</text>
    </svg>
  </div>
</div>

这个“先用 Gloo 牵线，再建 GPU 高速通道”的设计非常巧妙：
- SGLang 通过 ctypes 直接封装 `libnccl.so` 实现 `PyNcclCommunicator`，以绕过 PyTorch `ProcessGroupNCCL` 的额外调度开销并更好地支持 CUDA Graph；而初始化 `PyNcclCommunicator` 时，正是靠 `cpu_group`（Gloo）把 Rank 0 的 `ncclUniqueId` 广播给所有成员。
- 同理，机内 NVLink P2P 加速的 `CustomAllreduce` 也依赖 `cpu_group` 在进程间交换 CUDA IPC 显存句柄。

### 4.2 请求广播的源码调用链

如果你想直接在代码库里追踪“TP0 用 Gloo 广播请求”的逻辑，顺着下面这条链就能直接定位：

1. **调度主循环入口**：`python/sglang/srt/managers/scheduler.py`
   - `event_loop_normal` / `event_loop_overlap` 每轮都会调用 `self.recv_requests()`。
2. **拉取与广播逻辑**：
   - **新版路径**：抽离到了 `python/sglang/srt/managers/scheduler_components/request_receiver.py`（`SchedulerRequestReceiver`）：
     - `_pull_raw_reqs()`：只有 Rank 0（`attn_tp_rank == 0`）从 ZMQ 拉取请求。
     - `_broadcast_reqs_across_ranks()`：调用 `broadcast_pyobj(...)` 将请求同步给同组其他 TP Rank。
   - **旧版路径**：直接写在 `scheduler.py` 的 `recv_requests()` 中：
     ```python
     recv_reqs = broadcast_pyobj(recv_reqs, self.tp_rank, self.tp_cpu_group)
     ```
3. **底层序列化与 Gloo 广播**：`python/sglang/srt/utils/common.py`（旧版在 `utils.py`）
   - `broadcast_pyobj` 先用 `pickle.dumps` 把 Python 对象列表序列化成字节流并转为 CPU `torch.uint8` Tensor；
   - 接着调用两次 `dist.broadcast(..., group=dist_group)`（先广播字节长度，再广播字节内容）；
   - 其他 Rank 收到后 `pickle.loads` 还原出完全相同的请求对象。
4. **除了请求广播，Gloo 还负责哪些控制面协同？**
   - **启动期显存对齐**：各卡同步可用显存并取最小值，确保所有 TP Rank 分配完全一致的 KV Pool 页数。
   - **全局状态与异常同步**：如 Dynamic Chunk Profiling 失败时通过 `world_group.cpu_group` 广播 `None`，让全员一致回退禁用，防止部分 Rank 卡死。
   - **跨阶段元数据同步**：PP（流水线并行）传输 `tensor_dict` 时，先用 Gloo 广播字典的 key、shape、dtype 元信息，再走 NCCL 传显存张量。

---

## 五、多机部署与线上排障：Gloo 与 NCCL 的高频踩坑指南

正因为 SGLang 同时强依赖 **Gloo（TCP 控制面）** 和 **NCCL（GPU 数据面）**，多机部署（例如 2 机 16 卡）时经常出现“NCCL 测通了但服务起不来”或者“跑着跑着突然 Watchdog 超时”的问题。以下是生产环境最常见的四类坑与排查清单：

| 常见现象 / 报错 | 根因定位 | 解决与排查方法 |
| :--- | :--- | :--- |
| **`RuntimeError: Gloo connectFullMesh ... timed out`** | 多网卡环境下 Gloo 自动选错了网卡（如选到 `docker0` 或不可互通的内网口），或节点间 TCP 高端口被防火墙拦截 | 显式设置 `export GLOO_SOCKET_IFNAME=eth0`（按实际互通网卡名修改），放通节点间防火墙端口 |
| **建链卡死，但 `ping` 节点是通的** | 环境变量残留 `http_proxy` / `all_proxy`，或只配了 `NCCL_SOCKET_IFNAME` 漏配了 `GLOO_SOCKET_IFNAME` | 启动前 `unset http_proxy https_proxy all_proxy`；**成对配置** `GLOO_SOCKET_IFNAME` 和 `NCCL_SOCKET_IFNAME` |
| **`gloo/transport/tcp/pair.cc: Connection reset by peer`** | 对端某个 Scheduler 进程已经先崩溃（如 OOM、多模态 SHM 竞态报错、CUDA 异常），导致本端在 `broadcast_pyobj` 读 Socket 时被重置 | 不要只看报错的 Rank！**去查所有节点/所有 Rank 的日志，找到最早崩溃退出（`SIGQUIT` / `Traceback`）的那个源头 Rank** |
| **运行一段时间后卡死，触发 `Scheduler watchdog timeout`** | 一个 Rank 卡在 NCCL 集合通信（如 AllReduce / AllGather），另一个 Rank 已经回到 `_broadcast_reqs_across_ranks` 等下一轮 Gloo 广播 | 典型**调度分叉**或特定版本 NCCL Proxy Bug。排查是否开启了非确定性特性、检查各 Rank 超时配置是否一致，并用 `py-spy` 或 `gdb` 抓双端堆栈确认分叉点 |

### 多机启动推荐的基础网络环境变量模板

```bash
# 1. 清理可能干扰内部 TCP 建链的代理
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

# 2. 成对指定 Gloo 与 NCCL 的控制面/TCP 网卡（替换为实际互通网卡，如 bond0 / eth0）
export GLOO_SOCKET_IFNAME=eth0
export NCCL_SOCKET_IFNAME=eth0

# 3. 如有 InfiniBand / RoCE，单独指定 NCCL 数据面 HCA；若纯以太网则禁用 IB
# export NCCL_IB_HCA=mlx5_0,mlx5_1
# export NCCL_IB_DISABLE=1

# 4. 排障时按需开启详细日志
# export NCCL_DEBUG=INFO
# export TORCH_DISTRIBUTED_DEBUG=DETAIL
```

---

## 总结

回顾整篇文章，SGLang 中分布式进程与通信的协作可以浓缩为三句话：

1. **双后端各司其职**：`GroupCoordinator` 为每个并行组同时维护 `cpu_group`（Gloo / TCP）和 `device_group` / `PyNcclCommunicator`（NCCL / NVLink / RDMA），前者管建链与控制面，后者管 GPU 显存高速数据面。
2. **先广播、后各自确定性调度**：TP 模式下仅 Rank 0 读 ZMQ，第一时间通过 Gloo 将原始请求强一致广播给所有 TP Rank，各进程独立维护 `RadixCache` 并算出完全一致的 Batch，既保护了 Overlap Scheduling 的 GPU 流水线，又原生支持多机扩展。
3. **排障先分面**：看到 `gloo/transport/tcp` 优先查网卡、防火墙和最早崩溃的 Peer 进程；看到一侧卡 NCCL、一侧卡 `_broadcast_reqs_across_ranks`，则直奔“多 Rank 调度分叉”去排查。
