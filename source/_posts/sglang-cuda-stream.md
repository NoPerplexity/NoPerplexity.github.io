---
title: "SGLang 中的 CUDA Stream 调度与多流并发设计"
date: 2026-12-29 16:55:00
categories:
  - LLM Inference
  - Distributed Inference
tags:
  - SGLang
  - CUDA
  - CUDA Stream
  - CUDA Graph
  - Overlap Scheduling
  - TBO
  - HiCache
---

在现代 LLM 推理引擎中，仅靠把单个算子（FlashAttention、DeepGEMM、CUTLASS）卷到接近硬件屋顶线远远不够。端到端吞吐与延迟的真正杀手，往往藏在算子之外的**气泡（Bubble）**里：CPU 调度组批与元数据 H2D 拷贝、采样结果 D2H 回传、MoE 专家并行跨机 All-to-All 通信、长上下文下的 KV Cache 分层换入换出与 PD 分离传输。

如果把所有这些任务一股脑丢进同一条 CUDA Stream，GPU 的 Tensor Core、Copy Engine 与 NVLink/RDMA 引擎就会彼此干等、串行排队。**CUDA Stream 与 CUDA Event 编排**正是 SGLang Runtime（SRT）把这些异构硬件流水线“拧成一股绳”的底层骨架。

本文结合 SGLang（`python/sglang/srt/`）的真实工程实现，从底层机制到线上排障，系统拆解以下七个核心主题：

1. **CUDA Stream 与 Event 基础回顾**：默认流陷阱、PyTorch 32 槽流池别名机制、三类同步原语对比，以及 `CUDACachingAllocator` 与 `record_stream()` 的跨流显存生命周期法则。
2. **SGLang 中的多流架构全景**：全面梳理 `schedule_stream`、`forward_stream`、`copy_stream`、`alt_stream`、通信流与 HiCache 搬运流的职责划分与协作拓扑。
3. **零开销重叠调度（Overlap Scheduling）中的 Stream 协作**：从底层流与 Event 视角拆解 `event_loop_overlap` 的三流流水线、RAW 依赖与两级 WAR Barrier 防冒险设计。
4. **计算与通信重叠：TBO、SBO 与多流调度**：对比 Prefill TBO（双流 + SM 配额隔离）与 Decode TBO（IBGDA 零 SM 占用 Hook + 错相流水），以及小 Batch 下的单批双流重叠（SBO）。
5. **CUDA Graph 捕获与多流约束**：非默认流禁令、Fork-Join 捕获传染机制、三大高频报错根因、Capture Mode 隔离以及 BCG 断点处的流收口约束。
6. **KV Cache 异步传输与卸载中的 Stream 管理**：拆解 HiCache 双流双向 Fence、逐层加载事件（`LayerLoadingEvent`）与 PD 分离下的早期发送和释放门控。
7. **常见坑点与 Profiling 调试方法**：盘点生产环境五大高频多流 Bug（隐式同步、漏调 `record_stream`、跨流共享状态死锁、多 Rank 步调分裂、SM/Hyper-Q 伪并发），并给出 Nsight Systems（`nsys`）五步看图诊断法。

<!-- more -->

---

## 一、CUDA Stream 与 Event 基础回顾

在进入 SGLang 源码之前，必须把 CUDA 多流底层最容易踩坑的三个基石机制理清楚：**流队列语义与别名、跨流同步原语、缓存分配器的跨流生命周期**。

### 1.1 CUDA Stream 的本质、默认流陷阱与 PyTorch 流池别名

**CUDA Stream** 本质上是面向 GPU 的一条 **FIFO（先进先出）指令队列**：
- **流内严格串行**：提交到同一条 Stream 的 Kernel 和 `cudaMemcpyAsync`，GPU 硬件保证按提交顺序依次执行，后一个算子天然可见前一个算子的显存写入结果。
- **流间允许并发**：提交到不同 Stream 的任务彼此无序；只要 GPU 硬件资源允许（例如 SM 仍有空闲、或一条流占用 Tensor Core 计算而另一条流占用 DMA Copy Engine / NVLink / RDMA），硬件调度器（GigaThread Engine）即可将其真正重叠执行。

工程中最核心的两条认知红线：

1. **远离 Legacy Default Stream（Stream 0）**
   - CUDA 传统的默认流（Stream 0）具有**隐式全局同步语义**：Stream 0 上的任务在启动前会等待所有未设 `cudaStreamNonBlocking` 的流全部排空，同时阻止其他阻塞流启动。只要代码里不小心把某个算子或拷贝丢进了 Stream 0，精心编排的多流流水线就会被一刀斩断。
   - PyTorch 通过 `torch.cuda.Stream(priority=...)` 创建的都是 **Non-Blocking Stream**（底层调用 `cudaStreamCreateWithFlags(..., cudaStreamNonBlocking)`），不会与默认流发生隐式屏障。
   - **关于流优先级（`priority`）**：数值越小优先级越高（例如 `-1` 高于 `0`）。但 CUDA 流优先级是**非抢占式（Non-Preemptive）**的——它只影响新 Thread Block 的调度优先顺序，无法中途打断一个已经占满全部 SM 的大 Kernel。

2. **隐藏深坑：PyTorch 32 槽轮询流池与流别名（Stream Aliasing）**
   - PyTorch C++ 底层（`c10/cuda/CUDAStream.cpp`）并不是每次 `torch.cuda.Stream()` 都调用驱动新建一条物理流，而是为每个优先级预维护一个固定大小的环形流池（默认 **32 条**物理流），按轮询索引依次派发。
   - 这意味着：如果服务初始化阶段恰好创建过 32 个（或其整数倍）同优先级临时流，两条逻辑上完全独立的 `torch.cuda.Stream` 对象可能会拿到**同一个底层 `stream_id`**，导致多流重叠在无声无息中退化为单流串行！
   - 这正是 SGLang 在 `scheduler.py` 初始化多流时必须显式校验 `self.schedule_stream.stream_id == self.forward_stream.stream_id` 并在发生别名冲突时重新抽取的原因。

### 1.2 三类同步原语对比：切忌用 Host 同步替代 Stream 同步

CUDA 同步的开销差距极大，核心区别在于**是否把 CPU（Host 线程）卡死等待 GPU**：

| 同步原语 | 作用域 | 是否阻塞 CPU | 典型用途与性能特征 |
| :--- | :--- | :--- | :--- |
| **`torch.cuda.synchronize()`** | 整张 GPU（所有 Stream） | **是（全局卡死）** | 仅用于离线 Benchmark 计时或异常排障；推理热路径中调用会瞬间击穿所有多流重叠。 |
| **`stream.synchronize()` / `event.synchronize()`** | 单条 Stream / 指定 Event | **是（局部等待）** | 等待某个必须由 CPU 消费的结果落地（例如 Overlap 模式下等待上一轮 `copy_done` 事件，以便 CPU 读取采样后的 token ID 判断 EOS）。 |
| **`stream_b.wait_event(ev)` / `stream_b.wait_stream(stream_a)`** | Stream A → Stream B | **否（CPU 瞬间返回）** | **多流编排的核心积木**。CPU 仅向 GPU 指令队列写入一条依赖屏障便立刻返回继续发射后续算子，等待动作完全由 GPU 硬件异步完成。 |

> **工程微优化：复用预创建 `CUDA Event` 替代 `wait_stream()`**
> PyTorch 的 `dst.wait_stream(src)` 内部会在每次调用时临时创建一个 `Event`、`record(src)`、再 `dst.wait_event(ev)`。在推理主循环这种每秒数千次迭代的热路径上，反复创建/销毁 Event 会带来不必要的驱动开销。因此 SGLang 在 `scheduler.py` 中封装了 `_order_stream_after(dst_stream, src_stream, ev)`，复用预先分配好的持久 `Event` 对象（如 `self._sched_to_fwd_event`、`self._fwd_to_sched_event`），做到零额外对象分配。

### 1.3 PyTorch `CUDACachingAllocator` 与 `record_stream()` 法则

跨流编程中最阴险、最难排查的 Bug（不报错、偶发吐乱码）十有八九来自 **PyTorch 显存缓存分配器与跨流生命周期失配**。

PyTorch 的 `CUDACachingAllocator` 默认只追踪张量的**分配流（Allocating Stream）**，并不会自动扫描全卡所有流来判断谁还在读这块显存。考虑下面这段极常见的跨流生产者-消费者代码：

```python
# 错误示范：缺少 record_stream() 导致跨流显存踩踏（Use-After-Free）
with torch.cuda.stream(stream_a):
    x = torch.empty((4096, 4096), device="cuda")  # 分配流 = stream_a
    fill_kernel(x)
    ev.record(stream_a)

with torch.cuda.stream(stream_b):
    stream_b.wait_event(ev)
    consume_kernel(x)          # 仅向 stream_b 队列提交了指令，GPU 还没开始跑！

del x  # CPU 立刻释放 Python 引用！分配器发现 stream_a 已用完 x，立刻将其归还空闲池！

with torch.cuda.stream(stream_a):
    y = torch.empty((4096, 4096), device="cuda")  # 极高概率复用 x 的同一块物理显存！
    overwrite_kernel(y)        # stream_a 与 stream_b 并发：直接把 stream_b 正在读的 x 写脏！
```

**解法：调用 `x.record_stream(stream_b)`**。
它的底层机制非常清晰：
1. 在显存块（`Block`）的元数据里将 `stream_b` 记入关联流集合；
2. 当 Python 引用计数归零触发释放时，分配器**不会立即把该块放回空闲池**，而是在所有登记过的非分配流（`stream_b`）上插入一个 `CUDA Event`；
3. 直到后续分配器轮询确认该 `Event` 在 GPU 上真正执行完毕，这块显存才允许被重新分配。

> **权衡提示**：`record_stream()` 虽然绝对安全，但因为依赖分配器延后轮询回收，在显存极其紧张的大激活张量场景下可能轻微推高显存峰值。因此 SGLang 在部分热路径上还会配合**显式双步环形保活引用（如 `batch_record_buf` 中的 `extra_keep_alive_refs`）**或精确的 **WAR Barrier Event** 来兼顾安全与显存紧致度。

---

## 二、SGLang 中的多流架构全景

SGLang Runtime（SRT）遵循一条核心架构原则：**主计算绝不落在 Legacy Default Stream（Stream 0）上，所有控制面、计算面、结果回传、跨卡通信与 KV 搬运均通过职责分明的非默认流解耦，并以轻量级 CUDA Event 串联成有向无环图（DAG）。**

下图展示了 SGLang 单卡 Worker 进程内各类 CUDA Stream 的拓扑协作全景：

<div style="margin:1.5em 0;border:1px solid #d0d7de;border-radius:8px;background:#ffffff;overflow:hidden;box-shadow:0 1px 3px rgba(16,24,40,0.06);font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Hiragino Sans GB','Microsoft YaHei',sans-serif;">
  <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;padding:10px 16px;background:#f6f8fa;border-bottom:1px solid #d0d7de;">
    <span style="font-size:13.5px;font-weight:600;color:#1f2328;">SGLang 单卡 Worker 多流架构全景（以 forward_stream 为核心的 Event DAG）</span>
    <span style="display:flex;flex-wrap:wrap;gap:12px;font-size:11.5px;color:#57606a;">
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#dbeafe;border:1.5px solid #2563eb;display:inline-block;"></span>主计算核心</span>
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#e0f2fe;border:1px solid #0284c7;display:inline-block;"></span>控制面</span>
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#ffedd5;border:1px solid #ea580c;display:inline-block;"></span>并行通信</span>
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#dcfce7;border:1px solid #16a34a;display:inline-block;"></span>异步拷贝 / KV I/O</span>
    </span>
  </div>
  <div style="overflow-x:auto;-webkit-overflow-scrolling:touch;padding:12px 12px 10px 12px;background:#ffffff;">
    <svg viewBox="0 0 960 518" width="100%" style="min-width:760px;display:block;height:auto;" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="arch-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0284c7"/>
        </marker>
        <marker id="arch-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0d9488"/>
        </marker>
        <marker id="arch-purple" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#7c3aed"/>
        </marker>
        <marker id="arch-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#ea580c"/>
        </marker>
        <marker id="arch-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#16a34a"/>
        </marker>
        <marker id="arch-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#475569"/>
        </marker>
      </defs>
      <rect x="12" y="138" width="226" height="252" rx="8" fill="#fff7ed" stroke="#fdba74" stroke-width="1.2" stroke-dasharray="5,3"/>
      <text x="24" y="158" font-size="11.5" font-weight="700" fill="#c2410c">分布式并行通信流</text>
      <rect x="24" y="172" width="202" height="86" rx="6" fill="#ffffff" stroke="#ea580c" stroke-width="1.4"/>
      <text x="125" y="194" font-size="12" font-weight="700" fill="#9a3412" text-anchor="middle">DeepEP / NCCL Stream</text>
      <text x="125" y="214" font-size="10.5" fill="#475569" text-anchor="middle">TP AllReduce / EP All-to-All</text>
      <text x="125" y="232" font-size="10" fill="#c2410c" text-anchor="middle">Prefill TBO 独占 num_sms</text>
      <text x="125" y="247" font-size="10" fill="#c2410c" text-anchor="middle">Decode TBO 走零 SM IBGDA</text>
      <rect x="24" y="280" width="202" height="94" rx="6" fill="#ffffff" stroke="#ea580c" stroke-width="1.4" stroke-dasharray="4,2"/>
      <text x="125" y="303" font-size="12" font-weight="700" fill="#9a3412" text-anchor="middle">pp_comm_stream（可选）</text>
      <text x="125" y="323" font-size="10.5" fill="#475569" text-anchor="middle">PP Stage 间 Activation</text>
      <text x="125" y="340" font-size="10.5" fill="#475569" text-anchor="middle">异步 Send / Recv 解耦</text>
      <text x="125" y="360" font-size="9.5" fill="#c2410c" text-anchor="middle">SGLANG_PP_COMM_OVERLAP=1</text>
      <rect x="336" y="12" width="268" height="94" rx="8" fill="#f0f9ff" stroke="#7dd3fc" stroke-width="1.2" stroke-dasharray="5,3"/>
      <text x="348" y="30" font-size="11" font-weight="700" fill="#0369a1">控制面与调度准备</text>
      <rect x="348" y="38" width="244" height="58" rx="6" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.5"/>
      <text x="470" y="61" font-size="13" font-weight="700" fill="#075985" text-anchor="middle">schedule_stream</text>
      <text x="470" y="80" font-size="10.5" fill="#0369a1" text-anchor="middle">元数据 H2D · 页表更新 · 权重热更新</text>
      <rect x="336" y="168" width="268" height="190" rx="10" fill="#dbeafe" stroke="#2563eb" stroke-width="2.2"/>
      <rect x="350" y="180" width="240" height="26" rx="13" fill="#2563eb"/>
      <text x="470" y="197.5" font-size="13" font-weight="700" fill="#ffffff" text-anchor="middle">forward_stream（主计算核心）</text>
      <text x="470" y="228" font-size="11.5" font-weight="600" fill="#1e3a8a" text-anchor="middle">ModelRunner 前向计算 / 采样</text>
      <line x1="358" y1="242" x2="582" y2="242" stroke="#93c5fd" stroke-width="1"/>
      <text x="470" y="264" font-size="10.8" fill="#1e40af" text-anchor="middle">• Full / Breakable CUDA Graph 捕获与回放</text>
      <text x="470" y="286" font-size="10.8" fill="#1e40af" text-anchor="middle">• FutureMap 原地 resolve / publish 接力</text>
      <text x="470" y="308" font-size="10.8" fill="#1e40af" text-anchor="middle">• 同流严格 FIFO（零气泡连续执行）</text>
      <text x="470" y="336" font-size="10" font-weight="600" fill="#1d4ed8" text-anchor="middle">严禁落在 Legacy Default Stream (Stream 0)</text>
      <rect x="336" y="416" width="268" height="90" rx="8" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.2" stroke-dasharray="5,3"/>
      <text x="348" y="434" font-size="11" font-weight="700" fill="#6d28d9">单层内细粒度并发</text>
      <rect x="348" y="442" width="244" height="54" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.4"/>
      <text x="470" y="464" font-size="12.5" font-weight="700" fill="#5b21b6" text-anchor="middle">alt_stream (aux_stream)</text>
      <text x="470" y="483" font-size="10.5" fill="#6d28d9" text-anchor="middle">Shared Experts 并行 · SBO Down-GEMM 重叠</text>
      <rect x="716" y="12" width="232" height="494" rx="8" fill="#f0fdf4" stroke="#86efac" stroke-width="1.2" stroke-dasharray="5,3"/>
      <text x="728" y="32" font-size="11.5" font-weight="700" fill="#15803d">异步结果回传与 KV 传输流</text>
      <rect x="728" y="44" width="208" height="122" rx="6" fill="#ffffff" stroke="#16a34a" stroke-width="1.4"/>
      <rect x="738" y="54" width="188" height="42" rx="5" fill="#ffedd5" stroke="#ea580c" stroke-width="1.2"/>
      <text x="832" y="72" font-size="12" font-weight="700" fill="#9a3412" text-anchor="middle">copy_stream</text>
      <text x="832" y="88" font-size="10" fill="#c2410c" text-anchor="middle">token / logprobs 异步 D2H</text>
      <path d="M 832 96 L 832 115" fill="none" stroke="#475569" stroke-width="1.4" marker-end="url(#arch-slate)"/>
      <text x="880" y="110" font-size="9.2" fill="#475569" text-anchor="middle">copy_done.sync()</text>
      <rect x="738" y="118" width="188" height="38" rx="5" fill="#dcfce7" stroke="#16a34a" stroke-width="1.2"/>
      <text x="832" y="135" font-size="11" font-weight="700" fill="#166534" text-anchor="middle">CPU Scheduler 后处理</text>
      <text x="832" y="150" font-size="9.5" fill="#15803d" text-anchor="middle">判 EOS · 更新 RadixCache · 推流</text>
      <rect x="728" y="186" width="208" height="172" rx="6" fill="#ffffff" stroke="#0d9488" stroke-width="1.4"/>
      <text x="832" y="206" font-size="11.5" font-weight="700" fill="#0f766e" text-anchor="middle">HiCache 双流（PCIe L1 ↔ L2）</text>
      <rect x="738" y="218" width="188" height="58" rx="5" fill="#ccfbf1" stroke="#0d9488" stroke-width="1.2"/>
      <text x="832" y="238" font-size="11.5" font-weight="700" fill="#115e59" text-anchor="middle">host_to_device_stream</text>
      <text x="832" y="255" font-size="10" fill="#0f766e" text-anchor="middle">L2 Host → L1 GPU 逐层换入</text>
      <text x="832" y="269" font-size="9.5" fill="#0f766e" text-anchor="middle">受 load_fence_stream 保护</text>
      <rect x="738" y="288" width="188" height="58" rx="5" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.2"/>
      <text x="832" y="308" font-size="11.5" font-weight="700" fill="#075985" text-anchor="middle">device_to_host_stream</text>
      <text x="832" y="325" font-size="10" fill="#0369a1" text-anchor="middle">L1 GPU → L2 Host 异步卸载</text>
      <text x="832" y="339" font-size="9.5" fill="#0369a1" text-anchor="middle">Write-Back / Write-Through</text>
      <rect x="728" y="378" width="208" height="114" rx="6" fill="#ffffff" stroke="#16a34a" stroke-width="1.4"/>
      <text x="832" y="402" font-size="12" font-weight="700" fill="#166534" text-anchor="middle">PD 分离传输（RDMA）</text>
      <text x="832" y="424" font-size="10.5" fill="#475569" text-anchor="middle">Mooncake / NIXL 传输引擎</text>
      <text x="832" y="444" font-size="10" fill="#15803d" text-anchor="middle">Prefix 早发 / Chunk-by-Chunk</text>
      <text x="832" y="464" font-size="10" fill="#15803d" text-anchor="middle">不阻塞 P 侧继续计算下一个 Chunk</text>
      <text x="832" y="482" font-size="9.5" fill="#64748b" text-anchor="middle">inflight_queue 锁页直至发送完成</text>
      <path d="M 422 96 L 422 164" fill="none" stroke="#0284c7" stroke-width="2" marker-end="url(#arch-blue)"/>
      <rect x="326" y="120" width="90" height="28" rx="4" fill="#ffffff" stroke="#bae6fd" stroke-width="1"/>
      <text x="371" y="133" font-size="9.5" font-weight="700" fill="#0369a1" text-anchor="middle">RAW Event</text>
      <text x="371" y="144" font-size="8.8" fill="#0284c7" text-anchor="middle">_sched_to_fwd</text>
      <path d="M 518 168 L 518 100" fill="none" stroke="#0d9488" stroke-width="2" marker-end="url(#arch-teal)"/>
      <rect x="524" y="120" width="96" height="28" rx="4" fill="#ffffff" stroke="#99f6e4" stroke-width="1"/>
      <text x="572" y="133" font-size="9.5" font-weight="700" fill="#0f766e" text-anchor="middle">WAR Barrier</text>
      <text x="572" y="144" font-size="8.8" fill="#0d9488" text-anchor="middle">shared_read_done</text>
      <path d="M 470 362 L 470 438" fill="none" stroke="#7c3aed" stroke-width="2" marker-start="url(#arch-purple)" marker-end="url(#arch-purple)"/>
      <rect x="394" y="376" width="152" height="22" rx="4" fill="#ffffff" stroke="#ddd6fe" stroke-width="1"/>
      <text x="470" y="391" font-size="10" font-weight="600" fill="#6d28d9" text-anchor="middle">Fork / Join Event（图内传染）</text>
      <path d="M 230 215 L 332 215" fill="none" stroke="#ea580c" stroke-width="1.9" marker-start="url(#arch-orange)" marker-end="url(#arch-orange)"/>
      <rect x="242" y="191" width="80" height="20" rx="4" fill="#ffffff" stroke="#fed7aa" stroke-width="1"/>
      <text x="282" y="204.5" font-size="9.2" font-weight="600" fill="#c2410c" text-anchor="middle">Event / SM 隔离</text>
      <path d="M 226 326 L 332 326" fill="none" stroke="#ea580c" stroke-width="1.8" stroke-dasharray="4,2" marker-end="url(#arch-orange)"/>
      <rect x="242" y="302" width="80" height="20" rx="4" fill="#ffffff" stroke="#fed7aa" stroke-width="1"/>
      <text x="282" y="315.5" font-size="9.2" font-weight="600" fill="#c2410c" text-anchor="middle">record_stream</text>
      <path d="M 604 196 L 660 196 L 660 75 L 734 75" fill="none" stroke="#ea580c" stroke-width="1.9" marker-end="url(#arch-orange)"/>
      <rect x="630" y="114" width="60" height="20" rx="4" fill="#ffffff" stroke="#fed7aa" stroke-width="1"/>
      <text x="660" y="127.5" font-size="9.5" font-weight="600" fill="#c2410c" text-anchor="middle">采样 Event</text>
      <path d="M 738 247 L 608 247" fill="none" stroke="#0d9488" stroke-width="1.9" marker-end="url(#arch-teal)"/>
      <rect x="615" y="222" width="90" height="20" rx="4" fill="#ffffff" stroke="#99f6e4" stroke-width="1"/>
      <text x="660" y="235.5" font-size="9" font-weight="600" fill="#0f766e" text-anchor="middle">LayerLoadingEvent</text>
      <path d="M 604 316 L 734 316" fill="none" stroke="#0284c7" stroke-width="1.9" marker-end="url(#arch-blue)"/>
      <rect x="615" y="292" width="90" height="20" rx="4" fill="#ffffff" stroke="#bae6fd" stroke-width="1"/>
      <text x="660" y="305.5" font-size="9" font-weight="600" fill="#0369a1" text-anchor="middle">write_fence_stream</text>
      <path d="M 604 344 L 660 344 L 660 432 L 724 432" fill="none" stroke="#16a34a" stroke-width="1.9" marker-end="url(#arch-green)"/>
      <rect x="622" y="384" width="76" height="28" rx="4" fill="#ffffff" stroke="#bbf7d0" stroke-width="1"/>
      <text x="660" y="397" font-size="9.2" font-weight="600" fill="#15803d" text-anchor="middle">forward_done</text>
      <text x="660" y="408" font-size="8.8" fill="#16a34a" text-anchor="middle">indices_event</text>
    </svg>
  </div>
</div>

将各条核心流按创建位置、启用条件与核心职责整理如下表：

| Stream 名称 | 创建与维护位置 | 启用条件 | 核心职责 | 关键同步关系 |
| :--- | :--- | :--- | :--- | :--- |
| **`forward_stream`** | `model_runner.py` (`ModelRunner`) | 始终启用（支持 `SGLANG_PLB_STREAM_PRIORITY`） | 引擎唯一主计算流：承载 Prefill / Decode 前向、CUDA Graph 捕获与回放、`FutureMap` 原地解析与采样 | 等待 `schedule_stream`（RAW）；向 `schedule_stream` 发布 WAR 屏障；驱动 `copy_stream` 与 HiCache Fence |
| **`schedule_stream`** | `scheduler.py` (`Scheduler`) | 开启 Overlap 提前调度时为独立流（带 `stream_id` 去重）；非 Overlap 时复用 `forward_stream` | 调度线程的 GPU 侧操作：元数据 H2D 准备、页表更新、请求状态更新、热更新权重（`weight_updater.py`） | 通过 `_sched_to_fwd_event` 喂给 `forward_stream`；受 `_apply_war_barrier` 约束不覆写未读共享输入 |
| **`copy_stream`** | `scheduler.py` (`init_overlap`) | Overlap 模式与 PP 模式默认初始化 | 专用异步 D2H 拷贝流：将 `next_token_ids`、`logprobs` 等结果拷入 Pinned Host 内存 | 等待 `forward_stream` 完成后拷贝，打下 `copy_done` Event 供 CPU 下一轮阻塞读取 |
| **`alt_stream` / `aux_stream`** | `model_runner.py` / `multi_stream_utils.py` / `single_batch_overlap.py` | 开启 CUDA Graph 且模型支持多流（如 MoE Shared Experts）或开启 SBO 时启用 | 单层内细粒度算子并发：并行执行 Shared Experts 与 Routed Experts，或 SBO 中 `down_gemm` 与 `combine` 重叠 | 通过 `events[0]` / `events[1]` 对 `forward_stream` 做标准 Fork-Join，自动被 CUDA Graph 传染捕获 |
| **DeepEP / NCCL 通信流** | 通信后端（DeepEP / `ProcessGroupNCCL`） | 多卡 TP / EP / DP Attention 部署 | TP AllReduce、EP All-to-All Dispatch & Combine；Prefill TBO 下与主计算流按 SM 配额并行 | 通过 Event（Normal Mode）或零 SM 占用 IBGDA Hook（Low-Latency Mode）与 `forward_stream` 同步 |
| **`pp_comm_stream`** | `scheduler_pp_mixin.py` | PP 并行且 `SGLANG_PP_COMM_OVERLAP=1` | 将跨流水线阶段的隐藏状态（`PPProxyTensors`）Send/Recv 从 `schedule_stream` 剥离 | 异步发送不阻塞下一微批前向；接收张量需 `record_stream(forward_stream)` 防缓存分配器提前复用 |
| **HiCache 双流（`host_to_device` / `device_to_host`）** | `cache_controller.py` / `l2_transfer_engine` | 开启 `--enable-hierarchical-cache` | 专职 PCIe 方向的 L1 GPU ↔ L2 Host Pinned Memory 异步 KV 换入与写回 | 写回前等 `write_fence_stream`，换入前等 `load_fence_stream`；`forward_stream` 通过 `LayerLoadingEvent` 逐层等待 |

> **为什么早期文档里常见 `tp_worker_overlap_thread.py`，而新版主干收拢到了单线程三流？**
> 早期 SGLang 曾通过单独的 Python 后台线程（`TpModelWorkerClient`）异步发射 `forward_stream`，但多线程竞争 Python GIL、对象拷贝隔离以及与 Speculative Decoding / PP / HiCache 的状态同步复杂度极高。现代 SGLang 已演进为**单调度线程 + 三条异步 CUDA Stream（`schedule_stream` / `forward_stream` / `copy_stream`）+ `inflight_steps` 队列**的架构：充分利用 CUDA API 本身异步发射的特性，在单线程内既完全消除 GIL 竞争，又保留了完整的 One-Batch-Ahead 重叠能力。

---

## 三、零开销重叠调度（Overlap Scheduling）中的 Stream 协作

在《[SGLang 推理引擎调度主干解析](/2026/12/22/sglang-scheduler-core/)》第六节中，我们从算法视角介绍了 One-Batch-Ahead 流水线与 Future Token“先占坑、后填空”的思想。这一节我们下潜到 **`scheduler.py` 的 CUDA Stream 与 Event 层**，看 SGLang 如何在不引入任何数据竞争（Data Race）的前提下，让 CPU 调度、GPU 前向和 D2H 结果拷贝严丝合缝地咬合在一起。

### 3.1 `event_loop_overlap` 的三流协作全过程

在看完整时间线之前，先用大白话明确图里反复出现的几个关键动作——它们各自负责把“上一轮算出的结果”无缝接力给“下一轮”：

| 动作名 | 运行位置 | 通俗含义（到底在干什么？） |
| :--- | :--- | :--- |
| **组 Batch + 元数据 H2D** | CPU + `schedule_stream` | CPU 乐观假设上一轮请求还没结束，提前给 Step $t+1$ 分配 KV 槽位、准备页表和长度元数据，异步拷到 GPU 共享输入区（此时还不知道上一轮吐了啥词，输入 token 先空着占坑）。 |
| **`resolve`**（`resolve_forward_inputs`） | GPU `forward_stream` | **“显存原地填空”**。Step $t+1$ 正式开算前，直接在 GPU 显存里从 `FutureMap` 取出 Step $t$ 刚采样好的真实 token ID，填进 Step $t+1$ 的输入槽位（全程不经 CPU）。 |
| **`Forward + Sample`** | GPU `forward_stream` | 执行模型整套 Transformer 前向传播（或回放 CUDA Graph）并采样出本轮新的 token ID。 |
| **`publish`**（`future_map.publish`） | GPU `forward_stream` | **“把刚算出的新词挂上显存公告板”**。采样结束后，立刻把本轮新 token ID 和最新 `seq_lens` 写入 GPU 显存里的 `FutureMap` 表中，专供紧随其后的下一轮 `resolve` 原地读取。 |
| **异步 D2H & `copy_done`** | GPU `copy_stream` | 把刚采样出的 token ID / logprobs 异步拷回 CPU 锁页内存，并在拷贝末尾打下一个 `copy_done` 完成事件，通知 CPU “结果已到，可以来拿”。 |
| **WAR 屏障**（`shared_read_done`） | `forward_stream` → `schedule_stream` | **“防抢跑写脏”**。通知 `schedule_stream`：“Step $t+1$ 的共享输入已经被搬进私有区了，你可以放心为 Step $t+2$ 覆写共享缓冲区”。 |

理清这六个动作后，再看 `Scheduler.event_loop_overlap()` 在稳态下的一轮完整三流协作时序：

<div style="margin:1.5em 0;border:1px solid #d0d7de;border-radius:8px;background:#ffffff;overflow:hidden;box-shadow:0 1px 3px rgba(16,24,40,0.06);font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Hiragino Sans GB','Microsoft YaHei',sans-serif;">
  <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;padding:10px 16px;background:#f6f8fa;border-bottom:1px solid #d0d7de;">
    <span style="font-size:13.5px;font-weight:600;color:#1f2328;">event_loop_overlap 三流异步重叠时间线（Nsight Systems 视角）</span>
    <span style="display:flex;flex-wrap:wrap;gap:12px;font-size:11.5px;color:#57606a;">
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#dbeafe;border:1px solid #2563eb;display:inline-block;"></span>Forward / Sample</span>
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#fef3c7;border:1px solid #d97706;display:inline-block;"></span>resolve (显存填空)</span>
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#ccfbf1;border:1px solid #0d9488;display:inline-block;"></span>publish (写 FutureMap)</span>
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#ffedd5;border:1px solid #ea580c;display:inline-block;"></span>异步 D2H</span>
    </span>
  </div>
  <div style="overflow-x:auto;-webkit-overflow-scrolling:touch;padding:10px 12px 6px 12px;background:#ffffff;">
    <svg viewBox="0 0 960 392" width="100%" style="min-width:760px;display:block;height:auto;" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0284c7"/>
        </marker>
        <marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0d9488"/>
        </marker>
        <marker id="arr-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#ea580c"/>
        </marker>
        <marker id="arr-rose" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#e11d48"/>
        </marker>
      </defs>
      <line x1="158" y1="24" x2="934" y2="24" stroke="#94a3b8" stroke-width="1.5"/>
      <polygon points="934,20 944,24 934,28" fill="#94a3b8"/>
      <text x="162" y="17" font-size="11" font-weight="600" fill="#64748b">时间轴 (Time)</text>
      <text x="320" y="17" font-size="11" fill="#64748b" text-anchor="middle">Step t 执行期</text>
      <text x="568" y="17" font-size="11" font-weight="600" fill="#1d4ed8" text-anchor="middle">Step t+1 执行期（核心重叠窗口）</text>
      <text x="828" y="17" font-size="11" fill="#64748b" text-anchor="middle">Step t+2 执行期</text>
      <rect x="6" y="42" width="948" height="62" rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>
      <rect x="6" y="130" width="948" height="62" rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>
      <rect x="6" y="224" width="948" height="68" rx="6" fill="#eff6ff" stroke="#bfdbfe" stroke-width="1.2"/>
      <rect x="6" y="320" width="948" height="62" rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>
      <line x1="422" y1="30" x2="422" y2="384" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="4,3"/>
      <line x1="714" y1="30" x2="714" y2="384" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="4,3"/>
      <line x1="154" y1="42" x2="154" y2="104" stroke="#e2e8f0" stroke-width="1"/>
      <text x="16" y="69" font-size="12.5" font-weight="700" fill="#1e293b">CPU 主线程</text>
      <text x="16" y="87" font-size="10.5" fill="#64748b">Scheduler 主循环</text>
      <line x1="154" y1="130" x2="154" y2="192" stroke="#e2e8f0" stroke-width="1"/>
      <text x="16" y="157" font-size="12" font-weight="700" fill="#0369a1">schedule_stream</text>
      <text x="16" y="175" font-size="10.5" fill="#64748b">元数据 H2D / 页表</text>
      <line x1="154" y1="224" x2="154" y2="292" stroke="#bfdbfe" stroke-width="1"/>
      <text x="16" y="253" font-size="12.5" font-weight="700" fill="#1d4ed8">forward_stream</text>
      <text x="16" y="272" font-size="10.5" fill="#3b82f6">主计算 / 采样 (0 气泡)</text>
      <line x1="154" y1="320" x2="154" y2="382" stroke="#e2e8f0" stroke-width="1"/>
      <text x="16" y="347" font-size="12.5" font-weight="700" fill="#c2410c">copy_stream</text>
      <text x="16" y="365" font-size="10.5" fill="#64748b">结果异步 D2H</text>
      <rect x="164" y="50" width="142" height="46" rx="5" fill="#f3e8ff" stroke="#7c3aed" stroke-width="1.3"/>
      <text x="235" y="70" font-size="11.5" font-weight="600" fill="#5b21b6" text-anchor="middle">组 Batch t+1</text>
      <text x="235" y="86" font-size="10" fill="#6d28d9" text-anchor="middle">分配槽位 / Future 占坑</text>
      <rect x="310" y="50" width="102" height="46" rx="5" fill="#e0e7ff" stroke="#4f46e5" stroke-width="1.3"/>
      <text x="361" y="70" font-size="11.5" font-weight="600" fill="#3730a3" text-anchor="middle">发射 Step t+1</text>
      <text x="361" y="86" font-size="10" fill="#4338ca" text-anchor="middle">异步入队，不阻塞</text>
      <rect x="416" y="50" width="96" height="46" rx="5" fill="#fff1f2" stroke="#e11d48" stroke-width="1.3" stroke-dasharray="4,2"/>
      <text x="464" y="70" font-size="11" font-weight="600" fill="#be123c" text-anchor="middle">等 copy_done(t)</text>
      <text x="464" y="86" font-size="10" fill="#e11d48" text-anchor="middle">仅等上一轮结果</text>
      <rect x="516" y="50" width="114" height="46" rx="5" fill="#dcfce7" stroke="#16a34a" stroke-width="1.3"/>
      <text x="573" y="70" font-size="11.5" font-weight="600" fill="#166534" text-anchor="middle">后处理 Step t</text>
      <text x="573" y="86" font-size="10" fill="#15803d" text-anchor="middle">判 EOS / 归树 / 推流</text>
      <rect x="634" y="50" width="96" height="46" rx="5" fill="#f3e8ff" stroke="#7c3aed" stroke-width="1.3"/>
      <text x="682" y="70" font-size="11.5" font-weight="600" fill="#5b21b6" text-anchor="middle">组 + 发射 t+2</text>
      <text x="682" y="86" font-size="10" fill="#6d28d9" text-anchor="middle">提前排进 GPU 队列</text>
      <rect x="734" y="50" width="70" height="46" rx="5" fill="#fff1f2" stroke="#e11d48" stroke-width="1.3" stroke-dasharray="4,2"/>
      <text x="769" y="70" font-size="10.5" font-weight="600" fill="#be123c" text-anchor="middle">等 copy</text>
      <text x="769" y="86" font-size="10" fill="#e11d48" text-anchor="middle">done(t+1)</text>
      <rect x="808" y="50" width="136" height="46" rx="5" fill="#dcfce7" stroke="#16a34a" stroke-width="1.3"/>
      <text x="876" y="70" font-size="11.5" font-weight="600" fill="#166534" text-anchor="middle">后处理 Step t+1 ...</text>
      <text x="876" y="86" font-size="10" fill="#15803d" text-anchor="middle">判 EOS / 归树 / 推流</text>
      <rect x="234" y="138" width="150" height="46" rx="5" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.3"/>
      <text x="309" y="158" font-size="11.5" font-weight="600" fill="#075985" text-anchor="middle">H2D 元数据 / 页表 t+1</text>
      <text x="309" y="174" font-size="10" fill="#0369a1" text-anchor="middle">写入共享输入缓冲区</text>
      <rect x="520" y="147" width="88" height="28" rx="14" fill="#f0fdfa" stroke="#0d9488" stroke-width="1" stroke-dasharray="3,2"/>
      <text x="564" y="165" font-size="10.5" font-weight="600" fill="#0f766e" text-anchor="middle">WAR 已放行</text>
      <rect x="614" y="138" width="96" height="46" rx="5" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.3"/>
      <text x="662" y="158" font-size="11.5" font-weight="600" fill="#075985" text-anchor="middle">H2D 元数据 t+2</text>
      <text x="662" y="174" font-size="10" fill="#0369a1" text-anchor="middle">与 Forward t+1 重叠</text>
      <rect x="164" y="232" width="186" height="52" rx="5" fill="#dbeafe" stroke="#2563eb" stroke-width="1.5"/>
      <text x="257" y="254" font-size="12" font-weight="700" fill="#1e3a8a" text-anchor="middle">Forward t + Sample t</text>
      <text x="257" y="272" font-size="10" fill="#1d4ed8" text-anchor="middle">CUDA Graph 回放 / 模型前向</text>
      <rect x="352" y="232" width="68" height="52" rx="5" fill="#ccfbf1" stroke="#0d9488" stroke-width="1.5"/>
      <text x="386" y="254" font-size="11.5" font-weight="700" fill="#115e59" text-anchor="middle">publish t</text>
      <text x="386" y="272" font-size="9.5" fill="#0f766e" text-anchor="middle">写 FutureMap</text>
      <rect x="424" y="232" width="84" height="52" rx="5" fill="#fef3c7" stroke="#d97706" stroke-width="1.5"/>
      <text x="466" y="254" font-size="11.5" font-weight="700" fill="#92400e" text-anchor="middle">resolve t+1</text>
      <text x="466" y="272" font-size="9.5" fill="#b45309" text-anchor="middle">显存原地填空</text>
      <rect x="514" y="232" width="130" height="52" rx="5" fill="#dbeafe" stroke="#2563eb" stroke-width="1.5"/>
      <text x="579" y="254" font-size="12" font-weight="700" fill="#1e3a8a" text-anchor="middle">Forward t+1</text>
      <text x="579" y="272" font-size="10" fill="#1d4ed8" text-anchor="middle">+ Sample t+1（零空泡）</text>
      <rect x="646" y="232" width="66" height="52" rx="5" fill="#ccfbf1" stroke="#0d9488" stroke-width="1.5"/>
      <text x="679" y="254" font-size="11" font-weight="700" fill="#115e59" text-anchor="middle">publish</text>
      <text x="679" y="272" font-size="9.5" fill="#0f766e" text-anchor="middle">Step t+1</text>
      <rect x="716" y="232" width="84" height="52" rx="5" fill="#fef3c7" stroke="#d97706" stroke-width="1.5"/>
      <text x="758" y="254" font-size="11.5" font-weight="700" fill="#92400e" text-anchor="middle">resolve t+2</text>
      <text x="758" y="272" font-size="9.5" fill="#b45309" text-anchor="middle">显存原地填空</text>
      <rect x="804" y="232" width="140" height="52" rx="5" fill="#dbeafe" stroke="#2563eb" stroke-width="1.5"/>
      <text x="874" y="254" font-size="12" font-weight="700" fill="#1e3a8a" text-anchor="middle">Forward t+2 ...</text>
      <text x="874" y="272" font-size="10" fill="#1d4ed8" text-anchor="middle">同流 FIFO 无缝衔接</text>
      <rect x="424" y="328" width="88" height="46" rx="5" fill="#ffedd5" stroke="#ea580c" stroke-width="1.3"/>
      <text x="468" y="348" font-size="11.5" font-weight="600" fill="#9a3412" text-anchor="middle">异步 D2H t</text>
      <text x="468" y="364" font-size="9.5" fill="#c2410c" text-anchor="middle">记录 copy_done(t)</text>
      <rect x="716" y="328" width="88" height="46" rx="5" fill="#ffedd5" stroke="#ea580c" stroke-width="1.3"/>
      <text x="760" y="348" font-size="11.5" font-weight="600" fill="#9a3412" text-anchor="middle">异步 D2H t+1</text>
      <text x="760" y="364" font-size="9.5" fill="#c2410c" text-anchor="middle">记录 copy_done</text>
      <path d="M 384 184 L 384 208 L 434 208 L 434 229" fill="none" stroke="#0284c7" stroke-width="1.8" marker-end="url(#arr-blue)"/>
      <circle cx="408" cy="208" r="9.5" fill="#0284c7"/>
      <text x="408" y="212" font-size="11" font-weight="700" fill="#ffffff" text-anchor="middle">1</text>
      <path d="M 710 184 L 710 208 L 724 208 L 724 229" fill="none" stroke="#0284c7" stroke-width="1.4" stroke-dasharray="3,2" marker-end="url(#arr-blue)"/>
      <path d="M 488 232 L 488 187" fill="none" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-teal)"/>
      <circle cx="488" cy="208" r="9.5" fill="#0d9488"/>
      <text x="488" y="212" font-size="11" font-weight="700" fill="#ffffff" text-anchor="middle">2</text>
      <path d="M 418 284 L 418 306 L 434 306 L 434 325" fill="none" stroke="#ea580c" stroke-width="1.8" marker-end="url(#arr-orange)"/>
      <circle cx="426" cy="306" r="9.5" fill="#ea580c"/>
      <text x="426" y="310" font-size="11" font-weight="700" fill="#ffffff" text-anchor="middle">3</text>
      <path d="M 710 284 L 710 306 L 724 306 L 724 325" fill="none" stroke="#ea580c" stroke-width="1.4" stroke-dasharray="3,2" marker-end="url(#arr-orange)"/>
      <path d="M 511 328 L 511 99" fill="none" stroke="#e11d48" stroke-width="1.8" stroke-dasharray="5,3" marker-end="url(#arr-rose)"/>
      <circle cx="511" cy="306" r="9.5" fill="#e11d48"/>
      <text x="511" y="310" font-size="11" font-weight="700" fill="#ffffff" text-anchor="middle">4</text>
      <path d="M 803 328 L 803 99" fill="none" stroke="#e11d48" stroke-width="1.4" stroke-dasharray="4,3" marker-end="url(#arr-rose)"/>
    </svg>
  </div>
  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:8px 14px;padding:10px 16px 12px 16px;background:#f8fafc;border-top:1px solid #e2e8f0;font-size:12px;line-height:1.5;color:#334155;">
    <div><span style="display:inline-block;width:16px;height:16px;line-height:16px;text-align:center;border-radius:50%;background:#0284c7;color:#fff;font-size:10.5px;font-weight:700;margin-right:5px;">1</span><strong>RAW 依赖</strong>：<code>_sched_to_fwd_event</code>，等元数据 H2D 写完再启动前向（不阻塞 CPU）。</div>
    <div><span style="display:inline-block;width:16px;height:16px;line-height:16px;text-align:center;border-radius:50%;background:#0d9488;color:#fff;font-size:10.5px;font-weight:700;margin-right:5px;">2</span><strong>WAR 屏障</strong>：<code>shared_read_done</code>，共享输入搬完立刻放行 <code>schedule_stream</code> 准备下一轮。</div>
    <div><span style="display:inline-block;width:16px;height:16px;line-height:16px;text-align:center;border-radius:50%;background:#ea580c;color:#fff;font-size:10.5px;font-weight:700;margin-right:5px;">3</span><strong>异步 D2H</strong>：采样完通知 <code>copy_stream</code> 拷贝结果，与下一步计算并行。</div>
    <div><span style="display:inline-block;width:16px;height:16px;line-height:16px;text-align:center;border-radius:50%;background:#e11d48;color:#fff;font-size:10.5px;font-weight:700;margin-right:5px;">4</span><strong>错步同步</strong>：CPU 仅阻塞等待上一轮 <code>copy_done(t)</code>，此时 GPU 已在全速跑 Step t+1。</div>
  </div>
</div>

从这张时序图可以直观看出整个 Overlap 架构的精髓：**CPU 每次阻塞等待的永远是“上一轮（Step $t$）”的 `copy_done(t)`，而此时“下一轮（Step $t+1$）”已经靠着显存里的 `publish → resolve` 接力在 `forward_stream` 上全速跑起来了！** 只要 CPU 后处理 + 组下一批的时间小于单步 GPU Forward 时间，`forward_stream` 上就不会出现哪怕 1 微秒的空泡。

### 3.2 拆解四道核心同步边（源码级剖析）

要让上面这条三流流水线既快又不出错，必须精确守住四道依赖边界：

#### 边 1：RAW 依赖（`schedule_stream` → `forward_stream`）
在 `run_batch()` 中，调度器刚刚在 `schedule_stream` 上写完本轮的页表索引（`req_to_token_pool`）、序列长度及 H2D 元数据。切换到 `forward_stream_ctx` 启动模型前向之前，必须插入一条纯 GPU 侧的 **Read-After-Write** 屏障：

```python
# python/sglang/srt/managers/scheduler.py::run_batch (简化)
with self.forward_stream_ctx:
    # 纯 GPU 侧依赖：forward_stream 等 schedule_stream 写完元数据，Host 立即返回
    _order_stream_after(
        self.forward_stream,
        self.schedule_stream,
        self._sched_to_fwd_event,
    )
    # 在 forward_stream 上消费暂存输入，并从 FutureMap 原地 gather 上一步采样结果
    self.resolve_forward_inputs(batch, self.future_map)

    with self._forward_isolation(batch, overlap=True):
        batch_result = self.active_worker.forward_batch_generation(batch)
        # 将最新采样 token 与 seq_lens 发布到 GPU 侧 FutureMap
        self.future_map.publish(future_indices, batch.seq_lens + 1)
        # 触发 copy_stream 异步 D2H 回传
        self._copy_result_to_cpu(batch_result, batch)
```

#### 边 2：同流 FIFO 接力（Step $t$ → Step $t+1$ 都在 `forward_stream`）
为什么 Step $t+1$ 的 `resolve_forward_inputs` 既不用等 CPU、也不用额外插 Event 就能安全读到 Step $t$ 的真实 token，而且不会踩脏 Step $t$ 的 CUDA Graph 静态 Buffer？
- 答案就是 **同一条 `forward_stream` 的严格 FIFO 属性**。
- Step $t$ 的 `forward` → `sample` → `future_map.publish` 与 Step $t+1$ 的 `resolve_forward_inputs` → 静态缓冲 `copy_()` → `graph.replay()` 全部按序排在 `forward_stream` 上。GPU 硬件保证 Step $t$ 最后一个 Kernel 落盘后，才会执行 Step $t+1$ 的第一条拷贝与回填指令。

#### 边 3：D2H 异步剥离（`forward_stream` → `copy_stream` → CPU）
模型前向在 `forward_stream` 算完后，SGLang 并不直接同步拷贝回 CPU，而是通过 `_copy_result_to_cpu()` 交给独立的 `copy_stream`：
1. `copy_stream` 通过 Event 等待 `forward_stream`（以及可能存在的 `side_stream_done`）完成采样；
2. 在 `copy_stream_ctx` 中发起 `non_blocking=True` 的异步 D2H 拷贝至 Pinned Host Memory，并在末尾记录 `batch_result.copy_done` Event；
3. **跨平台工程细节**：在 AMD ROCm/HIP 平台上，实测对极小的 `next_token_ids` 张量做跨流 Event 同步的驱动开销反而大于 D2H 本身，因此 SGLang 特判 `if _is_hip:` 直接留在 `forward_stream` 上发起 D2H，而在 NVIDIA CUDA 上走独立 `copy_stream` 以与下一步前向计算并行。
4. CPU 直到下一轮在 `process_batch_result()` 中真正需要读取上一轮 token 判定 EOS/Stop 时，才调用 `step.result.copy_done.synchronize()`。

#### 边 4：最容易被忽视的防线 —— WAR 屏障（`forward_stream` → `schedule_stream`）
这是多流 Overlap 中最精妙的设计。思考一个 **Write-After-Read（WAR）冒险**：
- CPU 发射完 Step $t$ 的 `forward_stream` 任务后立刻返回，紧接着就开始在 `schedule_stream` 上为 Step $t+1$ 组装数据、覆写调度器与 Worker 共享的输入缓冲或页表。
- 此时 GPU 上的 `forward_stream` 可能才刚排到队尾，**还没来得及把 Step $t$ 的共享输入读走**！如果 `schedule_stream` 抢跑覆写，Step $t$ 就会读到 Step $t+1$ 的脏数据。

如果粗暴地让 `schedule_stream` 每次都等整轮 `forward_stream` 跑完，那 `schedule_stream` 的 H2D 准备就无法与 `forward_stream` 的 80 层计算重叠了！SGLang 在 `scheduler.py::_apply_war_barrier()` 中采用了**两级自适应 WAR 屏障**：

```python
# python/sglang/srt/managers/scheduler.py::_apply_war_barrier
def _apply_war_barrier(self):
    if not self._war_barrier_enabled:
        return
    runner = self.active_worker.last_shared_read_runner
    ev = runner.shared_read_done_event
    runner.shared_read_done_event = None
    if ev is not None and not envs.SGLANG_FORCE_COARSE_WAR_BARRIER.get():
        # 【细粒度优化】仅等待“共享输入拷入私有缓冲/图静态区”完成，无需等整模型算完！
        self.schedule_stream.wait_event(ev)
    else:
        # 【粗粒度兜底】等待整轮 forward_stream 结束
        _order_stream_after(
            self.schedule_stream, self.forward_stream, self._fwd_to_sched_event
        )
```

- **细粒度模式（CUDA Graph Decode & 支持 `PRE_REPLAY` 的 Prefill 后端）**：在模型前向刚起步、把共享输入张量拷入 CUDA Graph 私有静态 Buffer 之后（甚至还没进入第 0 层 Transformer！），Runner 立刻在 `forward_stream` 上打下 **`shared_read_done_event`**。于是 `schedule_stream` 只需等待这短短几微秒，就能放心地与后续几十毫秒的 80 层前向计算并行准备 Step $t+1$！
- **粗粒度兜底与特殊场景**：在未发布细粒度事件的 Eager 路径下，自动回退到整轮前向屏障；而在 RL 训练联合部署的 **`in_place` 暂停热更新权重** 场景下（如 `weight_updater.py`），由于权重在整轮前向的每一层都会被读取（而不仅仅是开头的 shared read），必须显式调用 **`wait_for_launched_forward()`**（即 `schedule_stream.wait_stream(forward_stream)`），否则热更新写入会直接踩脏正在前向计算中的模型权重！
- **跨流临时张量保活**：对于只在某一轮被 `schedule_stream` 创建、交给 `forward_stream` 消费的临时张量（例如 Mixed Chunk 中的 `mix_running_indices`），SGLang 一方面在 `overlap_utils.py` 中显式调用 `tensor.record_stream(current_stream)`，另一方面通过两步环形槽位 `self.batch_record_buf` 暂存 `extra_keep_alive_refs`，双保险杜绝跨流 Use-After-Free。

---

## 四、计算与通信重叠：Two-Batch Overlap（TBO）、SBO 与多流调度

Overlap Scheduling 消灭了 **CPU-GPU 之间的气泡**；而在大规模 MoE + Expert Parallelism（EP）部署（如 DeepSeek-V3/R1/V4、Qwen3-MoE）下，GPU 内部最大的瓶颈变成了 **All-to-All（Dispatch / Combine）通信延迟**（详见《[Fused MoE、Grouped GEMM、DeepGEMM 与 DeepEP 全景解析](/2026/12/27/fused-moe-grouped-gemm-deepgemm/)》）。

单 Batch 执行时，Attention → Gate → Dispatch → MoE GEMM → Combine 构成一条强串行依赖链，通信时计算单元全员空转。SGLang 针对大 Batch 和小 Batch 分别设计了 **Two-Batch Overlap（TBO）** 与 **Single-Batch Overlap（SBO）** 两套底层多流并发引擎。

### 4.1 TBO 的核心思想：协程化阶段切分 + 双微批交替发射

SGLang 的 TBO（`python/sglang/srt/batch_overlap/two_batch_overlap.py` 与 `operations.py`）将进入模型的单个 Batch 均分为两个微批 **Micro-batch A** 和 **Micro-batch B**，然后把每一层 Transformer 拆解为由 **`YieldOperation()`** 分隔的若干阶段（Stage），交由 `execute_overlapped_operations()` 像双协程一样交替驱动：

```python
# python/sglang/srt/batch_overlap/operations.py (核心调度骨架)
for _ in range(delta_stage):
    executor_a.next()          # 启动错相：A 先跑 delta_stage 个阶段

for _ in range(executor_a.num_stages - delta_stage):
    executor_a.next()          # A 跑完本阶段（通常是发起异步通信）后 Yield
    executor_b.next()          # 立刻切给 B 跑计算阶段，与 A 的通信硬件重叠！

for _ in range(delta_stage):
    executor_b.next()          # 收尾：B 跑完剩余阶段
```

看似同样的协程框架，在 **Prefill** 和 **Decode** 两个阶段下，SGLang 底层的 CUDA Stream 与硬件并发模型**截然不同**！

### 4.2 Prefill TBO vs Decode TBO：两种底层多流范式深度对比

查看 `python/sglang/srt/batch_overlap/operations_strategy.py` 可以清晰看到两者的差异：

| 维度 | Prefill TBO（DeepEP Normal Mode） | Decode TBO（DeepEP Low-Latency Mode） |
| :--- | :--- | :--- |
| **通信硬件机制** | NVLink + RDMA 高吞吐模式，需占用固定数量 SM 负责打包、路由与收发 | **NVSHMEM IBGDA**（GPU 直接敲网卡门铃），数据传输由 NIC 硬件后台完成，**零常驻 SM 占用** |
| **底层流与同步机制** | **双流并发（Compute Stream + DeepEP Comm Stream）+ CUDA Event 同步** | **单计算流交替 + 异步 `recv_hook`（无需额外通信流占 SM）** |
| **SM 配额隔离** | **必须隔离！** `deep_gemm_num_sms = total_num_sms - DeepEPConfig.num_sms` | **无需隔离**（`deep_gemm_num_sms = None`），计算算子可吃满 100% SM |
| **阶段错相 `tbo_delta_stages`** | **`0`**（A/B 同层对称交替） | **`2`**（A 领先 B 两个阶段，精准错开 RDMA 往返窗口） |
| **CUDA Graph 兼容性** | 常配合 BCG 或按 TBO 分桶静态化 | **完美兼容 Full CUDA Graph**（`TboCudaGraphRunnerPlugin` 预分配静态子批缓冲） |

#### 1）Prefill TBO：双流并发 + SM 物理切分（防伪重叠）

在 Prefill 阶段，最容易踩的一个坑叫**“逻辑双流、物理串行”**：你把 Micro-batch A 的 DeepEP Dispatch 提交到通信流，把 Micro-batch B 的 DeepGEMM 提交到计算流；但如果 DeepGEMM 启动了打满全卡 132 个 SM 的持久化 Grid，通信流的 Dispatch Kernel 就根本抢不到 SM，只能在硬件队列里干等 B 算完！

SGLang 的解法非常硬核——在 `operations_strategy.py` 中直接按 SM 数量硬切：
- 给 DeepEP 通信流预留 `DeepEPConfig.num_sms`（例如 H100/H800 上典型 20 ~ 24 个 SM）；
- 将计算流上 DeepGEMM 的最大并发 SM 数限制为 **`total_num_sms - DeepEPConfig.num_sms`**；
- 由此实现**真正的空间多路复用（Spatial Multiplexing）**：通信流与计算流在同一微秒内瓜分 GPU 的 SM 并发推进：

<div style="margin:1.5em 0;border:1px solid #d0d7de;border-radius:8px;background:#ffffff;overflow:hidden;box-shadow:0 1px 3px rgba(16,24,40,0.06);font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Hiragino Sans GB','Microsoft YaHei',sans-serif;">
  <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;padding:10px 16px;background:#f6f8fa;border-bottom:1px solid #d0d7de;">
    <span style="font-size:13.5px;font-weight:600;color:#1f2328;">Prefill TBO 双微批流水线（DeepEP Normal Mode：双流并发 + SM 配额隔离）</span>
    <span style="display:flex;flex-wrap:wrap;gap:12px;font-size:11.5px;color:#57606a;">
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#dbeafe;border:1px solid #2563eb;display:inline-block;"></span>Micro-batch A</span>
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#dcfce7;border:1px solid #16a34a;display:inline-block;"></span>Micro-batch B</span>
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#ffedd5;border:1px solid #ea580c;display:inline-block;"></span>DeepEP 通信</span>
    </span>
  </div>
  <div style="overflow-x:auto;-webkit-overflow-scrolling:touch;padding:10px 12px 12px 12px;background:#ffffff;">
    <svg viewBox="0 0 960 222" width="100%" style="min-width:740px;display:block;height:auto;" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="tbo-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#2563eb"/>
        </marker>
        <marker id="tbo-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#16a34a"/>
        </marker>
      </defs>
      <line x1="176" y1="22" x2="934" y2="22" stroke="#94a3b8" stroke-width="1.5"/>
      <polygon points="934,18 944,22 934,26" fill="#94a3b8"/>
      <text x="180" y="15" font-size="11" font-weight="600" fill="#64748b">时间轴 (单层 Transformer 内双微批交替推进)</text>
      <rect x="6" y="38" width="948" height="66" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>
      <rect x="6" y="140" width="948" height="72" rx="6" fill="#fff7ed" stroke="#fed7aa" stroke-width="1"/>
      <line x1="172" y1="38" x2="172" y2="104" stroke="#cbd5e1" stroke-width="1"/>
      <text x="16" y="66" font-size="12" font-weight="700" fill="#1e293b">Compute Stream</text>
      <text x="16" y="85" font-size="10.5" fill="#475569">配额: 108 SMs (余量)</text>
      <line x1="172" y1="140" x2="172" y2="212" stroke="#fed7aa" stroke-width="1"/>
      <text x="16" y="170" font-size="12" font-weight="700" fill="#c2410c">DeepEP Comm Stream</text>
      <text x="16" y="189" font-size="10.5" fill="#ea580c">配额: 24 SMs (num_sms)</text>
      <rect x="182" y="47" width="122" height="48" rx="5" fill="#dbeafe" stroke="#2563eb" stroke-width="1.4"/>
      <text x="243" y="68" font-size="11.5" font-weight="700" fill="#1e3a8a" text-anchor="middle">A: Attn + Gate</text>
      <text x="243" y="84" font-size="10" fill="#2563eb" text-anchor="middle">发起 Dispatch → Yield</text>
      <rect x="308" y="47" width="122" height="48" rx="5" fill="#dcfce7" stroke="#16a34a" stroke-width="1.4"/>
      <text x="369" y="68" font-size="11.5" font-weight="700" fill="#14532d" text-anchor="middle">B: Attn + Gate</text>
      <text x="369" y="84" font-size="10" fill="#15803d" text-anchor="middle">与 A Dispatch 并行</text>
      <rect x="434" y="47" width="122" height="48" rx="5" fill="#dbeafe" stroke="#2563eb" stroke-width="1.4"/>
      <text x="495" y="68" font-size="11.5" font-weight="700" fill="#1e3a8a" text-anchor="middle">A: MoE GEMM</text>
      <text x="495" y="84" font-size="10" fill="#2563eb" text-anchor="middle">与 B Dispatch 并行</text>
      <rect x="560" y="47" width="122" height="48" rx="5" fill="#dcfce7" stroke="#16a34a" stroke-width="1.4"/>
      <text x="621" y="68" font-size="11.5" font-weight="700" fill="#14532d" text-anchor="middle">B: MoE GEMM</text>
      <text x="621" y="84" font-size="10" fill="#15803d" text-anchor="middle">与 A Combine 并行</text>
      <rect x="686" y="47" width="122" height="48" rx="5" fill="#dbeafe" stroke="#2563eb" stroke-width="1.4"/>
      <text x="747" y="68" font-size="11.5" font-weight="700" fill="#1e3a8a" text-anchor="middle">A: Shared + Out</text>
      <text x="747" y="84" font-size="10" fill="#2563eb" text-anchor="middle">与 B Combine 并行</text>
      <rect x="812" y="47" width="128" height="48" rx="5" fill="#dcfce7" stroke="#16a34a" stroke-width="1.4"/>
      <text x="876" y="68" font-size="11.5" font-weight="700" fill="#14532d" text-anchor="middle">B: Shared + Out</text>
      <text x="876" y="84" font-size="10" fill="#15803d" text-anchor="middle">收尾进入下一层</text>
      <rect x="308" y="150" width="122" height="50" rx="5" fill="#ffedd5" stroke="#2563eb" stroke-width="1.5"/>
      <text x="369" y="172" font-size="11.5" font-weight="700" fill="#1e3a8a" text-anchor="middle">A: Dispatch</text>
      <text x="369" y="188" font-size="10" fill="#c2410c" text-anchor="middle">NVLink / RDMA</text>
      <rect x="434" y="150" width="122" height="50" rx="5" fill="#ffedd5" stroke="#16a34a" stroke-width="1.5"/>
      <text x="495" y="172" font-size="11.5" font-weight="700" fill="#14532d" text-anchor="middle">B: Dispatch</text>
      <text x="495" y="188" font-size="10" fill="#c2410c" text-anchor="middle">NVLink / RDMA</text>
      <rect x="560" y="150" width="122" height="50" rx="5" fill="#ffedd5" stroke="#2563eb" stroke-width="1.5"/>
      <text x="621" y="172" font-size="11.5" font-weight="700" fill="#1e3a8a" text-anchor="middle">A: Combine</text>
      <text x="621" y="188" font-size="10" fill="#c2410c" text-anchor="middle">聚合回传源卡</text>
      <rect x="686" y="150" width="122" height="50" rx="5" fill="#ffedd5" stroke="#16a34a" stroke-width="1.5"/>
      <text x="747" y="172" font-size="11.5" font-weight="700" fill="#14532d" text-anchor="middle">B: Combine</text>
      <text x="747" y="188" font-size="10" fill="#c2410c" text-anchor="middle">聚合回传源卡</text>
      <path d="M 294 95 L 294 120 L 318 120 L 318 147" fill="none" stroke="#2563eb" stroke-width="1.6" marker-end="url(#tbo-a)"/>
      <path d="M 418 150 L 418 126 L 442 126 L 442 98" fill="none" stroke="#2563eb" stroke-width="1.6" marker-end="url(#tbo-a)"/>
      <path d="M 544 95 L 544 120 L 568 120 L 568 147" fill="none" stroke="#2563eb" stroke-width="1.6" marker-end="url(#tbo-a)"/>
      <path d="M 670 150 L 670 126 L 694 126 L 694 98" fill="none" stroke="#2563eb" stroke-width="1.6" marker-end="url(#tbo-a)"/>
      <path d="M 426 95 L 426 114 L 448 114 L 448 147" fill="none" stroke="#16a34a" stroke-width="1.6" stroke-dasharray="4,2" marker-end="url(#tbo-b)"/>
      <path d="M 552 150 L 552 132 L 574 132 L 574 98" fill="none" stroke="#16a34a" stroke-width="1.6" stroke-dasharray="4,2" marker-end="url(#tbo-b)"/>
      <path d="M 678 95 L 678 114 L 700 114 L 700 147" fill="none" stroke="#16a34a" stroke-width="1.6" stroke-dasharray="4,2" marker-end="url(#tbo-b)"/>
      <path d="M 802 150 L 802 126 L 824 126 L 824 98" fill="none" stroke="#16a34a" stroke-width="1.6" stroke-dasharray="4,2" marker-end="url(#tbo-b)"/>
    </svg>
  </div>
</div>

#### 2）Decode TBO：IBGDA 零 SM 占用 Hook + `tbo_delta_stages = 2` 错相流水

Decode 阶段每次传输的数据量极小，如果为了通信白白割掉 24 个 SM，反而会拖慢本就吃紧的解码算子。因此 Decode TBO 采用 DeepEP Low-Latency 模式的 **`return_recv_hook=True`** 机制：
- `op_dispatch_a` 在计算流上发射一个极短的发送 Kernel（触发 IBGDA RDMA Write），网卡接手后台搬运后 Kernel 立刻退出，返回一个轻量级 `recv_hook`；
- 随后立刻 `YieldOperation()`，**同一条计算流**无缝切去执行另一个微批的 Attention / Shared Experts / MoE GEMM；
- 间隔 `tbo_delta_stages = 2` 个阶段后，再切回来调用 `op_dispatch_b`（执行 `recv_hook` 轮询等待远端数据落地到静态接收区），此时 RDMA 传输早已在后台悄悄完成！

> **TBO 均衡切分与 DP Rank 一致性铁律**
> 1. **切分均衡**：如果按请求边界粗暴切分（比如 3 条请求长度分别为 `7003, 6928, 2453`），会切成 `7003 vs 9381`，快微批干等慢微批造成重叠窗口浪费。SGLang 通过 **Token 级均衡切分**（`compute_split_token_index`）尽量保证两个微批计算量 1:1 对称。
> 2. **全 Rank 一致**：在 DP Attention + EP 场景下，`TboDPAttentionPreparer` 会在前向开始前对所有 DP Rank 做一次轻量全局同步（取 `min(local_can_run_tbo)` 并校验 `forward_mode` 一致），确保所有卡要么全员走 TBO、要么全员退回非 TBO，绝不出现部分卡切两批通信、部分卡切一批导致集体通信死锁。

### 4.3 小 Batch 救星：Single-Batch Overlap（SBO）与单层内 `alt_stream` 并发

当并发 Batch 很小（例如低延迟在线推理只有几个请求）时，把 Batch 劈成两半会导致单个 GEMM 的 `M` 维度腰斩，Tensor Core 利用率暴跌，TBO 反而变慢。此时 SGLang 启用 **Single-Batch Overlap（SBO，`single_batch_overlap.py`）** 与通用双流工具 **`maybe_execute_in_parallel`（`multi_stream_utils.py`）**：

1. **Shared Experts 与 Routed Experts / Combine 双流并行**
   在 DeepSeek 等带共享专家的 MoE 架构中，Shared Experts 的计算完全不依赖 Router 路由和 All-to-All Dispatch。SGLang 通过 `multi_stream_utils.py` 将其分叉到辅助流 `aux_stream`（`alt_stream`）并行执行：

```python
# python/sglang/srt/utils/multi_stream_utils.py::maybe_execute_in_parallel
multi_stream = do_multi_stream() and aux_stream is not None
if multi_stream:
    events[0].record()             # 主流打点
    result0 = fn0()                # 主流跑 Routed Experts / Combine

    with torch.cuda.stream(aux_stream):
        events[0].wait()           # 副流等待输入就绪（Fork）
        result1 = fn1()            # 副流并发跑 Shared Experts
        events[1].record()         # 副流打点
    events[1].wait()               # 主流汇合（Join）
```

   注意源码中的关键工程约束：**`multi_stream` 仅在开启 CUDA Graph 时才默认激活**。原因很现实：Eager 模式下在 Python 层来回切流、打 Event 的 Host 发射开销可达几十微秒，很容易超过小算子并行省下来的时间；而一旦捕获进 CUDA Graph，整套 Fork-Join 退化为纯 GPU 硬件 DAG 边，几乎零 Host 开销！

2. **算子级细粒度重叠：Down GEMM 与 Combine 双流流水**
   在 `single_batch_overlap.py` 中，对于支持的后端（如 FlashInfer CuteDSL / Hopper DeepGEMM），SGLang 甚至实现了**算子内部瓦片级（Tile-level）双流重叠**：通过 `CombineOverlapArgs`（携带 `stream`、`wait_event`、`num_sms` 与设备端 `signal` 信号张量），让 `down_gemm` 每算完一批 `block_m` token 就向 `signal` 写入就绪标志；另一条流上并发启动的 `combine` Kernel 轮询 `signal`，不等整个 GEMM 全部结束就把先算完的 token 立刻发回源卡！

---

## 五、CUDA Graph 捕获与多流约束

关于 SGLang 的两层 CUDA Graph 架构（Runner / Backend）、变长静态化与 Breakable CUDA Graph（BCG）原理，已在《[SGLang CUDA Graph 深度解析](/2026/12/29/sglang-cuda-graph/)》中全面拆解。本节聚焦**多流并发与 CUDA Graph 交互时的底层规则、传染机制与隐藏雷区**。

### 5.1 为什么非默认流是硬性前提？

CUDA 驱动明确规定：**严禁在 Legacy Default Stream（Stream 0）上调用 `cudaStreamBeginCapture`**。因为 Stream 0 承载着隐式全局同步契约，任何图外的第三方库或运行时隐式操作落到 Stream 0 都可能意外闯入捕获范围，彻底破坏图 DAG 的自封闭性。在 SGLang 中，所有 Decode / Prefill / EAGLE 的图捕获与回放均严格在独立的非默认流 **`forward_stream`** 上执行。

### 5.2 Fork-Join 捕获传染机制与三大高频报错

当模型内部使用 `alt_stream`（如 Shared Experts 并行或 SBO）或通信副流时，开发者**不需要**手动对每一条副流调用 `BeginCapture`。CUDA 驱动提供了一套自动的 **Event 传染（Stream Capture Propagation）**机制：

<div style="margin:1.5em 0;border:1px solid #d0d7de;border-radius:8px;background:#ffffff;overflow:hidden;box-shadow:0 1px 3px rgba(16,24,40,0.06);font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Hiragino Sans GB','Microsoft YaHei',sans-serif;">
  <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;padding:10px 16px;background:#f6f8fa;border-bottom:1px solid #d0d7de;">
    <span style="font-size:13.5px;font-weight:600;color:#1f2328;">CUDA Graph 多流捕获传染（Fork-Join 合法闭环 vs 典型违规拓扑）</span>
    <span style="display:flex;flex-wrap:wrap;gap:12px;font-size:11.5px;color:#57606a;">
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#dbeafe;border:1px solid #2563eb;display:inline-block;"></span>主捕获流</span>
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#ede9fe;border:1px solid #7c3aed;display:inline-block;"></span>被传染支流</span>
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#f1f5f9;border:1px dashed #94a3b8;display:inline-block;"></span>图外普通流</span>
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#ffe4e6;border:1px solid #e11d48;display:inline-block;"></span>违规报错</span>
    </span>
  </div>
  <div style="overflow-x:auto;-webkit-overflow-scrolling:touch;padding:12px 12px 12px 12px;background:#ffffff;">
    <svg viewBox="0 0 960 392" width="100%" style="min-width:760px;display:block;height:auto;" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="fg-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#2563eb"/>
        </marker>
        <marker id="fg-purple" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#7c3aed"/>
        </marker>
        <marker id="fg-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0d9488"/>
        </marker>
        <marker id="fg-rose" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#e11d48"/>
        </marker>
      </defs>
      <rect x="8" y="8" width="944" height="224" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>
      <rect x="20" y="18" width="234" height="22" rx="11" fill="#dcfce7" stroke="#86efac" stroke-width="1"/>
      <text x="137" y="33" font-size="11" font-weight="700" fill="#166534" text-anchor="middle">合法闭环：Fork-Join 自动传染成单张 DAG</text>
      <rect x="138" y="48" width="762" height="172" rx="8" fill="#ffffff" stroke="#2563eb" stroke-width="1.6" stroke-dasharray="6,4"/>
      <rect x="108" y="56" width="94" height="20" rx="4" fill="#2563eb"/>
      <text x="155" y="70" font-size="9.8" font-weight="700" fill="#ffffff" text-anchor="middle">BeginCapture</text>
      <rect x="844" y="56" width="84" height="20" rx="4" fill="#2563eb"/>
      <text x="886" y="70" font-size="9.8" font-weight="700" fill="#ffffff" text-anchor="middle">EndCapture</text>
      <text x="20" y="108" font-size="11.5" font-weight="700" fill="#1d4ed8">forward_stream</text>
      <text x="20" y="123" font-size="9.8" fill="#64748b">主捕获流</text>
      <text x="20" y="182" font-size="11.5" font-weight="700" fill="#6d28d9">alt_stream</text>
      <text x="20" y="197" font-size="9.8" fill="#64748b">被传染支流</text>
      <rect x="158" y="88" width="128" height="44" rx="6" fill="#dbeafe" stroke="#2563eb" stroke-width="1.5"/>
      <text x="222" y="107" font-size="11.5" font-weight="700" fill="#1e3a8a" text-anchor="middle">op_A (Node A)</text>
      <text x="222" y="123" font-size="9.8" fill="#1d4ed8" text-anchor="middle">前序输入 / Norm</text>
      <rect x="424" y="88" width="184" height="44" rx="6" fill="#dbeafe" stroke="#2563eb" stroke-width="1.5"/>
      <text x="516" y="107" font-size="11.5" font-weight="700" fill="#1e3a8a" text-anchor="middle">op_B (Routed / Combine)</text>
      <text x="516" y="123" font-size="9.8" fill="#1d4ed8" text-anchor="middle">与 op_C 在硬件上并发执行</text>
      <rect x="742" y="88" width="136" height="44" rx="6" fill="#dbeafe" stroke="#2563eb" stroke-width="1.5"/>
      <text x="810" y="107" font-size="11.5" font-weight="700" fill="#1e3a8a" text-anchor="middle">op_D (Node D)</text>
      <text x="810" y="123" font-size="9.8" fill="#1d4ed8" text-anchor="middle">Residual Add 汇合</text>
      <rect x="158" y="164" width="128" height="36" rx="18" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3,2"/>
      <text x="222" y="186" font-size="10" fill="#64748b" text-anchor="middle">尚未进入捕获态</text>
      <rect x="424" y="160" width="184" height="44" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.6"/>
      <text x="516" y="179" font-size="11.5" font-weight="700" fill="#5b21b6" text-anchor="middle">op_C (Shared Experts)</text>
      <text x="516" y="195" font-size="9.8" fill="#6d28d9" text-anchor="middle">被 Event 传染，自动录进同张图</text>
      <rect x="742" y="164" width="136" height="36" rx="18" fill="#f0fdfa" stroke="#5eead4" stroke-width="1" stroke-dasharray="3,2"/>
      <text x="810" y="186" font-size="10" font-weight="600" fill="#0f766e" text-anchor="middle">已收口，安全退出捕获</text>
      <path d="M 286 110 L 420 110" fill="none" stroke="#2563eb" stroke-width="1.8" marker-end="url(#fg-blue)"/>
      <path d="M 608 110 L 738 110" fill="none" stroke="#2563eb" stroke-width="1.8" marker-end="url(#fg-blue)"/>
      <path d="M 286 122 L 348 122 L 348 182 L 420 182" fill="none" stroke="#7c3aed" stroke-width="2" marker-end="url(#fg-purple)"/>
      <rect x="294" y="138" width="120" height="32" rx="4" fill="#ffffff" stroke="#c4b5fd" stroke-width="1"/>
      <text x="354" y="151" font-size="9.5" font-weight="700" fill="#6d28d9" text-anchor="middle">① Fork 传染瞬间</text>
      <text x="354" y="164" font-size="8.8" fill="#7c3aed" text-anchor="middle">alt.wait_event(ev_fork)</text>
      <path d="M 608 182 L 676 182 L 676 122 L 738 122" fill="none" stroke="#0d9488" stroke-width="2" marker-end="url(#fg-teal)"/>
      <rect x="614" y="138" width="120" height="32" rx="4" fill="#ffffff" stroke="#99f6e4" stroke-width="1"/>
      <text x="674" y="151" font-size="9.5" font-weight="700" fill="#0f766e" text-anchor="middle">② Join 汇合收口</text>
      <text x="674" y="164" font-size="8.8" fill="#0d9488" text-anchor="middle">fwd.wait_event(ev_join)</text>
      <rect x="8" y="246" width="464" height="138" rx="8" fill="#fff1f2" stroke="#fda4af" stroke-width="1.2"/>
      <text x="22" y="268" font-size="11.5" font-weight="700" fill="#be123c">违规 A：cudaErrorStreamCaptureUnjoined（支流未收口）</text>
      <rect x="22" y="280" width="388" height="90" rx="6" fill="#ffffff" stroke="#e11d48" stroke-width="1.2" stroke-dasharray="5,3"/>
      <rect x="34" y="290" width="76" height="28" rx="4" fill="#dbeafe" stroke="#2563eb" stroke-width="1.2"/>
      <text x="72" y="308" font-size="10" font-weight="600" fill="#1e3a8a" text-anchor="middle">op_A</text>
      <rect x="166" y="290" width="90" height="28" rx="4" fill="#dbeafe" stroke="#2563eb" stroke-width="1.2"/>
      <text x="211" y="308" font-size="10" font-weight="600" fill="#1e3a8a" text-anchor="middle">op_B → op_D</text>
      <rect x="166" y="332" width="110" height="28" rx="4" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.2"/>
      <text x="221" y="350" font-size="10" font-weight="600" fill="#5b21b6" text-anchor="middle">alt_stream: op_C</text>
      <path d="M 110 304 L 162 304" fill="none" stroke="#2563eb" stroke-width="1.4" marker-end="url(#fg-blue)"/>
      <path d="M 110 310 L 136 310 L 136 346 L 162 346" fill="none" stroke="#7c3aed" stroke-width="1.4" marker-end="url(#fg-purple)"/>
      <path d="M 256 304 L 386 304" fill="none" stroke="#2563eb" stroke-width="1.4" marker-end="url(#fg-blue)"/>
      <path d="M 276 346 L 386 346" fill="none" stroke="#e11d48" stroke-width="1.8" stroke-dasharray="4,2" marker-end="url(#fg-rose)"/>
      <text x="331" y="339" font-size="9.2" font-weight="700" fill="#be123c" text-anchor="middle">漏 Join 回主流!</text>
      <rect x="392" y="294" width="70" height="62" rx="6" fill="#ffe4e6" stroke="#e11d48" stroke-width="1.5"/>
      <text x="427" y="315" font-size="10" font-weight="700" fill="#be123c" text-anchor="middle">End</text>
      <text x="427" y="329" font-size="10" font-weight="700" fill="#be123c" text-anchor="middle">Capture</text>
      <text x="427" y="346" font-size="10.5" font-weight="700" fill="#e11d48" text-anchor="middle">✗ 报错</text>
      <rect x="488" y="246" width="464" height="138" rx="8" fill="#fff1f2" stroke="#fda4af" stroke-width="1.2"/>
      <text x="502" y="268" font-size="11.5" font-weight="700" fill="#be123c">违规 B：cudaErrorStreamCaptureIsolation（图内外非法交叉）</text>
      <rect x="502" y="280" width="144" height="90" rx="6" fill="#f1f5f9" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4,2"/>
      <text x="574" y="300" font-size="10" font-weight="700" fill="#475569" text-anchor="middle">图外普通流</text>
      <rect x="514" y="312" width="120" height="44" rx="5" fill="#ffffff" stroke="#64748b" stroke-width="1.2"/>
      <text x="574" y="331" font-size="9.8" font-weight="600" fill="#334155" text-anchor="middle">schedule / HiCache</text>
      <text x="574" y="346" font-size="9" fill="#64748b" text-anchor="middle">ev_ext.record()</text>
      <rect x="742" y="280" width="196" height="90" rx="6" fill="#ffffff" stroke="#2563eb" stroke-width="1.3" stroke-dasharray="5,3"/>
      <text x="840" y="298" font-size="9.8" font-weight="700" fill="#2563eb" text-anchor="middle">捕获区（Capture Scope）</text>
      <rect x="760" y="312" width="160" height="44" rx="5" fill="#dbeafe" stroke="#2563eb" stroke-width="1.3"/>
      <text x="840" y="331" font-size="10" font-weight="700" fill="#1e3a8a" text-anchor="middle">forward_stream</text>
      <text x="840" y="346" font-size="9" fill="#1d4ed8" text-anchor="middle">wait_event(ev_ext)</text>
      <path d="M 634 334 L 756 334" fill="none" stroke="#e11d48" stroke-width="2" stroke-dasharray="4,2" marker-end="url(#fg-rose)"/>
      <rect x="652" y="318" width="84" height="32" rx="4" fill="#ffe4e6" stroke="#e11d48" stroke-width="1.2"/>
      <text x="694" y="332" font-size="9.2" font-weight="700" fill="#be123c" text-anchor="middle">✗ 越界依赖</text>
      <text x="694" y="344" font-size="8.6" fill="#e11d48" text-anchor="middle">破坏图封闭性</text>
    </svg>
  </div>
</div>

只要满足 **“从主流 Fork 出去、在 EndCapture 前 Join 回主流”**，单次 `graph.replay()` 就会把这张菱形 DAG 一次性交给 GPU，由硬件自动并发执行 `op_B` 和 `op_C`。反之，一旦违反拓扑封闭性，CUDA 驱动会立刻抛出以下三大高频错误：

| CUDA 错误码 | 触发根因 | 典型踩坑场景与排查方向 |
| :--- | :--- | :--- |
| **`cudaErrorStreamCaptureUnsupported`** | 捕获期间出现了不允许入图的操作 | 隐式同步（`.item()`、`.nonzero()`、非 Pinned 拷贝）、传统 `cudaMalloc`、`empty_cache()`，或在未 Warmup 通信组时首次触发 NCCL 初始化 |
| **`cudaErrorStreamCaptureUnjoined`** | 被传染的副流未在 `EndCapture` 前汇合回主捕获流 | 支流执行完忘记 `forward_stream.wait_event(ev_join)`；或者**汇合之后支流上又多发射了算子**；或者 BCG 断图边界前漏了 Join |
| **`cudaErrorStreamCaptureIsolation`** | 捕获流与图外普通流发生了非法交叉依赖 | 捕获流去 `wait_event` 一条不属于本图的普通流（如后台 `schedule_stream` / HiCache 搬运流）的 Event，或反过来把图内 Event 传给图外流等待 |

### 5.3 Capture Mode 线程隔离、Graph Pool 与 BCG 断点约束

多流架构下还有三个实战中极易中招的深水区：

1. **后台线程与 `cudaStreamCaptureMode` 冲突**
   `cudaStreamBeginCapture` 支持三种模式：`Global`（全局禁令，捕获期间**同进程内任何其他线程**发起不安全 CUDA API 都会直接报错）、`ThreadLocal`（仅约束当前捕获线程）和 `Relaxed`。如果推理服务在运行期触发重捕获，而后台仍有 HiCache 搬运线程、LoRA 加载线程或 RDMA 发送线程在向同一块 GPU 提交流操作，采用 `Global` 模式会直接误杀后台线程。因此 SGLang 将绝大多数图捕获集中在服务启动初始化阶段（此时后台调度尚未启动），并在需要时通过线程局部隔离保证互不干扰。

2. **多流下的 Graph Memory Pool 显存复用**
   SGLang 遵循**“从大桶到小桶捕获、全桶共享同一 `graph_pool`”**原则。在同张图的 Fork-Join 支流上分配的临时张量，同样由该 `graph_pool` 接管——但前提是支流与主流之间存在明确的 Event 偏序关系，防止两个并行分支的中间激活被错误复用到同一物理块。更重要的是，图外分配给多流共享的输入张量（未纳入 `graph_pool`）必须由 Runner 持有强引用直至服务退出，且每次 Replay 前只能通过同址 `copy_()` 刷新。

3. **BCG（Breakable CUDA Graph）断点处的流收口**
   在 Prefill 默认后端 **BCG** 中，遇到 `@eager_on_graph` 算子（如动态变长 Attention 或 DeepEP Normal 通信）时会原地 `EndCapture`、跑完 Eager 再开启下一段 `BeginCapture`。**工程铁律：任何 `@eager_on_graph` 断点之前，所有 Fork 出去的 `alt_stream` 支流必须已经完成 Join 收口回 `forward_stream`**，否则 `EndCapture` 会瞬间触发 `cudaErrorStreamCaptureUnjoined`。

4. **顺带一提：PDMux 多路复用中的“多流≠空间并发”陷阱**
   在 SGLang 的 PDMux（单卡混跑 Prefill 流与 Decode 流）探索中，如果只是简单把 Prefill 和 Decode 丢进两条普通 CUDA Stream，由于 Prefill Kernel 瞬间打满全部 SM，Nsight Systems 上看到的依然是串行交替。即便引入 NVIDIA Green Context 对 SM 进行物理分区，每次动态切换 SM 分区组（stream-group switching）时也不可避免地需要同步两条流，因此工程上必须在**分区切换频率**与 **Decode 尾延迟干扰**之间做精细权衡（如调节 `split_forward_token_budget` 与 `sm_group_num`）。

---

## 六、KV Cache 异步传输与卸载中的 Stream 管理

当上下文长度迈向 128K ~ 1M tokens、或系统演进为 **PD 分离（Prefill-Decode Disaggregation）** 架构时，KV Cache 的搬运量可达数 GB 甚至数十 GB。如何让 **PCIe（H2D/D2H）** 与 **RDMA 网络传输** 和 **GPU 主计算流**彻底解耦且不产生读写脏数据，是 SGLang 存储与网络侧多流设计的核心命题。

### 6.1 HiCache 分层缓存的双流搬运与逐层流水（`cache_controller.py`）

SGLang 的 **HiCache** 构建了 `L1 GPU HBM ↔ L2 Host Pinned DRAM ↔ L3 分布式存储（如 3FS / Mooncake Store）` 的三级 KV 缓存体系。在 L1 与 L2 之间，HiCache 维护了两条独立的 PCIe DMA 搬运流：

- **`device_to_host_stream`（Write Stream）**：负责 Write-Back / Write-Through，将 GPU 刚算完的前缀或冷 KV 异步卸载至 Host 内存。
- **`host_to_device_stream`（Load Stream）**：负责 Load-Back，将命中的历史前缀 KV 从 Host 异步拉回 GPU KV Pool。

两条搬运流与主计算流 `forward_stream` 之间，存在三套极其精密的同步设计：

```mermaid
flowchart LR
    subgraph GPU_FWD["forward_stream (主计算流)"]
        F1["Step t Prefill / Decode<br/>写入 KV 到 GPU Pool"]
        F2["Step t+1 Layer 0 Attention"]
        F3["Step t+1 Layer 1 Attention"]
        F1 --> F2 --> F3
    end

    subgraph HICACHE_W["device_to_host_stream (卸载流)"]
        W1["异步 D2H 卸载 Step t KV<br/>(与 Step t+1 计算完全重叠)"]
    end

    subgraph HICACHE_L["host_to_device_stream (换入流)"]
        L0["异步 H2D 加载 Layer 0 KV"]
        L1["异步 H2D 加载 Layer 1 KV"]
        L0 --> L1
    end

    F1 -->|"write_fence_stream.wait"| W1
    L0 -->|"LayerLoadingEvent[0]"| F2
    L1 -->|"LayerLoadingEvent[1]"| F3
```

1. **双向 Fence 防止跨流读写冒险**
   - **Write Fence（防拷出半成品）**：在 Overlap 模式下，当调度器在 CPU 侧将某段前缀标记为“可写回 Host”时，`forward_stream` 上真正往显存写 KV 的 Kernel 可能还在排队执行！因此调度器在初始化时将 `cache_controller.write_fence_stream = self.forward_stream`，每次启动 D2H 写回前执行：
     `self.l2_transfer_engine.device_to_host_stream.wait_stream(self.write_fence_stream)`
     这样既保证绝不拷出未算完的半成品 KV，又允许**后续 Step $t+1$ 的 `forward_stream` 计算与本次 D2H 卸载完全并发**！
   - **Load Fence（防提前覆写回收页）**：同理，当 `host_to_device_stream` 准备把历史 KV 加载进刚刚从空闲池分配出来的 GPU 物理页时，这些被回收的页可能还在被排在 `forward_stream` 队列里的上一步计算读取。通过 `load_fence_stream = self.forward_stream` 设立屏障，杜绝 Load 踩脏上一步计算。

2. **Layer-by-Layer 逐层流水换入（`LayerLoadingEvent`）**
   如果一个长请求命中了 64K token 的 Host KV Cache，全部拉回 GPU 可能需要几十毫秒。等待全部 80 层搬完再算第 0 层会白白浪费这段时间。
   HiCache 引入了按层粒度的 **`LayerLoadingEvent`**（内置 3 组环形缓冲事件池 `num_counters = 3` 以支撑多步流水）：
   - `host_to_device_stream` 按层顺序执行 H2D 拷贝，每搬完第 $L$ 层就立刻 `load_events[L].record()`；
   - `forward_stream` 提前发车！在执行到第 $L$ 层 Attention 前，只需调用 `current_stream().wait_event(load_events[L])`。
   - 结果：当 GPU 正在算第 $L$ 层 Attention 与 MLP 时，PCIe DMA 引擎已经在后台同步搬运第 $L+1, L+2$ 层的 KV，把大部分 H2D 传输延迟彻底隐藏在计算时间之下。

3. **锁页内存红线（Pinned Memory Only）**
   `cache_controller.py` 中专门有一条血泪注释：哪怕只是把几 KB 的页表索引张量 `host_indices` 传给 GPU，如果它是一个普通的 **Pageable（可分页）CPU Tensor**，调用 `.to(device)` 时 CUDA 驱动会退化为**同步拷贝并强制排空当前流上的全部排队算子**！所有参与异步 H2D/D2H 的数据与索引缓冲都必须预先锁页（`pin_memory=True`）。

### 6.2 PD 分离与 PP 流水线下的传输流解耦

在《[PD 分离（Prefill-Decode Disaggregation）原理与工程实践](/2026/12/09/pd-disaggregation/)》中，我们从系统与网络视角分析了 Mooncake / NIXL 的跨机 RDMA KV 传输；落到单卡 Stream 层面，核心在于**让 RDMA 发送既不阻塞 P 节点继续算下一个 Chunk，也不让 RadixCache 提前覆写正在发送中的显存页**：

1. **Chunk-by-Chunk 与 Prefix Early-Send（早发重叠）**
   - 在 P 节点执行 Chunked Prefill 或命中部分 RadixCache 前缀时，无需等整个 Prompt 所有 Chunk 算完才启动网络传输。
   - 对已命中的 Prefix，P 节点在 `run_batch()` 刚启动未命中后缀计算时就立即调用 `maybe_send_cached_prefix()`（同时校验 `load_pending` 防止 HiCache 刚触发的换入尚未完成，见 SGLang #44070）；
   - 对新算完的每个 Chunk，P 节点在 `forward_stream` 上记录完成事件（`forward_done` / `indices_event`），将 Event 与待发页表索引交给后台传输引擎（Mooncake / NIXL）。后台线程等待该 Event 就绪后直接触发 GPUDirect RDMA Write，而 `forward_stream` 零停顿继续算下一个 Chunk。

2. **释放门控（KV Release Gate）与 D 节点准入解耦**
   - **P 侧防早释**：已提交异步 RDMA 发送的 KV 槽位会被挂入 `inflight_queue` 锁定引用计数，直到 RDMA 传输完成回调确认后才允许解锁回 RadixCache 参与驱逐。
   - **D 侧防早读**：D 节点收到请求后先在 `prealloc_queue` 划好本地 KV 物理槽位，交由远端 P 节点直接 RDMA 写入；只有收到传输完成通知（`transfer_queue` 确认落地）后，才并入 `running_batch` 交由 `forward_stream` 启动 Decode。

3. **PP 流水线通信流解耦（`SGLANG_PP_COMM_OVERLAP=1`）**
   当 P 节点或超长上下文部署开启 Pipeline Parallelism（PP）时，默认跨 Stage 的激活值（`PPProxyTensors`）Send/Recv 会占用调度/主同步通道。开启 `SGLANG_PP_COMM_OVERLAP=1` 后，`scheduler_pp_mixin.py` 会启用专用的 **`pp_comm_stream`** 承载跨阶段张量通信，使微批 $k$ 的激活发送与微批 $k+1$ 的本阶段前向完全重叠——同时必须对 `recv_tensor_dict` 接收的代理张量严格做好跨流生命周期保护（详见下一节坑 2）。

---

## 七、常见坑点与 Profiling 调试方法

多流并发是把双刃剑：设计得当可以把 GPU 利用率拉到 95%+，但只要漏掉一个 Event 或一次 `record_stream`，就会引出最折磨人的**偶发吐乱码、随机死锁、伪并发掉速**。下面总结生产环境中最高频的五大雷区与 Nsight Systems 实战定位手法。

### 7.1 生产环境五大高频多流 Bug 清单

| 坑点类型 | 线上典型症状 | 底层根因 | 排查与根治手段 |
| :--- | :--- | :--- | :--- |
| **1. 隐式全局同步** | Nsys 里所有流在某时刻齐刷刷出现竖直红线断层，Overlap 彻底失效 | 热路径误写了 `.item()`、`.tolist()`、`torch.nonzero()`、布尔掩码索引 `x[mask]`、Pageable 张量 `.to(device)` 或 `empty_cache()` | 全部替换为异步 GPU 算子 + Pinned Memory + `copy_stream`；用 `nsys` 全局搜 `cudaStreamSynchronize` / `cudaDeviceSynchronize` |
| **2. 漏调 `record_stream()`** | **不报任何 CUDA 错误**，高并发排队深时偶发输出乱码、甚至连续吐 Token 0（真实案例：SGLang PP Disagg #47613、#62167） | `stream_A`（如 `pp_comm_stream` / `schedule_stream`）分配张量给 `forward_stream` 读，Python 引用提前释放导致分配器将正在读的显存块复用给下一微批覆写 | 对跨流消费张量显式调用 `tensor.record_stream(consumer_stream)`，或使用延迟释放缓冲。**抓虫大杀器**：`PYTORCH_ALLOC_CONF=backend:cudaMallocAsync compute-sanitizer --tool memcheck --track-stream-ordered-races=all` |
| **3. 跨流共享全局设备状态** | GPU 利用率卡死在 99% 但进程永久无响应（GPU Hang，真实案例：#50780） | Persistent Kernel / 自定义融合算子在设备端缓存全局 `grid_barrier` 计数器；当两条流并发启动该算子时，两批 CTA 互相污染同一个 barrier 计数器导致永久自旋死锁 | 禁止并发调用共享全局 barrier 的持久化算子；按流隔离计数器或强制串行屏障 |
| **4. 多 Rank 异步流完成步调分裂** | TP / EP 集群高负载下随机永久死锁，各 Rank 堆栈卡在不同的 `Stream.synchronize`（真实案例：#57641、#42465） | 异步 LoRA 加载或异步 D2H 拷贝在 Rank 0 与 Rank 1 上完成先后差了半步，导致 Rank 0 准入请求跑 Prefill、Rank 1 跑 Decode，进入 NCCL AllReduce 永久互等 | **铁律：任何影响调度准入/分支决策的异步流完成状态，必须经过全 Rank 一致的轻量集体同步（如 AllReduce MIN）后再驱动决策** |
| **5. 伪并发（有流无重叠）** | 代码开了多流，Nsys 里两条流的 Kernel 却依然首尾相接串行执行 | ① 主流大 Kernel 打满全部 SM 饿死副流；② 环境变量 **`CUDA_DEVICE_MAX_CONNECTIONS=1`** 导致硬件 Hyper-Q 退化为单队列产生 False Dependency；③ PyTorch 32 槽流池撞车别名 | ① 计算流限制 SM（如 `deep_gemm_num_sms`）；② 推理多流重叠场景下**切勿照搬 Megatron-LM 把 `CUDA_DEVICE_MAX_CONNECTIONS` 设为 1**（保持默认 8 或更高）；③ 校验 `stream_id` 去重 |

### 7.2 Nsight Systems（`nsys`）多流 Profiling 实战指南

排查多流问题绝不能靠“猜”，直接拉 **Nsight Systems（`nsys`）** 看硬件泳道是最权威的方式。

#### 1）推荐采集命令（避免录制冷启动撑爆磁盘）

在 SGLang 生产排查中，强烈推荐使用 `--capture-range=cudaProfilerApi` 搭配 SGLang 内置的 `/start_profile` 与 `/stop_profile` HTTP 接口，只精准抓取稳态推理的几十个迭代：

```bash
# 1. 启动 SGLang 服务（挂载 nsys，等待 profiler API 触发）
nsys profile \
  --trace=cuda,nvtx,osrt \
  --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --output=sglang_multistream_trace \
  python3 -m sglang.launch_server \
    --model-path <MODEL_PATH> \
    --tp 8

# 2. 待服务预热进入稳态压测后，触发精准采样（录 10~20 步即可）
curl -X POST http://127.0.0.1:30000/start_profile
sleep 3
curl -X POST http://127.0.0.1:30000/stop_profile
```

> **必加参数：`--cuda-graph-trace=node`**
> 不加此参数时，Nsys 里整张 CUDA Graph 只显示为一个黑盒条块，完全看不到图内 `forward_stream` 与 `alt_stream` 的 Fork-Join 并发结构，也无法定位图内具体哪个算子慢。加上 `--cuda-graph-trace=node` 后，图内每个 Kernel 节点与跨流依赖线都会完整展开（注意此选项会轻微增加 profiling 开销，勿用于绝对吞吐跑分）。

#### 2）看图诊断五步法（Checklist）

拿到 `.nsys-rep` 文件在 Nsight Systems GUI 打开后，按以下五步从下往上逐层排雷：

1. **先扫 GPU `forward_stream` 泳道（找气泡）**
   - 健康状态：相邻两次 Decode / Prefill 之间应当无缝紧贴（间隙 `< 50 µs`）。
   - 异常信号：每步之间出现毫秒级空白 Gap → 鼠标拉框选中 Gap，向上对齐查看 **CPU 主线程与 CUDA API 泳道**，看是 CPU 调度耗时过长（超过了一步 GPU Forward 时间），还是触发了同步等待。
2. **查 CUDA API 泳道（揪隐式同步）**
   - 过滤检查是否存在意外的长耗时 `cudaStreamSynchronize`、`cudaDeviceSynchronize` 或同步 `cudaMemcpy`。
   - 正常 Overlap 模式下，CPU 每步应仅在 `process_batch_result` 处短暂停留于上一轮的 `cudaEventSynchronize`（对应 `copy_done`）；如果此处等待耗时极长，说明上一轮 GPU 还没算完就被提前拦停（检查 `process_last_batch_early` 触发条件或是否退化成了非 Overlap）。
3. **对照 Memory / Copy 泳道与 `copy_stream` / HiCache 泳道**
   - 确认 `copy_stream` 的 D2H 拷贝条块在时间轴上与下一步 `forward_stream` 计算**上下并行重叠**；
   - 开启 HiCache 时，确认 `host_to_device_stream` 的逐层 H2D 与 `forward_stream` 的逐层 Attention 呈阶梯状流水推进，而非整块搬完才起步计算。
4. **审视 TBO / DeepEP 通信泳道与 SM 占用**
   - 在 Prefill TBO 下，观察 DeepEP 通信流与计算流是否真正上下同时亮起。如果通信流 Kernel 虽然早早发射（Launch），但在硬件泳道上延迟很久才开始执行（Queued 状态拉得很长），重点核查 `deep_gemm_num_sms + DeepEPConfig.num_sms` 是否超过物理 SM 总数，以及是否误配了 `CUDA_DEVICE_MAX_CONNECTIONS=1`。
5. **展开 CUDA Graph 节点检查 `alt_stream` 并发**
   - 放大单层 MoE 区域，确认图内 Shared Experts 节点确实运行在独立的 `alt_stream` 泳道上并与 Routed Experts / Combine 并行，且结束后通过 Event 干净地汇合回 `forward_stream`。

---

## 附：核心源码入口与延伸阅读

如果你想结合 SGLang 源码（`python/sglang/srt/`）逐行印证本文的每一条流与同步边，推荐按以下清单切入：

| 专题方向 | SGLang 源码路径 | 核心关注符号 |
| :--- | :--- | :--- |
| **三流 Overlap 与 WAR Barrier** | `managers/scheduler.py` | `init_overlap`、`event_loop_overlap`、`run_batch`、`_order_stream_after`、`_apply_war_barrier`、`wait_for_launched_forward` |
| **FutureMap 与跨流保活** | `managers/overlap_utils.py` | `resolve_forward_inputs`、`FutureRelayBuffers`、`record_stream` 保护 |
| **单层内双流并发工具** | `utils/multi_stream_utils.py` | `maybe_execute_in_parallel`、`do_multi_stream` |
| **TBO 双微批与阶段编排** | `batch_overlap/two_batch_overlap.py`<br/>`batch_overlap/operations.py`<br/>`batch_overlap/operations_strategy.py` | `execute_overlapped_operations`、`YieldOperation`、`TboDPAttentionPreparer`、`deep_gemm_num_sms` |
| **SBO 单批双流重叠** | `batch_overlap/single_batch_overlap.py` | `SboFlags`、`CombineOverlapArgs`、`DownGemmOverlapArgs` |
| **HiCache 双流与逐层事件** | `managers/cache_controller.py` | `LayerLoadingEvent`、`write_fence_stream`、`load_fence_stream`、`device_to_host_stream` |
| **PP 通信流与 PD 早发** | `managers/scheduler_pp_mixin.py`<br/>`disaggregation/prefill.py` | `pp_comm_stream`、`SGLANG_PP_COMM_OVERLAP`、`maybe_send_cached_prefix` |

**站内关联阅读：**
- 《[SGLang 推理引擎调度主干解析：连续批处理、RadixAttention、显存管理与零开销重叠调度](/2026/12/22/sglang-scheduler-core/)》
- 《[SGLang CUDA Graph 深度解析：从 Launch 瓶颈到 BCG、变长静态化、EP MoE 与重叠调度](/2026/12/29/sglang-cuda-graph/)》
- 《[Fused MoE、Grouped GEMM、DeepGEMM 与 DeepEP 全景解析：从单卡融合算子到多机 FP8 推理](/2026/12/27/fused-moe-grouped-gemm-deepgemm/)》
- 《[PD 分离（Prefill-Decode Disaggregation）原理与工程实践：KV 传输建模、异构重排、池化与 RDMA 网络](/2026/12/09/pd-disaggregation/)》
