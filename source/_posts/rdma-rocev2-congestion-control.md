---
title: "RDMA 通信原理与 RoCEv2 无损网络及拥塞控制：从 DMA/TCP、PFC/DSCP、DCQCN 到大模型推理"
date: 2026-12-13 01:00:00
tags:
  - RDMA
  - RoCEv2
  - InfiniBand
  - PFC
  - DCQCN
  - Congestion Control
  - Distributed Inference
categories:
  - Distributed Inference
  - GPU Kernel
---

在分布式 AI 训练与大规模推理集群里，光有高算力 GPU 和机内 NVLink 远远不够——一旦数据跨越服务器边界，网络通信延迟与拥塞抖动就会直接卡住整个集群的迭代节奏。理解跨机高速互联，必须把**主机内数据路径**（DMA / TCP / RDMA）、**无损以太网链路流控**（PFC / Headroom / DSCP）以及**端到端拥塞控制**（DCQCN 等）串联成一条完整因果链。

本文从两个递进场景出发，系统拆解跨机 RDMA 通信的全链路原理：前半程跟踪一块 **4 KB 梯度数据**从主机 A 到主机 B 的点对点搬运，看清 RDMA 为何能取代传统 TCP；后半程将镜头拉到 **A 和 B 各以 100 Gb/s 同时发往 C、共用唯一 100 Gb/s 交换机出口** 的拥塞现场，讲透 PFC 逐跳流控、跨三层 DSCP 识别与 DCQCN 调速状态机，并进一步延伸到**单机 8 卡服务器网卡架构**与**大模型分布式推理（PD 分离、Wide EP）对拥塞控制的严苛诉求**。

<!-- more -->

> 配套阅读：本文与《[GPU 集群机内与跨机通信底座](/2026/12/09/gpu-interconnect-networking/)》、《[PD 分离原理与工程实践](/2026/12/09/pd-disaggregation/)》、《[深入理解 Mooncake](/2026/12/10/mooncake-architecture/)》及《[Expert Parallelism 原理与推理实践](/2026/12/09/expert-parallelism/)》共同构成完整的分布式系统底层网络图谱。

---

## 1. 全景主线：从“4 KB 主机内搬运”到“200 Gb/s 挤 100 Gb/s 出口”

把整套 RDMA 与 RoCEv2 拥塞控制拆开来看，其实围绕着两个核心问题展开：

| 视角 | 演示场景 | 核心矛盾 | 对应技术章节 |
| --- | --- | --- | --- |
| **主机与点对点路径** | A 向 B 发送 **4 KB** 梯度数据 | 传统 TCP 经历多次内存拷贝、内核态切换与主机 CPU 协议处理，延迟高、CPU 占用大 | **DMA → TCP 套接字 → RDMA Write → IB / RoCEv2 封装** |
| **多流汇入共享网络** | A、B 各以 **100 Gb/s** 同时写往 C，共用交换机 **100 Gb/s** 出口（200 Gb/s 挤进 100 Gb/s 管道） | 出口持续排队导致缓存溢出丢包；一旦丢包触发 Go-Back-N 回退重传，吞吐骤降 | **逐跳流控（Credit / PFC）→ 跨子网 DSCP 识别 → 端到端拥塞控制（DCQCN 等）** |

前半场解决“**单机侧谁搬数据、谁跑协议**”，后半场解决“**网络侧怎么不丢包、源端怎么降速**”。

---

## 2. 传统网络路径的瓶颈：本地 DMA 与 TCP 套接字

### 2.1 DMA（直接内存访问）：本机已经用上了硬件搬运

很多人误以为“用了 DMA 就是 RDMA”，实际上**传统以太网通信早就使用了本地 DMA**。

**DMA（Direct Memory Access）** 允许网卡绕开 CPU 逐字节搬运指令，直接读写本机物理内存。需要牢记一个原则：**DMA 的读写方向永远以“网卡”为参照**：

- **A 发送时（DMA 读）**：操作系统驱动把发送缓冲区的本机内存地址与长度交给网卡，A 的网卡主动通过 **DMA 读** 取出 4 KB 数据并封装发送到链路；
- **B 接收时（DMA 写）**：B 的驱动提前在内存中预留好接收缓冲区，B 的网卡收到包后通过 **DMA 写** 将数据落入本机内存，再向驱动报告完成。

既然本地已经用上了 DMA，传统网络究竟慢在哪里？答案就在**两端网卡之外的操作系统与 CPU 路径**。

### 2.2 传统 TCP 套接字如何交付 4 KB 数据？

在正式传输前，服务器 B 需先调用 `socket()`、`bind()`、`listen()` 监听端口；发送机 A 调用 `socket()` 与 `connect()`，经三次握手（`SYN` → `SYN+ACK` → `ACK`）后，B 通过 `accept()` 拿到已连接套接字。随后 4 KB 数据的完整交付路径如下：

```mermaid
flowchart TB
    subgraph HostA["发送机 A"]
        direction LR
        AApp["A 应用缓冲区<br/>4 KB 源数据"] -->|"1. send() 拷贝"| AKern["A 内核发送缓冲<br/>CPU 跑 TCP 分段"]
        AKern -->|"2. 本地 DMA 读"| ANIC["A 网卡"]
    end

    subgraph HostB["接收机 B"]
        direction LR
        BNIC["B 网卡"] -->|"4. 本地 DMA 写"| BKern["B 内核接收队列<br/>TCP 排序与 ACK"]
        BKern -->|"5. recv() 拷贝<br/>读满 4096 B"| BApp["B 应用缓冲区"]
    end

    HostA -->|"3. 以太网帧经交换机<br/>（按 MAC 转发）"| HostB
```

沿途可以看到传统 TCP 无法绕开的四个硬开销：

1. **双端内存拷贝**：A 端从应用缓冲区拷贝到内核缓冲区，B 端再从内核接收队列拷贝回应用缓冲区；
2. **频繁系统调用**：每次发送与接收都要通过 `send()` / `recv()` 陷入内核态，触发上下文切换；
3. **主机 CPU 扛协议栈**：字节编号、分段、校验、累计 ACK 确认与重传全由两端主机 CPU 跑内核协议栈完成；
4. **接收端应用必须主动参与**：TCP 提供无边界字节流，若一次 `recv()` 只取到 1024 字节，B 的应用必须循环读取余下 3072 字节才算拿齐 4 KB。

---

## 3. RDMA 基本原理与一次 RDMA Write 完整流程

### 3.1 为什么需要 RDMA？

**RDMA（Remote Direct Memory Access，远程直接内存访问）** 把“本机网卡读写本机内存”进一步升级成“**跨主机网卡协同读写对端已授权的应用内存**”。用同样的 4 KB 传输对比两种路径：

| 开销来源 | 常见缓冲式 TCP 套接字 | 硬件 RDMA Write（可靠连接 RC） |
| --- | --- | --- |
| **内存拷贝** | 数据在两端的**应用与内核缓冲区**之间多次复制 | 网卡直接读取 A 的源缓冲区，直接写入 B 的目标缓冲区（**零拷贝**） |
| **系统调用** | 每次收发通过 `send()` / `recv()` 陷入内核 | 建连与内存注册后，A 可直接在**用户态**提交写请求（**内核旁路**） |
| **协议处理** | 主机 CPU 运行内核 TCP 栈处理序号、确认与重传 | 可靠连接上的序号、ACK、重传等传输处理**卸载到 RDMA 网卡硬件** |
| **接收端参与** | B 必须调用 `recv()` 从套接字中取出数据 | B 预先注册授权目标内存，写入时**无需逐次调用 `recv()`**，不打扰 B 的 CPU |

对分布式 AI 训练而言，梯度同步往往落在每次迭代的关键路径上；压低通信时延并释放主机 CPU，意味着 GPU 等待下一轮计算的时间被直接缩短。

### 3.2 RDMA 核心对象速览

应用层（如基于 `rdma-core` 的 `libibverbs`）与支持 RDMA 的专有网卡（**RNIC**）协作，主要依赖 4 个核心对象：

| 对象 | 全称 | 核心作用 |
| --- | --- | --- |
| **MR** | Memory Region（内存区域） | 将应用分配的虚拟内存锁定物理页并注册给网卡，生成虚拟地址 **`VA`**、本地访问密钥 **`lkey`**（给自家网卡用）和远程访问密钥 **`rkey`**（交给对端机器远程读写用） |
| **QP** | Queue Pair（队列对） | 类似连接端点，由成对的**发送队列 `SQ`** 和**接收队列 `RQ`** 组成；队列里的每条指令称作 **WQE（Work Queue Element）** |
| **CQ** | Completion Queue（完成队列） | 网卡执行完任务后写入一条回执记录 **CQE（Completion Queue Element）**，供应用轮询或事件通知查询结果 |
| **WR** | Work Request（工作请求） | 应用通过 `ibv_post_send()` / `ibv_post_recv()` 提交的请求描述符，由驱动/verbs 提供程序编码为 `WQE` 放入对应队列 |

### 3.3 一次普通 RDMA Write 的 4 步工作流

以可靠连接（**RC**, Reliable Connection）上一次普通、非内联、且请求生成完成记录（`IBV_SEND_SIGNALED`）的 4 KB `RDMA Write` 为例：

```mermaid
sequenceDiagram
    autonumber
    participant AApp as 主机 A 应用
    participant ANIC as 主机 A RNIC
    participant BNIC as 主机 B RNIC
    participant BMem as 主机 B 内存 MR

    Note over AApp,BMem: 阶段 1：准备 MR 与 QP（控制面提前完成）
    BMem-->>AApp: 注册目标区 MR（允许远程写）<br/>带外通道发送目标 VA 与 rkey
    Note over AApp,ANIC: 阶段 2：A 下发任务
    AApp->>ANIC: ibv_post_send() 提交 WR<br/>（源 VA/lkey/4 KB, 目标 VA/rkey）入 SQ
    Note over ANIC,BMem: 阶段 3：网卡硬件直接搬运（B 的 CPU 与 RQ 全程不参与）
    ANIC->>ANIC: 凭 lkey 通过 DMA 读出 4 KB
    ANIC->>BNIC: 封装发送 RDMA Write 报文
    BNIC->>BMem: 校验 VA、rkey 与写权限<br/>DMA 直写 B 目标 Buffer
    BNIC-->>ANIC: 返回硬件层 RC ACK 确认
    Note over AApp,ANIC: 阶段 4：A 查本地完成队列
    ANIC->>AApp: 写 CQE 到本地 CQ<br/>A 调用 ibv_poll_cq() 确认成功
```

整套流程可以归纳为 4 句话：
1. **内存在哪里（准备 MR）**：A 注册源缓冲区 MR，B 注册允许远程写的目标区 MR 并配好 RC 连接的 `QP`；B 提前把目标 `VA` 和 `rkey` 交给 A。
2. **谁下任务（提交 WR）**：A 的应用提交写请求 `WR`，写明源地址、`lkey`、4 KB 长度、目标地址和 `rkey`，入本地 `SQ` 形成 `WQE`。
3. **谁搬数据（硬件 DMA）**：A 网卡凭 `lkey` 通过 DMA 读出 4 KB 发送；B 网卡校验地址范围、`rkey` 与写权限后，通过 DMA 直接写入 B 内存。**普通 Write 不消耗 B 的 `RQ` 接收请求，B 的 CPU 零参与**。
4. **怎么知道完成（查 CQ）**：A 轮询本地 `CQ` 取出 `CQE`，确认本次写操作成功后即可安全复用本地源缓冲区。

### 3.4 关键工程问题：单边写完后，B 怎么知道数据已经就绪？

由于普通 `RDMA Write` 不会给 B 的 `CQ` 生成任何通知，如果 B 需要知道这 4 KB 何时写完可以安全读取（防止读到写了一半的残缺数据），工程上主要有两种解法：

#### 方案一：B 轮询内存约定好的标志位（Polling Flag）

A 与 B 提前约定在 4 KB 数据的末尾（或紧邻的另一处控制地址）放置一个标志位 `flag`（初始为 `0`）。在同一条 RC `QP` 上，A 先提交 4 KB 数据写入，再写入 `flag = 1`（或把 `flag` 放在单次递增落盘写入的尾部）；B 在本地循环检查该内存地址：

```c
while (*flag == 0) {
    // 忙等待轮询本地内存，直到对端 RDMA Write 将 flag 置为 1
}
// 看到 1 后说明前面 4 KB 已完整就绪，消费数据并将 *flag 重置为 0
```

就像快递员把货放进仓库后顺手翻一下门口的牌子，你无需门铃，自己每隔一毫秒看一眼牌子即可。这种方式**延迟极低、零 `RQ`/`CQ` 消耗**，但会占用 B 端 CPU 轮询开销；当连接数多达数百上千时，挨个扫内存标志位代价较高。

#### 方案二：改用 `RDMA Write with Immediate`（按响门铃）

在普通 `RDMA Write` 的基础上，A 在发送请求里**顺带携带一个 32 位（4 字节）立即数（Immediate Data）**：

1. B 必须提前向自己的接收队列 `RQ` 投递一条接收请求（`Recv WQE`），这条请求不指定数据 Buffer，只用于“接通知”；
2. A 提交 `RDMA Write with Immediate`，一方面把 4 KB 写进 B 授权的内存，另一方面捎带一个 32 位整数（如传输字节数或分片编号）；
3. B 的网卡先将 4 KB 通过 DMA 写入目标内存，**写完后再消耗 `RQ` 里的一条请求**，往 B 的 `CQ` 里投递一条携带该 32 位立即数的 `CQE`。

| 对比维度 | 轮询内存标志位 | `RDMA Write with Immediate` |
| --- | --- | --- |
| **B 是否需要投递 `RQ`** | 不需要（纯单边） | 需要（每次通知消耗 1 个 `RQ` 项，需及时补充） |
| **B 是否收到 `CQE`** | 否 | 是（且严格保序，并附带 32 位元数据） |
| **延迟与资源权衡** | 延迟最低，但持续占 CPU 忙等 | 略多网卡通知开销，但多路通知汇总到统一 `CQ`，支持休眠等待 |
| **典型适用场景** | 少数固定连接的极限微秒级低延迟 | 多节点高并发通信、变长消息通知（如 **NCCL** 常用其顺带传递实际数据长度） |

---

## 4. 承载网络与逐跳流控：InfiniBand vs RoCEv2

### 4.1 同一次 RDMA Write 的两种网络封装

无论底层跑什么网络，深蓝色的 **RDMA 传输头（含目标 QP、操作类型、rkey 等）与载荷格式一致**，区别在于外层怎么封装、交换机按什么转发：

| 对比维度 | InfiniBand（IB） | RoCE（RDMA over Converged Ethernet） |
| --- | --- | --- |
| **报文封装** | `IB 路由头` + `RDMA 传输头` + `数据片段` | **RoCEv1**：仅二层 `以太网头` + `RDMA 传输头` + `数据`（限同二层域）<br>**RoCEv2**：`以太网头 / IP / UDP` + `RDMA 传输头` + `数据`（可跨三层 IP 子网路由） |
| **转发与路由** | 专用 IB 交换网络；子网管理器（SM）下发转发表，交换机按端口本地标识 **LID** 转发 | 沿用通用以太网；同二层按 MAC 转发，跨子网按目的 IP 路由；UDP 仅用于封装，RC 序号/ACK/重传仍由两端 RNIC 负责 |
| **逐跳流控** | 原生**基于信用的流控（Credit-based）** | 以太网天生允许丢包，无损部署常采用 **PFC（基于优先级的流控）** |

> 注：一次 4 KB 写入在网络上可能拆分成多个数据包，具体分包数量取决于路径 **MTU**。

### 4.2 当共享出口开始拥塞（200 Gb/s → 100 Gb/s）

现在进入第二个场景：假设服务器 A 和 B 同时向服务器 C 写入梯度分片，各自发送速率均为 **100 Gb/s**，而交换机通往 C 的出口只有 **100 Gb/s**：

```mermaid
flowchart LR
    A["发送机 A<br/>（100 Gb/s）"] --> SW["交换机<br/>（出口缓存开始排队）"]
    B["发送机 B<br/>（100 Gb/s）"] --> SW
    SW -->|"共用 100 Gb/s 出口"| C["接收机 C"]
```

多出来的 100 Gb/s 突发流量会迅速堆积在交换机缓存中。为防止**直连下一跳的接收缓存**被灌满丢包，IB 和 RoCE 采用截然不同的逐跳防溢出机制：

- **InfiniBand 信用流控（先领配额再发）**：相邻端口间按虚拟通道（VL）通告接收方还剩多少可用缓存（信用 Credit）。上游只有确认信用足够覆盖当前数据包才允许发送；信用耗尽就必须原地等待更新，**从机制上不会把下一跳缓存发爆**。
- **RoCE 无损部署中的 PFC（快满了喊停）**：下游发现某个优先级的接收缓存涨到暂停阈值时，通知直连上一跳暂停该优先级；等缓存消化回落后，再通知恢复发送。

**关键局限**：无论是 IB Credit 还是 RoCE PFC，**都只保护直连相邻两跳的接收缓存**。一旦 A 与 B 的总发送速率长期超过 100 Gb/s 出口容量，光靠逐跳“憋住”只会导致队列一路反压回源端，必须依靠第 6 节的**端到端拥塞控制**让发送端真正把速率降下来。

---

## 5. 传统 RoCE 为什么需要无损网络：PFC、Headroom 与跨三层 DSCP

### 5.1 丢 1 个包为何重发 3 个包？（Go-Back-N 回退重传）

在 RoCE 的语境里，**无损网络（Lossless Network）** 的目标就是让受保护的流量在网络正常运行时，避免因为**交换机缓存溢出**而丢包。传统 RoCE 如此忌讳丢包，源于早期 RDMA 网卡简单的**回退重传**（Go-Back-N）硬件设计：

```text
首次发送：  [包 1] ──► [包 2 ❌ 交换机缓存溢出丢失] ──► [包 3] ──► [包 4]
接收端 C：   收到包 1，正等包 2 ──► 收到乱序的包 3、包 4 ──► 直接全部丢弃！
回退重传：  A 必须从包 2 起重发 [包 2] [包 3] [包 4] ──► 再次挤占本已拥堵的 100 Gb/s 出口
```

**丢 1 个包，却要重发 3 个包**！这些重传包再次冲进同一个瓶颈出口，引发更严重的排队与超时；在同步分布式训练中，如果这恰好是计算无法掩盖的最后一个梯度分片，整轮参数更新都会被迫推迟。（注：现代支持选择性重传 SACK 的高端网卡能显著降低这一代价，因此该重传放大效应主要针对采用传统回退重传机制的 RoCE。）

### 5.2 PFC 如何保护单跳接收缓存？

以太网一条物理链路往往承载多种业务，**PFC（Priority-based Flow Control，IEEE 802.1Qbb）** 将链路划分为 **8 个独立逻辑优先级车道（0～7）**，把 RoCE 放进受保护车道（例如优先级 3），实现“**按优先级精准喊停，不误伤其他车道**”：

```text
  上游（上一跳设备）                         下游（交换机入口端口）
  [优先级 0 队列] ──── 照常发送 ──────►      [0 号缓存]
  [优先级 3 队列] ═══► 原本正常发送 ═══►     [3 号缓存 ▓▓▓▓▓▓▓░░░] ← 触及 XOFF 警戒线
                  ◄── 发 PFC 暂停帧(仅停 P3) ──┘  （右侧留出 Headroom 兜住已在途的包）
  [优先级 6 队列] ──── 照常发送 ──────►      [6 号缓存]
```

完整动作分为 4 步（对应水池高/低水位线机制）：

1. **正常发送**：调度器按权重从 0、3、6 等各优先级队列取帧发送；
2. **达到 `XOFF`（高阈值）喊停**：下游 3 号优先级缓存涨到 `XOFF` 警戒线时，向直连上一跳回发一帧 **PFC 暂停帧**，明确指定“暂停优先级 3”；
3. **同级流等待，别级照跑**：上游收到后仅暂停优先级 3，优先级 0 和 6 等其他队列依然正常调度发送；
4. **回落到 `XON`（低阈值）恢复**：下游趁上游暂停期间把 3 号队列慢慢消化转发出去，当占用降到较低的 `XON` 水位时，发送“暂停时间为 0”的 PFC 帧通知恢复。

这里有两个极易被忽略的工程细节：
- **为什么要预留 `Headroom`？**：从下游发出 PFC 暂停帧、帧传回上游、到上游硬件真正停发需要时间，此时网线上已经在飞的帧（in-flight frames）还会继续涌入下游。`XOFF` 之上到 100% 满之间必须留足 **Headroom** 空间接住这些在途数据，否则照样溢出丢包。
- **为什么 `XOFF` 和 `XON` 要拉开距离？**：形成迟滞窗口（Hysteresis），避免水位在单一临界点附近抖动时反复启停、频繁发暂停帧。
- **潜在副作用**：若拥塞长期不解，PFC 会将背压逐跳向上游传播（Congestion Spreading），极端环路场景甚至引发 **PFC 死锁**；同时同一优先级内会造成不同流之间的**队头阻塞（HoL Blocking）**。

### 5.3 跨三层 IP 子网时，下一跳如何认出 RoCE？（基于 DSCP 的 PFC）

传统二层网络里，设备靠以太网帧 **VLAN 标签里的 `PCP` 字段**识别优先级 3。但在大规模数据中心采用 **RoCEv2 跨三层 IP 子网**部署时，这套方法会立刻失灵。

可以把一个 RoCEv2 数据包想象成“**两层套娃快递包装**”：
- **外层纸箱（二层以太网头）**：写着下一跳 MAC 地址，**`PCP` 就贴在这个外纸箱上**；
- **内层信封（三层 IP 头）**：写着端到端源/目的 IP 地址，**`DSCP`（区分服务代码点）写在这个内层信封上**。

<style>
.rpkt-card,.rpkt-card *{box-sizing:border-box;}
.rpkt-card{margin:1.3em 0;padding:16px 18px;background:#fafafa;border:1px solid #e1e4e8;border-radius:6px;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;color:#24292e;line-height:1.5;}
.rpkt-cap{font-size:13px;font-weight:600;color:#586069;margin-bottom:12px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;}
.rpkt-scroll{overflow-x:auto;-webkit-overflow-scrolling:touch;padding-bottom:2px;}
.rpkt-inner{min-width:600px;}
.rpkt-frame{display:grid;grid-template-columns:1.15fr 1.15fr 0.95fr;gap:8px;align-items:stretch;}
.rpkt-seg{border-radius:6px;padding:12px 12px;display:flex;flex-direction:column;justify-content:space-between;gap:6px;text-align:center;}
.rpkt-seg-l2{background:#fffbeb;border:1.5px dashed #d97706;}
.rpkt-seg-l3{background:#eef8fc;border:1.5px solid #258fb8;}
.rpkt-seg-data{background:#f2fbf5;border:1.5px solid #9bd4b0;}
.rpkt-title{font-size:13px;font-weight:700;color:#1f2328;}
.rpkt-sub{font-size:12px;color:#57606a;}
.rpkt-tag{display:inline-block;margin:2px auto 0;font-size:11px;font-weight:700;padding:2px 9px;border-radius:10px;white-space:nowrap;}
.rpkt-tag-l2{background:#fef3c7;color:#9a5b13;border:1px solid #f59e0b;}
.rpkt-tag-l3{background:#d7eff8;color:#145d7a;border:1px solid #258fb8;}
.rpkt-tag-data{background:#dcfce7;color:#166534;border:1px solid #86efac;}
.rpkt-notes{display:grid;grid-template-columns:1.15fr 1.15fr 0.95fr;gap:8px;margin-top:6px;align-items:start;}
.rpkt-note{display:flex;flex-direction:column;align-items:center;gap:4px;text-align:center;}
.rpkt-pill{font-size:11px;font-weight:700;padding:3px 10px;border-radius:12px;white-space:nowrap;}
.rpkt-pill-l2{background:#fef3c7;color:#9a5b13;border:1px solid #f59e0b;}
.rpkt-pill-l3{background:#e8f4f8;color:#1b6e8f;border:1px solid #258fb8;}
.rpkt-pill-data{color:#57606a;font-size:11px;padding-top:18px;}
</style>
<div class="rpkt-card">
  <div class="rpkt-cap">
    <span>一个 RoCEv2 数据包的两层“套娃包装”</span>
    <span>二层头每跳重封 · 三层头全程保留</span>
  </div>
  <div class="rpkt-scroll">
    <div class="rpkt-inner">
      <div class="rpkt-frame">
        <div class="rpkt-seg rpkt-seg-l2">
          <div class="rpkt-title">外层纸箱：以太网头（二层）</div>
          <div class="rpkt-sub">写：下一站是谁（MAC 地址）</div>
          <span class="rpkt-tag rpkt-tag-l2">老标签贴这里 → PCP</span>
        </div>
        <div class="rpkt-seg rpkt-seg-l3">
          <div class="rpkt-title">内层信封：IP 头（三层）</div>
          <div class="rpkt-sub">写：最终从 A 到 B（IP 地址）</div>
          <span class="rpkt-tag rpkt-tag-l3">新标签贴这里 → DSCP</span>
        </div>
        <div class="rpkt-seg rpkt-seg-data">
          <div class="rpkt-title">里面的货：RDMA 数据</div>
          <div class="rpkt-sub">UDP / RDMA 传输头与载荷</div>
          <span class="rpkt-tag rpkt-tag-data">目标 QP · rkey · 4 KB</span>
        </div>
      </div>
      <div class="rpkt-notes">
        <div class="rpkt-note">
          <svg width="16" height="18" viewBox="0 0 16 18" aria-hidden="true">
            <polygon points="8,1 3,8 13,8" fill="#b45309"></polygon>
            <line x1="8" y1="8" x2="8" y2="17" stroke="#b45309" stroke-width="2"></line>
          </svg>
          <span class="rpkt-pill rpkt-pill-l2">每过一站就撕掉换新的</span>
        </div>
        <div class="rpkt-note">
          <svg width="16" height="18" viewBox="0 0 16 18" aria-hidden="true">
            <polygon points="8,1 3,8 13,8" fill="#1b6e8f"></polygon>
            <line x1="8" y1="8" x2="8" y2="17" stroke="#1b6e8f" stroke-width="2"></line>
          </svg>
          <span class="rpkt-pill rpkt-pill-l3">从起点到终点全程不换！</span>
        </div>
        <div class="rpkt-note">
          <span class="rpkt-pill-data">原封不动送达 B 端内存</span>
        </div>
      </div>
    </div>
  </div>
</div>

```mermaid
flowchart TB
    SA["服务器 A：在三层 IP 头写入约定 DSCP"] -->|"以太网头 1 + IP 头（DSCP）"| S1["交换机 1：按 DSCP 映射到本地优先级 3"]
    S1 -->|"拆旧帧头，换新帧头 2<br/>IP 头 DSCP 不变"| S2["交换机 2（三层路由）：按同一 DSCP 映射到优先级 3"]
    S2 -->|"拆旧帧头，换新帧头 3<br/>IP 头 DSCP 不变"| S3["交换机 3：按同一 DSCP 映射到优先级 3"]
    S3 -->|"全程受 PFC 优先级 3 保护"| SB["服务器 B：安全接收写入"]
```

当数据包跨子网经过三层交换机（如上图的交换机 2）路由转发时，设备必须**拆掉上一跳的旧以太网头、重新封装面向下一跳的新以太网头**——贴在旧以太网头里的 `PCP` 不会自动继承过去，下一跳就认不出它是 RoCE 流量，可能错塞进普通有损队列导致丢包。

微软在 *RDMA over Commodity Ethernet at Scale*（SIGCOMM 2016）中给出了工业界标准解法——**基于 DSCP 的 PFC（DSCP-based PFC）**：
- **改贴在内层信封**：发送端把 RoCE 的业务类别写进三层 IP 头的 **`DSCP`** 字段；跨路由转发时虽然外层以太网头每跳重封、IP 头的 `TTL` 会减 1，但 **`DSCP` 沿途保持不变**；
- **每跳本地映射**：沿途每台交换机统一配置规则，按相同的 `DSCP` 值把包映射到本地受 PFC 保护的队列（如优先级 3）；
- **PFC 暂停帧格式不变**：改变的只是“进门识别分类方式”，各段直连链路触发暂停时发出的依然是标准的二层 PFC 暂停帧，并同样需要在每跳预留 Headroom。

### 5.4 延伸思考：专用后端 RDMA 计算网为何依然有优先级 0 和优先级 6？

在理解“按优先级隔离”时，很多人会疑惑：*既然 GPU 集群的后端计算网已经和前端业务网物理隔开了，为什么链路里还会有优先级 0 和优先级 6？* 原因有两层：

1. **哪怕在“纯专用”后端 RDMA 网里，也绝对不能只有一种优先级！**
   - **优先级 6（高优先级控制面）绝不能被 PFC 暂停**：想想 DCQCN 的机制——当 3 号车道堵车触发 PFC 暂停时，接收端必须往回发 **CNP 拥塞通知包**让发送端降速；此外交换机间还跑着 **BGP / LLDP 等路由心跳**。如果 CNP 和路由心跳也挤在 3 号车道，3 号车道一暂停，连“叫人降速的报警信号”和“保活心跳”都会被一起堵死，轻则死锁降不了速，重则交换机误判邻居宕机引发全网路由震荡。
   - **优先级 0（普通默认队列）承接常规 TCP 辅助流量**：例如建连前通过 TCP 控制通道交换 `VA` 与 `rkey`、作业调度控制指令以及运维监控/Ping 测试等，它们对微量丢包不敏感，不应挤占 3 号无损车道。
2. **在通用“融合以太网（Converged Ethernet）”机房里本来就一网混跑**
   - 别忘了 RoCE 的 **C** 就是 **Converged（融合）**。在通用云数据中心、存储融合网及微软 SIGCOMM 2015/2016 论文的生产环境里，普通 TCP 业务（优先级 0）、RoCE 存储/计算（优先级 3）与控制/CNP（优先级 6）就是共享同一张物理网络以节省建设成本。

---

## 6. 端到端拥塞控制：DCQCN 与前沿方案演进

PFC 只能当“防丢包的紧急刹车”，若上游持续灌入超过瓶颈出口容量的流量，必须由端到端拥塞控制让源端把速度降下来。RoCEv2 最经典的算法是 **DCQCN**（SIGCOMM 2015）。

### 6.1 DCQCN 三角色与四步闭环

DCQCN 在网络中定义了三个分工明确的角色，可以记成“**采取行动的人、发现的人、报信的人**”：
- **RP（Reaction Point，反应点）**：发送端 A 的网卡——真正调节发送速率；
- **CP（Congestion Point，拥塞点）**：瓶颈交换机——监控出口队列长度，对数据包打标；
- **NP（Notification Point，通知点）**：接收端 C 的网卡——读到拥塞标记后回发通知包。

```mermaid
sequenceDiagram
    autonumber
    participant A as 发送端 A 网卡 (RP · 调速)
    participant SW as 瓶颈交换机 (CP · 标记)
    participant C as 接收端 C 网卡 (NP · 回信)

    A->>SW: ① 发送启用 ECN 的 RoCEv2 包<br/>（IP 头标 ECT，允许被标记）
    Note over SW: 出口排队深度达到 RED 标记条件
    SW->>C: ② 改标为 CE（经历拥塞）<br/>继续转发给 C
    C-->>A: ③ 读到 CE 后回送 CNP<br/>（带限频控制，走高优先级）
    Note over A: ④ 收到 CNP 立即降速<br/>随后按定时器/字节数逐步提速
```

接收端 NP 对同一条流的 CNP 会进行**限频**：短时间内收到多个带 `CE` 标记的数据包，只需由一条 CNP 代表反馈给发送端，避免通知风暴反过来挤占网络。

### 6.2 发送端（RP）降速规则与拥塞记忆 $\alpha$

对于每一条受控流，发送端网卡 RP 维护两个速率（当前发送速率 $R_C$、恢复目标速率 $R_T$）以及一个代表近期拥塞强度的记忆系数 $\alpha \in [0, 1]$（原论文中 $\alpha$ 初始值为 $1$）。

当一条流收到 **CNP** 时，RP 执行以下三步动作：

- **① 保存目标并乘性降速**：记住降速前的速度作为目标，再按当前 $\alpha$ 的一半降速：

$$R_T = R_C, \qquad R_C \leftarrow R_C \times \left(1 - \frac{\alpha}{2}\right)$$

- **② 更新拥塞记忆 $\alpha$**（采用权重参数 $g$ 做指数滑动平均）：

$$\alpha \leftarrow (1 - g)\alpha + g \quad (\text{本次收到 CNP 降速后，向 } 1 \text{ 靠近})$$

$$\alpha \leftarrow (1 - g)\alpha \quad (\text{经过一个观察周期无新 CNP，向 } 0 \text{ 衰减})$$

- **③ 重置计数状态**：重置本轮的提速定时器、字节计数器以及 $\alpha$ 观察时钟，把本轮触发次数 `T` 和 `BC` 清零，但**保留更新后的 $\alpha$** 延续使用。

> **算例推演**：假设降速前 A 正在以 $100\text{ Gb/s}$ 发送，此刻记录的 $\alpha = 0.4$。收到 CNP 后降幅为 $\alpha / 2 = 20\%$，因此 $R_C$ 降到 $80\text{ Gb/s}$，$R_T$ 记住为 $100\text{ Gb/s}$。随后网卡把 $\alpha$ 向 $1$ 拉近——近期 CNP 越频繁，$\alpha$ 越接近 $1$，下次遇到拥塞时直接降得更狠（最多砍半）。

### 6.3 发送端（RP）恢复提速状态机

降速之后，如果所有流都要“发够一大批字节”才准提速，被压得很慢的流会永远等不到提速机会。为此，DCQCN 设计了**双独立触发器**（满足任一即触发一次提速，同时累加对应计数）：
- **时间定时器触发**：每经过一个固定时间间隔，重置定时器并将 **`T` 加 1**；
- **字节计数器触发**：每发够一批字节，重置字节计数器并将 **`BC` 加 1**。

每次触发时，网卡按 `T` 和 `BC` 与门槛值 $F$（论文示例 $F = 5$）的关系，选择以下三个阶段之一（**注意边界是严格 `< 5` 与严格 `> 5`，任意一边等于 5 都落在第二档加性增长**）：

| 触发条件（门槛 $F = 5$） | 示例 | 恢复阶段 | 网卡调速动作 |
| --- | --- | --- | --- |
| **`T < 5` 且 `BC < 5`** | `T = 2, BC = 1` | **快速恢复（Fast Recovery）** | $R_T$ 保持不变，$R_C$ 向目标推进剩余差距的一半：<br>$R_C \leftarrow \frac{R_C + R_T}{2}$ |
| **其余组合（含任一等于 5）** | `T = 6, BC = 2` 或 `T = 5, BC = 5` | **加性增长（Additive Increase）** | 先将目标速率抬高固定步长：$R_T \leftarrow R_T + R_{AI}$，再让 $R_C \leftarrow \frac{R_C + R_T}{2}$ |
| **`T > 5` 且 `BC > 5`** | `T = 7, BC = 6` | **加速探测（Hyper Increase）** | 既过了足够久又发了足够多字节，用更大增幅（$R_{HAI}$）同时拉升目标与当前速率，积极探测空闲带宽 |

- **快速恢复数字示例**：从 $80\text{ Gb/s}$ 追向不变的目标 $100\text{ Gb/s}$，每次触发走完剩余差距的一半，速率依次演进为 **`80 → 90 → 95 → 97.5 Gb/s`**（再触发一次则为 `98.75 Gb/s`）。实际速率上限受物理链路与网卡能力约束。
- **随时打断**：恢复过程中无论处于哪个阶段，只要再次收到 CNP，立即以**当时的发送速率** $R_C$ 作为新目标重新执行乘性降速，并把 `T`、`BC` 清零重算。

### 6.4 其他主流拥塞控制技术路线对比

除了标准 DCQCN，业界在大型集群里也演进出了多条差异化路线（同以 A、B 并发写向 C 为背景）：

| 方案 / 论文 | 核心信号 | 控制机制 | 设计特点 |
| --- | --- | --- | --- |
| **DCQCN**（SIGCOMM 2015） | 交换机 ECN (`CE`) + 接收端 `CNP` | 端到端发送速率调节（Rate-based） | RoCEv2 无损以太网工业事实标准 |
| **原生 InfiniBand CC** | 交换机前向标记 `FECN` + 接收端反向 `BECN` | 发送端拉大包间发送间隔（Packet Pacing） | 与 IB 信用流控配合抑制长期队头阻塞 |
| **Google Swift**（SIGCOMM 2020） | 端到端**往返时延（RTT）** | 时延超过目标值则缩小拥塞窗口，压低在途字节数 | 不依赖交换机 ECN 标定，直接盯紧亚毫秒队列延迟 |
| **Meta 训练网络**（SIGCOMM 2024） | 接收端集合通信可用缓冲区就绪状态 | 接收端先发 **`CTS`**（允许发送）准入，发送端再提交 `RDMA Write` | 从源头防止多打一接收端过载，极大缓解 Incast 排队 |
| **MetaRoCE**（2026） | 接收端**带宽份额提示** + 网络 `ECN` | 发送端综合接收端带宽提示与 ECN 反馈协同调速 | 为 AI 规模以太网专门打造的接收端+网络联合流控传输层 |

---

## 7. 落地 AI 智算集群：单机 8 卡网卡架构与大模型推理中的拥塞控制

理解了底层协议后，最后回到两个最贴近实际 AI 工程架构的问题。

### 7.1 单机 8 卡服务器到底配几张网卡？

很多人直觉会认为：*一台 8 卡服务器只需要“两张网卡”——一张连外部互联网，一张连其他机柜*。这个直觉在“**网络平面隔离**”上完全正确，但在“**物理网卡数量**”上差了一个数量级。

主流 8 卡大模型训练节点（如 HGX/DGX H100、B200）背后通常隔离出**三套网络平面**，其中专门负责跨机柜互联的高速网卡是 **按 GPU 1:1 配置** 的：

```text
单机 8 卡大模型训练服务器
├── ① 后端计算网（跨机/跨机柜 GPU 互联）：8 个独立高速 RDMA 网口（400G / 800G IB 或 RoCEv2）
│      └─ 1 张 GPU 对应 1 个网口（常见物理形态：8 张单口卡 或 4 张双口卡）
│      └─ 与对应 GPU 挂在同一颗 PCIe Switch 下，走 GPUDirect RDMA 显存直达
│
├── ② 前端业务/存储网（集群外联与存储）：1～2 张普通高速以太网卡（如 100G / 200G）
│      └─ 负责 SSH/调度、拉取镜像数据集、读写分布式存储，并通过集群网关/代理访问外网
│
└── ③ 带外管理口（BMC / IPMI）：1 个独立千兆网口
       └─ 专供系统宕机或关机状态下的远程装机、重启与硬件监控

（注：同一台服务器内部 8 张 GPU 之间的高速通信直接走机内 NVLink / NVSwitch，不经过网卡）
```

之所以必须 **1 卡配 1 网口**，是因为单张算力卡吞吐极高：如果 8 张 GPU 共用 1 张 400G 网卡跨机传梯度，每卡只分到 50 Gb/s，GPU 将长时间空转等网；1:1 绑定（如 8 × 400G = 3.2 Tbps 或 8 × 800G = 6.4 Tbps）才能让跨机通信与计算对齐，并在硬件上实现 **GPUDirect RDMA** 绕开 CPU 内存。

当然，具体配比取决于业务定位：

| 服务器定位 | 典型 GPU : RDMA 网口配比 | 说明 |
| --- | --- | --- |
| **大规模预训练 / 超大 MoE 跨机推理** | **1 : 1**（8 个 400G/800G 网口） | 高频跨机梯度同步 / AlltoAll 通信，必须每卡独享 GPUDirect RDMA 通道 |
| **性价比训练集群 / 早期机型** | **2 : 1**（4 个 RDMA 网口） | 节省一半网卡与高端交换机端口预算，跨机带宽折半 |
| **单机推理 / 轻量微调** | **8 : 1 或 8 : 2**（全机共 1～2 张以太网卡） | 张量并行全在机内 NVLink 闭环，无需跨机高频大流量同步 |

### 7.2 拥塞控制和大模型推理有关系吗？

答案取决于推理规模：**单机（1～8 卡）跑中小模型推理几乎没有关系；但现代“大规模分布式大模型推理”关系极大，甚至对网络尾延迟抖动比训练还要敏感。**

单机推理通信量全在机内 NVLink 消化，对外只收发几 KB 的文本请求，根本不会把高速 RDMA 网络打堵。然而，一旦进入超大规模线上推理架构，以下 **3 个核心场景** 会频繁制造剧烈的 **多打一（Incast）拥塞**：

1. **PD 分离架构下的 KV Cache 跨机传输**
   - 在 [PD 分离](/2026/12/09/pd-disaggregation/) 集群中，Prefill 节点算完首字后，需要把数百 MB 到数 GB 的 KV Cache 通过 RDMA 传给 Decode 节点。高并发时多台 P 节点同时向同一台 D 节点写数据，瞬间打满交换机通往 D 的出口。一旦丢包重传或 PFC 级联停摆，用户的 **首字输出延迟（TTFT）** 会立刻飙升卡顿。
2. **超大 MoE 模型的跨机专家并行（Wide EP）**
   - 像 DeepSeek-V3/R1 等超大规模 MoE 模型在线上部署时，会将数百个专家铺在跨机柜的数十至上百张 GPU 上。**Decode 每生成一个 Token、每经过一层模型**，所有卡都要通过 RDMA 执行一轮全集群 `AlltoAll`。
   - 一旦某些“热门专家”在同一毫秒被大量 Token 同时选中，就会在目标机器端口引爆严重的多对一突发拥塞。由于 Decode 吐一个字的总预算往往只有几十毫秒，平摊到单层通信的时间窗口仅在**数十到数百微秒**量级——一次排队拉长或丢包重传就会让全员干等，直接恶化 **TPOT（每 Token 生成时间）与 P99 尾延迟**。
3. **分布式 KVCache 共享池（如 Mooncake / LMCache）**
   - 在长上下文与 Agent 多轮对话场景下，历史 KV Cache 池化存放在远端节点 DRAM/SSD 中（详见《[深入理解 Mooncake](/2026/12/10/mooncake-architecture/)》）。当大批新请求并发命中同一份热门 System Prompt 或长文档前缀时，多台推理机同时向同一存储节点发起高并发 RDMA 读取，同样容易诱发出口微突发拥塞。

把分布式训练与大规模分布式推理对拥塞控制的侧重点放在一起对比，差异一目了然：

| 对比维度 | 分布式训练 | 大规模分布式推理（PD 分离 / Wide EP） |
| --- | --- | --- |
| **核心 SLA 指标** | **高吞吐**（吃满 400G/800G 带宽，稳住算力利用率 MFU） | **极低尾延迟**（TTFT 首字快、TPOT 吐字稳，严控 P99 抖动） |
| **流量特征** | 周期性、大块同步流量（几十 MB 起步） | **PD 传 GB 级 KV 大流**与 **EP 每层几十 KB 超短突发流**混杂 |
| **对拥塞控制的要求** | 避免丢包重传拖慢整步；DCQCN 逐步收敛调速通常可胜任 | 队列必须压得极浅（绝不能靠深缓存硬扛排队延迟），对**快速反应**和**接收端协同准入**诉求更强（推动业界转向时延敏感控制如 Swift 或接收端调度如 Meta 方案） |

---

## 8. 小结与参考资料

串联全篇，现代 AI 智算集群跨机通信的核心脉络可以浓缩为五句话：

1. **为什么换 RDMA**：传统 TCP 虽有本地 DMA，但仍绕不开双端内存拷贝、内核态切换与主机 CPU 协议栈；RDMA 通过 MR/QP/CQ 硬件卸载实现零拷贝与内核旁路，普通 Write 甚至做到对端零 CPU 参与（需配合标志位轮询或 `Write with Immediate` 通知就绪）。
2. **为什么追求无损**：RoCEv2 把 RDMA 放进 UDP/IP 跑上通用以太网，但传统网卡 Go-Back-N 丢包重传代价比极高，必须依靠无损网络保护关键流量不因缓存溢出丢包。
3. **PFC 与 DSCP 怎么配合**：PFC 按优先级车道精准喊停（设 `XOFF`/`XON` 与 `Headroom` 接住在途帧），而跨三层子网时需把分类标识从易丢失的二层 `PCP` 改写到全程不变的三层 IP **`DSCP`**；哪怕在专用后端计算网里，也必须保留高优先级（如 P6）放行 CNP 与路由心跳、防止自锁。
4. **DCQCN 怎么真正治堵**：PFC 只保单跳防丢包，真正化解拥塞靠 `CP` 标 `CE` → `NP` 回 `CNP` → `RP` 按记忆 $\alpha$ 乘性降速，并借助定时器 `T` 与字节计数 `BC` 的三段式状态机恢复探测带宽。
5. **从硬件配比到推理架构**：大规模集群按 **1 GPU : 1 独立高速 RDMA 口** 物理隔离前后端；而在 PD 分离、Wide EP 与共享 KVCache 池等现代分布式大模型推理中，拥塞控制直接决定着线上用户的 TTFT 与 TPOT 稳定性。

### 参考资料

- Yibo Zhu 等，*Congestion Control for Large-Scale RDMA Deployments*（DCQCN 原论文），SIGCOMM 2015
- Chuanxiong Guo 等，*RDMA over Commodity Ethernet at Scale*（基于 DSCP 的 PFC 方案），SIGCOMM 2016
- Radhika Mittal 等，*Revisiting Network Support for RDMA*，SIGCOMM 2018
- Gautam Kumar 等，*Swift: Delay is Simple and Effective for Congestion Control in the Datacenter*，SIGCOMM 2020
- Adithya Gangidi 等，*RDMA over Ethernet for Distributed AI Training at Meta Scale*，SIGCOMM 2024
- Meta Engineering，*MetaRoCE: A New RDMA Transport Built for AI-Scale Ethernet*，2026
- NVIDIA *RDMA-aware Networks Programming Guide* / `rdma-core` 文档（`ibv_post_send(3)`, `ibv_poll_cq(3)`）
- RFC 3168（*The Addition of Explicit Congestion Notification (ECN) to IP*）与 RFC 9293（*Transmission Control Protocol (TCP)*）
