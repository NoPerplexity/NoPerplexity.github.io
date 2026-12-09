---
title: "GPU 集群机内与跨机通信底座：PCIe、NVLink/NVSwitch、GPUDirect RDMA、IB/RoCEv2 与 Rail-Optimized 拓扑"
date: 2026-12-09 17:00:00
tags:
  - GPU
  - NVLink
  - PCIe
  - RDMA
  - InfiniBand
  - RoCEv2
  - Distributed Inference
categories:
  - Distributed Inference
  - GPU Kernel
---

在大模型分布式推理中，为什么 **TP / SP / Ulysses** 通常要锁在单机内，而 **EP / Ring CP / PD 分离传 KV** 才适合跨机？所有上层并行策略的取舍，本质上都受制于底层硬件的**机内（Scale-Up）与跨机（Scale-Out）互联架构**。

本文从硬件物理链路出发，按「**全景带宽阶梯 → 机内 PCIe Switch vs NVSwitch → NIC 与 GPUDirect RDMA → 跨机 IB vs RoCEv2 拥塞控制 → 集群 Rail-Optimized 拓扑与 PXN**」五个维度，彻底理清万卡 GPU 集群的通信底座。

<!-- more -->

> 本文与《[NCCL 常用 Collective API](/2026/12/09/nccl-collective-api/)》、《[Tensor Parallelism](/2026/12/09/tensor-parallelism/)》、《[Expert Parallelism](/2026/12/09/expert-parallelism/)》、《[Context Parallelism](/2026/12/09/context-parallelism/)》及《[PD 分离](/2026/12/09/pd-disaggregation/)》配套阅读，构成从硬件互联到并行调度的完整知识链路。

---

## 1. 全景带宽阶梯：为什么 TP 锁机内、EP/PD 才跨机？

以主流 H100 / B200 集群为例，把各层级的**单卡带宽**排成一列（注意区分**双向总带宽**与**单向有效带宽**，厂商宣传规格常标双向）：

| 层级 | 互联技术 | 单卡双向带宽 | 单卡单向带宽 | 典型延迟 | 适配的并行维度 |
| --- | --- | --- | --- | --- | --- |
| **片内显存** | HBM3 / HBM3e | 3.35 ~ 8 TB/s | — | ~百 ns | 单卡计算 / FlashAttention |
| **机内（Scale-Up）** | NVLink 4 (H100) / NVLink 5 (B200) | 900 / 1800 GB/s | 450 / 900 GB/s | ~1–2 μs | **TP / SP / Ulysses CP** |
| **机内主板总线** | PCIe Gen5 x16 | 128 GB/s | 64 GB/s | ~1–2 μs | GPU ↔ CPU / GPU ↔ NIC |
| **跨机（Scale-Out）** | 400G / 800G IB 或 RoCEv2 | 100 / 200 GB/s | 50 / 100 GB/s | ~2–5 μs | **EP / Ring CP / PD 传 KV / DP** |

核心物理规律非常直白：**机内 NVLink 比跨机单卡 RDMA 快 9~18 倍**。因此工业界部署永远遵循同一条铁律——**高频、细粒度同步（TP / Ulysses）锁死在机内 NVLink 域；大块可与计算重叠或稀疏路由的通信（Ring CP / EP / PD 传 KV）才跨机走 RDMA**。

---

## 2. 机内互联（Scale-Up）：PCIe Switch vs NVSwitch

### 2.1 PCIe Switch 和 NVSwitch 是同一个东西吗？

**不是。它们是主板上两套完全独立的硬件交换芯片，走不同的物理线路，干完全不同的活。** 一台标准的 8 卡 H100 / H200（HGX）服务器主板上，**同时装着这两套芯片**：

| 对比维度 | NVSwitch | PCIe Switch |
| --- | --- | --- |
| **通信协议** | NVIDIA 专有 **NVLink** | 行业通用 **PCIe**（如 PCIe Gen5 x16） |
| **连接对象** | **只连 GPU**（8 卡全互联，不连 CPU/网卡/硬盘） | **连 GPU + NIC 网卡 + NVMe SSD + CPU** |
| **单卡双向带宽** | **900 GB/s**（H100）/ **1800 GB/s**（B200） | **128 GB/s**（PCIe Gen5 x16，单向 64 GB/s） |
| **核心分工** | 机内 GPU 之间高速集合通信（TP / SP / Ulysses / SHARP） | GPU 连向外界：GPUDirect RDMA 进出网卡、CPU 下发 CUDA 指令、加载权重 |

从单张 `GPU 0` 的视角看，它同时连着“机内专属高铁（NVSwitch）”与“对外通用立交桥（PCIe Switch）”两条通道：

```mermaid
flowchart TB
    OTHERS["机内其他 GPU 1 ~ 7"] <-->|"NVLink 4/5<br/>900~1800 GB/s 双向"| NVSW["NVSwitch 芯片<br/>（只连 GPU · 全互联无阻塞）"]
    NVSW <-->|"机内 GPU 专属高铁"| GPU0["GPU 0"]
    GPU0 <-->|"PCIe Gen5 x16<br/>128 GB/s 双向"| PCIESW["PCIe Switch 芯片<br/>（对外通用立交桥）"]
    PCIESW <-->|"GPUDirect RDMA<br/>零拷贝直达网卡"| NIC0["NIC 0（400G/800G 网卡）<br/>连向跨机 Leaf 交换机"]
    PCIESW <-->|"控制指令 / 权重加载"| CPU["CPU / 主机 DRAM / NVMe SSD"]
```

### 2.2 无 NVSwitch 时 NVLink 怎么连？有了 NVSwitch 怎么连？

先看历代 NVIDIA 旗舰 GPU 的单卡 NVLink 物理接口数演进（受限于芯片边缘高速 SerDes 面积、引脚与功耗预算）：

| 架构 / GPU | 工艺 | 每卡 NVLink 条数 | 单条双向带宽 | 单卡总双向带宽 |
| --- | --- | --- | --- | --- |
| P100（NVLink 1.0） | 16nm | **4 条** | 40 GB/s | 160 GB/s |
| V100（NVLink 2.0） | 12nm | **6 条** | 50 GB/s | 300 GB/s |
| A100（NVLink 3.0） | 7nm | **12 条** | 50 GB/s | 600 GB/s |
| H100（NVLink 4.0） | 4nm | **18 条** | 50 GB/s | 900 GB/s |
| B200（NVLink 5.0） | 4nm | **18 条** | **100 GB/s** | 1800 GB/s |

#### ① 没有 NVSwitch：GPU ↔ GPU 点对点拉死线（以 DGX-1 8×V100 为例）

没有 NVSwitch 时，每张 GPU 引出的 NVLink 通道只能**直接连向另一张 GPU**（2 卡工作站常见顶部扣一个 **NVLink Bridge** 桥接器；4 卡可两两全互联）。但到了 **8×V100（DGX-1）**，8 卡两两全互联至少需要每卡 7 条线，而 V100 物理上只有 **6 条**——线根本不够，只能做成 **Hybrid Cube-Mesh（混合立方网格）**：

- 每张卡固定只连 **4 个邻居**（同 4 卡组的 3 张卡 + 对面 4 卡组的 1 张对应卡）。6 条线分给 4 个邻居，按鸽巢原理必然分配成 **2 个 `NV2`（各 2 条，100 GB/s）+ 2 个 `NV1`（各 1 条，50 GB/s）**（$2+2+1+1=6$）；
- 不强行连 6 个邻居，是为了规避主板高频差分线长距离交叉布线瓶颈、加粗跨组过桥带宽，并让整机刚好拆出 **3 条互不重叠的 8 卡并行 Ring** 吃满 Ring AllReduce；
- 以真实 `nvidia-smi topo -m` 中的 **`GPU 0`** 为例，其 6 条 NVLink 分别连向：`GPU 1 (NV1)`、`GPU 2 (NV2)`、`GPU 3 (NV1)`、`GPU 7 (NV2)`；而与对面组的 **`GPU 4 / 5 / 6` 为 0 条直连（显示 `SYS`）**，点对点互访只能退化走慢 10 倍的 PCIe + CPU 总线，或由 NCCL 借道做 2 跳中转。

#### ② 有了 NVSwitch：星型全互联无阻塞交换（以 DGX H100 为例）

有了 NVSwitch 后，**GPU 不再直接连任何其他 GPU**——以 8×H100 为例，主板上部署了 **4 颗 NVSwitch 3 芯片**（每颗 64 端口），每张 GPU 的全部 **18 条 NVLink 4 通道**按 **`5 + 4 + 4 + 5 = 18`** 分别接入这 4 颗芯片（4 颗芯片分别接入 $40, 32, 32, 40$ 条链路，合计 $8 \times 18 = 144$ 条，这正是需要 4 颗而非 2 颗 64 口芯片的端口账原因）：

- **4 个完全独立的平行交换平面**：每一颗 NVSwitch 都同时连着全部 8 张 GPU，4 颗芯片之间**不需要互连**；当 `GPU 0` 给 `GPU 7` 发数据时，硬件将微包（Flit）沿全部 18 条链路并行发出，4 颗芯片各自在内部 Crossbar 直接路由给 `GPU 7` 对应的 `5 + 4 + 4 + 5` 条链路，互不干扰；
- **任意两卡 1 跳等距直达**：彻底消灭 `SYS` 和不对称跳数；
- **带宽动态汇聚**：单卡对单卡通信时可把全部 18 条 Link（900 GB/s）集中打满给目标卡；8 卡同时 `All-to-All` 则由 4 颗芯片无阻塞交叉调度；
- **硬件在网计算（NVLink SHARP）与超节点扩展**：交换机芯片内部直接硬件完成 `AllReduce` 求和与广播；将 NVSwitch 做成独立交换机托盘，即可进一步扩成 **GB200 NVL72** 整机柜超节点。

### 2.3 NVSwitch 怎么做 AllReduce？（NVLink SHARP / NVLS）

传统 Ring AllReduce 把 NVSwitch 当“纯转发器”，每张 GPU 跑完 `Reduce-Scatter + All-Gather` 需收发各 $\approx 2M$ 数据（耗时 $T_{\text{Ring}} \approx \frac{2M}{B}$），还要占用 GPU SM 算力做加法。

从 H100（NVSwitch 3）起，交换芯片内部集成了 **SHARP 硬件归约引擎（ALU 加法器 + 硬件多播）**，在 NCCL 中称为 **NVLS（NVLink SHARP）**，只需 **1 去 1 回** 两步：

1. **并发上行 + 芯片内硬件归约**：8 张 GPU 同时把各自数据发进 NVSwitch（每卡仅发 $1 \times M$），交换芯片内部的硬件 ALU 直接在转发途中把 8 份对应元素相加：$y = x_0 + x_1 + \dots + x_7$；
2. **硬件多播下行**：NVSwitch 的多播引擎将唯一的求和结果 $y$ 一次性复制 8 份广播回全部 GPU（每卡仅收 $1 \times M$）。

```mermaid
flowchart TB
    G["8 张 GPU（GPU 0 ~ GPU 7）"] -->|"Step 1: 并发上行（每卡仅发 1×M）"| S["NVSwitch 3/4 内部 SHARP 引擎<br/>硬件 ALU 原地求和：y = x0 + ... + x7"]
    S -->|"Step 2: 硬件多播下行（每卡仅收 1×M）"| G
```

借助全双工流水线（上行发下一块的同时下行收上一块结果），耗时直接腰斩至：
$$T_{\text{NVLS}} \approx \frac{M}{B}$$
有效带宽逼近传统 Ring 的 **2 倍**，跳数从 $2(N-1)$ 降为 **1 跳去 + 1 跳回**；配合 Hopper/Blackwell 新增的 `multimem` 多播内存指令，几乎不占用 GPU SM 算力，且 8 张卡收到同一份硬件求和副本，天然保证跨卡结果逐比特一致。

> **5 条线与 4 条线不均会拖后腿吗？** 不会。数据并不是按 4 颗芯片 `1:1:1:1` 平分，而是由硬件按细粒度**条带化（Striping）轮询撒到全部 18 条物理 Link 上**——等价于按链路比例 **`5 : 4 : 4 : 5` 加权分摊**。以 18 MB Tensor 为例（每条 Link 单向 25 GB/s）：接 5 条线的 `NVSwitch 0/3`（125 GB/s）各扛 5 MB，接 4 条线的 `NVSwitch 1/2`（100 GB/s）各扛 4 MB，4 颗芯片耗时**同为 $40\ \mu\text{s}$**，分毫不差、同时完工。

### 2.4 纯 PCIe 机器 vs NVSwitch 机器 vs NVL72 超节点

- **纯 PCIe 机器（无 NVLink）**：没有 NVSwitch，GPU 之间被迫挤在 PCIe Switch 上互访。同 Switch 下可走 **GPUDirect P2P** 绕过 CPU 内存，但单向仅 64 GB/s；一旦跨 CPU Socket（NUMA 0 ↔ NUMA 1），流量还要走 CPU 间 UPI/xGMI 总线，延迟飙升、带宽腰斩，极不适合大 TP。
- **NVLink + NVSwitch（DGX / HGX 标配）**：8 张 GPU 全互联无阻塞 + NVLink SHARP 硬件在网归约，是单机大 TP / SP / Ulysses 的黄金底座。
- **Scale-Up 边界外扩（GB200 NVL72 超节点）**：把 NVSwitch 从“单机 8 卡”扩成“**整机柜 18 台刀片 × 4 卡 = 72 卡**”，跨刀片走高密度铜缆背板直连 NVLink Switch。原本必须跨机走 RDMA 的大 EP 和 PD 传 KV，在 72 卡域内全部降维成 1.8 TB/s 级别的机内直访。

---

## 3. 机内到跨机的关键一跳：NIC、1:1 绑卡与 GPUDirect RDMA

### 3.1 NIC 是什么？为什么 8 卡机要配 8 张高速网卡？

**NIC（Network Interface Card）**即网卡。在 AI GPU 服务器里，通常指的是插在 PCIe 插槽上的**高速 RDMA 网卡**（例如 NVIDIA **ConnectX-7 400G**、**ConnectX-8 800G**，在 IB 体系中也称 **HCA**，Host Channel Adapter）。它一头接主板 PCIe Switch，另一头插光模块与光纤连向机柜顶部的交换机。

一台 8 卡 H100/H200 服务器通常部署**物理隔离的两类网卡**：
1. **8 张高速计算 NIC（400G/800G）**：与 8 张 GPU **1:1 绑定**（每张 GPU 和其专属 NIC 挂在**同一颗 PCIe Switch** 下），专跑 AllReduce、EP All-to-All、PD 传 KV 等大模型通信，整机提供 **8 × 50 GB/s = 400 GB/s（3.2 Tbps）** 的跨机单向吞吐；
2. **1~2 张普通管理/存储 NIC（25G/100G）**：专跑 SSH、监控日志、拉取镜像与权重，不与计算网抢带宽。

### 3.2 普通 TCP/IP vs GPUDirect RDMA

如果走传统 TCP/IP，数据必须经过操作系统内核协议栈与 CPU 内存多次拷贝；而 **GPUDirect RDMA** 让网卡芯片硬件卸载协议栈，数据直接穿过 PCIe Switch 在 GPU HBM 与 NIC 之间直达，**全程零拷贝、绕过双方 CPU 和操作系统内核**：

```mermaid
flowchart LR
    subgraph TCP["❌ 普通 TCP/IP（拷贝地狱 · CPU 先打满）"]
        direction LR
        TG1["GPU HBM"] --> TM["CPU DRAM"] --> TK["OS 内核 Socket"] --> TN["NIC"]
    end
    subgraph GDR["✅ GPUDirect RDMA（零拷贝 · 微秒级）"]
        direction LR
        GG1["P-GPU HBM"] --> GP["PCIe Switch"] --> GN1["P-NIC"] --> SW["IB / RoCEv2 交换机"] --> GN2["D-NIC"] --> GG2["D-GPU HBM"]
    end
```

---

## 4. 跨机互联（Scale-Out）：InfiniBand vs 高速以太网 RoCEv2

跨机高速 RDMA（支持双边 `Send/Recv` 与不惊动对端 CPU 的单边 `RDMA Write / Read`）主要有两大路线：

| 对比维度 | InfiniBand（IB） | 高速以太网 + RoCEv2 |
| --- | --- | --- |
| **技术本质** | 专用 HPC/AI 网络（NVIDIA Quantum 系列） | 将 RDMA 封装进 UDP/IP，跑在以太网交换机上 |
| **无损流控机制** | **原生硬件 Credit 流控**（对端无缓冲则不发，绝不丢包） | 以太网天生允许丢包，需用 **PFC + ECN/DCQCN** 改造无损 |
| **在网计算** | 原生支持 **IB SHARP**（跨机交换机硬件 AllReduce） | 较弱或依赖特定增强方案 |
| **成本与生态** | 成本高、厂商锁定强 | 性价比高、开放生态（云厂商与国内大厂主力） |

### 4.1 RoCEv2 在 AI 集群里的两大死穴与现代解法

传统以太网面向的是互联网“成千上万条短小 TCP 流”，搬到 AI 集群跑 RoCEv2 会暴露两大死穴：

1. **ECMP 哈希碰撞（大象流堵车）**：AI 通信流数量极少，但每条都是几十 GB/s 的**大象流（Elephant Flows）**。传统 ECMP 按五元组哈希把整条流绑死在一条物理链路上，两条大流一旦哈希撞车，一条链路 100% 堵死丢包，相邻链路却完全空闲。
2. **Incast 拥塞 & Go-Back-N 重传灾难**：典型如 EP `All-to-All` 或 PD 分离 `TP8 → TP1` 的多打一流量，瞬间打满交换机缓存。早期 RoCEv2 丢 1 个包要触发 Go-Back-N 重传后面一整串，吞吐断崖式暴跌；若单纯依赖 PFC 暂停帧硬拦，调优不当又极易引发“Pause 帧级联扩散（死锁）”。

**现代 AI 以太网的破局方案**（如 **NVIDIA Spectrum-X**、**AWS EFA SRD**、**Ultra Ethernet UEC**）：
- **Packet Spraying（逐包多路径喷洒）**：不再把一条流固定在单一路径，而是把每个数据包均匀喷洒到所有可用 Spine 链路上，彻底消灭 ECMP 碰撞；
- **网卡硬件乱序重组 + 选择性重传（SACK）**：接收端 NIC 硬件自动重排乱序到达的数据包，并仅重传丢失的单个包，把以太网跑出逼近 IB 的高吞吐与稳定性。

---

## 5. 集群组网拓扑：Rail-Optimized（轨道优化）与 PXN

万卡 AI 集群很少直接照搬传统互联网数据中心的普通 Leaf-Spine Fat-Tree，而是普遍采用 **Rail-Optimized（按卡号分轨）** 拓扑：

- 所有服务器的 **GPU 0 + NIC 0** 统一接入 **Rail 0 Leaf 交换机**；
- 所有服务器的 **GPU 1 + NIC 1** 统一接入 **Rail 1 Leaf 交换机**；
- 以此类推（8 卡机分为 Rail 0 ~ Rail 7 共 8 条独立轨道），每台 Leaf 交换机下挂 32~64 台机器的同号卡。

### 5.1 为什么 Rail-Optimized 能大幅提速？

1. **同号卡跨机 1 跳直达**：跨机 DP `AllReduce`、跨机 `Ring CP` 中，80% 以上的流量发生在**同号卡之间**（节点 A 的 `GPU 0` ↔ 节点 B 的 `GPU 0`）。它们连在同一台 Rail Leaf 交换机下，**1 跳直达、根本不经上层 Spine**，延迟最低且省下巨量 Spine 带宽。
2. **跨号卡通信的绝杀优化——NCCL PXN（PCIe × NVLink）**：
   在 EP `All-to-All` 或 PD 异构传输中，常出现跨号卡通信（如节点 A 的 `GPU 0` → 节点 B 的 `GPU 3`）。如果直接发网，数据包必须从 Rail 0 Leaf 爬上 Spine 再下到 Rail 3 Leaf（3 跳且易引发 Spine 拥塞）。
   **PXN** 换了一条更聪明的路：先走 **900 GB/s 机内 NVLink** 把数据转给本机的 `GPU 3`，再从本机 `NIC 3` 走 **Rail 3 Leaf 1 跳直达**节点 B 的 `GPU 3`！

```mermaid
flowchart LR
    A0["节点 A · GPU 0"] -->|"1. 机内 NVLink 转发<br/>（900 GB/s · 极低开销）"| A3["节点 A · GPU 3"]
    A3 -->|"2. PCIe Switch"| AN3["节点 A · NIC 3"]
    AN3 -->|"3. Rail 3 Leaf 交换机<br/>（1 跳直达 · 免上 Spine）"| BN3["节点 B · NIC 3"]
    BN3 --> B3["节点 B · GPU 3"]
```

---

## 小结

把底层硬件互联与前面五篇并行/架构文章对应起来，整张大模型分布式推理拼图就彻底闭合了：

1. **机内（NVLink / NVSwitch，900~1800 GB/s）**：只连 GPU、全互联无阻塞且支持硬件 SHARP，是 **TP、SP、Ulysses CP** 与 **PXN 转发**的物理底座；NVL72 超节点进一步把这一高带宽域外扩到了 72 卡。
2. **出海口（PCIe Switch + 1:1 高速 NIC）**：与 NVSwitch 完全独立，通过 **GPUDirect RDMA** 实现显存到网卡的零拷贝直达，彻底绕过 CPU 瓶颈。
3. **跨机（IB / RoCEv2 + Rail-Optimized 拓扑）**：单卡 50~100 GB/s，借助 **Credit / Packet Spraying + 硬件乱序重组** 抗住 Incast，配合 **Rail-Optimized + PXN** 让同号与跨号流量都能高效跑通 **EP、Ring CP 与 PD 分离 KV 传输**。
