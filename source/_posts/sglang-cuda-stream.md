---
title: "SGLang 中的 CUDA Stream 调度与多流并发设计"
date: 2026-12-29 16:55:00
categories:
  - LLM Inference
tags:
  - SGLang
  - CUDA
  - CUDA Stream
  - CUDA Graph
  - Overlap Scheduling
  - TBO
---

> 本文为大纲占位，后续逐步补充 SGLang 中 CUDA Stream 的源码拆解与 Nsight Systems 实战分析。

<!-- more -->

---

## 一、CUDA Stream 与 Event 基础回顾

<!-- TODO: 默认流 vs 非默认流、Host-Device / Stream-Stream 同步（Event）、PyTorch CachingAllocator 与 record_stream -->

---

## 二、SGLang 中的多流架构全景

<!-- TODO: 梳理 SGLang Runtime（SRT）中各类 CUDA Stream 的创建、职责划分与交互关系 -->

---

## 三、零开销重叠调度（Overlap Scheduling）中的 Stream 协作

<!-- TODO: forward_stream 与 copy_stream / 主循环如何通过 CUDA Event 实现 CPU 调度、D2H 拷贝与 GPU 计算的重叠 -->

---

## 四、计算与通信重叠：Two-Batch Overlap（TBO）与多流调度

<!-- TODO: DeepEP / All-to-All / AllReduce 通信流与计算流的双微批流水线编排与同步点设计 -->

---

## 五、CUDA Graph 捕获与多流约束

<!-- TODO: CUDA Graph Capture 下的非默认流要求、跨流 Event Fork/Join 依赖、显存池复用及分段捕获注意点 -->

---

## 六、KV Cache 异步传输与卸载中的 Stream 管理

<!-- TODO: HiCache（H2D/D2H 异步换入换出）与 PD 分离场景下 KV 传输流与计算流的解耦 -->

---

## 七、常见坑点与 Profiling 调试方法

<!-- TODO: 隐式全局同步（.item() / 同步拷贝）、未调用 record_stream 导致的显存踩踏、使用 Nsight Systems (nsys) 定位多流气泡 -->
