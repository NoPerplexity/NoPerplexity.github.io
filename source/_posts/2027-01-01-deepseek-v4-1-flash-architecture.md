---
title: "DeepSeek-V4.1-Flash 模型架构图解：从整体全景到七大核心子模块拆解"
date: 2027-01-01 15:30:00
categories:
  - 大模型
  - 模型架构
tags:
  - DeepSeek
  - DeepSeek-V4.1-Flash
  - CED
  - CSA2
  - MoE
  - mHC
  - Engram
  - DSpark
  - KV Cache
---

**DeepSeek-V4.1-Flash**（*DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*）是 DeepSeek 面向超长上下文、高输入/输出比 Agent 场景打造的全新原生多模态 MoE 架构。模型拥有 **552B 骨干参数 + 196B Engram 条件记忆参数**，采用非对称激活（Prefill 仅激活 **8B**、Decode 激活 **16B**），支持 **1M 上下文**，并将全局 HBM KV Cache 压降至 **890 bytes/token**（约为 V4-Flash 的 1/4、V1 的 1/437），持久化 KV Cache 降至 V4-Flash 的约 **1/8**。

本文使用纯 HTML/SVG 绘制结构图，**先给出模型整体架构全景与 40 层排布图，再逐一拆分七大核心子模块**，帮助建立从宏观数据流到微观算子的完整认知。

<!-- more -->

- 技术报告：[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression (arXiv:2609.19969)](https://arxiv.org/abs/2609.19969)
- 模型权重：[deepseek-ai/DeepSeek-V4.1-Flash (Hugging Face, MIT)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)

{% raw %}
<style>
.ds41-wrap {
  margin: 1.4em 0 1.8em;
  padding: 18px 20px 16px;
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
  overflow-x: auto;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  color: #1e293b;
  line-height: 1.5;
}
.ds41-title {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 14px;
  padding-bottom: 10px;
  border-bottom: 1px solid #e2e8f0;
}
.ds41-title strong {
  font-size: 15px;
  font-weight: 700;
  color: #0f172a;
}
.ds41-badge {
  display: inline-block;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.2px;
  background: #e0f2fe;
  color: #0369a1;
}
.ds41-caption {
  margin-top: 10px;
  font-size: 12.5px;
  color: #64748b;
  text-align: center;
}
.ds41-svg {
  display: block;
  width: 100%;
  height: auto;
  min-width: 680px;
}
.ds41-svg text {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
}
.ds41-svg .mono {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
/* Layer Map Grid */
.ds41-layermap {
  display: flex;
  flex-direction: column;
  gap: 12px;
  min-width: 640px;
}
.ds41-stack-row {
  display: flex;
  align-items: center;
  gap: 10px;
}
.ds41-stack-label {
  width: 118px;
  flex-shrink: 0;
  font-size: 12px;
  font-weight: 700;
  color: #334155;
}
.ds41-stack-label span {
  display: block;
  font-size: 10.5px;
  font-weight: 500;
  color: #64748b;
}
.ds41-cells {
  display: grid;
  grid-template-columns: repeat(20, minmax(24px, 1fr));
  gap: 4px;
  flex: 1;
}
.ds41-cell {
  position: relative;
  height: 36px;
  border-radius: 6px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  font-size: 10px;
  font-weight: 700;
  border: 1px solid transparent;
  transition: transform 0.15s ease;
}
.ds41-cell:hover {
  transform: translateY(-2px);
}
.ds41-cell small {
  font-size: 8.5px;
  font-weight: 600;
  opacity: 0.9;
  line-height: 1;
}
.ds41-swa { background: #e2e8f0; color: #334155; border-color: #cbd5e1; }
.ds41-full { background: #d1fae5; color: #065f46; border-color: #34d399; }
.ds41-reuse { background: #e0f2fe; color: #075985; border-color: #7dd3fc; }
.ds41-reind { background: #fef3c7; color: #92400e; border-color: #fbbf24; }
.ds41-engram-dot {
  position: absolute;
  top: -5px;
  right: -3px;
  width: 12px;
  height: 12px;
  border-radius: 50%;
  background: #9333ea;
  color: #fff;
  font-size: 8px;
  line-height: 12px;
  text-align: center;
  box-shadow: 0 0 0 2px #f8fafc;
}
.ds41-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 14px;
  margin-top: 8px;
  padding-top: 10px;
  border-top: 1px dashed #cbd5e1;
  font-size: 11.5px;
  color: #475569;
}
.ds41-legend-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.ds41-swatch {
  width: 12px;
  height: 12px;
  border-radius: 3px;
  display: inline-block;
  border: 1px solid rgba(0,0,0,0.12);
}
/* KV Funnel cards */
.ds41-kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(140px, 1fr));
  gap: 10px;
  margin-top: 12px;
}
.ds41-kpi {
  background: #ffffff;
  border: 1px solid #e2e8f0;
  border-radius: 8px;
  padding: 10px 12px;
  text-align: center;
}
.ds41-kpi .val {
  font-size: 18px;
  font-weight: 800;
  color: #0f172a;
}
.ds41-kpi .lbl {
  font-size: 11.5px;
  color: #64748b;
  margin-top: 2px;
}
/* Mode matrix table inside HTML card */
.ds41-mini-table {
  width: 100%;
  table-layout: fixed;
  border-collapse: collapse;
  font-size: 11.5px;
  background: #fff;
  border-radius: 8px;
  overflow: hidden;
  border: 1px solid #e2e8f0;
  margin-bottom: 14px;
}
.ds41-mini-table th, .ds41-mini-table td {
  padding: 7px 6px;
  border-bottom: 1px solid #e2e8f0;
  text-align: center;
  white-space: normal !important;
  word-break: break-word;
  line-height: 1.4;
}
.ds41-mini-table th {
  background: #f1f5f9;
  color: #334155;
  font-weight: 700;
}
.ds41-mini-table tr:last-child td {
  border-bottom: none;
}
.ds41-tag-calc {
  display: inline-block;
  padding: 2px 6px;
  border-radius: 4px;
  background: #dcfce7;
  color: #166534;
  font-weight: 600;
  font-size: 11px;
  line-height: 1.35;
}
.ds41-tag-reuse {
  display: inline-block;
  padding: 2px 6px;
  border-radius: 4px;
  background: #e0f2fe;
  color: #075985;
  font-weight: 600;
  font-size: 11px;
  line-height: 1.35;
}
</style>
{% endraw %}

---

## 一、整体模型架构全景图

DeepSeek-V4.1-Flash 的语言主干由 **40 层因果 Transformer** 组成，均分为 **20 层 Causal Encoder** 与 **20 层 Decoder**。视觉前端（DeepSeek-ViT + 3×3 Pixel-Unshuffle + MLP）与文本词表嵌入在最底层早期融合；全部 40 层由 **Single-Pass mHC（4 条并行残差流）** 串联；第 1 层与第 14 层挂载 **Engram 条件记忆（196B）**；所有 FFN 均为 **DeepSeekMoE（1 共享 + 384 路由选 6）**；输出端由 **DSpark** 负责半自回归投机解码加速。

{% raw %}
<div class="ds41-wrap">
  <div class="ds41-title">
    <strong>图 1：DeepSeek-V4.1-Flash 端到端整体架构全景图</strong>
    <span class="ds41-badge">552B Backbone + 196B Engram · 8B Prefill / 16B Decode · 1M Context</span>
  </div>
  <svg class="ds41-svg" viewBox="0 0 980 560" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
      </marker>
      <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/>
      </marker>
      <marker id="arr-purple" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#9333ea"/>
      </marker>
      <marker id="arr-rose" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#e11d48"/>
      </marker>
      <marker id="arr-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#0891b2"/>
      </marker>
    </defs>

    <!-- Top Banner: Single-Pass mHC 4-Stream Residual Highway -->
    <rect x="195" y="14" width="600" height="36" rx="8" fill="#fff1f2" stroke="#fda4af" stroke-width="1.5"/>
    <text x="495" y="36" text-anchor="middle" font-size="12.5" font-weight="700" fill="#be123c">Single-Pass mHC · 4 条并行残差流贯通全部 40 层（Mega-mHC 单遍融合算子，显存流量减半）</text>
    <line x1="340" y1="50" x2="340" y2="74" stroke="#e11d48" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#arr-rose)"/>
    <line x1="650" y1="50" x2="650" y2="74" stroke="#e11d48" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#arr-rose)"/>

    <!-- Column 1: Multimodal Input -->
    <rect x="16" y="76" width="152" height="356" rx="10" fill="#f0fdfa" stroke="#5eead4" stroke-width="1.5"/>
    <text x="92" y="98" text-anchor="middle" font-size="13" font-weight="700" fill="#0f766e">原生多模态输入</text>
    <text x="92" y="114" text-anchor="middle" font-size="10.5" fill="#115e59">早期融合 · 45T 预训练</text>

    <rect x="28" y="128" width="128" height="44" rx="7" fill="#ffffff" stroke="#14b8a6" stroke-width="1.3"/>
    <text x="92" y="147" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">图像输入</text>
    <text x="92" y="162" text-anchor="middle" font-size="10" fill="#64748b">最高约 1344×1344</text>

    <line x1="92" y1="172" x2="92" y2="190" stroke="#475569" stroke-width="1.4" marker-end="url(#arr-slate)"/>

    <rect x="28" y="192" width="128" height="50" rx="7" fill="#ccfbf1" stroke="#0d9488" stroke-width="1.3"/>
    <text x="92" y="211" text-anchor="middle" font-size="11.5" font-weight="700" fill="#115e59">DeepSeek-ViT</text>
    <text x="92" y="226" text-anchor="middle" font-size="9.5" fill="#0f766e">2D-RoPE · Linear Patch</text>
    <text x="92" y="237" text-anchor="middle" font-size="9.5" fill="#0f766e">RMSNorm · SwiGLU</text>

    <line x1="92" y1="242" x2="92" y2="258" stroke="#475569" stroke-width="1.4" marker-end="url(#arr-slate)"/>

    <rect x="28" y="260" width="128" height="44" rx="7" fill="#ffffff" stroke="#14b8a6" stroke-width="1.3"/>
    <text x="92" y="279" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">3×3 Pixel-Unshuffle</text>
    <text x="92" y="294" text-anchor="middle" font-size="9.5" fill="#64748b">Token 压缩 9× + 2层MLP</text>

    <line x1="92" y1="304" x2="92" y2="322" stroke="#475569" stroke-width="1.4" marker-end="url(#arr-slate)"/>

    <rect x="28" y="324" width="128" height="40" rx="7" fill="#ffffff" stroke="#94a3b8" stroke-width="1.3"/>
    <text x="92" y="342" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">文本 Token 嵌入</text>
    <text x="92" y="356" text-anchor="middle" font-size="9.5" fill="#64748b">Vocab 129,280 · d=5120</text>

    <rect x="28" y="376" width="128" height="42" rx="7" fill="#0f766e"/>
    <text x="92" y="395" text-anchor="middle" font-size="11.5" font-weight="700" fill="#ffffff">图文混合序列</text>
    <text x="92" y="410" text-anchor="middle" font-size="9.5" fill="#ccfbf1">Context ≤ 1,048,576</text>

    <!-- Arrow Input -> Encoder -->
    <line x1="168" y1="254" x2="194" y2="254" stroke="#2563eb" stroke-width="2" marker-end="url(#arr-blue)"/>

    <!-- Column 2: Causal Encoder (Layers 0-19) -->
    <rect x="196" y="76" width="272" height="356" rx="10" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.6"/>
    <text x="332" y="99" text-anchor="middle" font-size="13.5" font-weight="700" fill="#1d4ed8">Causal Encoder（前 20 层 · L0–L19）</text>
    <text x="332" y="116" text-anchor="middle" font-size="11" fill="#1e40af">Prefill 仅跑此半区 · 激活 8B 参数/token</text>

    <!-- L0-L1 SWA -->
    <rect x="212" y="130" width="240" height="58" rx="8" fill="#ffffff" stroke="#94a3b8" stroke-width="1.3"/>
    <text x="224" y="149" font-size="11.5" font-weight="700" fill="#334155">L0 – L1（×2 层）</text>
    <rect x="224" y="156" width="102" height="22" rx="4" fill="#e2e8f0"/>
    <text x="275" y="171" text-anchor="middle" font-size="10.5" font-weight="600" fill="#334155">纯 SWA (128)</text>
    <rect x="334" y="156" width="106" height="22" rx="4" fill="#ffedd5" stroke="#fdba74"/>
    <text x="387" y="171" text-anchor="middle" font-size="10.5" font-weight="600" fill="#9a3412">DeepSeekMoE</text>

    <line x1="332" y1="188" x2="332" y2="206" stroke="#475569" stroke-width="1.4" marker-end="url(#arr-slate)"/>

    <!-- L2-L19 CSA2(2, Full) + 5x Reuse -->
    <rect x="212" y="208" width="240" height="148" rx="8" fill="#ffffff" stroke="#60a5fa" stroke-width="1.4"/>
    <text x="224" y="227" font-size="11.5" font-weight="700" fill="#1d4ed8">L2 – L19（3 组 × 6 层 = 18 层）</text>

    <rect x="224" y="236" width="216" height="44" rx="6" fill="#ecfdf5" stroke="#34d399" stroke-width="1.2"/>
    <text x="234" y="254" font-size="11" font-weight="700" fill="#065f46">1× CSA2 (ratio=2, Full)</text>
    <text x="234" y="270" font-size="9.5" fill="#047857">生成 Main KV(FP4) + Indexer K + Top-512</text>

    <line x1="332" y1="280" x2="332" y2="294" stroke="#475569" stroke-width="1.2" marker-end="url(#arr-slate)"/>

    <rect x="224" y="296" width="216" height="48" rx="6" fill="#f0f9ff" stroke="#7dd3fc" stroke-width="1.2"/>
    <text x="234" y="314" font-size="11" font-weight="700" fill="#075985">5× CSA2 (ratio=2, Reuse)</text>
    <text x="234" y="330" font-size="9.5" fill="#0369a1">复用 Main KV 与 Top-K 索引 + 各自 SWA(128)</text>

    <!-- Encoder Footer: H_20 output -->
    <rect x="212" y="368" width="240" height="48" rx="8" fill="#1d4ed8"/>
    <text x="332" y="389" text-anchor="middle" font-size="11.5" font-weight="700" fill="#ffffff">Encoder 最终隐藏状态 H₂₀</text>
    <text x="332" y="406" text-anchor="middle" font-size="9.5" fill="#dbeafe">直接投影生成 Decoder 全局 KV Cache</text>

    <!-- Bridge between Encoder and Decoder -->
    <line x1="468" y1="254" x2="520" y2="254" stroke="#2563eb" stroke-width="2" marker-end="url(#arr-blue)"/>
    <rect x="472" y="216" width="46" height="32" rx="5" fill="#dbeafe" stroke="#60a5fa"/>
    <text x="495" y="230" text-anchor="middle" font-size="9" font-weight="700" fill="#1e40af">KV 投影</text>
    <text x="495" y="242" text-anchor="middle" font-size="8.5" fill="#1e40af">H₂₀→KV</text>

    <!-- SWA Bounded Replay annotation arrow -->
    <path d="M 452 392 L 495 392 L 495 336 L 520 336" fill="none" stroke="#0d9488" stroke-width="1.6" stroke-dasharray="4 2" marker-end="url(#arr-slate)"/>
    <rect x="471" y="346" width="48" height="34" rx="5" fill="#f0fdfa" stroke="#2dd4bf"/>
    <text x="495" y="361" text-anchor="middle" font-size="8.5" font-weight="700" fill="#0f766e">Bounded</text>
    <text x="495" y="373" text-anchor="middle" font-size="8.5" font-weight="700" fill="#0f766e">Replay 128</text>

    <!-- Column 3: Decoder (Layers 20-39) -->
    <rect x="522" y="76" width="272" height="356" rx="10" fill="#eef2ff" stroke="#a5b4fc" stroke-width="1.6"/>
    <text x="658" y="99" text-anchor="middle" font-size="13.5" font-weight="700" fill="#4338ca">Decoder（后 20 层 · L20–L39）</text>
    <text x="658" y="116" text-anchor="middle" font-size="11" fill="#3730a3">Decode 穿过全 40 层 · 激活 16B 参数/token</text>

    <!-- L20-L23 Full + 3x Reuse -->
    <rect x="538" y="130" width="240" height="104" rx="8" fill="#ffffff" stroke="#818cf8" stroke-width="1.4"/>
    <text x="550" y="149" font-size="11.5" font-weight="700" fill="#4338ca">L20 – L23（首组 · 4 层）</text>

    <rect x="550" y="157" width="216" height="36" rx="6" fill="#ecfdf5" stroke="#34d399" stroke-width="1.2"/>
    <text x="560" y="173" font-size="10.5" font-weight="700" fill="#065f46">L20: CSA2 (ratio=1, Full)</text>
    <text x="560" y="187" font-size="9" fill="#047857">构建 Candidate Pool (≤16,384) + Top-512</text>

    <rect x="550" y="198" width="216" height="28" rx="6" fill="#f0f9ff" stroke="#7dd3fc" stroke-width="1.2"/>
    <text x="560" y="216" font-size="10.5" font-weight="700" fill="#075985">L21–23: 3× CSA2 (ratio=1, Reuse)</text>

    <line x1="658" y1="234" x2="658" y2="250" stroke="#475569" stroke-width="1.4" marker-end="url(#arr-slate)"/>

    <!-- L24-L39 4x (Reindex + 3x Reuse) -->
    <rect x="538" y="252" width="240" height="110" rx="8" fill="#ffffff" stroke="#f59e0b" stroke-width="1.4"/>
    <text x="550" y="271" font-size="11.5" font-weight="700" fill="#b45309">L24 – L39（4 组 × 4 层 = 16 层）</text>

    <rect x="550" y="279" width="216" height="40" rx="6" fill="#fffbeb" stroke="#fbbf24" stroke-width="1.2"/>
    <text x="560" y="295" font-size="10.5" font-weight="700" fill="#92400e">1× CSA2 (ratio=1, Reindex)</text>
    <text x="560" y="310" font-size="9" fill="#b45309">仅在 Candidate Pool 内重选 Top-512</text>

    <rect x="550" y="324" width="216" height="30" rx="6" fill="#f0f9ff" stroke="#7dd3fc" stroke-width="1.2"/>
    <text x="560" y="343" font-size="10.5" font-weight="700" fill="#075985">3× CSA2 (ratio=1, Reuse)</text>

    <!-- Decoder MoE note -->
    <rect x="538" y="372" width="240" height="44" rx="8" fill="#fff7ed" stroke="#fdba74" stroke-width="1.3"/>
    <text x="658" y="391" text-anchor="middle" font-size="11" font-weight="700" fill="#9a3412">全 40 层 FFN = DeepSeekMoE</text>
    <text x="658" y="407" text-anchor="middle" font-size="9.5" fill="#c2410c">1 Shared + 384 Routed（每 token 激活 6）</text>

    <!-- Arrow Decoder -> Output/DSpark -->
    <line x1="794" y1="254" x2="820" y2="254" stroke="#0891b2" stroke-width="2" marker-end="url(#arr-cyan)"/>

    <!-- Column 4: Output + DSpark -->
    <rect x="822" y="76" width="142" height="356" rx="10" fill="#ecfeff" stroke="#67e8f9" stroke-width="1.5"/>
    <text x="893" y="99" text-anchor="middle" font-size="13" font-weight="700" fill="#0e7490">输出与解码加速</text>
    <text x="893" y="115" text-anchor="middle" font-size="10" fill="#155e75">高吞吐自回归生成</text>

    <rect x="834" y="132" width="118" height="66" rx="7" fill="#ffffff" stroke="#22d3ee" stroke-width="1.3"/>
    <text x="893" y="152" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Final Norm</text>
    <text x="893" y="168" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">+ LM Head</text>
    <text x="893" y="185" text-anchor="middle" font-size="9.5" fill="#64748b">FP32 Logits</text>

    <line x1="893" y1="198" x2="893" y2="220" stroke="#0891b2" stroke-width="1.5" marker-end="url(#arr-cyan)"/>

    <rect x="834" y="222" width="118" height="126" rx="7" fill="#cffafe" stroke="#0891b2" stroke-width="1.4"/>
    <text x="893" y="242" text-anchor="middle" font-size="12" font-weight="700" fill="#164e63">DSpark 投机解码</text>
    <text x="893" y="260" text-anchor="middle" font-size="9.5" fill="#155e75">3× SWA(128) Block</text>
    <text x="893" y="276" text-anchor="middle" font-size="9.5" fill="#155e75">并行起草 5 Tokens</text>
    <text x="893" y="292" text-anchor="middle" font-size="9.5" fill="#155e75">+ Markov Head</text>
    <text x="893" y="308" text-anchor="middle" font-size="9.5" fill="#155e75">+ Confidence Head</text>
    <text x="893" y="324" text-anchor="middle" font-size="9.5" font-weight="600" fill="#0e7490">动态长度验证调度</text>

    <line x1="893" y1="348" x2="893" y2="370" stroke="#0891b2" stroke-width="1.5" marker-end="url(#arr-cyan)"/>

    <rect x="834" y="372" width="118" height="44" rx="7" fill="#0e7490"/>
    <text x="893" y="391" text-anchor="middle" font-size="11.5" font-weight="700" fill="#ffffff">文本输出流</text>
    <text x="893" y="407" text-anchor="middle" font-size="9.5" fill="#cffafe">Effort 1–100 可控</text>

    <!-- Bottom Banner: Engram Conditional Memory (196B) -->
    <rect x="196" y="468" width="598" height="72" rx="10" fill="#faf5ff" stroke="#c084fc" stroke-width="1.6"/>
    <text x="495" y="492" text-anchor="middle" font-size="13" font-weight="700" fill="#7e22ce">Engram 条件记忆模块（196B 参数 · 静态知识与动态计算解耦）</text>
    <text x="495" y="511" text-anchor="middle" font-size="11" fill="#6b21a8">均分挂载于 Encoder 第 1 层（98B）与第 14 层（98B） · N-gram {2, 3, 4} · 每阶 8 哈希头 · 总维 2048/阶</text>
    <text x="495" y="528" text-anchor="middle" font-size="10.5" fill="#9333ea">寻址仅依赖输入 Token ID → 支持从 Host Memory 异步预取，几乎零额外 GPU 矩阵算力开销</text>

    <!-- Arrows from Engram to Encoder L1 & L14 -->
    <line x1="280" y1="468" x2="280" y2="434" stroke="#9333ea" stroke-width="1.8" marker-end="url(#arr-purple)"/>
    <text x="292" y="454" font-size="10" font-weight="700" fill="#7e22ce">注入 L1</text>
    <line x1="390" y1="468" x2="390" y2="434" stroke="#9333ea" stroke-width="1.8" marker-end="url(#arr-purple)"/>
    <text x="402" y="454" font-size="10" font-weight="700" fill="#7e22ce">注入 L14</text>
  </svg>
  <div class="ds41-caption">全景数据流：图文早期融合 → 20 层因果编码器（含 Engram L1/L14）→ H₂₀ 跨层 KV 投影 + 128-token SWA 重放 → 20 层解码器（分层索引）→ DSpark 投机解码。</div>
</div>
{% endraw %}

### 40 层注意力模式精确排布图（Layer 0 – Layer 39）

为了更直观地看清哪些层真正保存 KV、哪些层运行索引器，下面将全部 40 层展开为逐层矩阵：

{% raw %}
<div class="ds41-wrap">
  <div class="ds41-title">
    <strong>图 1b：40 层注意力模式与 Engram 挂载点精确分布</strong>
    <span class="ds41-badge">仅 4 层存全局 KV · 仅 8 层跑索引器</span>
  </div>
  <div class="ds41-layermap">
    <div class="ds41-stack-row">
      <div class="ds41-stack-label">Causal Encoder<span>L0–L19 · ratio=2</span></div>
      <div class="ds41-cells">
        <div class="ds41-cell ds41-swa">0<small>SWA</small></div>
        <div class="ds41-cell ds41-swa">1<small>SWA</small><span class="ds41-engram-dot" title="Engram #1">E</span></div>
        <div class="ds41-cell ds41-full">2<small>Full</small></div>
        <div class="ds41-cell ds41-reuse">3<small>R</small></div>
        <div class="ds41-cell ds41-reuse">4<small>R</small></div>
        <div class="ds41-cell ds41-reuse">5<small>R</small></div>
        <div class="ds41-cell ds41-reuse">6<small>R</small></div>
        <div class="ds41-cell ds41-reuse">7<small>R</small></div>
        <div class="ds41-cell ds41-full">8<small>Full</small></div>
        <div class="ds41-cell ds41-reuse">9<small>R</small></div>
        <div class="ds41-cell ds41-reuse">10<small>R</small></div>
        <div class="ds41-cell ds41-reuse">11<small>R</small></div>
        <div class="ds41-cell ds41-reuse">12<small>R</small></div>
        <div class="ds41-cell ds41-reuse">13<small>R</small></div>
        <div class="ds41-cell ds41-full">14<small>Full</small><span class="ds41-engram-dot" title="Engram #2">E</span></div>
        <div class="ds41-cell ds41-reuse">15<small>R</small></div>
        <div class="ds41-cell ds41-reuse">16<small>R</small></div>
        <div class="ds41-cell ds41-reuse">17<small>R</small></div>
        <div class="ds41-cell ds41-reuse">18<small>R</small></div>
        <div class="ds41-cell ds41-reuse">19<small>R</small></div>
      </div>
    </div>
    <div class="ds41-stack-row">
      <div class="ds41-stack-label">Decoder<span>L20–L39 · ratio=1</span></div>
      <div class="ds41-cells">
        <div class="ds41-cell ds41-full">20<small>Full</small></div>
        <div class="ds41-cell ds41-reuse">21<small>R</small></div>
        <div class="ds41-cell ds41-reuse">22<small>R</small></div>
        <div class="ds41-cell ds41-reuse">23<small>R</small></div>
        <div class="ds41-cell ds41-reind">24<small>Reind</small></div>
        <div class="ds41-cell ds41-reuse">25<small>R</small></div>
        <div class="ds41-cell ds41-reuse">26<small>R</small></div>
        <div class="ds41-cell ds41-reuse">27<small>R</small></div>
        <div class="ds41-cell ds41-reind">28<small>Reind</small></div>
        <div class="ds41-cell ds41-reuse">29<small>R</small></div>
        <div class="ds41-cell ds41-reuse">30<small>R</small></div>
        <div class="ds41-cell ds41-reuse">31<small>R</small></div>
        <div class="ds41-cell ds41-reind">32<small>Reind</small></div>
        <div class="ds41-cell ds41-reuse">33<small>R</small></div>
        <div class="ds41-cell ds41-reuse">34<small>R</small></div>
        <div class="ds41-cell ds41-reuse">35<small>R</small></div>
        <div class="ds41-cell ds41-reind">36<small>Reind</small></div>
        <div class="ds41-cell ds41-reuse">37<small>R</small></div>
        <div class="ds41-cell ds41-reuse">38<small>R</small></div>
        <div class="ds41-cell ds41-reuse">39<small>R</small></div>
      </div>
    </div>
  </div>
  <div class="ds41-legend">
    <span class="ds41-legend-item"><span class="ds41-swatch" style="background:#e2e8f0"></span>纯 SWA（2 层：L0–1）</span>
    <span class="ds41-legend-item"><span class="ds41-swatch" style="background:#d1fae5"></span>CSA2 Full（4 层：L2, L8, L14, L20 — 唯一存全局 KV）</span>
    <span class="ds41-legend-item"><span class="ds41-swatch" style="background:#fef3c7"></span>CSA2 Reindex（4 层：L24, L28, L32, L36 — 候选池内重选 Top-K）</span>
    <span class="ds41-legend-item"><span class="ds41-swatch" style="background:#e0f2fe"></span>CSA2 Reuse（30 层 — 复用 KV 与 Top-K）</span>
    <span class="ds41-legend-item"><span class="ds41-swatch" style="background:#9333ea;border-radius:50%"></span>E = Engram 挂载层（L1, L14）</span>
  </div>
</div>
{% endraw %}

---

## 二、子模块 1：因果编码器-解码器（CED）与 SWA 有界重放

**CED 全称为 Causal Encoder-Decoder（因果编码器-解码器）**。

* **为什么强调“因果（Causal）”？** 传统的 Encoder-Decoder（如 T5、BART）采用**双向注意力**编码器，一旦多轮对话或 Agent 工具调用追加新输入，前面的编码状态全部失效，无法复用前缀缓存（Prefix Caching）。CED 的前 20 层 Encoder 严格采用**从左到右的因果掩码**，既保证了多轮增量 KV Cache 复用，又让后 20 层 Decoder 的全局 KV 直接从 Encoder 最终层输出 $H_{20}$ 投影生成。
* **解决什么问题？** 在长程 Agent 场景下，每轮都要向模型塞入大量历史对话、代码文件与工具返回，但只生成少量推理与调用指令。CED 让「读（Prefill）」与「写（Decode）」的计算深度解耦；SWA Bounded Replay 则避免了把每层 128 窗口的局部 KV 持久化到 SSD。

{% raw %}
<div class="ds41-wrap">
  <div class="ds41-title">
    <strong>图 2：CED 非对称计算路径（Prefill 8B vs Decode 16B）与 SWA Bounded Replay</strong>
    <span class="ds41-badge">Prefill 算力近乎减半 · 持久化 KV 降至 1/8</span>
  </div>
  <svg class="ds41-svg" viewBox="0 0 960 360" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arr-ced-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/>
      </marker>
      <marker id="arr-ced-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#0d9488"/>
      </marker>
      <marker id="arr-ced-p" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#4f46e5"/>
      </marker>
    </defs>

    <!-- Left Panel: Prefill Phase -->
    <rect x="14" y="14" width="490" height="330" rx="10" fill="#ffffff" stroke="#bfdbfe" stroke-width="1.5"/>
    <rect x="14" y="14" width="490" height="34" rx="10" fill="#eff6ff"/>
    <text x="259" y="36" text-anchor="middle" font-size="13" font-weight="700" fill="#1d4ed8">阶段 A：Prefill（读取 Prompt）—— 仅激活 8B 参数</text>

    <!-- Prompt tokens bar -->
    <rect x="34" y="280" width="310" height="44" rx="6" fill="#dbeafe" stroke="#60a5fa"/>
    <text x="189" y="299" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1e3a8a">前部 Prompt Tokens（0 … T − 129）</text>
    <text x="189" y="315" text-anchor="middle" font-size="10" fill="#1d4ed8">跳过 Decoder 主干，无需逐层计算 Decoder KV</text>

    <rect x="352" y="280" width="134" height="44" rx="6" fill="#ccfbf1" stroke="#14b8a6" stroke-width="1.4"/>
    <text x="419" y="299" text-anchor="middle" font-size="11" font-weight="700" fill="#115e59">尾部 128 Tokens</text>
    <text x="419" y="315" text-anchor="middle" font-size="9.5" fill="#0f766e">Bounded Replay 区</text>

    <!-- Encoder block in Prefill -->
    <rect x="34" y="176" width="452" height="68" rx="8" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.5"/>
    <text x="260" y="202" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1d4ed8">Causal Encoder（L0 – L19 · 全量 Prompt 均通过）</text>
    <text x="260" y="222" text-anchor="middle" font-size="10.5" fill="#1e40af">输出 H₂₀ → 一次性投影出 Decoder 所需的全局 KV Cache（FP4）</text>

    <line x1="189" y1="280" x2="189" y2="246" stroke="#2563eb" stroke-width="1.8" marker-end="url(#arr-ced-b)"/>
    <line x1="419" y1="280" x2="419" y2="246" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-ced-g)"/>

    <!-- Decoder block in Prefill (Skipped vs Replayed) -->
    <rect x="34" y="68" width="310" height="72" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-dasharray="5 4" stroke-width="1.5"/>
    <text x="189" y="99" text-anchor="middle" font-size="12" font-weight="700" fill="#94a3b8">Decoder（L20 – L39）</text>
    <text x="189" y="118" text-anchor="middle" font-size="10.5" fill="#94a3b8">前部 Token 直接跳过！省去约 50% Prefill 计算</text>

    <rect x="352" y="68" width="134" height="72" rx="8" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.5"/>
    <text x="419" y="94" text-anchor="middle" font-size="11" font-weight="700" fill="#0f766e">Decoder SWA</text>
    <text x="419" y="110" text-anchor="middle" font-size="11" font-weight="700" fill="#0f766e">Bounded Replay</text>
    <text x="419" y="128" text-anchor="middle" font-size="9.5" fill="#115e59">仅重放最后 128 tok</text>

    <!-- Projection arrow from Encoder H20 to Global KV -->
    <path d="M 189 176 L 189 156 L 346 156" fill="none" stroke="#2563eb" stroke-width="1.6" stroke-dasharray="3 2" marker-end="url(#arr-ced-b)"/>
    <text x="260" y="152" text-anchor="middle" font-size="9.5" font-weight="600" fill="#2563eb">H₂₀ 投影为全局 KV（不落盘 SWA KV）</text>
    <line x1="419" y1="176" x2="419" y2="142" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-ced-g)"/>

    <!-- Right Panel: Decode Phase -->
    <rect x="524" y="14" width="422" height="330" rx="10" fill="#ffffff" stroke="#c7d2fe" stroke-width="1.5"/>
    <rect x="524" y="14" width="422" height="34" rx="10" fill="#eef2ff"/>
    <text x="735" y="36" text-anchor="middle" font-size="13" font-weight="700" fill="#4338ca">阶段 B：Decode（生成新 Token）—— 激活 16B 参数</text>

    <!-- New token input -->
    <rect x="615" y="280" width="240" height="44" rx="6" fill="#e0e7ff" stroke="#6366f1" stroke-width="1.4"/>
    <text x="735" y="299" text-anchor="middle" font-size="11.5" font-weight="700" fill="#312e81">当前生成的 Token xₜ</text>
    <text x="735" y="315" text-anchor="middle" font-size="10" fill="#4338ca">完整穿过 Encoder + Decoder 全部 40 层</text>

    <!-- Encoder in Decode -->
    <rect x="556" y="180" width="358" height="64" rx="8" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.4"/>
    <text x="735" y="205" text-anchor="middle" font-size="12" font-weight="700" fill="#1d4ed8">Causal Encoder（L0 – L19 · 激活 8B）</text>
    <text x="735" y="224" text-anchor="middle" font-size="10" fill="#1e40af">更新 Encoder KV，产出 h₂₀(t) 并追加至 Decoder 全局 KV</text>

    <!-- Decoder in Decode -->
    <rect x="556" y="72" width="358" height="72" rx="8" fill="#eef2ff" stroke="#6366f1" stroke-width="1.5"/>
    <text x="735" y="96" text-anchor="middle" font-size="12" font-weight="700" fill="#4338ca">Decoder（L20 – L39 · 再激活 8B，共 16B）</text>
    <text x="735" y="114" text-anchor="middle" font-size="10" fill="#3730a3">读取全局稀疏 KV（Top-512）+ 本层局部 SWA（128）</text>
    <text x="735" y="131" text-anchor="middle" font-size="10" font-weight="600" fill="#0e7490">→ 输出隐藏状态至 LM Head / DSpark</text>

    <line x1="735" y1="280" x2="735" y2="246" stroke="#4f46e5" stroke-width="2" marker-end="url(#arr-ced-p)"/>
    <line x1="735" y1="180" x2="735" y2="146" stroke="#4f46e5" stroke-width="2" marker-end="url(#arr-ced-p)"/>
  </svg>
  <div class="ds41-caption">为什么 Bounded Replay 能省 8 倍持久化存储？因为精确重建 SWA 需要重放 L × 128 个 token 或落盘每层 SWA KV；仅重放尾部 128 token 即可无损近似，彻底消除 SWA 落盘。</div>
</div>
{% endraw %}

### 2.1 为什么严格重建 SWA 需要 $L \times 128$ 个 Token？（倒金字塔依赖）

每一层的局部 SWA KV 都是由**本层输入隐藏状态**（即上一层的输出）独立投影出来的。以 10 万 token 序列末尾为例：
* **第 39 层**想要末尾 128 个位置（`99873 ~ 100000`）的精确 SWA KV，必须先由**第 38 层**精确算出它们的隐藏状态；
* 而其中最早的位置 `99873` 在第 38 层做 SWA（窗口 128）时，自己又需要往前看 **`99746 ~ 99873`**，导致第 38 层必须算 `99746 ~ 100000`（共 **256 个** token）；
* 每往下推 1 层，感受野就向外扩 128 个 token，滚成一个倒金字塔：20 层 Decoder 严格重建需重放 **$20 \times 128 = 2,560$ 个** token，全 40 层则需重放 **$40 \times 128 = 5,120$ 个** token。

**SWA Bounded Replay** 的核心发现是：多层 SWA 叠加后的实际有效感受野远小于理论的 $L \times 128$。因此直接**一刀把倒金字塔切齐**——无论多少层，**永远只重放最后 1 个窗口（128 个 token）**，截断点之前的局部历史直接忽略。虽然最左边缘 token 有一点近似误差，但最右侧用于生成新 token 的位置视野几乎完整，实验表明精度几乎无损。

### 2.2 存储–计算权衡：为什么多算 128 个 Token“血赚”？

* **为什么 HBM 里很小的 SWA（约 5–6 MB），存到 SSD 却很贵？** 正在运行的请求在 HBM 里只需留当前末尾 1 份 128 窗口；但在多轮 Agent **前缀缓存（Prefix Caching）** 集群中，系统不知道下一轮会从哪个历史截断点命中，若要持久化 SWA，就得每隔一段（如每 128 token 块边界）把 40 层 SWA 快照全部落盘，其持久化体积甚至与 4 层全局 Main KV 相当。
* **以极小重算换巨额存储**：GPU 并行 Prefill 区区 128 个 token 仅需几毫秒（能直接吃满算力），却能**彻底免去 40 层 SWA KV 的 SSD 持久化与跨机传输**，叠加全局 Main KV 压缩 4 倍，最终将**持久化 KV Cache 总体积压降至 V4-Flash 的约 1/8**。

### 2.3 两条具体执行路径：怎么做 Bounded Replay？

1. **全新 Prefill（Decoder SWA Bounded Replay）**：
   * 以 10,000 token 输入（`0 ~ 9999`）为例：全部 10,000 token 先跑完 20 层 Encoder，产出 $H_{20}[0 \dots 9999]$ 并在 `L20` 一次性投影出 10,000 条 Decoder 全局 Main KV #4；
   * 前 `0 ~ 9871` 个 token 直接结束、不进 Decoder；**仅截取末尾 128 个隐藏状态 $H_{20}[9872 \dots 9999]$** 送进 `L20 ~ L39` 跑一遍前向——全局分支正常检索全量 10,000 条 Main KV，局部分支在这 128 个 token 内部做因果 SWA 并填满 `L20 ~ L39` 的局部窗口，随即开始 Decode。
2. **多轮前缀缓存命中（从 SSD/Host 恢复 SWA）**：
   * 假设历史 `0 ~ 9999` 的 4 份全局 Main KV 命中缓存、新追加 50 个 token（`10000 ~ 10049`）：从 SSD/Host **只加载 4 份全局 Main KV** 到 HBM；
   * 再从前缀末尾往前多捞 **128 个旧原文 token**（`9872 ~ 9999`），与新来的 50 个 token 拼成 178 个 token 一起 Prefill：前 128 个旧 token 不覆写全局 KV、只用于快速填满各层局部 SWA 窗口（`9872` 之前的局部依赖直接截断），紧接着的 50 个新 token 即可无缝衔接计算并进入 Decode。

---

## 三、子模块 2：Attention 内部机制、CSA2 跨层复用与 FP4 KV Cache

DeepSeek-V4.1-Flash 的底层注意力建立在 **MLA 演进形态（64 Q Heads 共享 1 个 512 维 KV 潜向量）+ 稀疏索引（CSA2）+ 局部滑动窗口（SWA）** 之上。下面先拆解单层 Attention 的内部计算结构，再看跨层复用与分层稀疏索引。

### 3.1 单层 Attention 内部计算架构（基于官方 `config.json`）

| 超参数 | 数值 | 说明 |
| :--- | :--- | :--- |
| `num_attention_heads` / `num_key_value_heads` | **64 / 1** | 64 个 Query 头**共享 1 个 KV 头**（K 与 V 共享同一份 512 维潜向量） |
| `head_dim` / `qk_rope_head_dim` | **512 / 64** | **总维 512 = 448 维 Nope + 64 维 RoPE**（RoPE 在 512 维内部，非 V3 MLA 的 512+64=576；YaRN 16× 扩展至 1M） |
| `q_lora_rank` | **1280** | Query 低秩压缩投影（$5120 \to 1280 \to 64 \times 512$），同时被 `indexer.wq_b` 复用 |
| `o_groups` / `o_lora_rank` | **8 / 1024** | 分组低秩输出投影（64 头分 8 组压缩映射回 $d = 5120$） |
| `index_n_heads` / `index_head_dim` / `index_topk` | **32 / 128 / 512** | 轻量级稀疏索引器规格，每步选出 Top-512 全局条目 |
| `sliding_window` | **128** | 每层独立投影并维护的局部滑动窗口 KV Cache（固定 128 长度环形缓冲） |

{% raw %}
<div class="ds41-wrap">
  <div class="ds41-title">
    <strong>图 3a：单层 CSA2 Attention 内部计算架构（448+64=512 共享 KV + 联合 Softmax）</strong>
    <span class="ds41-badge">64 Q Heads · 1 Shared KV Head (512d) · Joint Softmax (≤640 + Sink)</span>
  </div>
  <svg class="ds41-svg" viewBox="0 0 960 420" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arr-att-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/>
      </marker>
      <marker id="arr-att-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"/>
      </marker>
      <marker id="arr-att-t" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#0d9488"/>
      </marker>
      <marker id="arr-att-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/>
      </marker>
      <marker id="arr-att-s" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
      </marker>
    </defs>

    <!-- Input hidden state -->
    <rect x="14" y="160" width="110" height="88" rx="8" fill="#ffffff" stroke="#94a3b8" stroke-width="1.5"/>
    <text x="69" y="189" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">子层输入 h</text>
    <text x="69" y="207" text-anchor="middle" font-size="10" fill="#475569">d = 5,120</text>
    <text x="69" y="224" text-anchor="middle" font-size="9" fill="#64748b">经 mHC Pre +</text>
    <text x="69" y="236" text-anchor="middle" font-size="9" fill="#64748b">RMSNorm</text>

    <!-- Split arrows from Input -->
    <path d="M 124 180 L 146 180 L 146 62 L 168 62" fill="none" stroke="#2563eb" stroke-width="1.6" marker-end="url(#arr-att-b)"/>
    <line x1="124" y1="204" x2="168" y2="204" stroke="#059669" stroke-width="1.6" marker-end="url(#arr-att-g)"/>
    <path d="M 124 228 L 146 228 L 146 356 L 168 356" fill="none" stroke="#0d9488" stroke-width="1.6" marker-end="url(#arr-att-t)"/>

    <!-- Branch 1 (Top): Low-Rank Q Projection -->
    <rect x="170" y="16" width="452" height="90" rx="9" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.5"/>
    <text x="184" y="36" font-size="11.5" font-weight="700" fill="#1d4ed8">① Query 低秩投影（全部 40 层各自独立计算）</text>

    <rect x="184" y="46" width="166" height="48" rx="6" fill="#ffffff" stroke="#60a5fa"/>
    <text x="267" y="66" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1e3a8a">q_lora (1280 维)</text>
    <text x="267" y="83" text-anchor="middle" font-size="9.5" fill="#2563eb">wq_a + RMSNorm（兼供索引）</text>

    <line x1="350" y1="70" x2="376" y2="70" stroke="#2563eb" stroke-width="1.5" marker-end="url(#arr-att-b)"/>

    <rect x="378" y="46" width="230" height="48" rx="6" fill="#dbeafe" stroke="#3b82f6"/>
    <text x="493" y="66" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1e3a8a">attn.wq_b → 64 Q Heads × 512</text>
    <text x="493" y="83" text-anchor="middle" font-size="9.5" fill="#1d4ed8">448d Nope + 64d RoPE（YaRN 16×）</text>

    <!-- Branch 2 (Middle): Global Shared Latent KV + CSA2 Indexer -->
    <rect x="170" y="120" width="452" height="178" rx="9" fill="#ecfdf5" stroke="#34d399" stroke-width="1.6"/>
    <text x="184" y="140" font-size="11" font-weight="700" fill="#065f46">② 全局稀疏 KV 分支（仅 4 层 Full 投影；其余 34 层跳过投影直读缓存）</text>

    <rect x="184" y="150" width="176" height="62" rx="6" fill="#ffffff" stroke="#10b981"/>
    <text x="272" y="168" text-anchor="middle" font-size="10.5" font-weight="700" fill="#065f46">1 KV Head 共享 512d 潜向量</text>
    <text x="272" y="184" text-anchor="middle" font-size="9.5" fill="#047857">448d Nope + 64d RoPE（K/V 共用）</text>
    <text x="272" y="200" text-anchor="middle" font-size="9" fill="#64748b">Enc 2:1 池化 / Dec 1:1 来自 H₂₀</text>

    <line x1="360" y1="181" x2="380" y2="181" stroke="#059669" stroke-width="1.5" marker-end="url(#arr-att-g)"/>

    <rect x="382" y="150" width="226" height="62" rx="6" fill="#d1fae5" stroke="#059669"/>
    <text x="495" y="168" text-anchor="middle" font-size="10.5" font-weight="700" fill="#064e3b">FP4 E2M1 全局缓存（288 B/条）</text>
    <text x="495" y="184" text-anchor="middle" font-size="9.5" fill="#065f46">512×0.5 + 32B E4M3 Scale · 反量化读</text>
    <text x="495" y="200" text-anchor="middle" font-size="9" font-weight="600" fill="#047857">64 Q 头共享此单份 512d 潜向量</text>

    <!-- Dashed feed from q_lora down to Indexer Q -->
    <path d="M 267 94 L 267 112 L 158 112 L 158 256 L 182 256" fill="none" stroke="#d97706" stroke-width="1.4" stroke-dasharray="3 2" marker-end="url(#arr-att-a)"/>

    <!-- Indexer sub-row inside Middle Branch -->
    <rect x="184" y="222" width="424" height="64" rx="6" fill="#fffbeb" stroke="#f59e0b"/>
    <text x="396" y="240" text-anchor="middle" font-size="10.5" font-weight="700" fill="#92400e">轻量级稀疏索引器（仅 8 层运行；30 层 Reuse 直接复用 Top-512）</text>
    <text x="396" y="256" text-anchor="middle" font-size="9.5" fill="#b45309">Indexer Q (32×128): 复用 q_lora → indexer.wq_b + weights_proj(h)</text>
    <text x="396" y="272" text-anchor="middle" font-size="9.5" fill="#92400e">Indexer K (1×128): 由 512d Main KV → indexer.wk + k_norm（FP4 68 B/条）</text>

    <!-- Branch 3 (Bottom): Local SWA (128) -->
    <rect x="170" y="312" width="452" height="90" rx="9" fill="#f0fdfa" stroke="#2dd4bf" stroke-width="1.5"/>
    <text x="184" y="332" font-size="11.5" font-weight="700" fill="#0f766e">③ 局部滑动窗口分支（SWA · 全部 40 层各自独立投影与缓存）</text>

    <rect x="184" y="342" width="194" height="48" rx="6" fill="#ffffff" stroke="#14b8a6"/>
    <text x="281" y="362" text-anchor="middle" font-size="10.5" font-weight="700" fill="#115e59">本层独立局部 KV 投影</text>
    <text x="281" y="379" text-anchor="middle" font-size="9.5" fill="#0f766e">用本层 h 算出 512d（448+64）</text>

    <line x1="378" y1="366" x2="404" y2="366" stroke="#0d9488" stroke-width="1.5" marker-end="url(#arr-att-t)"/>

    <rect x="406" y="342" width="202" height="48" rx="6" fill="#ccfbf1" stroke="#0d9488"/>
    <text x="507" y="362" text-anchor="middle" font-size="10.5" font-weight="700" fill="#115e59">128 长度环形 SWA KV Cache</text>
    <text x="507" y="379" text-anchor="middle" font-size="9.5" fill="#0f766e">全网常数约 5–6 MB · 不落盘 SSD</text>

    <!-- Arrows into Attention Core -->
    <path d="M 622 70 L 644 70 L 644 150 L 664 150" fill="none" stroke="#2563eb" stroke-width="1.8" marker-end="url(#arr-att-b)"/>
    <line x1="622" y1="208" x2="664" y2="208" stroke="#059669" stroke-width="1.8" marker-end="url(#arr-att-g)"/>
    <path d="M 622 366 L 644 366 L 644 268 L 664 268" fill="none" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-att-t)"/>

    <!-- Attention Core -->
    <rect x="666" y="102" width="156" height="216" rx="10" fill="#eef2ff" stroke="#6366f1" stroke-width="1.6"/>
    <text x="744" y="126" text-anchor="middle" font-size="12" font-weight="700" fill="#3730a3">联合 Softmax 注意力</text>
    <text x="744" y="143" text-anchor="middle" font-size="9.5" fill="#4338ca">拼成统一 KV 池（≤640 条）</text>

    <rect x="678" y="154" width="132" height="36" rx="5" fill="#ffffff" stroke="#10b981"/>
    <text x="744" y="170" text-anchor="middle" font-size="10" font-weight="700" fill="#065f46">Top-512 全局 Main KV</text>
    <text x="744" y="184" text-anchor="middle" font-size="9" fill="#047857">跨层共享 512d 潜向量</text>

    <rect x="678" y="198" width="132" height="36" rx="5" fill="#ffffff" stroke="#14b8a6"/>
    <text x="744" y="214" text-anchor="middle" font-size="10" font-weight="700" fill="#0f766e">128 局部 SWA KV</text>
    <text x="744" y="228" text-anchor="middle" font-size="9" fill="#115e59">本层专属近邻 512d</text>

    <rect x="678" y="242" width="132" height="28" rx="5" fill="#e0e7ff" stroke="#818cf8"/>
    <text x="744" y="260" text-anchor="middle" font-size="9.5" font-weight="700" fill="#312e81">+ Attention Sink 槽</text>

    <rect x="678" y="278" width="132" height="28" rx="5" fill="#fef3c7" stroke="#f59e0b"/>
    <text x="744" y="296" text-anchor="middle" font-size="9" font-weight="700" fill="#92400e">输出 64d 逆 RoPE 修正</text>

    <!-- Arrow -> Grouped Low-Rank O Proj -->
    <line x1="822" y1="208" x2="844" y2="208" stroke="#475569" stroke-width="1.8" marker-end="url(#arr-att-s)"/>

    <!-- O Projection -->
    <rect x="846" y="132" width="102" height="152" rx="9" fill="#0f172a"/>
    <text x="897" y="162" text-anchor="middle" font-size="11.5" font-weight="700" fill="#ffffff">分组低秩</text>
    <text x="897" y="180" text-anchor="middle" font-size="11.5" font-weight="700" fill="#ffffff">O 投影</text>
    <rect x="856" y="194" width="82" height="44" rx="5" fill="#1e293b"/>
    <text x="897" y="212" text-anchor="middle" font-size="9.5" fill="#93c5fd">8 Groups</text>
    <text x="897" y="228" text-anchor="middle" font-size="9.5" fill="#93c5fd">rank=1024</text>
    <text x="897" y="260" text-anchor="middle" font-size="9.5" fill="#cbd5e1">→ d = 5,120</text>
    <text x="897" y="274" text-anchor="middle" font-size="9" fill="#94a3b8">送入 mHC Post</text>
  </svg>
  <div class="ds41-caption">关键辨析：①「复用 KV」是指 Reuse/Reindex 层对全局 Main KV 完全不做 K/V 投影，直接读前一个 Full 层缓存；② 全局 Top-512 与局部 128 SWA 沿序列维拼接（底层通过 Online Softmax 等价合并）做<strong>一次联合 Softmax</strong>，让远近景自动竞争权重；③ 局部 SWA 仍有 KV Cache，但 40 层固定 128 窗口总计仅约 5–6 MB 且不落盘 SSD。</div>
</div>
{% endraw %}

**全局 Main KV 与局部 SWA KV 如何混合？（Shared-KV 直接复用 + 联合 Softmax）**

两路 KV 的单条向量格式完全一致（均为 1 个 KV 头 × 512 维，其中前 448 维 Nope + 后 64 维 RoPE）。它们**既不需要再投影成独立的 K 和 V**，也**不是**「分别算两次 Attention 再相加」，而是直接沿序列维拼进同一个 KV 池 $C \in \mathbb{R}^{640 \times 512}$，做一次**原生 Shared-KV MQA-512 + 联合 Softmax**：

1. **统一 KV 池与访问上限（无需 K/V 升维投影）**：
   $$C = \text{Concat}\!\big(KV_{\text{global}}^{\text{Top-512}},\; KV_{\text{swa}}^{\text{128}}\big) \in \mathbb{R}^{640 \times 512}$$
   从 HBM 读出并反量化后，**直接拿这同一份 $C$ 既当 Key 又当 Value**（无 $W_{UK} / W_{UV}$ 升维矩阵）：
   * **当 Key 算分数**：$S = \frac{Q \cdot C^T}{\sqrt{512}} \in \mathbb{R}^{64 \times 640}$（其中 $Q \in \mathbb{R}^{64 \times 512}$），再拼上 1 个可学习的 **Attention Sink** 虚拟 logit 槽位，**一起做一次联合 Softmax** 得到权重 $P \in \mathbb{R}^{64 \times 640}$，让远景（Top-512）与近景（128 SWA）自由竞争总和为 1 的概率；
   * **当 Value 加权求和**：$O = P \cdot C \in \mathbb{R}^{64 \times 512}$。

   因此无论上下文长到 4K 还是 1M，单层主注意力每步最多只访问 **$(512 + 128) \times 512$** 个元素，且只需读一遍（不像标准 MHA/GQA 那样把 K 和 V 分别读两遍）。
2. **为什么必须配「逆 RoPE」与「分组低秩 O 投影」？**
   * **64d 逆 RoPE 修正**：$C$ 的后 64 维为了当 Key 已施加 RoPE；当它直接充当 Value 混入输出 $O$ 时，会让 $O$ 的后 64 维带上绝对位置旋转，因此输出后需按当前位置 $t$ 做一次**反向旋转（Inverse RoPE）**还原相对位置性质。
   * **分组低秩 O 投影（`o_groups=8, o_lora_rank=1024`）**：64 个头每头输出高达 512 维，拼接后达 $64 \times 512 = 32,768$ 维（是常规 128 维头的 4 倍），直接乘稠密 $W_O$ 代价过高，故分 8 组先压至 1024 维再映射回 $d = 5120$。
   * **与 DeepSeek-V3（MLA）的区别**：V3 存的 512d 潜向量理论上需经 $W_{UK}, W_{UV}$ 还原为 K 和 V（推理时靠矩阵吸收绕开）；V4 / V4.1-Flash 则彻底省掉 $W_{UK}, W_{UV}$，直接以原生 Shared-KV MQA-512 计算。
3. **GPU 算子实现（Online Softmax 零拷贝合并）**：
   实际在 TileLang / FlashMLA 算子中无需真的把两块显存拷贝拼接，而是分别扫描 512 条全局 KV 与 128 条局部 SWA KV，通过 **Online Softmax（LogSumExp 合并局部最大值与分母）** 数学等价地完成同一次联合 Softmax。

### 3.2 序列维度 2:1 无重叠压缩（Compressor）与 `ABCDE` 步进示例

在 Encoder 的 3 个 Full 层（`L2, L8, L14`），Compressor 沿序列长度方向把每 **2 个相邻 token 无重叠合并为 1 条全局 Main KV**（相比 V4 CSA 去掉了相邻块重叠采样和绝对位置编码 APE）：

1. **逐通道加权池化**：对相邻一对 token $(h_{2i},\; h_{2i+1}) \in \mathbb{R}^{5120}$，先经 `compressor.wkv`（`[512, 5120]`）投影出各自 512 维潜向量 $c_{2i}, c_{2i+1}$，再用 `compressor.wgate` 计算**逐通道（channel-wise）**归一化权重 $\alpha_{2i}, \alpha_{2i+1} \in \mathbb{R}^{512}$：
   $$\tilde{c}_i = \alpha_{2i} \odot c_{2i} + \alpha_{2i+1} \odot c_{2i+1} \in \mathbb{R}^{512}$$
2. **具体例子（Prefill 输入 `A B C D E`，再 Decode 生成 `F`）**：
   * **Prefill `A B C D E`（pos 0–4）**：Encoder Full 层将 `(A, B)` 合并为 `E₀`、`(C, D)` 合并为 `E₁` 存入全局 Main KV；末尾落单的 `E` 暂不压缩（挂起等待配对），由每层 128 窗口未压缩的 **局部 SWA** 兜底覆盖，严格保持因果性。Decoder `L20` 则采用 `ratio=1` 不压缩，直接从 $H_{20}$ 投影出 5 条 1:1 全局 KV `[KV(A)…KV(E)]`，保留逐 token 精准寻址能力。
   * **Decode 生成 `F`（pos 5）**：`F` 经过 Encoder 时与挂起的 `E` 凑齐一对，立刻合成 `E₂ = Pool(E, F)` 追加进 Encoder 全局 KV；随后 `L20` 将 $H_{20}(F)$ 投影为 `KV(F)` 追加进 Decoder 全局 KV。

### 3.3 Indexer Q/K 的产生、4 份 Main KV 归属与 890 B/tok 精确算账

* **Indexer Q 与 Indexer K 怎么产生？**
  * **Indexer Q**（仅 8 个索引层：`L2, L8, L14, L20, L24, L28, L32, L36`）：直接复用主注意力的 1280 维低秩 $q_{\text{lora}}$，经 `indexer.wq_b`（`1280 → 32 × 128`）+ RoPE 生成 32 头 `Indexer Q`，同时用 `indexer.weights_proj`（`5120 → 32`）从隐藏状态 $h_t$ 生成 32 个头权重 $w_t$。
  * **Indexer K**（仅 4 个 Full 层：`L2, L8, L14, L20`）：CSA2 取消了 V4 独立的压缩路径，直接把 512 维 Main KV 经 `indexer.wk`（`512 → 128`）+ `indexer.k_norm` + RoPE 投影为 1 头 128 维 `Indexer K`（FP4 缓存，68 B/条）。
  * **32 头广播点积打分（Q 32 头共享 K 1 头）**：对当前 1 个 Query token 的 $Q_{\text{idx}} \in \mathbb{R}^{32 \times 128}$ 与历史 $S$ 条全局记录的 $K_{\text{idx}} \in \mathbb{R}^{S \times 128}$：
    1. **广播矩阵乘**：将 1 份 $K_{\text{idx}}$ 共享给 32 个 Q 头做一次 GEMM，$\underbrace{Q_{\text{idx}}}_{[32,128]} \times \underbrace{K_{\text{idx}}^T}_{[128,S]} = A \in \mathbb{R}^{32 \times S}$；
    2. **ReLU 截断负分**：$R = \text{ReLU}(A)$，防止无关头的负分抵消高相关头的匹配信号；
    3. **32 头加权汇总**：$\underbrace{w_t^T}_{[1,32]} \times \underbrace{R}_{[32,S]} = I_t \in \mathbb{R}^{1 \times S}$，即 $I_{t, s} = \sum_{j=1}^{32} w_{t,j} \cdot \text{ReLU}\!\left(q_{t,j}^{\text{idx}} \cdot k_{s}^{\text{idx}}\right)$，最后在 $I_t$ 上取 **Top-512** 下标；
    4. **为何极快**：每条历史只读 1 个 128d K（FP4 仅 68 B）即可喂给 32 个 Q 头复用（高算术强度、吃满 Tensor Core），且用 ReLU 替代 Softmax 省去了昂贵的 `exp` 与全局归约。
* **全网 4 份全局 Main KV 的归属**：
  * `Main KV #1 / #2 / #3`（L2 / L8 / L14，2:1 压缩）**只在 Encoder 内部使用**（分别供 L2–7、L8–13、L14–19 共享；但 Decode 时新 token 仍需先跑完 Encoder 产出 $H_{20}(t)$，因此常驻 HBM）；
  * `Main KV #4`（L20 由 $H_{20}$ 投影，1:1 不压缩）供 **Decoder L20–39 全部 20 层共用**。
* **精确到 1 字节的 890 bytes/token 算账**：
  * 平均每 token 全局条目数：$3 \times 0.5\text{ (Encoder)} + 1 \times 1.0\text{ (Decoder)} = \mathbf{2.5\text{ 条/token}}$；
  * 单条 Main KV（512d，含 448 Nope + 64 RoPE，FP4 E2M1 + 每 16 通道 1B E4M3 scale）：$512 \times 0.5 + 512/16 = \mathbf{288\text{ B}}$；
  * 单条 Indexer K（128d，FP4 + scale）：**68 B**；
  * 合计：$(288 + 68) \times 2.5 = 356 \times 2.5 = \mathbf{890\text{ bytes/token}}$（一字节不差）。

{% raw %}
<div class="ds41-wrap">
  <div class="ds41-title">
    <strong>图 3b：CSA2 三种静态模式、Decoder 分层稀疏索引器与 FP4 KV 压缩</strong>
    <span class="ds41-badge">全局 KV = 890 bytes/token · 4K→1M Decode FLOPs 仅增 1/4</span>
  </div>

  <table class="ds41-mini-table">
    <thead>
      <tr>
        <th>CSA2 静态模式</th>
        <th>层数分布</th>
        <th>Main Q &amp; 局部 SWA(128)</th>
        <th>全局 Main KV &amp; Indexer K</th>
        <th>Top-512 稀疏索引选择</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong style="color:#065f46">Full 模式</strong></td>
        <td>4 层（L2, L8, L14, L20）</td>
        <td><span class="ds41-tag-calc">本层独立计算</span></td>
        <td><span class="ds41-tag-calc">本层计算并缓存 (FP4)</span></td>
        <td><span class="ds41-tag-calc">全量打分 + 构建候选池</span></td>
      </tr>
      <tr>
        <td><strong style="color:#92400e">Reindex 模式</strong></td>
        <td>4 层（L24, L28, L32, L36）</td>
        <td><span class="ds41-tag-calc">本层独立计算</span></td>
        <td><span class="ds41-tag-reuse">跨层复用 Full 层缓存</span></td>
        <td><span class="ds41-tag-calc">用自身 Q 在候选池内重选</span></td>
      </tr>
      <tr>
        <td><strong style="color:#075985">Reuse 模式</strong></td>
        <td>30 层（其余 CSA2 层）</td>
        <td><span class="ds41-tag-calc">本层独立计算</span></td>
        <td><span class="ds41-tag-reuse">跨层复用 Full 层缓存</span></td>
        <td><span class="ds41-tag-reuse">直接复用前层 Top-512</span></td>
      </tr>
    </tbody>
  </table>

  <svg class="ds41-svg" viewBox="0 0 960 275" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arr-csa-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"/>
      </marker>
      <marker id="arr-csa-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/>
      </marker>
      <marker id="arr-csa-s" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
      </marker>
    </defs>

    <!-- Left: Full Context 1M -->
    <rect x="16" y="20" width="215" height="235" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>
    <text x="123" y="44" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">Decoder 全局 Main KV</text>
    <text x="123" y="61" text-anchor="middle" font-size="10.5" fill="#64748b">最高 1,048,576 条目（ratio=1）</text>

    <!-- FP4 quantization box -->
    <rect x="30" y="76" width="187" height="58" rx="6" fill="#f1f5f9" stroke="#94a3b8"/>
    <text x="123" y="96" text-anchor="middle" font-size="11" font-weight="700" fill="#1e293b">FP4 E2M1 压缩存储</text>
    <text x="123" y="113" text-anchor="middle" font-size="9.5" fill="#475569">每 16 通道共享 1× E4M3 Scale</text>
    <text x="123" y="127" text-anchor="middle" font-size="9.5" fill="#0369a1">Indexer K 直接由 Main KV 投影</text>

    <!-- Visual blocks representation -->
    <text x="32" y="154" font-size="10" font-weight="600" fill="#475569">按 8 条目分块（Blocks of 8）：</text>
    <g transform="translate(30, 162)">
      <rect x="0" y="0" width="26" height="18" rx="3" fill="#d1fae5" stroke="#10b981"/>
      <rect x="32" y="0" width="26" height="18" rx="3" fill="#e2e8f0" stroke="#cbd5e1"/>
      <rect x="64" y="0" width="26" height="18" rx="3" fill="#d1fae5" stroke="#10b981"/>
      <rect x="96" y="0" width="26" height="18" rx="3" fill="#e2e8f0" stroke="#cbd5e1"/>
      <rect x="128" y="0" width="26" height="18" rx="3" fill="#e2e8f0" stroke="#cbd5e1"/>
      <rect x="160" y="0" width="26" height="18" rx="3" fill="#d1fae5" stroke="#10b981"/>
      <rect x="0" y="24" width="26" height="18" rx="3" fill="#e2e8f0" stroke="#cbd5e1"/>
      <rect x="32" y="24" width="26" height="18" rx="3" fill="#d1fae5" stroke="#10b981"/>
      <rect x="64" y="24" width="26" height="18" rx="3" fill="#e2e8f0" stroke="#cbd5e1"/>
      <rect x="96" y="24" width="26" height="18" rx="3" fill="#d1fae5" stroke="#10b981"/>
      <rect x="128" y="24" width="26" height="18" rx="3" fill="#e2e8f0" stroke="#cbd5e1"/>
      <rect x="160" y="24" width="26" height="18" rx="3" fill="#e2e8f0" stroke="#cbd5e1"/>
    </g>
    <text x="123" y="226" text-anchor="middle" font-size="9.5" fill="#059669">绿块 = 被 L20 选入候选池的高分块</text>
    <text x="123" y="242" text-anchor="middle" font-size="9.5" fill="#64748b">灰块 = 后续深层直接剪枝不打分</text>

    <!-- Arrow -> L20 Full Indexer -->
    <line x1="231" y1="138" x2="264" y2="138" stroke="#059669" stroke-width="2" marker-end="url(#arr-csa-g)"/>

    <!-- Middle: L20 Full Mode -->
    <rect x="266" y="20" width="215" height="235" rx="9" fill="#ecfdf5" stroke="#34d399" stroke-width="1.6"/>
    <text x="373" y="44" text-anchor="middle" font-size="12.5" font-weight="700" fill="#065f46">第 1 级：L20 (Full Indexer)</text>
    <text x="373" y="61" text-anchor="middle" font-size="10.5" fill="#047857">扫描全量上下文（最多 1M）</text>

    <rect x="282" y="78" width="183" height="58" rx="7" fill="#ffffff" stroke="#10b981"/>
    <text x="373" y="99" text-anchor="middle" font-size="11" font-weight="700" fill="#065f46">① 选出本层 Top-512</text>
    <text x="373" y="116" text-anchor="middle" font-size="9.5" fill="#047857">供 L20 及 Reuse 层 L21–L23</text>
    <text x="373" y="129" text-anchor="middle" font-size="9.5" fill="#047857">与各自 128 SWA 联合计算注意力</text>

    <rect x="282" y="150" width="183" height="88" rx="7" fill="#d1fae5" stroke="#059669" stroke-width="1.4"/>
    <text x="373" y="172" text-anchor="middle" font-size="11.5" font-weight="700" fill="#064e3b">② 构建 Candidate Pool</text>
    <text x="373" y="191" text-anchor="middle" font-size="10" fill="#065f46">以 8 条目为 1 Block 取最高分</text>
    <text x="373" y="208" text-anchor="middle" font-size="10.5" font-weight="700" fill="#047857">至多保留 2,048 Blocks</text>
    <text x="373" y="226" text-anchor="middle" font-size="11" font-weight="800" fill="#065f46">= 上限 16,384 个候选条目</text>

    <!-- Arrow -> Reindex -->
    <line x1="481" y1="194" x2="514" y2="194" stroke="#d97706" stroke-width="2" marker-end="url(#arr-csa-a)"/>

    <!-- Right-Mid: L24/28/32/36 Reindex -->
    <rect x="516" y="20" width="215" height="235" rx="9" fill="#fffbeb" stroke="#fbbf24" stroke-width="1.6"/>
    <text x="623" y="44" text-anchor="middle" font-size="12.5" font-weight="700" fill="#92400e">第 2 级：深层 Reindex</text>
    <text x="623" y="61" text-anchor="middle" font-size="10.5" fill="#b45309">L24 / L28 / L32 / L36（共 4 层）</text>

    <rect x="532" y="78" width="183" height="72" rx="7" fill="#ffffff" stroke="#f59e0b"/>
    <text x="623" y="99" text-anchor="middle" font-size="11" font-weight="700" fill="#92400e">受限域重打分（O(1) 复杂度）</text>
    <text x="623" y="117" text-anchor="middle" font-size="9.5" fill="#b45309">仅在 ≤16,384 候选池内打分</text>
    <text x="623" y="133" text-anchor="middle" font-size="9.5" fill="#b45309">打分成本与 1M 上下文长度无关</text>

    <rect x="532" y="164" width="183" height="74" rx="7" fill="#fef3c7" stroke="#d97706"/>
    <text x="623" y="185" text-anchor="middle" font-size="11" font-weight="700" fill="#78350f">产出各层专属 Top-512</text>
    <text x="623" y="203" text-anchor="middle" font-size="9.5" fill="#92400e">复用 L20 的 Main KV &amp; Indexer K</text>
    <text x="623" y="220" text-anchor="middle" font-size="9.5" fill="#92400e">并下发给紧邻的 3 层 Reuse 复用</text>

    <!-- Arrow -> Final Attention -->
    <line x1="731" y1="138" x2="762" y2="138" stroke="#475569" stroke-width="2" marker-end="url(#arr-csa-s)"/>

    <!-- Far Right: Final Sparse + Local Attention -->
    <rect x="764" y="20" width="180" height="235" rx="9" fill="#f0f9ff" stroke="#38bdf8" stroke-width="1.5"/>
    <text x="854" y="44" text-anchor="middle" font-size="12" font-weight="700" fill="#0369a1">最终注意力计算</text>
    <text x="854" y="61" text-anchor="middle" font-size="10" fill="#0284c7">每层 Query 仅看固定条目</text>

    <rect x="778" y="80" width="152" height="58" rx="6" fill="#ffffff" stroke="#0284c7"/>
    <text x="854" y="102" text-anchor="middle" font-size="11" font-weight="700" fill="#0c4a6e">Top-512 全局稀疏 KV</text>
    <text x="854" y="121" text-anchor="middle" font-size="9.5" fill="#0369a1">长程语义检索</text>

    <text x="854" y="156" text-anchor="middle" font-size="14" font-weight="800" fill="#0284c7">+</text>

    <rect x="778" y="168" width="152" height="58" rx="6" fill="#ffffff" stroke="#0d9488"/>
    <text x="854" y="190" text-anchor="middle" font-size="11" font-weight="700" fill="#115e59">128 局部 SWA KV</text>
    <text x="854" y="209" text-anchor="middle" font-size="9.5" fill="#0f766e">全分辨率近邻上下文</text>
  </svg>

  <div class="ds41-kpi-grid">
    <div class="ds41-kpi"><div class="val" style="color:#059669">890 B/tok</div><div class="lbl">V4.1-Flash 全局 HBM KV</div></div>
    <div class="ds41-kpi"><div class="val" style="color:#64748b">3,514 B/tok</div><div class="lbl">V4-Flash 全局 HBM KV</div></div>
    <div class="ds41-kpi"><div class="val" style="color:#2563eb">约 1/4</div><div class="lbl">相比 V4-Flash HBM 降幅</div></div>
    <div class="ds41-kpi"><div class="val" style="color:#9333ea">约 1/437</div><div class="lbl">相比 DeepSeek-V1 降幅</div></div>
  </div>
</div>
{% endraw %}

---

## 四、子模块 3：DeepSeekMoE 与模态感知负载均衡

全部 40 层的 FFN 均采用细粒度 **DeepSeekMoE**，不再保留早期的稠密 FFN 层。每层包含 **1 个常驻共享专家 + 384 个细粒度路由专家**，每次前向为每个 token 动态挑选 **6 个路由专家**，并针对图文混合序列引入**模态特定负载均衡（Modality-Specific Load Balancing）**。

{% raw %}
<div class="ds41-wrap">
  <div class="ds41-title">
    <strong>图 4：DeepSeekMoE 细粒度专家路由与模态特定负载均衡</strong>
    <span class="ds41-badge">1 Shared + 384 Routed · Top-6 激活</span>
  </div>
  <svg class="ds41-svg" viewBox="0 0 920 265" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arr-moe-o" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#ea580c"/>
      </marker>
      <marker id="arr-moe-s" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
      </marker>
    </defs>

    <!-- Input Token -->
    <rect x="20" y="96" width="142" height="72" rx="8" fill="#ffffff" stroke="#94a3b8" stroke-width="1.4"/>
    <text x="91" y="122" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">子层输入 h (d=5120)</text>
    <text x="91" y="140" text-anchor="middle" font-size="10" fill="#0d9488">视觉 Token</text>
    <text x="91" y="155" text-anchor="middle" font-size="10" fill="#2563eb">文本 Token</text>

    <!-- Split arrows -->
    <path d="M 162 118 L 200 118 L 200 56 L 238 56" fill="none" stroke="#475569" stroke-width="1.6" marker-end="url(#arr-moe-s)"/>
    <path d="M 162 146 L 200 146 L 200 184 L 238 184" fill="none" stroke="#ea580c" stroke-width="1.8" marker-end="url(#arr-moe-o)"/>

    <!-- Shared Expert Path (Top) -->
    <rect x="240" y="24" width="440" height="64" rx="8" fill="#f0f9ff" stroke="#38bdf8" stroke-width="1.5"/>
    <text x="460" y="51" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0369a1">1× Shared Expert（共享专家 · 恒定激活）</text>
    <text x="460" y="71" text-anchor="middle" font-size="10.5" fill="#0284c7">捕获跨领域通用知识，避免路由专家之间重复学习基础特征</text>

    <!-- Router + Modality-Specific LB -->
    <rect x="240" y="122" width="176" height="122" rx="8" fill="#fff7ed" stroke="#fb923c" stroke-width="1.5"/>
    <text x="328" y="146" text-anchor="middle" font-size="12" font-weight="700" fill="#9a3412">Router（门控路由）</text>
    <text x="328" y="166" text-anchor="middle" font-size="10.5" fill="#c2410c">计算 384 维亲和度分数</text>
    <text x="328" y="182" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ea580c">选取 Top-6 路由专家</text>
    <rect x="252" y="194" width="152" height="38" rx="5" fill="#ffedd5" stroke="#f97316"/>
    <text x="328" y="210" text-anchor="middle" font-size="9.5" font-weight="700" fill="#7c2d12">模态特定负载均衡</text>
    <text x="328" y="224" text-anchor="middle" font-size="9" fill="#9a3412">文本 / 图像独立均衡约束</text>

    <line x1="416" y1="184" x2="452" y2="184" stroke="#ea580c" stroke-width="1.8" marker-end="url(#arr-moe-o)"/>

    <!-- 384 Routed Experts Pool -->
    <rect x="454" y="112" width="226" height="132" rx="8" fill="#ffffff" stroke="#fdba74" stroke-width="1.5"/>
    <text x="567" y="133" text-anchor="middle" font-size="11.5" font-weight="700" fill="#9a3412">384 个细粒度 Routed Experts</text>

    <!-- Grid of expert boxes -->
    <g transform="translate(470, 144)">
      <rect x="0" y="0" width="34" height="22" rx="4" fill="#ea580c"/><text x="17" y="15" text-anchor="middle" font-size="9" font-weight="700" fill="#fff">E₁</text>
      <rect x="40" y="0" width="34" height="22" rx="4" fill="#f1f5f9" stroke="#cbd5e1"/><text x="57" y="15" text-anchor="middle" font-size="9" fill="#94a3b8">E₂</text>
      <rect x="80" y="0" width="34" height="22" rx="4" fill="#ea580c"/><text x="97" y="15" text-anchor="middle" font-size="9" font-weight="700" fill="#fff">E₃</text>
      <rect x="120" y="0" width="34" height="22" rx="4" fill="#f1f5f9" stroke="#cbd5e1"/><text x="137" y="15" text-anchor="middle" font-size="9" fill="#94a3b8">…</text>
      <rect x="160" y="0" width="34" height="22" rx="4" fill="#ea580c"/><text x="177" y="15" text-anchor="middle" font-size="9" font-weight="700" fill="#fff">E₉₈</text>

      <rect x="0" y="30" width="34" height="22" rx="4" fill="#f1f5f9" stroke="#cbd5e1"/><text x="17" y="45" text-anchor="middle" font-size="9" fill="#94a3b8">…</text>
      <rect x="40" y="30" width="34" height="22" rx="4" fill="#ea580c"/><text x="57" y="45" text-anchor="middle" font-size="9" font-weight="700" fill="#fff">E₁₄₂</text>
      <rect x="80" y="30" width="34" height="22" rx="4" fill="#f1f5f9" stroke="#cbd5e1"/><text x="97" y="45" text-anchor="middle" font-size="9" fill="#94a3b8">…</text>
      <rect x="120" y="30" width="34" height="22" rx="4" fill="#ea580c"/><text x="137" y="45" text-anchor="middle" font-size="9" font-weight="700" fill="#fff">E₂₇₁</text>
      <rect x="160" y="30" width="34" height="22" rx="4" fill="#ea580c"/><text x="177" y="45" text-anchor="middle" font-size="9" font-weight="700" fill="#fff">E₃₈₄</text>
    </g>
    <text x="567" y="218" text-anchor="middle" font-size="10" font-weight="600" fill="#ea580c">橙色 = 当前激活 Top-6（占比 1.56%）</text>
    <text x="567" y="234" text-anchor="middle" font-size="9.5" fill="#64748b">加权汇总：Σ gᵢ · FFNᵢ(h)</text>

    <!-- Combine to Output -->
    <path d="M 680 56 L 732 56 L 732 114" fill="none" stroke="#475569" stroke-width="1.6" marker-end="url(#arr-moe-s)"/>
    <path d="M 680 184 L 732 184 L 732 152" fill="none" stroke="#ea580c" stroke-width="1.8" marker-end="url(#arr-moe-o)"/>

    <circle cx="732" cy="133" r="18" fill="#ffffff" stroke="#0f172a" stroke-width="1.6"/>
    <text x="732" y="139" text-anchor="middle" font-size="18" font-weight="700" fill="#0f172a">+</text>

    <line x1="750" y1="133" x2="782" y2="133" stroke="#475569" stroke-width="1.8" marker-end="url(#arr-moe-s)"/>

    <rect x="784" y="96" width="118" height="72" rx="8" fill="#0f172a"/>
    <text x="843" y="126" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">MoE 输出</text>
    <text x="843" y="146" text-anchor="middle" font-size="10" fill="#cbd5e1">送入 mHC Post</text>
  </svg>
</div>
{% endraw %}

---

## 五、子模块 4：单遍流形约束超连接（Single-Pass mHC & Mega-mHC）

常规 Transformer 只有单条残差流；DeepSeek-V4 引入了 **mHC（Manifold-Constrained Hyper-Connections）**，用 **4 条并行残差流**（每条 5,120 维）加双随机矩阵流形约束来提升跨层信号表达力与稳定性。但原版 mHC 需要先读取 4 条残差流计算本层系数，再做汇聚与更新，导致显存读写次数多（4 个独立 kernel）。

**V4.1-Flash 的 Single-Pass mHC** 通过**将 `Pre-mix` 权重前移一个子层计算**，消除了这一串行依赖，使部署端能够通过单一融合算子 **Mega-mHC** 在一次显存遍历中完成全部残差流操作，**激活显存流量直接减半**。

{% raw %}
<div class="ds41-wrap">
  <div class="ds41-title">
    <strong>图 5：Single-Pass mHC 四路残差流混合与权重前移机制（Mega-mHC）</strong>
    <span class="ds41-badge">4 并行残差流 · 20 步 Sinkhorn 双随机约束 · 显存流量减半</span>
  </div>
  <svg class="ds41-svg" viewBox="0 0 940 310" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arr-mhc-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#e11d48"/>
      </marker>
      <marker id="arr-mhc-s" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
      </marker>
      <marker id="arr-mhc-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/>
      </marker>
    </defs>

    <!-- 4 Residual Streams Input -->
    <rect x="16" y="34" width="128" height="236" rx="8" fill="#fff1f2" stroke="#fda4af" stroke-width="1.5"/>
    <text x="80" y="56" text-anchor="middle" font-size="11.5" font-weight="700" fill="#be123c">4 条并行残差流</text>
    <text x="80" y="72" text-anchor="middle" font-size="9.5" fill="#9f1239">每条 d = 5,120</text>
    <rect x="30" y="88" width="100" height="32" rx="5" fill="#ffe4e6" stroke="#fb7185"/><text x="80" y="108" text-anchor="middle" font-size="10.5" font-weight="600" fill="#881337">Stream 0</text>
    <rect x="30" y="130" width="100" height="32" rx="5" fill="#ffe4e6" stroke="#fb7185"/><text x="80" y="150" text-anchor="middle" font-size="10.5" font-weight="600" fill="#881337">Stream 1</text>
    <rect x="30" y="172" width="100" height="32" rx="5" fill="#ffe4e6" stroke="#fb7185"/><text x="80" y="192" text-anchor="middle" font-size="10.5" font-weight="600" fill="#881337">Stream 2</text>
    <rect x="30" y="214" width="100" height="32" rx="5" fill="#ffe4e6" stroke="#fb7185"/><text x="80" y="234" text-anchor="middle" font-size="10.5" font-weight="600" fill="#881337">Stream 3</text>

    <!-- Mega-mHC Fused Kernel Highlight Box -->
    <rect x="174" y="18" width="582" height="274" rx="12" fill="#ffffff" stroke="#e11d48" stroke-width="1.8" stroke-dasharray="6 4"/>
    <rect x="190" y="8" width="280" height="22" rx="11" fill="#e11d48"/>
    <text x="330" y="23" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff">Mega-mHC 单遍融合算子（1 次显存遍历）</text>

    <!-- Upper Branch: Pre-mix (from prev sublayer) -> Sublayer -> Post-mix -->
    <rect x="196" y="48" width="144" height="66" rx="7" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.4"/>
    <text x="268" y="70" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1d4ed8">Pre-mix (4 → 1)</text>
    <text x="268" y="87" text-anchor="middle" font-size="9.5" fill="#1e40af">直接使用上一子层</text>
    <text x="268" y="102" text-anchor="middle" font-size="9.5" font-weight="700" fill="#2563eb">提前算好的权重！</text>

    <line x1="144" y1="104" x2="194" y2="81" stroke="#2563eb" stroke-width="1.6" marker-end="url(#arr-mhc-b)"/>
    <line x1="340" y1="81" x2="374" y2="81" stroke="#475569" stroke-width="1.6" marker-end="url(#arr-mhc-s)"/>

    <rect x="376" y="48" width="166" height="66" rx="7" fill="#f8fafc" stroke="#475569" stroke-width="1.5"/>
    <text x="459" y="71" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">RMSNorm + Sublayer</text>
    <text x="459" y="90" text-anchor="middle" font-size="10" fill="#475569">CSA2 Attention 或 MoE</text>
    <text x="459" y="104" text-anchor="middle" font-size="9.5" fill="#64748b">单流计算 (d=5120)</text>

    <line x1="542" y1="81" x2="574" y2="81" stroke="#475569" stroke-width="1.6" marker-end="url(#arr-mhc-s)"/>

    <rect x="576" y="48" width="158" height="66" rx="7" fill="#fff1f2" stroke="#f43f5e" stroke-width="1.4"/>
    <text x="655" y="70" text-anchor="middle" font-size="11.5" font-weight="700" fill="#be123c">Post-mix (1 → 4)</text>
    <text x="655" y="88" text-anchor="middle" font-size="9.5" fill="#9f1239">非负有界缩放系数</text>
    <text x="655" y="103" text-anchor="middle" font-size="9.5" fill="#9f1239">写回 4 条并行流</text>

    <!-- Middle Branch: Res-mix (4x4 Sinkhorn) -->
    <rect x="342" y="140" width="240" height="58" rx="7" fill="#ffe4e6" stroke="#e11d48" stroke-width="1.4"/>
    <text x="462" y="162" text-anchor="middle" font-size="11.5" font-weight="700" fill="#881337">Res-mix (4 × 4 双随机混合矩阵)</text>
    <text x="462" y="180" text-anchor="middle" font-size="9.5" fill="#9f1239">20 步 Sinkhorn–Knopp 迭代 · 行列和恒为 1</text>

    <line x1="144" y1="168" x2="340" y2="168" stroke="#e11d48" stroke-width="1.8" marker-end="url(#arr-mhc-r)"/>

    <!-- Lower Branch: Coefficient Predictor for current Res/Post + NEXT Pre -->
    <rect x="196" y="218" width="538" height="56" rx="7" fill="#fefce8" stroke="#eab308" stroke-width="1.4"/>
    <text x="465" y="241" text-anchor="middle" font-size="11.5" font-weight="700" fill="#854d0e">动态系数预测头（基于当前输入一次性并行生成三组系数）</text>
    <text x="465" y="260" text-anchor="middle" font-size="10" fill="#a16207">① 本层 Res-mix (4×4)　　② 本层 Post-mix (1→4)　　③ 下一子层的 Pre-mix (4→1)（传递给下一层）</text>

    <path d="M 144 230 L 194 244" fill="none" stroke="#ca8a04" stroke-width="1.5" marker-end="url(#arr-mhc-s)"/>

    <!-- Sum node & Output Streams -->
    <circle cx="716" cy="168" r="16" fill="#ffffff" stroke="#e11d48" stroke-width="1.6"/>
    <text x="716" y="174" text-anchor="middle" font-size="17" font-weight="700" fill="#e11d48">+</text>

    <line x1="582" y1="168" x2="698" y2="168" stroke="#e11d48" stroke-width="1.8" marker-end="url(#arr-mhc-r)"/>
    <path d="M 655 114 L 655 130 L 716 130 L 716 150" fill="none" stroke="#e11d48" stroke-width="1.6" marker-end="url(#arr-mhc-r)"/>

    <line x1="732" y1="168" x2="788" y2="168" stroke="#e11d48" stroke-width="2" marker-end="url(#arr-mhc-r)"/>

    <!-- Output 4 Streams -->
    <rect x="790" y="34" width="134" height="236" rx="8" fill="#fff1f2" stroke="#fda4af" stroke-width="1.5"/>
    <text x="857" y="56" text-anchor="middle" font-size="11.5" font-weight="700" fill="#be123c">更新后 4 条残差流</text>
    <text x="857" y="72" text-anchor="middle" font-size="9.5" fill="#9f1239">+ 下一层 Pre-mix</text>
    <rect x="804" y="92" width="106" height="28" rx="5" fill="#ffe4e6" stroke="#fb7185"/><text x="857" y="110" text-anchor="middle" font-size="10" font-weight="600" fill="#881337">Stream 0'</text>
    <rect x="804" y="128" width="106" height="28" rx="5" fill="#ffe4e6" stroke="#fb7185"/><text x="857" y="146" text-anchor="middle" font-size="10" font-weight="600" fill="#881337">Stream 1'</text>
    <rect x="804" y="164" width="106" height="28" rx="5" fill="#ffe4e6" stroke="#fb7185"/><text x="857" y="182" text-anchor="middle" font-size="10" font-weight="600" fill="#881337">Stream 2'</text>
    <rect x="804" y="200" width="106" height="28" rx="5" fill="#ffe4e6" stroke="#fb7185"/><text x="857" y="218" text-anchor="middle" font-size="10" font-weight="600" fill="#881337">Stream 3'</text>
    <rect x="804" y="236" width="106" height="24" rx="5" fill="#dbeafe" stroke="#60a5fa"/><text x="857" y="252" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1d4ed8">Next Pre-mix</text>
  </svg>
</div>
{% endraw %}

### 5.1 三组动态系数 $(A_l, B_l, C_l) = \mathcal{H}(X_l)$

mHC 将单路残差流扩宽为 **4 条并行残差流** $X_l \in \mathbb{R}^{4 \times 5120}$，而中间的 Attention / MoE 子层 $\mathcal{F}_l$ 仍是单流（输入输出各 1 条 5,120 维）。因此每个子层前后需要由极轻量的预测头 $\mathcal{H}(X_l)$ 根据当前 token 的 4 条残差流实时算出 **3 组动态门控系数**（共仅 **24 个标量**）：

| 系数 | 形状（标量数） | 数值约束（防深层发散） | 作用 |
| :--- | :--- | :--- | :--- |
| **$A_l$（Pre-mix）** | `1×4`（4 个数） | `sigmoid + eps`（非负有界） | 将 4 条车道加权汇成 1 条，送进本层 Attention / MoE |
| **$B_l$（Res-mix）** | `4×4`（16 个数） | `softmax` + **20 步 Sinkhorn 迭代** → **双随机矩阵**（行列和均为 1） | 4 条主车道之间能量守恒地互相“变道混流” |
| **$C_l$（Post-mix）** | `4×1`（4 个数） | `2 * sigmoid`（非负、范围 $(0, 2)$） | 将子层吐出的 1 条结果按比例写回 4 条残差流 |

> **常见误区澄清：4 条残差流 ≠ Attention / MoE 要算 4 次！**
> 进子层前，`Pre-mix` 已把 4 条 5,120 维向量加权合为 **1 条**，因此最耗算力的 **Attention 和 MoE 每层全程依然只算 1 次**，输出的 `y` 也只有 **1 条**。变成 4 份的仅仅是残差状态本身的标量加权混合（新增 FLOPs 不足 1%，真正增加的是**残差显存读写带宽**，这也正是 Single-Pass mHC + Mega-mHC 要把显存遍历压成 1 遍的原因）：

```text
mHC（4 条残差流 S₀, S₁, S₂, S₃，每条 5,120 维）：
  1. 进子层前（4→1 合并成 1 条）：in = a₀·S₀ + a₁·S₁ + a₂·S₂ + a₃·S₃
  2. Attention / MoE（只算 1 次！）：拿这 1 条 in 算完得到 1 条 y
  3. 残差更新（更新这 4 条，每条都是简单标量加权）：
       S₀' = b₀₀·S₀ + b₀₁·S₁ + b₀₂·S₂ + b₀₃·S₃ + c₀·y
       S₁' = b₁₀·S₀ + b₁₁·S₁ + b₁₂·S₂ + b₁₃·S₃ + c₁·y
       S₂' = b₂₀·S₀ + b₂₁·S₁ + b₂₂·S₂ + b₂₃·S₃ + c₂·y
       S₃' = b₃₀·S₀ + b₃₁·S₁ + b₃₂·S₂ + b₃₃·S₃ + c₃·y
```

### 5.2 为什么只把 $A$ 错位一层？（原版死锁 vs Single-Pass 破局）

对比原版 mHC 与 Single-Pass mHC 的数学公式（**注意：数学上只有 $A$ 错位了一层，$B_l$ 和 $C_l$ 始终是本层算、本层用**）：

$$\text{原版 mHC：}\quad X_{l+1} = B_l X_l + C_l \,\mathcal{F}_l(\mathbf{A_l} X_l), \qquad (A_l, B_l, C_l) = \mathcal{H}(X_l)$$
$$\text{Single-Pass mHC：}\quad X_{l+1} = B_l X_l + C_l \,\mathcal{F}_l(\mathbf{A_{l-1}} X_l), \qquad (A_l, B_l, C_l) = \mathcal{H}(X_l)$$

* **原版为什么被迫读两遍显存？** 要算出 $A_l = \mathcal{H}(X_l)$，GPU 必须先把 $X_l \in \mathbb{R}^{4 \times 5120}$ 从 HBM **完整扫完第 1 遍**做 RMSNorm 和归约；在扫完之前 $A_l$ 还没出来，因此没法顺手算 $A_l X_l$，只能等 $A_l$ 出来后再把 $X_l$ **重读第 2 遍**（就算极限融合，访存量也要 $(3n+2)d = 14d$；未融合的原版 4-kernel 实现开销更大）。
* **为什么只需要把 $A$ 错位，而 $B, C$ 不用？** 因为 $B_l, C_l$ 要等本层 Attention / MoE 跑完才用得上，时间上本来就来得及；只有 $A$ 是在跑子层**之前**立刻就要用的。把 $A_l$ 换成上一层已经算好的 $A_{l-1}$，死锁瞬间解开！

### 5.3 Mega-mHC 融合算子的单遍接力流程

工程上，**Mega-mHC** 把「上一层的收尾残差更新（用 $B_{l-1}, C_{l-1}$）」与「本层的开头输入汇聚（用 $A_{l-1}$）+ 预测本层系数 $(A_l, B_l, C_l)$」合并进同一个单遍融合 kernel，按隐藏维度分块（Tile）流式扫描，**一次显存遍历同时干完 3 件事**，将激活显存访存量压至理论下界 $(2n+2)d = 10d$（相比原版 4-kernel 实现流量减半）：

```text
【第 l 层的 Mega-mHC（只扫一遍显存，同时干 3 件事）】
  ① 写回本层残差流：    X_l = B_{l-1}·X_{l-1} + C_{l-1}·y_{l-1}   （上一层的收尾）
  ② 趁 X_l 还在寄存器： in_l = A_{l-1}·X_l                          （用上一层的 A，立刻算本层输入）
  ③ 趁 X_l 还在寄存器： 累加投影与 RMS → 扫完即得本层的 (A_l, B_l, C_l) = H(X_l)
                                          │
                                          ▼
【本层子层计算】  y_l = F_l(in_l)  （Attention 或 MoE）
                                          │
                                          ▼
【第 l+1 层的 Mega-mHC】用本层 B_l, C_l 写回 X_{l+1}，用本层 A_l 算下一层输入 in_{l+1} ……
```

> **首尾边界**：第 0 层起步时将输入 Embedding 复制为 4 条相同残差流；最后一层（L39 MoE）跑完后，正好用最后一次产出的 `Pre-mix` 权重将 4 条残差流 4→1 归约为 1 条，送入 Final RMSNorm + LM Head。

---

## 六、子模块 5：Engram 条件记忆模块（196B 稀疏查表记忆）

Engram 将“静态高频模式记忆（实体名、固定搭配、常见代码片段）”从 MoE 计算参数中剥离出来，变成与 MoE 正交的**条件记忆轴**。V4.1-Flash 在 **第 1 层与第 14 层** 各部署一个 98B 的 Engram 模块（共 **196B**），每个模块支持 `{2, 3, 4}` 三阶 Suffix N-gram，每阶 8 个独立哈希头（总嵌入维度 2,048/阶）。相比原版 Engram 论文，V4.1-Flash **去掉了短因果卷积**以简化推理栈，并改用**动量更新 + Sinkhorn 均衡**优化嵌入表。

{% raw %}
<div class="ds41-wrap">
  <div class="ds41-title">
    <strong>图 6：Engram 条件记忆寻址、多头哈希查表与上下文门控融合</strong>
    <span class="ds41-badge">196B 参数（L1 + L14 各 98B）· O(1) 查表 · 支持 Host 内存预取</span>
  </div>
  <svg class="ds41-svg" viewBox="0 0 940 280" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arr-eng-p" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#9333ea"/>
      </marker>
      <marker id="arr-eng-s" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
      </marker>
    </defs>

    <!-- Step 1: Tokenizer Compression -->
    <rect x="16" y="72" width="140" height="128" rx="8" fill="#ffffff" stroke="#c084fc" stroke-width="1.4"/>
    <text x="86" y="96" text-anchor="middle" font-size="11.5" font-weight="700" fill="#6b21a8">① 词表规范化压缩</text>
    <text x="86" y="114" text-anchor="middle" font-size="10" fill="#7e22ce">x'ₜ = P(xₜ)</text>
    <rect x="28" y="126" width="116" height="58" rx="5" fill="#faf5ff" stroke="#e9d5ff"/>
    <text x="86" y="144" text-anchor="middle" font-size="9.5" fill="#581c87">NFKC / 大小写折叠</text>
    <text x="86" y="160" text-anchor="middle" font-size="9.5" fill="#581c87">合并表面等价词元</text>
    <text x="86" y="175" text-anchor="middle" font-size="9.5" fill="#9333ea">构造因果 Suffix N-gram</text>

    <!-- Arrows to 2/3/4-gram -->
    <path d="M 156 106 L 196 58" fill="none" stroke="#9333ea" stroke-width="1.5" marker-end="url(#arr-eng-p)"/>
    <line x1="156" y1="136" x2="196" y2="136" stroke="#9333ea" stroke-width="1.5" marker-end="url(#arr-eng-p)"/>
    <path d="M 156 166 L 196 214" fill="none" stroke="#9333ea" stroke-width="1.5" marker-end="url(#arr-eng-p)"/>

    <!-- Step 2: Multi-Head Hashing & Host Prefetch -->
    <rect x="198" y="20" width="246" height="232" rx="9" fill="#faf5ff" stroke="#a855f7" stroke-width="1.5"/>
    <text x="321" y="42" text-anchor="middle" font-size="12" font-weight="700" fill="#6b21a8">② 多头确定性哈希查表（Host 可预取）</text>

    <rect x="212" y="54" width="218" height="48" rx="6" fill="#ffffff" stroke="#c084fc"/>
    <text x="224" y="73" font-size="11" font-weight="700" fill="#7e22ce">2-gram: (x'ₜ₋₁, x'ₜ)</text>
    <text x="224" y="91" font-size="9.5" fill="#64748b">8× Hash Heads → 查表拼接 2,048 维</text>

    <rect x="212" y="112" width="218" height="48" rx="6" fill="#ffffff" stroke="#c084fc"/>
    <text x="224" y="131" font-size="11" font-weight="700" fill="#7e22ce">3-gram: (x'ₜ₋₂, x'ₜ₋₁, x'ₜ)</text>
    <text x="224" y="149" font-size="9.5" fill="#64748b">8× Hash Heads → 查表拼接 2,048 维</text>

    <rect x="212" y="170" width="218" height="48" rx="6" fill="#ffffff" stroke="#c084fc"/>
    <text x="224" y="189" font-size="11" font-weight="700" fill="#7e22ce">4-gram: (x'ₜ₋₃ … x'ₜ)</text>
    <text x="224" y="207" font-size="9.5" fill="#64748b">8× Hash Heads → 查表拼接 2,048 维</text>

    <text x="321" y="240" text-anchor="middle" font-size="9.5" font-weight="600" fill="#9333ea">训练优化：动量更新 + Sinkhorn 均衡</text>

    <!-- Arrow -> Concat & Proj -->
    <line x1="444" y1="136" x2="480" y2="136" stroke="#9333ea" stroke-width="1.8" marker-end="url(#arr-eng-p)"/>

    <!-- Step 3: Concat + Context-Aware Gating -->
    <rect x="482" y="40" width="232" height="192" rx="9" fill="#ffffff" stroke="#9333ea" stroke-width="1.5"/>
    <text x="598" y="64" text-anchor="middle" font-size="12" font-weight="700" fill="#6b21a8">③ 上下文感知门控（Context Gate）</text>

    <rect x="498" y="78" width="200" height="36" rx="6" fill="#f3e8ff" stroke="#c084fc"/>
    <text x="598" y="100" text-anchor="middle" font-size="10.5" font-weight="600" fill="#581c87">Concat 静态记忆 eₜ ∈ R⁶¹⁴⁴</text>

    <rect x="498" y="128" width="200" height="52" rx="6" fill="#eff6ff" stroke="#60a5fa"/>
    <text x="598" y="149" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1d4ed8">当前层 Hidden State hₜ 门控</text>
    <text x="598" y="167" text-anchor="middle" font-size="9.5" fill="#1e40af">消除多义词与哈希碰撞噪声</text>

    <rect x="498" y="190" width="200" height="28" rx="5" fill="#fef2f2" stroke="#fca5a5"/>
    <text x="598" y="208" text-anchor="middle" font-size="9.5" font-weight="600" fill="#991b1b">V4.1 简化：已移除原版短因果卷积</text>

    <!-- Arrow -> Inject into mHC -->
    <line x1="714" y1="136" x2="752" y2="136" stroke="#9333ea" stroke-width="2" marker-end="url(#arr-eng-p)"/>

    <!-- Step 4: Multi-Branch Injection -->
    <rect x="754" y="64" width="170" height="144" rx="9" fill="#7e22ce"/>
    <text x="839" y="96" text-anchor="middle" font-size="12.5" font-weight="700" fill="#ffffff">多分支残差注入</text>
    <text x="839" y="120" text-anchor="middle" font-size="10.5" fill="#f3e8ff">分别投影并融合至</text>
    <text x="839" y="138" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff">L1 &amp; L14 残差流</text>
    <rect x="770" y="156" width="138" height="36" rx="5" fill="#9333ea"/>
    <text x="839" y="178" text-anchor="middle" font-size="10" fill="#ffffff">零额外 Attention 开销</text>
  </svg>
</div>
{% endraw %}

### 6.1 196B 参数是怎么算出来的？（子表 ≠ N-gram，而是可训练 `nn.Embedding` 字典）

先理清三个容易混淆的概念：
* **N-gram**：是要查的词组（查询词），例如 2-gram `(18420, 29711)`；
* **哈希头（Hash Head）**：即「**1 个独立的哈希函数 + 它专属的 1 张独立子表**」；
* **子表（Sub-table）**：本质上就是一个可训练的 **`nn.Embedding(M, 256)` 权重矩阵**（约 1,600 万行 × 256 列），根据哈希算出的行号取出对应的 256 维向量。

在 DeepSeek-V4.1-Flash 官方 `config.json` 中，Engram 挂载于 **L1 和 L14** 两层，每层包含 3 阶（`{2, 3, 4}`-gram）× 每阶 8 头 = **24 张独立子表**（工程上首尾拼成 1 张连续大表、用偏移量寻址）：
* **L1 Engram 大表**：`384,006,168 行 × 256 列` $\approx$ **98.3B 参数**；
* **L14 Engram 大表**：`384,016,682 行 × 256 列` $\approx$ **98.3B 参数**；
* **两层合计**：$98.3\text{B} + 98.3\text{B} \approx \mathbf{196.6\text{B}}$（配套投影矩阵 $W_K, W_V$ 仅约 0.03B，几乎是零头），FP8 存储约占 **196 GB**。

### 6.2 乘法–异或哈希 + 质数取模 + 全部拼接（24 路并行）

1. **词表压缩与因果 N-gram**：先将 129,280 原始词表经 NFKC/大小写折叠映射到 `99,092` 个规范 ID（$x'_t = \mathcal{P}(x_t)$），构造以当前位置结尾的 2/3/4-gram（序列最开头不足 $n$ 个词时，左侧补 `engram_pad_token_id = 2`）。
2. **乘法–异或哈希与质数取模**：每一阶 $n \in \{2, 3, 4\}$ 的第 $k \in \{1 \dots 8\}$ 个哈希头，用预先固定好的 64 位随机大奇数乘子 $c_{n,k,i}$ 与该子表专属的质数行数 $M_{n,k}$（约 1,600 万）计算行号：
   $$z_{t,n,k} = \left( \bigoplus_{i=0}^{n-1} \big(x'_{t-i} \times c_{n,k,i}\big) \right) \bmod M_{n,k}$$
   * **不同槽位乘不同大奇数**：既能严格区分词序（避免 `a ^ b == b ^ a`），又因奇数在 64 位整数环上是双射而不丢信息；
   * **24 个互不相同的质数表长**：避免合数/2 的幂取模导致的周期聚集，且跨头彻底去相关（这也是 L1/L14 总行数呈现零头的原因），就算两短语在某张子表撞车，在其余 7 张子表同时撞车的概率几乎为零。
3. **每阶都做，最后全部「拼接（Concat）」而非相加**：
   ```text
   2-gram (x'_{t-1}, x'_t)           → 8 个哈希函数查 8 张子表 → 拼接 2,048 维 ──┐
   3-gram (x'_{t-2}, x'_{t-1}, x'_t) → 8 个哈希函数查 8 张子表 → 拼接 2,048 维 ──┼──► 拼接 eₜ ∈ R⁶¹⁴⁴
   4-gram (x'_{t-3} … x'_t)          → 8 个哈希函数查 8 张子表 → 拼接 2,048 维 ──┘
   ```
   拼接保留了每一阶、每一个哈希头的独立子空间，避免哈希碰撞噪声与其他阶的特征混叠，再统一交由 $W_K, W_V \in \mathbb{R}^{5120 \times 6144}$ 自主学习组合与过滤。

### 6.3 怎么异步读取？（确定性寻址 + Host 内存 Offload + 双流预取）

196 GB 的 Engram 大表无需常驻昂贵的 GPU HBM，因为 Engram 具备 **确定性寻址（Deterministic Addressing）**——所有行号只依赖最原始的输入 Token ID，**在网络还没开始跑第 0 层之前，L1 和 L14 要查的全部 48 个行号就已 100% 确定**！

```text
GPU 计算流 (Compute Stream):
  [ L0 (SWA+MoE) ] ──► [ L1 + 融合 Engram #1 ] ──► [ L2 ~ L13 (12 层计算) ] ──► [ L14 + 融合 Engram #2 ]

异步预取流 (Prefetch / DMA Stream):
  ├─ t=0 立刻用 Token ID 算出 L1 & L14 全部 48 个行号
  ├─ [ CPU Gather + PCIe H2D 预取 L1 所需行 ] ──► 就位！
  └───────────────────── [ CPU Gather + PCIe H2D 预取 L14 所需行（藏在 L2~L13 后面）] ──► 早就位！
```

* **带宽账**：每 token 在单层仅需搬运 `24 行 × 256 维 × 1 字节 (FP8) = 6 KB`；即便 Decode Batch = 128，一次仅传 **768 KB**，在 PCIe Gen5（64 GB/s）上只需约 **12 微秒**，完全隐藏在 L0 或 L2–L13 的计算时间后面；再配合 Zipf 热点 HBM 缓存，PCIe 流量还可进一步大幅降低。

### 6.4 上下文感知门控（Context-Aware Gating）与 V4.1-Flash 的两项改动

拿到静态记忆 $e_t \in \mathbb{R}^{6144}$ 后，投影出 $k_t = W_K e_t$ 和 $v_t = W_V e_t$，由当前层动态隐藏状态 $h_t$ 做归一化点积门控（多分支分别注入 4 条 mHC 残差流），自动滤除多义词错配与哈希碰撞噪声：

$$\alpha_t = \sigma\!\left(\frac{\operatorname{RMSNorm}(h_t)^\top \operatorname{RMSNorm}(k_t)}{\sqrt{d}}\right) \in (0, 1), \qquad \tilde{v}_t = \alpha_t \cdot v_t$$

相比原版 Engram 论文，V4.1-Flash 做了两项工程精简：① **移除了原版短因果卷积（Conv1D）**，门控后直接残差注入，大幅降低推理引擎复杂度；② 训练时采用**动量更新 + Sinkhorn 均衡**优化嵌入表，部署以 **FP8** 存储。

---

## 七、子模块 6：原生多模态视觉前端（DeepSeek-ViT + Pixel-Unshuffle + MLP）

V4.1-Flash 的视觉塔 **DeepSeek-ViT** 完全从零训练，在架构上向现代 LLM 对齐（**Linear Patch Embedding + 2D-RoPE + RMSNorm + SwiGLU**），使其能够直接用 **Muon 优化器**与语言主干端到端联合训练，并原生支持任意长宽比的高分辨率图像。

{% raw %}
<div class="ds41-wrap">
  <div class="ds41-title">
    <strong>图 7：DeepSeek-ViT 视觉编码、3×3 Pixel-Unshuffle 压缩与图文早期融合</strong>
    <span class="ds41-badge">从零训练 · 2D-RoPE · 9× 视觉 Token 压缩 · 最高约 1344×1344</span>
  </div>
  <svg class="ds41-svg" viewBox="0 0 940 220" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arr-vit-t" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#0d9488"/>
      </marker>
    </defs>

    <!-- 1. Raw Image -->
    <rect x="16" y="42" width="124" height="134" rx="8" fill="#ffffff" stroke="#5eead4" stroke-width="1.5"/>
    <text x="78" y="66" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f766e">任意分辨率图像</text>
    <rect x="34" y="78" width="88" height="58" rx="5" fill="#ccfbf1" stroke="#14b8a6"/>
    <line x1="63" y1="78" x2="63" y2="136" stroke="#5eead4" stroke-width="1"/>
    <line x1="93" y1="78" x2="93" y2="136" stroke="#5eead4" stroke-width="1"/>
    <line x1="34" y1="97" x2="122" y2="97" stroke="#5eead4" stroke-width="1"/>
    <line x1="34" y1="116" x2="122" y2="116" stroke="#5eead4" stroke-width="1"/>
    <text x="78" y="158" text-anchor="middle" font-size="9.5" fill="#115e59">最高约 1344×1344</text>

    <line x1="140" y1="109" x2="164" y2="109" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-vit-t)"/>

    <!-- 2. Linear Patch Embedding -->
    <rect x="166" y="42" width="144" height="134" rx="8" fill="#f0fdfa" stroke="#14b8a6" stroke-width="1.5"/>
    <text x="238" y="68" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f766e">Linear Patch Embed</text>
    <rect x="178" y="82" width="120" height="44" rx="5" fill="#ffffff" stroke="#5eead4"/>
    <text x="238" y="100" text-anchor="middle" font-size="10" font-weight="600" fill="#115e59">线性投影替代卷积</text>
    <text x="238" y="116" text-anchor="middle" font-size="9.5" fill="#0d9488">原生兼容 Muon 优化器</text>
    <text x="238" y="152" text-anchor="middle" font-size="9.5" fill="#64748b">切分为空间 Patch 序列</text>

    <line x1="310" y1="109" x2="334" y2="109" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-vit-t)"/>

    <!-- 3. DeepSeek-ViT -->
    <rect x="336" y="28" width="182" height="162" rx="9" fill="#ccfbf1" stroke="#0d9488" stroke-width="1.6"/>
    <text x="427" y="54" text-anchor="middle" font-size="12.5" font-weight="700" fill="#115e59">DeepSeek-ViT 编码器</text>
    <text x="427" y="72" text-anchor="middle" font-size="10" fill="#0f766e">与 LLM 同构设计</text>
    <rect x="352" y="84" width="150" height="26" rx="5" fill="#ffffff" stroke="#2dd4bf"/>
    <text x="427" y="101" text-anchor="middle" font-size="10" font-weight="700" fill="#0f766e">2D-RoPE 空间位置编码</text>
    <rect x="352" y="116" width="150" height="26" rx="5" fill="#ffffff" stroke="#2dd4bf"/>
    <text x="427" y="133" text-anchor="middle" font-size="10" font-weight="600" fill="#115e59">RMSNorm + SwiGLU</text>
    <text x="427" y="172" text-anchor="middle" font-size="9.5" fill="#115e59">输出二维空间特征网格</text>

    <line x1="518" y1="109" x2="542" y2="109" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-vit-t)"/>

    <!-- 4. 3x3 Pixel-Unshuffle -->
    <rect x="544" y="42" width="160" height="134" rx="8" fill="#ffffff" stroke="#0d9488" stroke-width="1.5"/>
    <text x="624" y="66" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f766e">3×3 Pixel-Unshuffle</text>
    <text x="624" y="84" text-anchor="middle" font-size="10" font-weight="700" fill="#059669">Token 数量压缩 9 倍</text>
    <rect x="560" y="96" width="128" height="64" rx="5" fill="#f0fdfa" stroke="#99f6e4"/>
    <text x="624" y="116" text-anchor="middle" font-size="9.5" fill="#115e59">将 3×3 空间邻域</text>
    <text x="624" y="132" text-anchor="middle" font-size="9.5" fill="#115e59">重排拼入通道维（9C）</text>
    <text x="624" y="148" text-anchor="middle" font-size="9.5" fill="#0d9488">大幅降低后续 LLM 序列长</text>

    <line x1="704" y1="109" x2="728" y2="109" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-vit-t)"/>

    <!-- 5. 2-Layer MLP + Early Fusion -->
    <rect x="730" y="42" width="194" height="134" rx="8" fill="#0f766e"/>
    <text x="827" y="68" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">2-Layer MLP 投影器</text>
    <text x="827" y="88" text-anchor="middle" font-size="10" fill="#ccfbf1">映射至语言主干 d = 5,120</text>
    <rect x="744" y="102" width="166" height="58" rx="6" fill="#115e59"/>
    <text x="827" y="122" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff">插入图像占位符位置</text>
    <text x="827" y="140" text-anchor="middle" font-size="9.5" fill="#99f6e4">与文本 Token 交错输入 CED</text>
    <text x="827" y="154" text-anchor="middle" font-size="9.5" fill="#99f6e4">从 45T 预训练起点联合学习</text>
  </svg>
</div>
{% endraw %}

---

## 八、子模块 7：DSpark 投机解码模块（半自回归草稿 + 置信度动态调度）

V4.1-Flash 取消了 DeepSeek-V3 中与主干绑定预训练的 MTP 模块，转而采用解耦的 **DSpark** 投机解码架构：单次前向即可并行起草 **5 个未来 token**，并借助 **Markov Head** 建模草稿间依赖，最后由 **Confidence Head + 吞吐调度器** 根据系统实时负载动态决定最优验证长度。

{% raw %}
<div class="ds41-wrap">
  <div class="ds41-title">
    <strong>图 8：DSpark 半自回归草稿生成与置信度动态验证调度</strong>
    <span class="ds41-badge">3× SWA(128) · 并行 5 Draft · 动态验证长度 · 梯度隔离训练</span>
  </div>
  <svg class="ds41-svg" viewBox="0 0 940 270" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arr-dsp-c" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#0891b2"/>
      </marker>
      <marker id="arr-dsp-s" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
      </marker>
    </defs>

    <!-- 1. Target Backbone Hidden State -->
    <rect x="16" y="64" width="142" height="120" rx="8" fill="#eef2ff" stroke="#818cf8" stroke-width="1.5"/>
    <text x="87" y="96" text-anchor="middle" font-size="11.5" font-weight="700" fill="#3730a3">主干最终隐藏状态</text>
    <text x="87" y="116" text-anchor="middle" font-size="10" fill="#4338ca">Decoder L39 输出</text>
    <rect x="28" y="132" width="118" height="38" rx="5" fill="#ffffff" stroke="#a5b4fc"/>
    <text x="87" y="148" text-anchor="middle" font-size="9.5" font-weight="700" fill="#4338ca">Stop-Gradient</text>
    <text x="87" y="162" text-anchor="middle" font-size="9" fill="#64748b">不向主干回传梯度</text>

    <line x1="158" y1="124" x2="188" y2="124" stroke="#0891b2" stroke-width="1.8" marker-end="url(#arr-dsp-c)"/>

    <!-- 2. DSpark Drafter (3x SWA Transformer) -->
    <rect x="190" y="42" width="188" height="164" rx="9" fill="#ecfeff" stroke="#06b6d4" stroke-width="1.6"/>
    <text x="284" y="66" text-anchor="middle" font-size="12" font-weight="700" fill="#0e7490">DSpark 草稿网络</text>
    <text x="284" y="84" text-anchor="middle" font-size="10" fill="#155e75">3× Transformer Blocks</text>
    <rect x="206" y="96" width="156" height="30" rx="5" fill="#ffffff" stroke="#22d3ee"/>
    <text x="284" y="115" text-anchor="middle" font-size="10" font-weight="600" fill="#0e7490">滑动窗口 SWA = 128</text>
    <rect x="206" y="136" width="156" height="54" rx="6" fill="#cffafe" stroke="#0891b2"/>
    <text x="284" y="156" text-anchor="middle" font-size="10.5" font-weight="700" fill="#164e63">单次前向并行预测</text>
    <text x="284" y="174" text-anchor="middle" font-size="10" fill="#155e75">5 个位置基础 Logits (t+1…t+5)</text>

    <!-- Split to Markov Head & Confidence Head -->
    <path d="M 378 96 L 414 72" fill="none" stroke="#0891b2" stroke-width="1.6" marker-end="url(#arr-dsp-c)"/>
    <path d="M 378 152 L 414 176" fill="none" stroke="#0891b2" stroke-width="1.6" marker-end="url(#arr-dsp-c)"/>

    <!-- 3A. Markov Head -->
    <rect x="416" y="24" width="212" height="86" rx="8" fill="#ffffff" stroke="#0891b2" stroke-width="1.4"/>
    <text x="522" y="47" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0e7490">轻量级 Markov Head</text>
    <text x="522" y="66" text-anchor="middle" font-size="10" fill="#475569">建模相邻草稿 Token 间的条件依赖</text>
    <text x="522" y="84" text-anchor="middle" font-size="10" font-weight="600" fill="#0891b2">→ 生成连贯的 5-Token 草稿序列</text>
    <text x="522" y="99" text-anchor="middle" font-size="9.5" fill="#64748b">（半自回归，避免独立预测不连贯）</text>

    <!-- 3B. Confidence Head -->
    <rect x="416" y="130" width="212" height="86" rx="8" fill="#fffbeb" stroke="#f59e0b" stroke-width="1.4"/>
    <text x="522" y="153" text-anchor="middle" font-size="11.5" font-weight="700" fill="#92400e">Confidence Head（置信度头）</text>
    <text x="522" y="172" text-anchor="middle" font-size="10" fill="#b45309">预测各位置的条件接受概率 pᵢ</text>
    <text x="522" y="190" text-anchor="middle" font-size="10" font-weight="600" fill="#92400e">→ 估算前缀存活概率曲线</text>
    <text x="522" y="205" text-anchor="middle" font-size="9.5" fill="#a16207">（第 k 步草稿仍被接受的期望概率）</text>

    <!-- Merge to Dynamic Scheduler -->
    <path d="M 628 68 L 664 106" fill="none" stroke="#0891b2" stroke-width="1.6" marker-end="url(#arr-dsp-c)"/>
    <path d="M 628 172 L 664 140" fill="none" stroke="#475569" stroke-width="1.6" marker-end="url(#arr-dsp-s)"/>

    <!-- 4. Dynamic Verification Scheduler -->
    <rect x="666" y="42" width="258" height="164" rx="9" fill="#0e7490"/>
    <text x="795" y="68" text-anchor="middle" font-size="12.5" font-weight="700" fill="#ffffff">置信度动态验证调度器</text>
    <rect x="682" y="82" width="226" height="52" rx="6" fill="#155e75"/>
    <text x="795" y="102" text-anchor="middle" font-size="10" fill="#cffafe">结合引擎实测吞吐曲线 + 当前系统并发负载</text>
    <text x="795" y="120" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff">为每个请求动态选定验证长度 k ∈ [1..5]</text>

    <rect x="682" y="146" width="226" height="46" rx="6" fill="#ffffff"/>
    <text x="795" y="165" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">主干单步并行验证 → 无损输出</text>
    <text x="795" y="182" text-anchor="middle" font-size="9.5" fill="#0e7490">同时加速在线 Serving 与 RL/OPD Rollout</text>

    <!-- Footer Training note -->
    <rect x="16" y="226" width="908" height="32" rx="6" fill="#f1f5f9" stroke="#cbd5e1"/>
    <text x="470" y="246" text-anchor="middle" font-size="10.5" fill="#334155">训练策略：骨干预训练完成后冻结主干单独训练 DSpark → 后训练（SFT / RL / OPD）阶段随主干同步更新（梯度截断，始终对齐最新策略）</text>
  </svg>
</div>
{% endraw %}

---

## 九、总结：七大模块的系统级协同

DeepSeek-V4.1-Flash 并非孤立地堆砌技巧，而是围绕**长程 Agent 推理瓶颈**形成的系统级协同：

| 瓶颈维度 | 对应核心模块 | 带来的收益 |
| :--- | :--- | :--- |
| **长 Prompt Prefill 算力** | **CED（20+20 非对称架构）** | Prefill 仅跑前 20 层（激活 **8B**），计算量近乎减半 |
| **HBM KV Cache 显存** | **CSA2（Full/Reindex/Reuse）+ FP4 E2M1** | 全网仅 4 层存全局 KV，压降至 **890 bytes/token**（约 V4-Flash 的 1/4） |
| **SSD/Host 持久化缓存** | **SWA Bounded Replay** | 仅重放尾部 128 token 重建 SWA，持久化 KV 降至 V4-Flash 的 **1/8** |
| **超长上下文索引开销** | **Hierarchical Sparse Indexer** | 深层 Reindex 仅搜索 ≤16,384 候选池，4K→1M 单 token Decode FLOPs 仅增 1/4 |
| **模型容量与知识记忆** | **DeepSeekMoE（1+384 选 6）+ Engram（196B）** | 动态计算与静态查表解耦，Engram 支持 Host 内存预取 |
| **残差流表达与访存带宽** | **Single-Pass mHC + Mega-mHC** | 4 路双随机流形残差流，单遍融合算子使激活显存流量减半 |
| **图文理解与生成速度** | **DeepSeek-ViT（9×压缩）+ DSpark** | 原生动态分辨率视觉理解 + 半自回归 5-token 动态置信度投机解码 |
