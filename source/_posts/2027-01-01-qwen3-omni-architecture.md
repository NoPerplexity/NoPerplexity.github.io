---
title: "Qwen3-Omni 深度架构图解：从 Thinker–Talker 全局全景到六大核心模块拆解"
date: 2027-01-01 17:30:00
categories:
  - 大模型
  - 模型架构
  - 多模态
tags:
  - Qwen3-Omni
  - Thinker-Talker
  - MoE
  - AuT
  - TM-RoPE
  - Multi-Codebook
  - Code2Wav
  - 流式语音
---

**Qwen3-Omni**（*Qwen3-Omni Technical Report*, arXiv:2509.17765）是通义千问团队推出的原生端到端全模态（Omni-Modal）基础模型。它首次在单一模型内实现了**文本、图像、音频、视频**四模态的统一感知与**文本 + 实时语音**双路流式生成，同时做到与同尺寸单模态模型相比**无性能退化（Non-Degradation）**。模型支持 **119 种文本语言**、**19 种语音理解语言**（最长支持 **40 分钟**单次音频输入）与 **10 种语音生成语言**，在冷启动场景下端到端音频首包延迟低至 **234 ms**。

本文使用纯 **HTML / SVG** 绘制全部结构图与时序图，**先介绍 Qwen3-Omni 的整体架构全景与演进脉络，再自底向上逐一拆解六大核心模块**（AuT 音频编码器、SigLIP2 视觉编码器、TM-RoPE 位置编码、Thinker 30B-A3B MoE、Talker 3B-A0.3B + MTP 多码本预测器、Code2Wav 因果卷积声码器），最后剖析其流式并发工程优化与训练范式。

<!-- more -->

- 技术报告：[Qwen3-Omni Technical Report (arXiv:2509.17765)](https://arxiv.org/abs/2509.17765)
- 开源仓库：[QwenLM/Qwen3-Omni (GitHub, Apache 2.0)](https://github.com/QwenLM/Qwen3-Omni)
- 开源家族：`Qwen3-Omni-30B-A3B-Instruct`、`Qwen3-Omni-30B-A3B-Thinking`、`Qwen3-Omni-30B-A3B-Captioner`

{% raw %}
<style>
.qo3-wrap {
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
.qo3-title {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 14px;
  padding-bottom: 10px;
  border-bottom: 1px solid #e2e8f0;
}
.qo3-title strong {
  font-size: 15px;
  font-weight: 700;
  color: #0f172a;
}
.qo3-badge {
  display: inline-block;
  padding: 2px 10px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.2px;
  background: #e0f2fe;
  color: #0369a1;
}
.qo3-badge-purple {
  background: #f3e8ff;
  color: #7e22ce;
}
.qo3-badge-emerald {
  background: #d1fae5;
  color: #065f46;
}
.qo3-badge-amber {
  background: #fef3c7;
  color: #92400e;
}
.qo3-caption {
  margin-top: 10px;
  font-size: 12.5px;
  color: #64748b;
  text-align: center;
}
.qo3-svg {
  display: block;
  width: 100%;
  height: auto;
  min-width: 680px;
}
.qo3-svg text {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
}
.qo3-svg .mono {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
.qo3-kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(140px, 1fr));
  gap: 10px;
  margin-top: 12px;
}
.qo3-kpi {
  background: #ffffff;
  border: 1px solid #e2e8f0;
  border-radius: 8px;
  padding: 10px 12px;
  text-align: center;
}
.qo3-kpi .val {
  font-size: 18px;
  font-weight: 800;
  color: #0f172a;
}
.qo3-kpi .lbl {
  font-size: 11.5px;
  color: #64748b;
  margin-top: 2px;
}
.qo3-mini-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
  background: #ffffff;
  border-radius: 8px;
  overflow: hidden;
  border: 1px solid #e2e8f0;
  margin-top: 10px;
}
.qo3-mini-table th, .qo3-mini-table td {
  padding: 8px 10px;
  border-bottom: 1px solid #e2e8f0;
  text-align: center;
  line-height: 1.45;
}
.qo3-mini-table th {
  background: #f1f5f9;
  color: #334155;
  font-weight: 700;
}
.qo3-mini-table tr:last-child td {
  border-bottom: none;
}
.qo3-pill {
  display: inline-block;
  padding: 2px 7px;
  border-radius: 4px;
  font-size: 11px;
  font-weight: 600;
}
.qo3-pill-ok { background: #dcfce7; color: #166534; }
.qo3-pill-blue { background: #dbeafe; color: #1e40af; }
.qo3-pill-amber { background: #fef3c7; color: #92400e; }
.qo3-pill-gray { background: #e2e8f0; color: #475569; }
/* TM-RoPE frequency bar */
.qo3-rope-bar {
  display: flex;
  gap: 2px;
  min-width: 640px;
  padding: 8px 0;
}
.qo3-rope-slot {
  flex: 1;
  height: 28px;
  border-radius: 4px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 9.5px;
  font-weight: 700;
  color: #ffffff;
}
.qo3-slot-t { background: #2563eb; }
.qo3-slot-h { background: #059669; }
.qo3-slot-w { background: #d97706; }
/* Latency stacked bars */
.qo3-lat-row {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-bottom: 10px;
  min-width: 620px;
}
.qo3-lat-label {
  width: 130px;
  flex-shrink: 0;
  font-size: 12px;
  font-weight: 700;
  color: #334155;
}
.qo3-lat-label span {
  display: block;
  font-size: 10.5px;
  font-weight: 500;
  color: #64748b;
}
.qo3-lat-track {
  flex: 1;
  height: 30px;
  background: #e2e8f0;
  border-radius: 6px;
  display: flex;
  overflow: hidden;
}
.qo3-lat-seg {
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 10px;
  font-weight: 700;
  color: #ffffff;
  white-space: nowrap;
  overflow: hidden;
}
.qo3-lat-total {
  width: 82px;
  flex-shrink: 0;
  text-align: right;
  font-size: 12.5px;
  font-weight: 800;
  color: #0f172a;
}
.qo3-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 14px;
  margin-top: 10px;
  padding-top: 10px;
  border-top: 1px dashed #cbd5e1;
  font-size: 11.5px;
  color: #475569;
}
.qo3-legend-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.qo3-swatch {
  width: 12px;
  height: 12px;
  border-radius: 3px;
  display: inline-block;
}
</style>
{% endraw %}

---

## 一、整体架构全景与核心设计理念

人类在实时交互中并行接收视觉与听觉信号，在大脑中完成跨模态思考，再通过语言或发声输出反馈。Qwen3-Omni 延续并全面升级了 Qwen2.5-Omni 提出的 **Thinker–Talker（思考者–发声者）** 端到端双模块架构：

- **Thinker（大脑）**：负责全模态感知（文本、音频、图像、视频）与高层语义推理，并自回归生成流式**文本 Token**。
- **Talker（声带）**：接收 Thinker 传递的多模态上下文表征与流式离散文本 Token，通过**多码本（Multi-Codebook）**分层自回归方式在 **12.5 Hz** 帧率下生成离散语音编码，再由轻量级因果卷积声码器 **Code2Wav** 逐帧实时合成为 **24 kHz** 语音波形。

{% raw %}
<div class="qo3-wrap">
  <div class="qo3-title">
    <strong>图 1：Qwen3-Omni-30B-A3B 端到端 Thinker–Talker MoE 架构全景图</strong>
    <span class="qo3-badge">全模态输入 · 文本/语音双路流式输出 · 234ms 音频首包延迟</span>
  </div>
  <svg class="qo3-svg" viewBox="0 0 980 540" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="qo3-arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
      </marker>
      <marker id="qo3-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/>
      </marker>
      <marker id="qo3-arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#0d9488"/>
      </marker>
      <marker id="qo3-arr-purple" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#7c3aed"/>
      </marker>
      <marker id="qo3-arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/>
      </marker>
    </defs>

    <!-- Column 1: Multimodal Input & Encoders -->
    <rect x="14" y="20" width="215" height="495" rx="10" fill="#f0fdfa" stroke="#5eead4" stroke-width="1.5"/>
    <text x="121" y="44" text-anchor="middle" font-size="13" font-weight="700" fill="#0f766e">1. 全模态感知前端</text>
    <text x="121" y="60" text-anchor="middle" font-size="10.5" fill="#115e59">统一投影至 d = 2048</text>

    <!-- Text Tokenizer -->
    <rect x="28" y="76" width="187" height="72" rx="8" fill="#ffffff" stroke="#94a3b8" stroke-width="1.3"/>
    <text x="121" y="96" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">文本 Tokenizer</text>
    <text x="121" y="113" text-anchor="middle" font-size="10" fill="#475569">Byte-level BPE · 119 语种</text>
    <text x="121" y="128" text-anchor="middle" font-size="10" class="mono" fill="#64748b">Vocab 152,064 → d=2048</text>

    <!-- Audio Encoder AuT -->
    <rect x="28" y="164" width="187" height="122" rx="8" fill="#ccfbf1" stroke="#0d9488" stroke-width="1.4"/>
    <text x="121" y="185" text-anchor="middle" font-size="12" font-weight="700" fill="#115e59">AuT 音频编码器 (650M)</text>
    <text x="121" y="202" text-anchor="middle" font-size="10" fill="#0f766e">20M 小时监督音频从头预训练</text>
    <text x="121" y="218" text-anchor="middle" font-size="10" fill="#0f766e">128-Mel → 3×Conv2D (8× 下采样)</text>
    <text x="121" y="234" text-anchor="middle" font-size="10" fill="#0f766e">32 层 Transformer · 动态窗 1–8s</text>
    <rect x="44" y="246" width="155" height="26" rx="5" fill="#0f766e"/>
    <text x="121" y="263" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff">12.5 Hz (80ms/帧) · 流式支持</text>

    <!-- Vision Encoder SigLIP2 -->
    <rect x="28" y="302" width="187" height="122" rx="8" fill="#ecfdf5" stroke="#10b981" stroke-width="1.4"/>
    <text x="121" y="323" text-anchor="middle" font-size="12" font-weight="700" fill="#065f46">视觉编码器 (540M)</text>
    <text x="121" y="340" text-anchor="middle" font-size="10" fill="#047857">SigLIP2-So400m (Qwen3-VL)</text>
    <text x="121" y="356" text-anchor="middle" font-size="10" fill="#047857">27 层 ViT · 3D Patch (16×16×2)</text>
    <text x="121" y="372" text-anchor="middle" font-size="10" fill="#047857">2×2 Spatial Merge · 动态帧率</text>
    <rect x="44" y="384" width="155" height="26" rx="5" fill="#059669"/>
    <text x="121" y="401" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff">DeepStack L8/L16/L24 注入</text>

    <!-- TM-RoPE Box -->
    <rect x="28" y="440" width="187" height="60" rx="8" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.4"/>
    <text x="121" y="460" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1d4ed8">TM-RoPE 绝对时间对齐</text>
    <text x="121" y="476" text-anchor="middle" font-size="9.5" fill="#1e40af">交错频率 [T:24, H:20, W:20]</text>
    <text x="121" y="490" text-anchor="middle" font-size="9.5" fill="#1e40af">1 Temporal ID = 80ms</text>

    <!-- Arrow Encoders -> Thinker -->
    <line x1="229" y1="265" x2="262" y2="265" stroke="#2563eb" stroke-width="2.2" marker-end="url(#qo3-arr-blue)"/>

    <!-- Column 2: Thinker MoE -->
    <rect x="266" y="20" width="236" height="495" rx="10" fill="#eff6ff" stroke="#60a5fa" stroke-width="1.6"/>
    <text x="384" y="44" text-anchor="middle" font-size="13.5" font-weight="700" fill="#1d4ed8">2. Thinker（理解与推理主干）</text>
    <text x="384" y="61" text-anchor="middle" font-size="10.5" fill="#1e40af">MoE Transformer · 30B-A3B</text>

    <!-- Thinker System Prompt -->
    <rect x="282" y="76" width="204" height="40" rx="7" fill="#dbeafe" stroke="#3b82f6" stroke-width="1.2"/>
    <text x="384" y="94" text-anchor="middle" font-size="11" font-weight="700" fill="#1e3a8a">Thinker 独立 System Prompt</text>
    <text x="384" y="109" text-anchor="middle" font-size="9.5" fill="#1d4ed8">控制对话内容、角色设定与推理模式</text>

    <!-- Thinker Backbone -->
    <rect x="282" y="130" width="204" height="224" rx="8" fill="#ffffff" stroke="#3b82f6" stroke-width="1.4"/>
    <text x="384" y="152" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">48 层稀疏 MoE 解码器</text>

    <rect x="294" y="164" width="180" height="46" rx="6" fill="#f1f5f9" stroke="#cbd5e1"/>
    <text x="384" y="183" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">GQA + QK-Norm + TM-RoPE</text>
    <text x="384" y="199" text-anchor="middle" font-size="9.5" class="mono" fill="#64748b">32 Q / 4 KV · head_dim=128</text>

    <rect x="294" y="220" width="180" height="50" rx="6" fill="#ffedd5" stroke="#fb923c"/>
    <text x="384" y="239" text-anchor="middle" font-size="11" font-weight="700" fill="#9a3412">Sparse MoE FFN (全 48 层)</text>
    <text x="384" y="255" text-anchor="middle" font-size="9.5" class="mono" fill="#c2410c">128 Experts · Top-8 · d_ff=768</text>

    <rect x="294" y="280" width="180" height="60" rx="6" fill="#f5f3ff" stroke="#a78bfa"/>
    <text x="384" y="299" text-anchor="middle" font-size="11" font-weight="700" fill="#5b21b6">Chunked Async Prefill</text>
    <text x="384" y="315" text-anchor="middle" font-size="9.5" fill="#6d28d9">分块流式预填充，每完成一块</text>
    <text x="384" y="329" text-anchor="middle" font-size="9.5" fill="#6d28d9">立即异步送入 Talker 预填充</text>

    <!-- Text Output Box -->
    <rect x="282" y="372" width="204" height="56" rx="8" fill="#1d4ed8"/>
    <text x="384" y="395" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">流式文本输出 (Text Stream)</text>
    <text x="384" y="413" text-anchor="middle" font-size="10" fill="#dbeafe">LM Head → 离散文本 Token</text>

    <!-- External Intervention Box -->
    <rect x="282" y="444" width="204" height="56" rx="8" fill="#fefce8" stroke="#eab308" stroke-width="1.3" stroke-dasharray="4 3"/>
    <text x="384" y="464" text-anchor="middle" font-size="11" font-weight="700" fill="#854d0e">外部介入点（文本解耦红利）</text>
    <text x="384" y="481" text-anchor="middle" font-size="9.5" fill="#a16207">支持 RAG / Function Calling / 安全过滤</text>

    <!-- Dual Bridge: Thinker -> Talker -->
    <!-- Path A: Multimodal features -->
    <path d="M 486 245 L 554 245" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#qo3-arr-purple)"/>
    <rect x="504" y="213" width="46" height="24" rx="4" fill="#f3e8ff" stroke="#c084fc"/>
    <text x="527" y="229" text-anchor="middle" font-size="9" font-weight="700" fill="#6b21a8">视听特征</text>

    <!-- Path B: Discrete text tokens (decoupled) -->
    <path d="M 486 400 L 526 400 L 526 320 L 554 320" fill="none" stroke="#2563eb" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#qo3-arr-blue)"/>
    <rect x="504" y="346" width="46" height="24" rx="4" fill="#dbeafe" stroke="#60a5fa"/>
    <text x="527" y="362" text-anchor="middle" font-size="9" font-weight="700" fill="#1e40af">离散文本</text>

    <!-- Column 3: Talker + MTP -->
    <rect x="558" y="20" width="218" height="495" rx="10" fill="#faf5ff" stroke="#c084fc" stroke-width="1.6"/>
    <text x="667" y="44" text-anchor="middle" font-size="13.5" font-weight="700" fill="#6b21a8">3. Talker + MTP</text>
    <text x="667" y="61" text-anchor="middle" font-size="10.5" fill="#7e22ce">多码本流式声学生成</text>

    <!-- Talker System Prompt -->
    <rect x="572" y="76" width="190" height="40" rx="7" fill="#f3e8ff" stroke="#a855f7" stroke-width="1.2"/>
    <text x="667" y="94" text-anchor="middle" font-size="11" font-weight="700" fill="#581c87">Talker 独立 System Prompt</text>
    <text x="667" y="109" text-anchor="middle" font-size="9.5" fill="#7e22ce">独立控制音色、语调与情绪风格</text>

    <!-- Talker MoE Backbone -->
    <rect x="572" y="132" width="190" height="148" rx="8" fill="#ffffff" stroke="#a855f7" stroke-width="1.4"/>
    <text x="667" y="153" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">Talker MoE (3B-A0.3B)</text>
    <text x="667" y="170" text-anchor="middle" font-size="10" fill="#6b21a8">输入：历史对话 + 视听特征</text>
    <text x="667" y="185" text-anchor="middle" font-size="10" fill="#6b21a8">+ Thinker 流式离散文本</text>
    <text x="667" y="201" text-anchor="middle" font-size="10" fill="#6b21a8">+ 上一帧全码本聚合嵌入</text>
    <rect x="586" y="216" width="162" height="48" rx="6" fill="#7c3aed"/>
    <text x="667" y="236" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">预测第 0 层主码本 c₀</text>
    <text x="667" y="253" text-anchor="middle" font-size="9.5" fill="#ede9fe">12.5 Hz · 语义与核心韵律</text>

    <!-- Arrow Talker -> MTP -->
    <line x1="667" y1="280" x2="667" y2="306" stroke="#7c3aed" stroke-width="2" marker-end="url(#qo3-arr-purple)"/>

    <!-- MTP Module -->
    <rect x="572" y="310" width="190" height="120" rx="8" fill="#fffbeb" stroke="#f59e0b" stroke-width="1.5"/>
    <text x="667" y="331" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">MTP 残差预测器 (80M)</text>
    <text x="667" y="348" text-anchor="middle" font-size="10" fill="#b45309">超轻量固定步数 Dense Transformer</text>
    <text x="667" y="364" text-anchor="middle" font-size="10" fill="#b45309">按步自回归补全 c₁ ~ c₁₅ 残差码本</text>
    <rect x="586" y="378" width="162" height="38" rx="6" fill="#fef3c7" stroke="#f59e0b"/>
    <text x="667" y="394" text-anchor="middle" font-size="10" font-weight="700" fill="#92400e">固定 KV Cache · CUDA Graph</text>
    <text x="667" y="408" text-anchor="middle" font-size="9.5" class="mono" fill="#b45309">单帧耗时仅 ~14 ms</text>

    <!-- Feedback loop note -->
    <rect x="572" y="444" width="190" height="56" rx="8" fill="#ffffff" stroke="#d8b4fe" stroke-width="1.2"/>
    <text x="667" y="465" text-anchor="middle" font-size="10.5" font-weight="700" fill="#6b21a8">每帧完整 16 码本向量</text>
    <text x="667" y="482" text-anchor="middle" font-size="9.5" fill="#7e22ce">聚合反馈 Talker 下一步 &amp; 实时送声码器</text>

    <!-- Arrow MTP -> Code2Wav -->
    <line x1="776" y1="370" x2="804" y2="370" stroke="#d97706" stroke-width="2.2" marker-end="url(#qo3-arr-amber)"/>

    <!-- Column 4: Code2Wav -->
    <rect x="808" y="20" width="158" height="495" rx="10" fill="#fff7ed" stroke="#fdba74" stroke-width="1.6"/>
    <text x="887" y="44" text-anchor="middle" font-size="13" font-weight="700" fill="#9a3412">4. Code2Wav</text>
    <text x="887" y="61" text-anchor="middle" font-size="10.5" fill="#c2410c">实时流式声码器</text>

    <rect x="820" y="96" width="134" height="176" rx="8" fill="#ffffff" stroke="#fb923c" stroke-width="1.4"/>
    <text x="887" y="118" text-anchor="middle" font-size="11.5" font-weight="700" fill="#9a3412">因果 ConvNet</text>
    <text x="887" y="134" text-anchor="middle" font-size="10" class="mono" fill="#c2410c">Params: ~200M</text>
    <line x1="832" y1="146" x2="942" y2="146" stroke="#fed7aa"/>
    <text x="887" y="166" text-anchor="middle" font-size="10" fill="#475569">替代厚重的</text>
    <text x="887" y="182" text-anchor="middle" font-size="10" fill="#475569">Block-wise DiT</text>
    <line x1="832" y1="194" x2="942" y2="194" stroke="#fed7aa"/>
    <text x="887" y="214" text-anchor="middle" font-size="10" font-weight="700" fill="#0f766e">Left-Context-Only</text>
    <text x="887" y="230" text-anchor="middle" font-size="9.5" fill="#0f766e">仅依赖左侧历史上下文</text>
    <text x="887" y="246" text-anchor="middle" font-size="9.5" fill="#0f766e">首帧即刻出声 (零前瞻)</text>
    <text x="887" y="262" text-anchor="middle" font-size="9.5" class="mono" fill="#c2410c">单帧仅需 ~3 ms</text>

    <line x1="887" y1="272" x2="887" y2="306" stroke="#d97706" stroke-width="2" marker-end="url(#qo3-arr-amber)"/>

    <!-- Waveform Output -->
    <rect x="820" y="310" width="134" height="114" rx="8" fill="#ea580c"/>
    <text x="887" y="336" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">24 kHz 实时语音</text>
    <text x="887" y="354" text-anchor="middle" font-size="10" fill="#ffedd5">每帧 80ms 增量流式输出</text>
    <!-- Mini waveform SVG -->
    <path d="M 834 388 L 842 388 L 847 372 L 853 404 L 859 366 L 865 408 L 871 378 L 877 396 L 883 364 L 889 410 L 895 376 L 901 398 L 907 370 L 913 404 L 919 380 L 925 394 L 931 388 L 940 388" fill="none" stroke="#ffffff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>

    <rect x="820" y="444" width="134" height="56" rx="8" fill="#dcfce7" stroke="#22c55e" stroke-width="1.2"/>
    <text x="887" y="465" text-anchor="middle" font-size="10.5" font-weight="700" fill="#166534">端到端理论首包</text>
    <text x="887" y="484" text-anchor="middle" font-size="11.5" font-weight="800" class="mono" fill="#15803d">234ms / 547ms</text>
  </svg>

  <div class="qo3-kpi-grid">
    <div class="qo3-kpi">
      <div class="val">30B-A3B / 3B-A0.3B</div>
      <div class="lbl">Thinker / Talker 双 MoE 骨干</div>
    </div>
    <div class="qo3-kpi">
      <div class="val">12.5 Hz (80ms)</div>
      <div class="lbl">输入/输出统一超低音频帧率</div>
    </div>
    <div class="qo3-kpi">
      <div class="val">234 ms / 547 ms</div>
      <div class="lbl">音频 / 视频冷启动首包延迟</div>
    </div>
    <div class="qo3-kpi">
      <div class="val">119 / 19 / 10</div>
      <div class="lbl">文本 / 语音理解 / 语音生成语种</div>
    </div>
  </div>
  <div class="qo3-caption">图 1：Qwen3-Omni-30B-A3B 整体端到端数据流，涵盖感知前端、Thinker、Talker+MTP 与 Code2Wav 四大阶段。</div>
</div>
{% endraw %}

### 1.1 六大核心模块规格总览

下表汇总了 Qwen3-Omni-30B-A3B 全部六个核心子模块的架构形态、参数量、核心配置与流式能力（基于论文 Table 1 与开源权重 `config.json`）：

{% raw %}
<div class="qo3-wrap">
  <div class="qo3-title">
    <strong>表 1：Qwen3-Omni-30B-A3B 六大子模块参数与架构规格一览</strong>
    <span class="qo3-badge qo3-badge-emerald">Total ~34.5B · 激活 ~3.3B + 轻量前端/声码器</span>
  </div>
  <table class="qo3-mini-table">
    <thead>
      <tr>
        <th style="width:16%;">模块名称</th>
        <th style="width:18%;">基础架构</th>
        <th style="width:12%;">参数量</th>
        <th style="width:42%;">核心结构规格</th>
        <th style="width:12%;">流式能力</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>Audio Encoder (AuT)</strong></td>
        <td>Audio Transformer</td>
        <td><strong>~650M</strong></td>
        <td>128-Mel → 3×Conv2D (8×下采样至 12.5Hz) → 32 层 Transformer (d=1280, 20H) + 动态窗口 1–8s</td>
        <td><span class="qo3-pill qo3-pill-ok">✓ 流式分块</span></td>
      </tr>
      <tr>
        <td><strong>Vision Encoder</strong></td>
        <td>SigLIP2-So400m ViT</td>
        <td><strong>~540M</strong></td>
        <td>27 层 ViT (d=1152, 16H)，3D Patch (16×16×2)，2×2 Spatial Merge，DeepStack L8/16/24</td>
        <td><span class="qo3-pill qo3-pill-gray">按帧/块编码</span></td>
      </tr>
      <tr>
        <td><strong>Thinker</strong></td>
        <td>MoE Transformer</td>
        <td><strong>30B-A3B</strong></td>
        <td>48 层，d=2048，GQA (32Q/4KV, QK-Norm)，128 路由专家选 8，TM-RoPE [24,20,20]</td>
        <td><span class="qo3-pill qo3-pill-ok">✓ 异步预填充</span></td>
      </tr>
      <tr>
        <td><strong>Talker</strong></td>
        <td>MoE Transformer</td>
        <td><strong>3B-A0.3B</strong></td>
        <td>接收多模态特征 + 离散文本，自回归预测 12.5Hz 第 0 层主码本 c₀，支持独立 System Prompt</td>
        <td><span class="qo3-pill qo3-pill-ok">✓ 帧级流式</span></td>
      </tr>
      <tr>
        <td><strong>MTP Module</strong></td>
        <td>Dense Transformer</td>
        <td><strong>~80M</strong></td>
        <td>固定步数自回归稠密小模型，补全当前帧剩余残差码本 (c₁..c₁₅)，固定 KV Cache + CUDA Graph</td>
        <td><span class="qo3-pill qo3-pill-ok">✓ 帧级流式</span></td>
      </tr>
      <tr>
        <td><strong>Code2Wav</strong></td>
        <td>Causal ConvNet</td>
        <td><strong>~200M</strong></td>
        <td>仅左上下文（Left-Context-Only）因果卷积声码器，从首帧码本即刻渲染 24kHz 波形</td>
        <td><span class="qo3-pill qo3-pill-ok">✓ 首帧起播</span></td>
      </tr>
    </tbody>
  </table>
</div>
{% endraw %}

### 1.2 相比 Qwen2.5-Omni 的五大核心演进

1. **Thinker 与 Talker 全面 MoE 化**：从稠密模型升级为 `30B-A3B` + `3B-A0.3B` 双 MoE 结构，显著降低长序列下的 KV Cache 与权重访存 IO，大幅提升高并发吞吐（TPS）。
2. **自研 AuT 取代 Whisper 编码器**：在 2000 万小时监督音频上从头训练 AuT，通过动态窗口 Flash Attention 同时兼顾流式 Prefill 缓存与长达 40 分钟的离线长音频理解。
3. **Thinker–Talker 文本表征解耦**：Talker 不再读取 Thinker 的高层文本隐藏状态，而是直接读取离散文本 Token + 多模态视听特征，从而支持**独立双 System Prompt** 与外部 RAG / 工具调用 / 安全过滤介入。
4. **多码本（Multi-Codebook）+ MTP + 轻量因果 ConvNet**：放弃 Qwen2.5-Omni 的单轨码本 + 厚重 Block-wise DiT 扩散声码器，改用分层多码本自回归预测 + 200M 因果 ConvNet，音质与韵律表现力更强且推理 FLOPs 断崖式下降。
5. **12.5 Hz 超低码率与绝对时间 TM-RoPE**：输入音频与输出语音统一降至 12.5 Hz（每帧 80 ms），取消固定 2 秒视听分块，改用绝对时间锚定的交错式 TM-RoPE，原生支持任意时长流式交互。

---

## 二、模块一：音频编码器 AuT（Audio Transformer，650M）

在 Qwen2.5-Omni 中，音频前端沿用了 Whisper 编码器；但 Whisper 面向 30 秒固定切片设计，在超长音频（如 30–40 分钟会议/播客）、通用非语音音频（音乐、环境音）以及实时流式 Prefill 缓存上存在明显瓶颈。为此，Qwen3-Omni 从头设计并训练了 **AuT（Audio Transformer）**。

### 2.1 2000 万小时监督预训练与 8× 下采样

- **预训练范式**：AuT 本身是一个 Attention-Encoder-Decoder 自回归模型，在 **2000 万小时**监督音频数据上从头训练（完成后取其约 **650M** 参数的 Encoder 接入 Qwen3-Omni）。
- **数据配比**：80% 中英文伪标注 ASR 数据 + 10% 其他语种 ASR 数据 + 10% 通用音频理解数据（声音事件、音乐、副语言信息等），赋予其超越纯语音识别的通用声学表征能力。
- **前端下采样**：原始音频重采样至 **16 kHz**，提取 **128 通道 Mel 频谱**（窗长 25 ms，帧移 10 ms，即 **100 Hz**）；随后经过 **3 层 stride=2 的 Conv2D 下采样块**（`downsample_hidden_size=480`），在时间维度实现 **8× 下采样**，将 Token 速率压降至 **12.5 Hz**（每 1 个 Audio Token 精确对应 **80 ms** 原始音频）。

### 2.2 动态窗口 Flash Attention：兼顾实时流式与离线长音频

如果使用全局自注意力，流式场景下每来一段新音频就需要重算前面所有帧的注意力，无法复用 Prefill 缓存；如果固定极小局部窗口，离线长音频理解又会损失上下文语义。AuT 的解法是在 32 层 Transformer 中引入**动态注意力窗口（Dynamic Attention Window）**的 Flash Attention：

- 训练与推理时支持覆盖 **1 秒到 8 秒** 的动态窗口模式（`n_window=50`, `n_window_infer=800`）。
- 在实时交互时使用较小块级窗口实现**实时 Prefill 缓存复用**；在离线处理长达 40 分钟的音频时平滑扩展感受野，不牺牲识别与理解精度。

{% raw %}
<div class="qo3-wrap">
  <div class="qo3-title">
    <strong>图 2：AuT（Audio Transformer）650M 音频编码器内部数据流</strong>
    <span class="qo3-badge qo3-badge-emerald">100 Hz Mel → 8× Conv2D → 12.5 Hz (80ms/token) · 32L Transformer</span>
  </div>
  <svg class="qo3-svg" viewBox="0 0 960 270" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="aut-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#0d9488"/>
      </marker>
    </defs>

    <!-- Step 1: Raw Audio -->
    <rect x="14" y="42" width="128" height="148" rx="8" fill="#ffffff" stroke="#94a3b8" stroke-width="1.3"/>
    <text x="78" y="66" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">原始音频波形</text>
    <text x="78" y="84" text-anchor="middle" font-size="10" class="mono" fill="#64748b">16 kHz Mono</text>
    <path d="M 28 118 L 36 118 L 42 100 L 48 136 L 54 94 L 60 142 L 66 108 L 72 128 L 78 96 L 84 140 L 90 106 L 96 132 L 102 102 L 108 134 L 114 118 L 128 118" fill="none" stroke="#0d9488" stroke-width="2" stroke-linecap="round"/>
    <text x="78" y="168" text-anchor="middle" font-size="9.5" fill="#475569">单次最长支持 40 分钟</text>

    <line x1="142" y1="116" x2="168" y2="116" stroke="#0d9488" stroke-width="1.8" marker-end="url(#aut-arr)"/>

    <!-- Step 2: Mel Spectrogram -->
    <rect x="172" y="42" width="144" height="148" rx="8" fill="#f0fdfa" stroke="#5eead4" stroke-width="1.3"/>
    <text x="244" y="66" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f766e">128-ch Mel 频谱</text>
    <text x="244" y="86" text-anchor="middle" font-size="10" class="mono" fill="#115e59">Win 25ms · Hop 10ms</text>
    <rect x="188" y="102" width="112" height="46" rx="5" fill="#ccfbf1" stroke="#14b8a6"/>
    <text x="244" y="122" text-anchor="middle" font-size="11" font-weight="700" fill="#0f766e">100 Hz 帧率</text>
    <text x="244" y="138" text-anchor="middle" font-size="9.5" class="mono" fill="#115e59">[T_mel, 128]</text>
    <text x="244" y="172" text-anchor="middle" font-size="9.5" fill="#0f766e">视频音轨同步抽取</text>

    <line x1="316" y1="116" x2="342" y2="116" stroke="#0d9488" stroke-width="1.8" marker-end="url(#aut-arr)"/>

    <!-- Step 3: 3x Conv2D Downsample -->
    <rect x="346" y="42" width="166" height="148" rx="8" fill="#ecfdf5" stroke="#34d399" stroke-width="1.4"/>
    <text x="429" y="66" text-anchor="middle" font-size="11.5" font-weight="700" fill="#065f46">3× Conv2D 下采样</text>
    <text x="429" y="84" text-anchor="middle" font-size="9.5" class="mono" fill="#047857">stride=2 × 3 → 8× 压缩</text>
    <rect x="360" y="96" width="138" height="22" rx="4" fill="#ffffff" stroke="#10b981"/>
    <text x="429" y="111" text-anchor="middle" font-size="9.5" class="mono" fill="#065f46">Conv2D (c=480, s=2)</text>
    <rect x="360" y="122" width="138" height="22" rx="4" fill="#ffffff" stroke="#10b981"/>
    <text x="429" y="137" text-anchor="middle" font-size="9.5" class="mono" fill="#065f46">Conv2D ×2 (480, s=2)</text>
    <rect x="360" y="150" width="138" height="28" rx="5" fill="#059669"/>
    <text x="429" y="168" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff">12.5 Hz · 80 ms / 帧</text>

    <line x1="512" y1="116" x2="538" y2="116" stroke="#0d9488" stroke-width="1.8" marker-end="url(#aut-arr)"/>

    <!-- Step 4: 32L AuT Transformer -->
    <rect x="542" y="28" width="236" height="176" rx="8" fill="#eff6ff" stroke="#60a5fa" stroke-width="1.5"/>
    <text x="660" y="52" text-anchor="middle" font-size="12" font-weight="700" fill="#1d4ed8">32 层 AuT Transformer</text>
    <text x="660" y="70" text-anchor="middle" font-size="10" class="mono" fill="#1e40af">d_model=1280 · 20H · FFN=5120</text>
    <rect x="556" y="84" width="208" height="58" rx="6" fill="#ffffff" stroke="#3b82f6"/>
    <text x="660" y="103" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1e3a8a">动态窗口 Flash Attention</text>
    <text x="660" y="119" text-anchor="middle" font-size="9.5" fill="#1d4ed8">窗口范围：1s ~ 8s 动态块注意力</text>
    <text x="660" y="133" text-anchor="middle" font-size="9.5" fill="#475569">支持流式 Prefill 缓存复用</text>
    <rect x="556" y="152" width="208" height="38" rx="6" fill="#dbeafe"/>
    <text x="660" y="168" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e40af">20M 小时监督训练配比</text>
    <text x="660" y="182" text-anchor="middle" font-size="9" fill="#1d4ed8">80% 中英ASR · 10% 多语ASR · 10% 通用音频</text>

    <line x1="778" y1="116" x2="804" y2="116" stroke="#0d9488" stroke-width="1.8" marker-end="url(#aut-arr)"/>

    <!-- Step 5: Projection to Thinker -->
    <rect x="808" y="42" width="138" height="148" rx="8" fill="#0f766e"/>
    <text x="877" y="76" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">Audio Adapter</text>
    <text x="877" y="96" text-anchor="middle" font-size="10" class="mono" fill="#ccfbf1">1280 → 2048</text>
    <line x1="824" y1="112" x2="930" y2="112" stroke="#14b8a6"/>
    <text x="877" y="134" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff">送入 Thinker</text>
    <text x="877" y="152" text-anchor="middle" font-size="9.5" fill="#99f6e4">与 TM-RoPE 80ms</text>
    <text x="877" y="168" text-anchor="middle" font-size="9.5" fill="#99f6e4">时间刻度 1:1 对齐</text>

    <!-- Footer bar -->
    <rect x="14" y="216" width="932" height="36" rx="6" fill="#f1f5f9" stroke="#cbd5e1"/>
    <text x="480" y="238" text-anchor="middle" font-size="11" fill="#334155">
      <tspan font-weight="700" fill="#0f172a">工程收益：</tspan>相比 25Hz/50Hz 音频编码，12.5Hz 将 40 分钟音频序列压缩至约 30,000 Token，直接落入 Thinker 32K 上下文窗口内。
    </text>
  </svg>
</div>
{% endraw %}

---

## 三、模块二：视觉编码器（SigLIP2-So400m + DeepStack，540M）

Qwen3-Omni 的视觉感知模块复用自 **Qwen3-VL** 的视觉编码器，以 **SigLIP2-So400m** 初始化（约 **540M** 参数），在图像与视频混合数据上联合训练，同时兼顾高分辨率静态图像细粒度 OCR/图表理解与动态视频时序理解。

### 3.1 核心结构设计

1. **统一 3D Patch Embedding**：采用 `patch_size = 16`、`temporal_patch_size = 2`，将视频中连续 2 帧切分为 3D 时空块（静态图像则沿时间维复制为 2 帧以复用同一套 3D 卷积权重）。
2. **27 层 ViT 主干**：`hidden_size = 1152`，`num_heads = 16`，`intermediate_size = 4304`，激活函数为 `gelu_pytorch_tanh`，支持原生动态分辨率（Native Resolution）。
3. **2×2 Spatial Merger**：通过 `spatial_merge_size = 2` 将相邻 $2 \times 2$ 个空间 Patch 合并为 1 个视觉 Token（Token 数压缩 **4×**），再经 MLP 投影至 Thinker 的 `out_hidden_size = 2048`。
4. **DeepStack 多层级视觉注入**：在 `config.json` 中可以看到关键字段 `deepstack_visual_indexes: [8, 16, 24]`。与传统 VLM 仅将 ViT 最后一层输出喂给 LLM 不同，Qwen3-Omni 额外抽取第 **8、16、24 层**的中间视觉特征（分别对应边缘/纹理、局部目标部件、高层语义），经轻量投影后直接注入 Thinker 浅层对应的视觉 Token 位置，显著增强细粒度文档、计数与空间定位能力。
5. **动态帧率采样（Dynamic FPS）**：视频流按动态帧率采样，并与音频的 **80 ms** 绝对时间刻度对齐，避免长视频冗余帧挤占上下文。

{% raw %}
<div class="qo3-wrap">
  <div class="qo3-title">
    <strong>图 3：视觉编码器（SigLIP2-So400m）与 DeepStack 多层级特征注入架构</strong>
    <span class="qo3-badge qo3-badge-emerald">27 层 ViT · 540M · 2×2 Spatial Merge · DeepStack [8, 16, 24]</span>
  </div>
  <svg class="qo3-svg" viewBox="0 0 960 280" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="vis-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"/>
      </marker>
      <marker id="vis-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/>
      </marker>
    </defs>

    <!-- Input -->
    <rect x="14" y="54" width="136" height="148" rx="8" fill="#ffffff" stroke="#94a3b8" stroke-width="1.3"/>
    <text x="82" y="80" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">图像 / 视频输入</text>
    <rect x="26" y="96" width="112" height="36" rx="5" fill="#ecfdf5" stroke="#6ee7b7"/>
    <text x="82" y="112" text-anchor="middle" font-size="10" font-weight="700" fill="#065f46">动态原生分辨率</text>
    <text x="82" y="126" text-anchor="middle" font-size="9" fill="#047857">保留原始宽高比</text>
    <rect x="26" y="142" width="112" height="44" rx="5" fill="#f0f9ff" stroke="#7dd3fc"/>
    <text x="82" y="159" text-anchor="middle" font-size="10" font-weight="700" fill="#0369a1">视频动态帧率</text>
    <text x="82" y="175" text-anchor="middle" font-size="9" fill="#075985">对齐 80ms 时间戳</text>

    <line x1="150" y1="128" x2="174" y2="128" stroke="#059669" stroke-width="1.8" marker-end="url(#vis-arr)"/>

    <!-- 3D Patch Embed -->
    <rect x="178" y="66" width="132" height="124" rx="8" fill="#ecfdf5" stroke="#10b981" stroke-width="1.4"/>
    <text x="244" y="92" text-anchor="middle" font-size="11.5" font-weight="700" fill="#065f46">3D Patch Embed</text>
    <text x="244" y="112" text-anchor="middle" font-size="10" class="mono" fill="#047857">16 × 16 × 2</text>
    <text x="244" y="132" text-anchor="middle" font-size="9.5" fill="#475569">2D-RoPE +</text>
    <text x="244" y="148" text-anchor="middle" font-size="9.5" fill="#475569">绝对位置插值</text>
    <text x="244" y="174" text-anchor="middle" font-size="10" class="mono" font-weight="700" fill="#065f46">d = 1152</text>

    <line x1="310" y1="128" x2="334" y2="128" stroke="#059669" stroke-width="1.8" marker-end="url(#vis-arr)"/>

    <!-- 27L ViT Blocks -->
    <rect x="338" y="28" width="288" height="196" rx="10" fill="#f0fdf4" stroke="#22c55e" stroke-width="1.5"/>
    <text x="482" y="50" text-anchor="middle" font-size="12" font-weight="700" fill="#166534">SigLIP2-So400m ViT（27 层）</text>
    <text x="482" y="66" text-anchor="middle" font-size="9.5" class="mono" fill="#15803d">d=1152 · 16 Heads · FFN=4304 · GELU-tanh</text>

    <!-- 4 stages inside ViT -->
    <rect x="352" y="82" width="58" height="82" rx="6" fill="#ffffff" stroke="#86efac" stroke-width="1.3"/>
    <text x="381" y="114" text-anchor="middle" font-size="10.5" font-weight="700" fill="#166534">L0–L8</text>
    <text x="381" y="132" text-anchor="middle" font-size="9" fill="#475569">低层纹理</text>
    <circle cx="381" cy="154" r="5" fill="#2563eb"/>

    <rect x="420" y="82" width="58" height="82" rx="6" fill="#ffffff" stroke="#86efac" stroke-width="1.3"/>
    <text x="449" y="114" text-anchor="middle" font-size="10.5" font-weight="700" fill="#166534">L9–L16</text>
    <text x="449" y="132" text-anchor="middle" font-size="9" fill="#475569">局部部件</text>
    <circle cx="449" cy="154" r="5" fill="#2563eb"/>

    <rect x="488" y="82" width="58" height="82" rx="6" fill="#ffffff" stroke="#86efac" stroke-width="1.3"/>
    <text x="517" y="114" text-anchor="middle" font-size="10.5" font-weight="700" fill="#166534">L17–L24</text>
    <text x="517" y="132" text-anchor="middle" font-size="9" fill="#475569">目标语义</text>
    <circle cx="517" cy="154" r="5" fill="#2563eb"/>

    <rect x="556" y="82" width="58" height="82" rx="6" fill="#dcfce7" stroke="#16a34a" stroke-width="1.4"/>
    <text x="585" y="114" text-anchor="middle" font-size="10.5" font-weight="700" fill="#14532d">L25–L26</text>
    <text x="585" y="132" text-anchor="middle" font-size="9" fill="#166534">顶层全局</text>

    <!-- DeepStack tap line -->
    <path d="M 381 159 L 381 200 L 716 200 L 716 184" fill="none" stroke="#2563eb" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#vis-arr-blue)"/>
    <line x1="449" y1="159" x2="449" y2="200" stroke="#2563eb" stroke-width="1.6" stroke-dasharray="4 3"/>
    <line x1="517" y1="159" x2="517" y2="200" stroke="#2563eb" stroke-width="1.6" stroke-dasharray="4 3"/>
    <text x="482" y="216" text-anchor="middle" font-size="10" font-weight="700" fill="#1d4ed8">DeepStack 旁路抽取：L8 / L16 / L24 多尺度特征</text>

    <!-- Main arrow ViT -> Merger -->
    <line x1="626" y1="118" x2="650" y2="118" stroke="#059669" stroke-width="1.8" marker-end="url(#vis-arr)"/>

    <!-- Spatial Merger -->
    <rect x="654" y="60" width="136" height="122" rx="8" fill="#ffffff" stroke="#059669" stroke-width="1.4"/>
    <text x="722" y="84" text-anchor="middle" font-size="11.5" font-weight="700" fill="#065f46">2×2 Spatial Merge</text>
    <text x="722" y="102" text-anchor="middle" font-size="10" fill="#047857">Token 数量压缩 4×</text>
    <rect x="668" y="114" width="108" height="26" rx="5" fill="#d1fae5"/>
    <text x="722" y="131" text-anchor="middle" font-size="9.5" class="mono" fill="#065f46">MLP → d=2048</text>
    <rect x="668" y="148" width="108" height="24" rx="5" fill="#dbeafe"/>
    <text x="722" y="164" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e40af">DeepStack 投影</text>

    <line x1="790" y1="118" x2="814" y2="118" stroke="#2563eb" stroke-width="1.8" marker-end="url(#vis-arr-blue)"/>

    <!-- Thinker Injection -->
    <rect x="818" y="42" width="128" height="176" rx="8" fill="#1d4ed8"/>
    <text x="882" y="74" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">Thinker 输入层</text>
    <text x="882" y="96" text-anchor="middle" font-size="10" fill="#dbeafe">主干视觉 Token</text>
    <text x="882" y="112" text-anchor="middle" font-size="9.5" fill="#bfdbfe">拼入多模态序列</text>
    <line x1="832" y1="128" x2="932" y2="128" stroke="#60a5fa"/>
    <text x="882" y="150" text-anchor="middle" font-size="10" font-weight="700" fill="#fef08a">+ DeepStack 残差</text>
    <text x="882" y="168" text-anchor="middle" font-size="9.5" fill="#dbeafe">逐层注入 Thinker</text>
    <text x="882" y="184" text-anchor="middle" font-size="9.5" fill="#dbeafe">浅层视觉位置</text>
  </svg>
  <div class="qo3-caption">图 3：视觉编码器通过 2×2 空间合并压缩 Token 长度，并借助 DeepStack 将第 8/16/24 层细节特征注入 Thinker。</div>
</div>
{% endraw %}

---

## 四、模块三：时间对齐多模态位置编码（TM-RoPE）

将文本、静态图像、连续音频与音视频流塞入同一个 Transformer 时，位置编码必须同时表达**空间拓扑**（图像宽、高）与**绝对时间对齐**（画面与声音同步）。Qwen3-Omni 在 M-RoPE 的基础上升级提出了 **交错式绝对时间多模态旋转位置编码（TM-RoPE）**。

### 4.1 从连续切分到交错式频率重分配 `[24, 20, 20]`

在 Thinker 中，每个注意力头的维度为 `head_dim = 128`，对应 **64 个旋转角频率分量**（从高频到低频排列）：

- **旧版 M-RoPE 的痛点**：直接将前 16 个最高频的旋转角全部分配给时间维度（T），后两段给高度（H）与宽度（W）。高频分量震荡剧烈，虽然擅长捕捉局部短期变化，但缺乏低频分量导致**长视频/长音频时间外推能力受限**。
- **Qwen3-Omni 的改进（`mrope_interleaved: true`, `mrope_section: [24, 20, 20]`）**：
  1. 将 64 个旋转角按 **T: 24、H: 20、W: 20** 重新配额；
  2. 采用**交错排列（Interleaved）**方式把 T、H、W 均匀分散在整个高频到低频频谱上，使时间维度与空间维度同时拥有高频局部解析力与低频长程外推力。

### 4.2 绝对时间锚定（80 ms/ID）取代固定 2 秒分块

Qwen2.5-Omni 曾将音视频强行按每 2 秒切块交织排布；Qwen3-Omni 彻底取消了固定 2 秒切块限制，直接用 **Position ID 的时间分量 $T$ 锚定物理绝对时间（1 Temporal ID = 80 ms）**：

- **文本 Token**：$(T, H, W)$ 三个分量完全相等，退化为标准 1D-RoPE。
- **静态图像**：所有视觉 Patch 共享同一个常量 $T$，而 $(H, W)$ 分别编码其行列坐标。
- **纯音频**：$(T, H, W)$ 共享递增的绝对时间 ID，每步 +1 精确对应 AuT 输出的 80 ms 帧。
- **音视频流**：音频每 80 ms 递增 1 个 $T$；视频帧的 $T$ 根据真实时间戳动态换算到 80 ms 网格上，$(H, W)$ 编码帧内空间位置。不同模态段之间连续顺延（后一模态从前一模态最大 ID + 1 开始），杜绝位置冲突，支持**任意时长流式输入**。

{% raw %}
<div class="qo3-wrap">
  <div class="qo3-title">
    <strong>图 4：TM-RoPE 交错式旋转频率分配与四模态 (T, H, W) 编码规则</strong>
    <span class="qo3-badge">mrope_section = [24, 20, 20] · Interleaved · 1 Temporal ID = 80 ms</span>
  </div>

  <div style="font-size:12px; font-weight:700; color:#334155; margin-bottom:4px;">1) 64 组旋转角频谱分布（高频 → 低频，T/H/W 交错排列，末尾由 T 补足 4 组低频）：</div>
  <div class="qo3-rope-bar">
    <div class="qo3-rope-slot qo3-slot-t">T</div><div class="qo3-rope-slot qo3-slot-h">H</div><div class="qo3-rope-slot qo3-slot-w">W</div>
    <div class="qo3-rope-slot qo3-slot-t">T</div><div class="qo3-rope-slot qo3-slot-h">H</div><div class="qo3-rope-slot qo3-slot-w">W</div>
    <div class="qo3-rope-slot qo3-slot-t">T</div><div class="qo3-rope-slot qo3-slot-h">H</div><div class="qo3-rope-slot qo3-slot-w">W</div>
    <div class="qo3-rope-slot qo3-slot-t">T</div><div class="qo3-rope-slot qo3-slot-h">H</div><div class="qo3-rope-slot qo3-slot-w">W</div>
    <div class="qo3-rope-slot qo3-slot-t">T</div><div class="qo3-rope-slot qo3-slot-h">H</div><div class="qo3-rope-slot qo3-slot-w">W</div>
    <div class="qo3-rope-slot qo3-slot-t">T</div><div class="qo3-rope-slot qo3-slot-h">H</div><div class="qo3-rope-slot qo3-slot-w">W</div>
    <div class="qo3-rope-slot qo3-slot-t">T</div><div class="qo3-rope-slot qo3-slot-h">H</div><div class="qo3-rope-slot qo3-slot-w">W</div>
    <div class="qo3-rope-slot qo3-slot-t">T</div><div class="qo3-rope-slot qo3-slot-h">H</div><div class="qo3-rope-slot qo3-slot-w">W</div>
    <div class="qo3-rope-slot qo3-slot-t" style="flex:1.4; opacity:0.85;">···×12···</div>
    <div class="qo3-rope-slot qo3-slot-t">T</div><div class="qo3-rope-slot qo3-slot-t">T</div><div class="qo3-rope-slot qo3-slot-t">T</div><div class="qo3-rope-slot qo3-slot-t">T</div>
  </div>
  <div style="display:flex; justify-content:space-between; font-size:10.5px; color:#64748b; margin-bottom:14px;">
    <span>← 高频区（局部细粒度变化）</span>
    <span>T=24（蓝色） · H=20（绿色） · W=20（琥珀色） · 共 64 旋转对 (head_dim=128)</span>
    <span>低频区（长程外推依赖）→</span>
  </div>

  <div style="font-size:12px; font-weight:700; color:#334155; margin-bottom:6px;">2) 不同输入模态的 3D Position ID (T, H, W) 分配矩阵：</div>
  <table class="qo3-mini-table">
    <thead>
      <tr>
        <th style="width:16%;">输入模态</th>
        <th style="width:24%;">Temporal ID (T)</th>
        <th style="width:20%;">Height ID (H)</th>
        <th style="width:20%;">Width ID (W)</th>
        <th style="width:20%;">等价行为</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>纯文本</strong></td>
        <td><code>p, p+1, p+2, ...</code></td>
        <td>与 T 相同</td>
        <td>与 T 相同</td>
        <td>退化为标准 1D-RoPE</td>
      </tr>
      <tr>
        <td><strong>静态图像</strong></td>
        <td>常量 <code>p</code>（全图一致）</td>
        <td>Patch 行索引 <code>0..H-1</code></td>
        <td>Patch 列索引 <code>0..W-1</code></td>
        <td>2D 空间位置编码</td>
      </tr>
      <tr>
        <td><strong>纯音频 (12.5Hz)</strong></td>
        <td>每 80ms 帧递增 +1</td>
        <td>与 T 相同</td>
        <td>与 T 相同</td>
        <td>绝对时间 1D-RoPE</td>
      </tr>
      <tr>
        <td><strong>音视频流</strong></td>
        <td>音频每 80ms +1；视频按实际时间戳映射至 80ms 刻度</td>
        <td>音频同 T；视频为帧内行坐标</td>
        <td>音频同 T；视频为帧内列坐标</td>
        <td>原生任意时长视听对齐</td>
      </tr>
    </tbody>
  </table>
</div>
{% endraw %}

---

## 五、模块四：Thinker（多模态理解与推理主干，30B-A3B MoE）

Thinker 是整个系统的认知中枢，由 **Qwen3-30B-A3B** 语言骨干初始化，在保持与同尺寸纯文本/纯视觉模型同等能力的前提下，承担全模态融合理解、逻辑推理（Thinking 版本支持显式 `<think>` 思维链）与流式文本生成。

### 5.1 48 层细粒度稀疏 MoE 主干

- **网络深度与维度**：48 层解码器，隐藏维度 `hidden_size = 2048`，最大位置编码 `65,536`（S3 长上下文训练长度 `32,768`），词表大小 `152,064`（含 151,643 个常规 Byte-level BPE Token 及音视频/TTS 控制符）。
- **注意力层**：Grouped-Query Attention（GQA），**32 个 Q 头 / 4 个 KV 头**，`head_dim = 128`，启用 **QK-Norm** 稳定深层多模态训练，RoPE 基频 `rope_theta = 1,000,000`。
- **MoE FFN 层**：全部 48 层均为稀疏 MoE（无稠密 MLP 层，无共享专家），每层包含 **128 个路由专家**，每个 Token 激活 **Top-8** 专家（`moe_intermediate_size = 768`，SwiGLU 激活，`norm_topk_prob = true`）。每个 Token 实际仅激活约 **3B** 参数，大幅降低了多路并发推理时的显存带宽压力。

### 5.2 架构精髓：Thinker → Talker 的“文本表征解耦”设计

在 Qwen2.5-Omni 中，Talker 直接消费 Thinker 输出的**高层文本隐藏状态（Hidden States）**；而 Qwen3-Omni 做出了一个极具工程洞察力的架构改动——**Talker 不再消费 Thinker 的文本隐藏状态，只接收两路信号**：

1. **多模态视听特征直通**：直接继承 Thinker 中间层（如 `accept_hidden_layer = 18`）的音频/视频高维表征，保留说话人原始副语言特征（例如语音翻译时保留原声的情绪、语气与韵律）。
2. **离散文本 Token 通道**：Thinker 生成的文本先解码为离散文本 Token，再传入 Talker 自己的词嵌入层。

为什么要做这一步“解耦”？论文给出了三个关键理由：
- **信息等价性**：对于纯文本内容，离散 Token 与 Embedding 在语义上已基本等价，传高维 Hidden State 并无额外收益；
- **系统可控性与外部介入**：因为中间是标准离散文本，外部工程系统（**RAG 检索、Function Calling 工具调用、敏感词/安全过滤器、数字/专有名词播报规范化**）可以直接对 Thinker 的文本输出做拦截或改写，再喂给 Talker 实时朗读；
- **独立双 System Prompt**：Thinker 与 Talker 可以配置各自独立的 System Prompt——Thinker 专注决定“**说什么**”（人设、知识、思考深度），Talker 专注决定“**怎么说**”（音色、语速、情绪、播报风格）。

{% raw %}
<div class="qo3-wrap">
  <div class="qo3-title">
    <strong>图 5：Thinker 48 层 MoE 主干与 Thinker→Talker 双通道解耦桥接机制</strong>
    <span class="qo3-badge">48L MoE (128E Top-8) · 文本解耦 · 独立双 System Prompt</span>
  </div>
  <svg class="qo3-svg" viewBox="0 0 960 320" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="tk-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/>
      </marker>
      <marker id="tk-arr-purple" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#7c3aed"/>
      </marker>
      <marker id="tk-arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/>
      </marker>
    </defs>

    <!-- Left: Thinker 48L Block Detail -->
    <rect x="16" y="20" width="380" height="280" rx="10" fill="#eff6ff" stroke="#60a5fa" stroke-width="1.5"/>
    <text x="206" y="44" text-anchor="middle" font-size="13" font-weight="700" fill="#1d4ed8">Thinker 单层结构（×48 层 · 30B-A3B）</text>

    <!-- Layer Flow inside Thinker -->
    <rect x="34" y="60" width="344" height="44" rx="7" fill="#ffffff" stroke="#93c5fd"/>
    <text x="206" y="79" text-anchor="middle" font-size="11" font-weight="700" fill="#1e3a8a">RMSNorm → GQA (32 Q / 4 KV, head_dim=128)</text>
    <text x="206" y="95" text-anchor="middle" font-size="9.5" fill="#475569">QK-Norm 稳定训练 + 交错式 TM-RoPE [24, 20, 20]</text>

    <line x1="206" y1="104" x2="206" y2="122" stroke="#2563eb" stroke-width="1.6" marker-end="url(#tk-arr-blue)"/>

    <rect x="34" y="126" width="344" height="84" rx="7" fill="#fff7ed" stroke="#fb923c" stroke-width="1.3"/>
    <text x="206" y="146" text-anchor="middle" font-size="11" font-weight="700" fill="#9a3412">RMSNorm → Sparse MoE FFN（128 专家选 8）</text>
    <rect x="48" y="156" width="90" height="40" rx="5" fill="#ffedd5" stroke="#fdba74"/>
    <text x="93" y="173" text-anchor="middle" font-size="9.5" font-weight="700" fill="#9a3412">Softmax Router</text>
    <text x="93" y="187" text-anchor="middle" font-size="8.5" fill="#c2410c">norm_topk_prob</text>

    <rect x="148" y="156" width="118" height="40" rx="5" fill="#ffffff" stroke="#fb923c"/>
    <text x="207" y="173" text-anchor="middle" font-size="9.5" font-weight="700" fill="#9a3412">Top-8 SwiGLU</text>
    <text x="207" y="187" text-anchor="middle" font-size="8.5" class="mono" fill="#c2410c">d_ff = 768 / expert</text>

    <rect x="276" y="156" width="88" height="40" rx="5" fill="#ffedd5" stroke="#fdba74"/>
    <text x="320" y="173" text-anchor="middle" font-size="9.5" font-weight="700" fill="#9a3412">加权汇聚</text>
    <text x="320" y="187" text-anchor="middle" font-size="8.5" fill="#c2410c">激活仅 ~3B</text>

    <line x1="206" y1="210" x2="206" y2="230" stroke="#2563eb" stroke-width="1.6" marker-end="url(#tk-arr-blue)"/>

    <rect x="34" y="234" width="164" height="48" rx="7" fill="#f3e8ff" stroke="#a855f7"/>
    <text x="116" y="254" text-anchor="middle" font-size="10.5" font-weight="700" fill="#6b21a8">中间层视听特征抽取</text>
    <text x="116" y="270" text-anchor="middle" font-size="9" class="mono" fill="#7e22ce">e.g. accept_hidden_layer</text>

    <rect x="214" y="234" width="164" height="48" rx="7" fill="#1d4ed8"/>
    <text x="296" y="254" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff">LM Head (Vocab 152K)</text>
    <text x="296" y="270" text-anchor="middle" font-size="9" fill="#dbeafe">流式采样离散文本 Token</text>

    <!-- Middle: Decoupled Bridge -->
    <!-- Upper Path: Multimodal Features -->
    <path d="M 396 86 L 700 86" fill="none" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#tk-arr-purple)"/>
    <rect x="442" y="42" width="218" height="74" rx="8" fill="#faf5ff" stroke="#c084fc" stroke-width="1.4"/>
    <text x="551" y="63" text-anchor="middle" font-size="11" font-weight="700" fill="#6b21a8">通道 A：多模态高维特征直通</text>
    <text x="551" y="81" text-anchor="middle" font-size="9.5" fill="#7e22ce">保留原音频韵律、音色、情绪与视觉语境</text>
    <text x="551" y="98" text-anchor="middle" font-size="9.5" fill="#7e22ce">（不包含 Thinker 文本隐藏状态）</text>

    <!-- Lower Path: Discrete Text + Middleware -->
    <path d="M 378 258 L 438 258" fill="none" stroke="#2563eb" stroke-width="2" marker-end="url(#tk-arr-blue)"/>
    <rect x="442" y="164" width="218" height="132" rx="8" fill="#fefce8" stroke="#eab308" stroke-width="1.5"/>
    <text x="551" y="186" text-anchor="middle" font-size="11" font-weight="700" fill="#854d0e">通道 B：离散文本流（可介入层）</text>
    <rect x="456" y="198" width="190" height="24" rx="4" fill="#ffffff" stroke="#fde047"/>
    <text x="551" y="214" text-anchor="middle" font-size="9.5" fill="#713f12">RAG 检索 / Function Calling 结果注入</text>
    <rect x="456" y="228" width="190" height="24" rx="4" fill="#ffffff" stroke="#fde047"/>
    <text x="551" y="244" text-anchor="middle" font-size="9.5" fill="#713f12">内容安全过滤 / 合规改写</text>
    <rect x="456" y="258" width="190" height="24" rx="4" fill="#ffffff" stroke="#fde047"/>
    <text x="551" y="274" text-anchor="middle" font-size="9.5" fill="#713f12">Thinking 模型剥离 &lt;think&gt; 仅播报正文</text>

    <path d="M 660 230 L 700 230" fill="none" stroke="#d97706" stroke-width="2.2" marker-end="url(#tk-arr-amber)"/>

    <!-- Right: Talker Receiver -->
    <rect x="704" y="20" width="240" height="280" rx="10" fill="#faf5ff" stroke="#a855f7" stroke-width="1.6"/>
    <text x="824" y="46" text-anchor="middle" font-size="13" font-weight="700" fill="#6b21a8">Talker 接收端 (3B-A0.3B)</text>

    <rect x="720" y="64" width="208" height="50" rx="7" fill="#ffffff" stroke="#c084fc"/>
    <text x="824" y="84" text-anchor="middle" font-size="10.5" font-weight="700" fill="#6b21a8">视听特征投影融合</text>
    <text x="824" y="100" text-anchor="middle" font-size="9.5" fill="#7e22ce">支撑跨模态一致语音表达</text>

    <rect x="720" y="128" width="208" height="52" rx="7" fill="#f3e8ff" stroke="#a855f7"/>
    <text x="824" y="149" text-anchor="middle" font-size="10.5" font-weight="700" fill="#581c87">Talker 独立 System Prompt</text>
    <text x="824" y="166" text-anchor="middle" font-size="9.5" fill="#7e22ce">自由指定音色 (Chelsie/Ethan) 与情绪</text>

    <rect x="720" y="194" width="208" height="88" rx="7" fill="#7c3aed"/>
    <text x="824" y="220" text-anchor="middle" font-size="11.5" font-weight="700" fill="#ffffff">离散文本重嵌入 + 流式合成</text>
    <text x="824" y="240" text-anchor="middle" font-size="9.5" fill="#ede9fe">边接收 Thinker 流式输出文本</text>
    <text x="824" y="256" text-anchor="middle" font-size="9.5" fill="#ede9fe">边以 12.5 Hz 生成多码本语音</text>
  </svg>
</div>
{% endraw %}

---

## 六、模块五：Talker（3B-A0.3B MoE）与 MTP 残差码本预测器（80M）

语音信号包含极其丰富的声学细节（语义、音色、基频、语调、呼吸停顿、背景声等）。如果只用单层离散码本（Single-Codebook），单帧信息容量有限，往往必须依赖后端沉重的扩散模型（DiT）来“脑补”丢失的声学细节，从而拖慢首包延迟。

Qwen3-Omni 的核心突破在于**转向多码本 RVQ（残差矢量量化，16 层码本、12.5 Hz 帧率）表征**，并设计了 **Talker 主干 + MTP 模块** 的两级分层自回归解码机制：

### 6.1 分层自回归工作流（每帧 80 ms）

在每一个时间步 $t$（对应 80 ms 语音）：

1. **特征聚合输入**：Talker 将上一帧 $t-1$ 已经生成的全部码本嵌入求和/聚合，并与当前流式文本表征、历史多模态上下文拼接。
2. **Talker 主干（3B-A0.3B MoE）预测 $c_0^{(t)}$**：经过轻量化稀疏 MoE Transformer 计算出当前帧的隐藏状态 $h^{(t)}$，通过线性分类头预测**第 0 层主码本 $c_0^{(t)}$**（主要承载语言语义与核心韵律）。
3. **MTP 模块（80M Dense Transformer）预测残差码本 $c_1^{(t)} \dots c_{15}^{(t)}$**：以 $h^{(t)}$ 和 $c_0^{(t)}$ 为条件，超轻量级的 MTP 模块以**固定步数自回归**方式依次补全当前帧剩余的 15 层声学残差码本。
4. **双路分发**：当前帧完整的 16 层码本立即送往 **Code2Wav** 合成 80 ms 波形，同时聚合成下一帧输入反馈给 Talker。

### 6.2 为什么 MTP 仅 80M 却如此高效？

- **固定步数 = 固定 KV Cache**：MTP 每次只做固定步数（15 步）的深度轴自回归，不随对话长度增长，因此可以预先分配**静态固定显存的 KV Cache**。
- **极度适配 `torch.compile` + CUDA Graph**：80M 稠密小模型的显存带宽占用极低，配合 CUDA Graph 消除 Kernel Launch 开销后，单并发下每帧耗时仅 **14 ms**，6 并发批处理下也仅微增至 **18 ms**。

{% raw %}
<div class="qo3-wrap">
  <div class="qo3-title">
    <strong>图 6：Talker (3B-A0.3B) + MTP (80M) 分层多码本自回归时序图</strong>
    <span class="qo3-badge qo3-badge-purple">12.5 Hz (80ms/帧) · 16 层 RVQ 码本 · 固定 KV Cache + CUDA Graph</span>
  </div>
  <svg class="qo3-svg" viewBox="0 0 960 350" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="mtp-arr-p" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#7c3aed"/>
      </marker>
      <marker id="mtp-arr-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/>
      </marker>
      <marker id="mtp-arr-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"/>
      </marker>
    </defs>

    <!-- Time Axis Header -->
    <text x="160" y="26" text-anchor="middle" font-size="12" font-weight="700" fill="#475569">帧 t - 1（前 80ms）</text>
    <text x="480" y="26" text-anchor="middle" font-size="12" font-weight="700" fill="#6b21a8">当前帧 t（80ms 完整解码细节）</text>
    <text x="820" y="26" text-anchor="middle" font-size="12" font-weight="700" fill="#475569">帧 t + 1（下 80ms）</text>

    <!-- Frame t-1 compact column -->
    <rect x="36" y="42" width="248" height="278" rx="10" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1.3"/>
    <rect x="54" y="64" width="212" height="58" rx="7" fill="#ffffff" stroke="#94a3b8"/>
    <text x="160" y="88" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">Talker MoE (3B-A0.3B)</text>
    <text x="160" y="106" text-anchor="middle" font-size="9.5" fill="#64748b">输出 h(t-1) → 预测 c₀(t-1)</text>

    <line x1="160" y1="122" x2="160" y2="146" stroke="#7c3aed" stroke-width="1.6" marker-end="url(#mtp-arr-p)"/>

    <rect x="54" y="150" width="212" height="62" rx="7" fill="#fffbeb" stroke="#fbbf24"/>
    <text x="160" y="174" text-anchor="middle" font-size="11" font-weight="700" fill="#92400e">MTP (80M) 补全残差码本</text>
    <text x="160" y="194" text-anchor="middle" font-size="9.5" class="mono" fill="#b45309">c₁(t-1), c₂(t-1), ..., c₁₅(t-1)</text>

    <line x1="160" y1="212" x2="160" y2="236" stroke="#d97706" stroke-width="1.6" marker-end="url(#mtp-arr-a)"/>

    <rect x="54" y="240" width="212" height="60" rx="7" fill="#7c3aed"/>
    <text x="160" y="264" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">16 码本嵌入求和聚合</text>
    <text x="160" y="284" text-anchor="middle" font-size="9.5" class="mono" fill="#ede9fe">E_agg(t-1) = Σ Emb(c_k)</text>

    <!-- Feedback Arrow t-1 -> t -->
    <path d="M 266 270 L 304 270 L 304 92 L 332 92" fill="none" stroke="#7c3aed" stroke-width="2" marker-end="url(#mtp-arr-p)"/>

    <!-- Frame t detailed column -->
    <rect x="336" y="42" width="328" height="278" rx="10" fill="#faf5ff" stroke="#a855f7" stroke-width="1.8"/>

    <!-- Talker Backbone in t -->
    <rect x="354" y="58" width="292" height="68" rx="8" fill="#ffffff" stroke="#7c3aed" stroke-width="1.4"/>
    <text x="500" y="79" text-anchor="middle" font-size="11.5" font-weight="700" fill="#581c87">Step 1: Talker MoE (3B-A0.3B)</text>
    <text x="500" y="96" text-anchor="middle" font-size="9.5" fill="#6b21a8">输入：E_agg(t-1) + 流式文本 + 视听上下文</text>
    <text x="500" y="113" text-anchor="middle" font-size="10" font-weight="700" class="mono" fill="#7c3aed">输出隐状态 h(t) &amp; Linear Head → c₀(t)</text>

    <line x1="500" y1="126" x2="500" y2="146" stroke="#7c3aed" stroke-width="1.8" marker-end="url(#mtp-arr-p)"/>

    <!-- MTP depth-wise AR inside t -->
    <rect x="354" y="150" width="292" height="92" rx="8" fill="#fffbeb" stroke="#f59e0b" stroke-width="1.5"/>
    <text x="500" y="170" text-anchor="middle" font-size="11.5" font-weight="700" fill="#92400e">Step 2: MTP 固定步数自回归 (80M Dense)</text>
    <!-- Mini codebook chain -->
    <rect x="366" y="182" width="44" height="28" rx="5" fill="#7c3aed"/>
    <text x="388" y="200" text-anchor="middle" font-size="10" font-weight="700" fill="#ffffff">c₀</text>
    <line x1="410" y1="196" x2="424" y2="196" stroke="#d97706" stroke-width="1.5" marker-end="url(#mtp-arr-a)"/>

    <rect x="428" y="182" width="44" height="28" rx="5" fill="#f59e0b"/>
    <text x="450" y="200" text-anchor="middle" font-size="10" font-weight="700" fill="#ffffff">c₁</text>
    <line x1="472" y1="196" x2="486" y2="196" stroke="#d97706" stroke-width="1.5" marker-end="url(#mtp-arr-a)"/>

    <rect x="490" y="182" width="44" height="28" rx="5" fill="#f59e0b"/>
    <text x="512" y="200" text-anchor="middle" font-size="10" font-weight="700" fill="#ffffff">c₂</text>
    <text x="554" y="200" text-anchor="middle" font-size="12" font-weight="700" fill="#b45309">···</text>

    <rect x="574" y="182" width="58" height="28" rx="5" fill="#d97706"/>
    <text x="603" y="200" text-anchor="middle" font-size="10" font-weight="700" fill="#ffffff">c₁₅</text>

    <text x="500" y="230" text-anchor="middle" font-size="9.5" fill="#b45309">由粗到细补齐音色、齿音、气声与高频声学细节（~14ms）</text>

    <line x1="500" y1="242" x2="500" y2="260" stroke="#059669" stroke-width="1.8" marker-end="url(#mtp-arr-g)"/>

    <!-- Immediate Code2Wav dispatch -->
    <rect x="354" y="264" width="292" height="44" rx="7" fill="#059669"/>
    <text x="500" y="283" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">Step 3: 立即送入 Code2Wav 渲染 80ms 波形</text>
    <text x="500" y="299" text-anchor="middle" font-size="9.5" fill="#d1fae5">无需等待 t+1 帧 · 同时聚合 E_agg(t) 推进下一帧</text>

    <!-- Arrow t -> t+1 -->
    <path d="M 646 286 L 686 286 L 686 92 L 714 92" fill="none" stroke="#7c3aed" stroke-width="2" marker-end="url(#mtp-arr-p)"/>

    <!-- Frame t+1 compact column -->
    <rect x="718" y="42" width="226" height="278" rx="10" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1.3"/>
    <rect x="734" y="64" width="194" height="58" rx="7" fill="#ffffff" stroke="#94a3b8"/>
    <text x="831" y="88" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">Talker MoE (3B-A0.3B)</text>
    <text x="831" y="106" text-anchor="middle" font-size="9.5" fill="#64748b">消费 E_agg(t) → 预测 c₀(t+1)</text>

    <line x1="831" y1="122" x2="831" y2="146" stroke="#7c3aed" stroke-width="1.6" marker-end="url(#mtp-arr-p)"/>

    <rect x="734" y="150" width="194" height="62" rx="7" fill="#fffbeb" stroke="#fbbf24"/>
    <text x="831" y="174" text-anchor="middle" font-size="11" font-weight="700" fill="#92400e">MTP (80M) 补全残差</text>
    <text x="831" y="194" text-anchor="middle" font-size="9.5" class="mono" fill="#b45309">c₁(t+1) ... c₁₅(t+1)</text>

    <line x1="831" y1="212" x2="831" y2="236" stroke="#059669" stroke-width="1.6" marker-end="url(#mtp-arr-g)"/>

    <rect x="734" y="240" width="194" height="60" rx="7" fill="#ecfdf5" stroke="#10b981"/>
    <text x="831" y="264" text-anchor="middle" font-size="11" font-weight="700" fill="#065f46">持续流式输出下一个 80ms</text>
    <text x="831" y="284" text-anchor="middle" font-size="9.5" fill="#047857">RTF 仅 0.47 ~ 0.66（远低于 1）</text>
  </svg>
</div>
{% endraw %}

---

## 七、模块六：Code2Wav 流式因果声码器（200M ConvNet）

由于多码本 RVQ（16 层码本）本身已经完整编码了语音的语义与精细声学纹理，波形重建阶段不再需要做复杂的“去噪生成”。Qwen3-Omni 借此完成了流式语音合成最关键的一刀：**用约 200M 参数的轻量级因果卷积网络（Causal ConvNet）彻底替换了 Qwen2.5-Omni 的 Block-wise DiT（扩散 Transformer）**。

### 7.1 Left-Context-Only：从“攒块等待”到“首帧即播”

- **Qwen2.5-Omni（Block-wise DiT）的瓶颈**：必须先等 Talker 连续吐出足够多帧组成一个完整 Block（包含右侧未来上下文），再执行多步扩散迭代采样（Diffusion Sampling）才能输出第一段声音，首包延迟和算力开销都居高不下。
- **Qwen3-Omni（Code2Wav Causal ConvNet）的突破**：
  1. **内部流水线**：多码本嵌入求和 (`code_embedding`) → 轻量级因果前置 Transformer (`pre_transformer`) → 多级因果转置卷积上采样与残差卷积解码块 (`upsample` + `decoder`)，将 12.5 Hz 帧率精确上采样 **1920×** 至 **24 kHz** 原始波形（$12.5 \times 1920 = 24{,}000$）。
  2. **仅左上下文（Left-Context-Only）**：所有卷积与注意力均严格因果，零未来帧前瞻（Zero Lookahead）。只要 Talker + MTP 吐出**第 1 帧**多码本编码，Code2Wav 立刻在 **3 ms** 内渲染出前 80 ms 的音频波形。
  3. **硬件极致友好**：纯卷积结构在 GPU / NPU 上拥有最成熟的硬件加速库支持，配合 vLLM-Omni 等框架的 CUDA Graph 分桶（Bucketed CUDA Graph）批处理，6 并发下每帧耗时仍仅 **5 ms**。

{% raw %}
<div class="qo3-wrap">
  <div class="qo3-title">
    <strong>图 7：声码器范式对比 — Qwen2.5-Omni Block-wise DiT vs Qwen3-Omni 因果 ConvNet (Code2Wav)</strong>
    <span class="qo3-badge qo3-badge-amber">200M Causal ConvNet · 1920× 上采样至 24kHz · 3ms/帧</span>
  </div>
  <svg class="qo3-svg" viewBox="0 0 960 300" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="c2w-arr-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/>
      </marker>
      <marker id="c2w-arr-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"/>
      </marker>
    </defs>

    <!-- Top Row: Qwen2.5-Omni Block-wise DiT -->
    <rect x="14" y="16" width="932" height="118" rx="10" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.4"/>
    <text x="30" y="38" font-size="12" font-weight="700" fill="#991b1b">旧方案：Qwen2.5-Omni（单码本 + Block-wise DiT 扩散声码器）</text>

    <rect x="30" y="50" width="230" height="66" rx="7" fill="#ffffff" stroke="#f87171"/>
    <text x="145" y="72" text-anchor="middle" font-size="11" font-weight="700" fill="#991b1b">等待攒满完整 Block</text>
    <text x="145" y="90" text-anchor="middle" font-size="9.5" fill="#b91c1c">需要多帧右上下文（Lookahead）</text>
    <text x="145" y="106" text-anchor="middle" font-size="9.5" fill="#7f1d1d">[f₁, f₂, ..., f_B] 攒齐才启动</text>

    <line x1="260" y1="83" x2="294" y2="83" stroke="#dc2626" stroke-width="1.8" marker-end="url(#c2w-arr-r)"/>

    <rect x="298" y="50" width="276" height="66" rx="7" fill="#fee2e2" stroke="#ef4444"/>
    <text x="436" y="72" text-anchor="middle" font-size="11" font-weight="700" fill="#991b1b">多步迭代 DiT 去噪采样</text>
    <text x="436" y="90" text-anchor="middle" font-size="9.5" fill="#b91c1c">计算 FLOPs 高 · 串行多步迭代</text>
    <text x="436" y="106" text-anchor="middle" font-size="9.5" fill="#7f1d1d">高并发下显存带宽与延迟压力大</text>

    <line x1="574" y1="83" x2="608" y2="83" stroke="#dc2626" stroke-width="1.8" marker-end="url(#c2w-arr-r)"/>

    <rect x="612" y="50" width="318" height="66" rx="7" fill="#ffffff" stroke="#f87171"/>
    <text x="771" y="74" text-anchor="middle" font-size="11.5" font-weight="700" fill="#b91c1c">首包延迟高（需叠加攒块 + 扩散耗时）</text>
    <text x="771" y="96" text-anchor="middle" font-size="10" fill="#7f1d1d">单轨码本信息量有限，极度依赖声码器补全音质</text>

    <!-- Bottom Row: Qwen3-Omni Code2Wav Causal ConvNet -->
    <rect x="14" y="150" width="932" height="134" rx="10" fill="#ecfdf5" stroke="#34d399" stroke-width="1.6"/>
    <text x="30" y="172" font-size="12" font-weight="700" fill="#065f46">新方案：Qwen3-Omni Code2Wav（16 码本 + 200M 因果卷积声码器，首帧即播）</text>

    <rect x="30" y="186" width="150" height="82" rx="7" fill="#ffffff" stroke="#10b981"/>
    <text x="105" y="208" text-anchor="middle" font-size="11" font-weight="700" fill="#065f46">单帧 16 码本</text>
    <text x="105" y="226" text-anchor="middle" font-size="9.5" class="mono" fill="#047857">[c₀, c₁, ..., c₁₅]</text>
    <text x="105" y="244" text-anchor="middle" font-size="9.5" fill="#059669">第 1 帧到达即触发</text>
    <text x="105" y="260" text-anchor="middle" font-size="9" fill="#64748b">零未来帧等待</text>

    <line x1="180" y1="227" x2="206" y2="227" stroke="#059669" stroke-width="1.8" marker-end="url(#c2w-arr-g)"/>

    <rect x="210" y="186" width="184" height="82" rx="7" fill="#d1fae5" stroke="#059669"/>
    <text x="302" y="208" text-anchor="middle" font-size="11" font-weight="700" fill="#065f46">Code Emb + 因果前置</text>
    <text x="302" y="226" text-anchor="middle" font-size="9.5" fill="#047857">多码本查表求和</text>
    <text x="302" y="244" text-anchor="middle" font-size="9.5" fill="#047857">因果 Pre-Transformer</text>
    <text x="302" y="260" text-anchor="middle" font-size="9" fill="#065f46">仅看左侧历史上下文</text>

    <line x1="394" y1="227" x2="420" y2="227" stroke="#059669" stroke-width="1.8" marker-end="url(#c2w-arr-g)"/>

    <rect x="424" y="186" width="224" height="82" rx="7" fill="#ffffff" stroke="#059669" stroke-width="1.4"/>
    <text x="536" y="208" text-anchor="middle" font-size="11" font-weight="700" fill="#065f46">因果 ConvNet 上采样解码</text>
    <text x="536" y="226" text-anchor="middle" font-size="9.5" class="mono" fill="#047857">12.5 Hz × 1920 → 24 kHz</text>
    <text x="536" y="244" text-anchor="middle" font-size="9.5" fill="#059669">单步前向（无扩散迭代）</text>
    <text x="536" y="260" text-anchor="middle" font-size="9.5" font-weight="700" fill="#065f46">CUDA Graph 批处理加速</text>

    <line x1="648" y1="227" x2="674" y2="227" stroke="#059669" stroke-width="1.8" marker-end="url(#c2w-arr-g)"/>

    <rect x="678" y="186" width="252" height="82" rx="7" fill="#059669"/>
    <text x="804" y="212" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">首帧 80ms 波形即刻出声</text>
    <text x="804" y="234" text-anchor="middle" font-size="10.5" class="mono" fill="#d1fae5">1 并发 3 ms · 6 并发 5 ms</text>
    <text x="804" y="254" text-anchor="middle" font-size="9.5" fill="#a7f3d0">端到端音质超越 DiT，算力极低</text>
  </svg>
</div>
{% endraw %}

---

## 八、流式异步预填充、并发延迟拆解与训练体系

### 8.1 分块异步预填充（Chunked Asynchronous Prefilling）

在实时音视频对话中，用户输入是一段持续流入的音视频流。Qwen3-Omni 保留并强化了**分块异步预填充**机制：

- 音频编码器（AuT）与视觉编码器沿时间维逐块输出特征 Chunk；
- 当 Thinker 完成第 $i$ 块的 Prefill 后，立刻将高维表征**异步推送给 Talker** 执行第 $i$ 块的 Prefill，同时 Thinker 自己并行推进第 $i+1$ 块的 Prefill；
- 如此流水线重叠（Pipelining）后，当用户说完最后一句话（尾包到达）时，绝大部分上下文早已完成预填充，大幅压缩 Thinker 与 Talker 的 TTFT（Time-To-First-Token）。

### 8.2 端到端首包延迟与高并发 RTF 拆解

论文在 vLLM 框架下（对 MTP 与 Code2Wav 开启 `torch.compile` 和 CUDA Graph）测算了 1 / 4 / 6 并发下的理论首包延迟与实时率（RTF）。由于 Talker 以 12.5 Hz 工作，**每生成 1 个语音帧就能合成 80 ms 语音**，因此只要单步总耗时（Thinker + Talker + MTP + Code2Wav）小于 80 ms（即 $\text{RTF} < 1$），就能保证音频播放丝滑不断流：

{% raw %}
<div class="qo3-wrap">
  <div class="qo3-title">
    <strong>图 8：Qwen3-Omni-30B-A3B 音频首包延迟分项拆解（1 / 4 / 6 并发，单位：ms）</strong>
    <span class="qo3-badge">vLLM + torch.compile + CUDA Graph · RTF 全程 &lt; 0.67</span>
  </div>

  <!-- 1 Concurrency: 72 + 88 + 57 + 14 + 3 = 234ms -->
  <div class="qo3-lat-row">
    <div class="qo3-lat-label">1 并发（音频）<span>RTF = 0.47</span></div>
    <div class="qo3-lat-track">
      <div class="qo3-lat-seg" style="width:6.1%; background:#0d9488;" title="尾包预处理 72ms">72</div>
      <div class="qo3-lat-seg" style="width:7.5%; background:#2563eb;" title="Thinker TTFT 88ms">88</div>
      <div class="qo3-lat-seg" style="width:4.9%; background:#7c3aed;" title="Talker TTFT 57ms">57</div>
      <div class="qo3-lat-seg" style="width:1.6%; background:#f59e0b;" title="MTP 14ms"></div>
      <div class="qo3-lat-seg" style="width:0.8%; background:#ea580c;" title="Code2Wav 3ms"></div>
    </div>
    <div class="qo3-lat-total">234 ms</div>
  </div>

  <!-- 4 Concurrency: 94 + 468 + 145 + 16 + 5 = 728ms -->
  <div class="qo3-lat-row">
    <div class="qo3-lat-label">4 并发（音频）<span>RTF = 0.56</span></div>
    <div class="qo3-lat-track">
      <div class="qo3-lat-seg" style="width:8.0%; background:#0d9488;">94</div>
      <div class="qo3-lat-seg" style="width:39.9%; background:#2563eb;">Thinker 468ms</div>
      <div class="qo3-lat-seg" style="width:12.4%; background:#7c3aed;">145</div>
      <div class="qo3-lat-seg" style="width:1.6%; background:#f59e0b;"></div>
      <div class="qo3-lat-seg" style="width:0.8%; background:#ea580c;"></div>
    </div>
    <div class="qo3-lat-total">728 ms</div>
  </div>

  <!-- 6 Concurrency: 100 + 673 + 376 + 18 + 5 = 1172ms -->
  <div class="qo3-lat-row">
    <div class="qo3-lat-label">6 并发（音频）<span>RTF = 0.66</span></div>
    <div class="qo3-lat-track">
      <div class="qo3-lat-seg" style="width:8.5%; background:#0d9488;">100</div>
      <div class="qo3-lat-seg" style="width:57.4%; background:#2563eb;">Thinker TTFT 673ms</div>
      <div class="qo3-lat-seg" style="width:32.1%; background:#7c3aed;">Talker TTFT 376ms</div>
      <div class="qo3-lat-seg" style="width:1.5%; background:#f59e0b;"></div>
      <div class="qo3-lat-seg" style="width:0.5%; background:#ea580c;"></div>
    </div>
    <div class="qo3-lat-total">1172 ms</div>
  </div>

  <div class="qo3-legend">
    <span class="qo3-legend-item"><span class="qo3-swatch" style="background:#0d9488;"></span>尾包预处理（音频/视觉编码）</span>
    <span class="qo3-legend-item"><span class="qo3-swatch" style="background:#2563eb;"></span>Thinker TTFT</span>
    <span class="qo3-legend-item"><span class="qo3-swatch" style="background:#7c3aed;"></span>Talker TTFT</span>
    <span class="qo3-legend-item"><span class="qo3-swatch" style="background:#f59e0b;"></span>MTP (14/16/18 ms)</span>
    <span class="qo3-legend-item"><span class="qo3-swatch" style="background:#ea580c;"></span>Code2Wav (3/5/5 ms)</span>
  </div>

  <table class="qo3-mini-table">
    <thead>
      <tr>
        <th>指标（Qwen3-Omni-30B-A3B）</th>
        <th>1 并发</th>
        <th>4 并发</th>
        <th>6 并发</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>总首包延迟（音频 / 视频）</strong></td>
        <td><strong>234 ms / 547 ms</strong></td>
        <td>728 ms / 1517 ms</td>
        <td>1172 ms / 2284 ms</td>
      </tr>
      <tr>
        <td><strong>Thinker 生成速率 (TPS)</strong></td>
        <td>75 tokens/s</td>
        <td>63 tokens/s</td>
        <td>53 tokens/s</td>
      </tr>
      <tr>
        <td><strong>Talker 生成速率 (TPS)</strong></td>
        <td>140 tokens/s</td>
        <td>125 tokens/s</td>
        <td>110 tokens/s</td>
      </tr>
      <tr>
        <td><strong>实时因子 (Generation RTF)</strong></td>
        <td><span class="qo3-pill qo3-pill-ok">0.47 (&lt; 1)</span></td>
        <td><span class="qo3-pill qo3-pill-ok">0.56 (&lt; 1)</span></td>
        <td><span class="qo3-pill qo3-pill-ok">0.66 (&lt; 1)</span></td>
      </tr>
    </tbody>
  </table>
</div>
{% endraw %}

### 8.3 实现“无模态退化”的训练体系

Qwen3-Omni 证明单一全模态模型可以不牺牲单模态精度，其背后是一套克制且严谨的分阶段训练流水线：

1. **三阶段预训练（Pretraining）**：
   - **S1 编码器对齐阶段**：冻结 Qwen3 LLM，分别训练视觉与音频分支（先训 Adapter 再训 Encoder）。团队特别指出，**放弃了旧版“冻结 LLM 同时联合训练 Encoder + Adapter”的做法**，因为这会迫使 Encoder 去“代偿”冻结 LLM 的局限，反而损伤感知表征能力。
   - **S2 通用全模态混训阶段**：全参数解冻，在约 **2T Tokens** 混合语料上联合训练——文本 `0.57T`、音频 `0.77T`、图像 `0.82T`、视频 `0.05T`、音视频 `0.05T`。从早期就将单模态与跨模态数据充分混合，是消除模态间互相干扰（Modality Trade-off）的关键。
   - **S3 长上下文扩展阶段**：最大序列长度从 `8,192` 扩展至 `32,768`，显著提高长音频与长视频数据比例。
2. **Thinker 三阶段后训练**：
   - 轻量 SFT（ChatML 格式覆盖纯文本/视觉/音频/混合对话）→ **强到弱蒸馏（Strong-to-Weak Distillation）**（先 Off-policy 响应蒸馏，再 On-policy KL 散度对齐教师模型 `Qwen3-32B` / `Qwen3-235B-A22B`）→ **GSPO 强化学习**（规则奖励用于数学/代码/指令遵循，LLM-as-a-Judge 模型奖励由 Qwen3 与 Qwen2.5-VL 分别把关通用与视觉任务）。
3. **Talker 四阶段后训练**：
   - 亿级多模态语音数据建立单调映射 → 高质量数据持续预训练（CPT）+ 长上下文训练以消除幻觉 → 多语种偏好对 **DPO** 优化泛化与稳定性 → 特定说话人音色微调（如开源内置的 `Chelsie` 与 `Ethan`）。
4. **开源衍生模型家族**：
   - `Qwen3-Omni-30B-A3B-Instruct`：主力全模态实时交互模型；
   - `Qwen3-Omni-30B-A3B-Thinking`：支持针对文本、图像、音频、视频进行显式多模态深度思考推理；
   - `Qwen3-Omni-30B-A3B-Captioner`：在精细音频描述语料上微调，填补开源社区通用、低幻觉音频 Captioner 的空白。

---

## 九、总结

Qwen3-Omni 的价值不仅在于在 36 项音频与音视频基准中拿下 32 项开源 SOTA、22 项综合 SOTA，更在于它交出了一份**工业级全模态实时交互模型的标准蓝图**：

- **感知侧**：用 20M 小时预训练的 **AuT（12.5 Hz + 动态窗口）** 和 **SigLIP2 + DeepStack** 打通高质量音视觉输入，再用交错式绝对时间 **TM-RoPE** 实现任意时长同步对齐；
- **认知侧**：用 **30B-A3B MoE Thinker** 与早期多模态混训守住文本/视觉单模态不退化的底线，并通过**文本解耦设计**打通 RAG、Agent 工具调用与双 System Prompt；
- **表达侧**：用 **3B-A0.3B Talker + 80M MTP 多码本自回归 + 200M 因果 ConvNet（Code2Wav）** 彻底抛弃高延迟扩散声码器，实现首帧即播、234 ms 超低首包与高并发下稳定的实时流式语音体验。
