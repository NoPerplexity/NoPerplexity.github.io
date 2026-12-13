---
title: "测试：在 Hexo 博客中内嵌纯 HTML/SVG 静态与交互式流程图"
date: 2026-12-13 12:30:00
tags:
  - Hexo
  - HTML
  - SVG
  - 测试
categories:
  - 博客
---

在之前的文章里，我们用 Mermaid 绘制了通信流程图，但在浏览器缩放或高分屏下容易遇到字体测宽不准、节点被压缩或边标签被截断的问题。其实 Hexo 的 Markdown 原生支持直接内嵌 **HTML + CSS + SVG**（甚至搭配原生 JavaScript 实现交互），不仅排版完全可控、零外部 CDN 依赖，还能做出可点击分步演示的动态图解。

本文作为一篇实战测试，在同一篇文章中分别内嵌一个**静态 HTML/SVG 流程图**和一个**可交互 4 步演示的 RDMA Write 流程图**，验证它们在当前博客主题（`hexo-theme-landscape`）与渲染链路下的实际效果。

<!-- more -->

<style>
.hf-card,.hf-card *,.hf-rdma,.hf-rdma *{box-sizing:border-box;}
.hf-card,.hf-rdma{margin:1.5em 0;padding:18px;background:#fafafa;border:1px solid #e1e4e8;border-radius:6px;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;color:#24292e;line-height:1.5;}
.hf-caption{font-size:13px;font-weight:600;color:#586069;margin-bottom:12px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;}
.hf-scroll{overflow-x:auto;-webkit-overflow-scrolling:touch;padding-bottom:4px;}
.hf-stack{min-width:620px;display:flex;flex-direction:column;align-items:center;gap:10px;}
.hf-host{width:100%;background:#ffffff;border:1px solid #d0d7de;border-radius:6px;padding:12px 14px;}
.hf-host-title{font-size:13px;font-weight:700;color:#1f2328;margin-bottom:10px;display:flex;align-items:center;gap:6px;}
.hf-dot{width:8px;height:8px;border-radius:50%;background:#258fb8;display:inline-block;}
.hf-row{display:flex;align-items:center;justify-content:space-between;gap:8px;}
.hf-node{flex:1;background:#f6f8fa;border:1px solid #d0d7de;border-radius:5px;padding:10px 10px;text-align:center;}
.hf-node-title{font-size:13px;font-weight:700;color:#1f2328;margin-bottom:4px;}
.hf-node-sub{font-size:12px;color:#57606a;margin-bottom:6px;}
.hf-badge{display:inline-block;font-size:11px;font-weight:600;padding:1px 7px;border-radius:10px;}
.hf-user{background:#e8f4f8;color:#1b6e8f;border:1px solid #b6dce9;}
.hf-kernel{background:#fef3e2;color:#9a5b13;border:1px solid #f4d29c;}
.hf-hw{background:#eaf7ee;color:#1e6b3a;border:1px solid #b7e1c4;}
.hf-arrow{flex:0 0 auto;display:flex;flex-direction:column;align-items:center;min-width:94px;}
.hf-arrow-label{font-size:11px;color:#444d56;font-weight:600;margin-bottom:2px;white-space:nowrap;}
.hf-bridge{display:flex;flex-direction:column;align-items:center;gap:4px;padding:2px 0;}
.hf-bridge-pill{font-size:12px;font-weight:600;color:#1b6e8f;background:#e8f4f8;border:1px solid #b6dce9;padding:4px 14px;border-radius:14px;white-space:nowrap;}
.hf-controls{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:14px;padding-bottom:12px;border-bottom:1px solid #e1e4e8;}
.hf-tabs{display:flex;flex-wrap:wrap;gap:6px;}
.hf-tab{appearance:none;border:1px solid #d0d7de;background:#ffffff;color:#24292e;font-size:12px;font-weight:600;padding:5px 10px;border-radius:4px;cursor:pointer;transition:all 0.15s ease;}
.hf-tab:hover{border-color:#258fb8;color:#258fb8;}
.hf-tab.is-active{background:#258fb8;border-color:#258fb8;color:#ffffff;}
.hf-actions{display:flex;gap:6px;}
.hf-btn{appearance:none;border:1px solid #d0d7de;background:#f6f8fa;color:#24292e;font-size:12px;font-weight:600;padding:5px 10px;border-radius:4px;cursor:pointer;}
.hf-btn:hover{background:#eaeef2;}
.hf-btn.is-playing{background:#1e6b3a;border-color:#1e6b3a;color:#ffffff;}
.hf-grid{min-width:620px;display:grid;grid-template-columns:1fr 180px 1fr;gap:12px;align-items:stretch;}
.hf-col{background:#ffffff;border:1px solid #d0d7de;border-radius:6px;padding:12px;display:flex;flex-direction:column;gap:8px;}
.hf-box{background:#f6f8fa;border:1.5px solid #d0d7de;border-radius:5px;padding:8px 10px;transition:all 0.2s ease;}
.hf-box.is-lit{background:#eef8fc;border-color:#258fb8;box-shadow:0 0 0 2px rgba(37,143,184,0.16);}
.hf-box.is-bypass{border-style:dashed;background:#fafbfc;color:#6e7781;}
.hf-box.is-bypass.is-lit-muted{border-color:#9a5b13;background:#fffaf0;color:#7a4b12;}
.hf-box-title{font-size:12px;font-weight:700;margin-bottom:2px;}
.hf-box-desc{font-size:11px;color:#57606a;}
.hf-mid{display:flex;flex-direction:column;justify-content:center;align-items:center;gap:12px;padding:6px 4px;}
.hf-link-card{width:100%;background:#ffffff;border:1.5px solid #d0d7de;border-radius:6px;padding:10px 8px;text-align:center;transition:all 0.2s ease;}
.hf-link-card.is-lit{background:#eef8fc;border-color:#258fb8;box-shadow:0 0 0 2px rgba(37,143,184,0.16);}
.hf-link-dir{font-size:12px;font-weight:700;color:#258fb8;margin-bottom:3px;}
.hf-link-text{font-size:11px;color:#444d56;}
.hf-explain{margin-top:12px;padding:10px 12px;background:#ffffff;border-left:4px solid #258fb8;border-radius:0 4px 4px 0;font-size:13px;color:#24292e;}
.hf-explain-head{font-weight:700;color:#1b6e8f;margin-bottom:2px;}
</style>

## 1. 示例一：纯 HTML/CSS + SVG 静态流程图（传统 TCP 4 KB 交付）

这张图直接用 Flexbox + 内联 SVG 箭头重绘了“传统 TCP 套接字交付 4 KB 数据”的完整路径。无论在桌面高分屏还是手机横滑浏览下，文字都不会被截断或等比压缩，同时还能用颜色徽章一眼区分**用户态**、**内核态**与**硬件网卡**：

<div class="hf-card">
  <div class="hf-caption">
    <span>传统 TCP 套接字交付 4 KB 数据全路径</span>
    <span>纯 HTML + CSS + 内联 SVG（零外部依赖）</span>
  </div>
  <div class="hf-scroll">
    <div class="hf-stack">
      <div class="hf-host">
        <div class="hf-host-title"><span class="hf-dot"></span>发送机 A</div>
        <div class="hf-row">
          <div class="hf-node">
            <div class="hf-node-title">A 应用缓冲区</div>
            <div class="hf-node-sub">4 KB 源数据</div>
            <span class="hf-badge hf-user">用户态</span>
          </div>
          <div class="hf-arrow">
            <div class="hf-arrow-label">1. send() 拷贝</div>
            <svg width="86" height="16" viewBox="0 0 86 16" aria-hidden="true">
              <line x1="2" y1="8" x2="76" y2="8" stroke="#258fb8" stroke-width="2"></line>
              <polygon points="75,3 84,8 75,13" fill="#258fb8"></polygon>
            </svg>
          </div>
          <div class="hf-node">
            <div class="hf-node-title">A 内核发送缓冲</div>
            <div class="hf-node-sub">CPU 跑 TCP 分段编号</div>
            <span class="hf-badge hf-kernel">内核态</span>
          </div>
          <div class="hf-arrow">
            <div class="hf-arrow-label">2. 本地 DMA 读</div>
            <svg width="86" height="16" viewBox="0 0 86 16" aria-hidden="true">
              <line x1="2" y1="8" x2="76" y2="8" stroke="#258fb8" stroke-width="2"></line>
              <polygon points="75,3 84,8 75,13" fill="#258fb8"></polygon>
            </svg>
          </div>
          <div class="hf-node">
            <div class="hf-node-title">A 网卡</div>
            <div class="hf-node-sub">封装以太网帧发送</div>
            <span class="hf-badge hf-hw">硬件网卡</span>
          </div>
        </div>
      </div>
      <div class="hf-bridge">
        <svg width="20" height="22" viewBox="0 0 20 22" aria-hidden="true">
          <line x1="10" y1="0" x2="10" y2="14" stroke="#258fb8" stroke-width="2"></line>
          <polygon points="5,13 10,21 15,13" fill="#258fb8"></polygon>
        </svg>
        <div class="hf-bridge-pill">3. 以太网帧经交换机（按 MAC 转发）</div>
        <svg width="20" height="22" viewBox="0 0 20 22" aria-hidden="true">
          <line x1="10" y1="0" x2="10" y2="14" stroke="#258fb8" stroke-width="2"></line>
          <polygon points="5,13 10,21 15,13" fill="#258fb8"></polygon>
        </svg>
      </div>
      <div class="hf-host">
        <div class="hf-host-title"><span class="hf-dot"></span>接收机 B</div>
        <div class="hf-row">
          <div class="hf-node">
            <div class="hf-node-title">B 网卡</div>
            <div class="hf-node-sub">收到以太网帧</div>
            <span class="hf-badge hf-hw">硬件网卡</span>
          </div>
          <div class="hf-arrow">
            <div class="hf-arrow-label">4. 本地 DMA 写</div>
            <svg width="86" height="16" viewBox="0 0 86 16" aria-hidden="true">
              <line x1="2" y1="8" x2="76" y2="8" stroke="#258fb8" stroke-width="2"></line>
              <polygon points="75,3 84,8 75,13" fill="#258fb8"></polygon>
            </svg>
          </div>
          <div class="hf-node">
            <div class="hf-node-title">B 内核接收队列</div>
            <div class="hf-node-sub">CPU 解析排序与回 ACK</div>
            <span class="hf-badge hf-kernel">内核态</span>
          </div>
          <div class="hf-arrow">
            <div class="hf-arrow-label">5. recv() 拷贝</div>
            <svg width="86" height="16" viewBox="0 0 86 16" aria-hidden="true">
              <line x1="2" y1="8" x2="76" y2="8" stroke="#258fb8" stroke-width="2"></line>
              <polygon points="75,3 84,8 75,13" fill="#258fb8"></polygon>
            </svg>
          </div>
          <div class="hf-node">
            <div class="hf-node-title">B 应用缓冲区</div>
            <div class="hf-node-sub">累计读满 4096 B</div>
            <span class="hf-badge hf-user">用户态</span>
          </div>
        </div>
      </div>
    </div>
  </div>
</div>

---

## 2. 示例二：可交互式 HTML 流程图（RDMA Write 4 步演示）

相比纯静态的图片或 Mermaid，直接内嵌 HTML + 原生 JS 还可以做成**交互式分步教学组件**。你可以点击下方的任意步骤按钮、点击“上一步 / 下一步”，或打开“自动播放”，观察每一步亮起的核心硬件对象与数据传输方向：

<div class="hf-rdma" id="hf-rdma-demo">
  <div class="hf-controls">
    <div class="hf-tabs">
      <button type="button" class="hf-tab is-active" data-step-btn="1">步骤 1：准备 MR</button>
      <button type="button" class="hf-tab" data-step-btn="2">步骤 2：提交 WR</button>
      <button type="button" class="hf-tab" data-step-btn="3">步骤 3：DMA 搬运</button>
      <button type="button" class="hf-tab" data-step-btn="4">步骤 4：查本地 CQ</button>
    </div>
    <div class="hf-actions">
      <button type="button" class="hf-btn" data-nav="prev">上一步</button>
      <button type="button" class="hf-btn" data-nav="next">下一步</button>
      <button type="button" class="hf-btn" data-nav="auto">自动播放</button>
    </div>
  </div>
  <div class="hf-scroll">
    <div class="hf-grid">
      <div class="hf-col">
        <div class="hf-host-title"><span class="hf-dot"></span>主机 A（发起端）</div>
        <div class="hf-box" data-steps="1,2,3">
          <div class="hf-box-title">A 应用与源缓冲区 MR</div>
          <div class="hf-box-desc">注册源内存并取得本地密钥 lkey</div>
        </div>
        <div class="hf-box" data-steps="2,3">
          <div class="hf-box-title">发送队列 SQ（WQE）</div>
          <div class="hf-box-desc">用户态直接下发写请求，无需进内核</div>
        </div>
        <div class="hf-box" data-steps="4">
          <div class="hf-box-title">完成队列 CQ（CQE）</div>
          <div class="hf-box-desc">轮询本地 CQE 确认 4 KB 写完</div>
        </div>
        <div class="hf-box" data-steps="3,4">
          <div class="hf-box-title">A 的 RNIC 网卡</div>
          <div class="hf-box-desc">凭 lkey 读出 4 KB 并接收硬件 ACK</div>
        </div>
      </div>
      <div class="hf-mid">
        <div class="hf-link-card" data-link-step="1">
          <div class="hf-link-dir" id="hf-link-dir-1">B ──► A（控制面）</div>
          <div class="hf-link-text" id="hf-link-txt-1">带外交付目标 VA 与 rkey</div>
        </div>
        <div class="hf-link-card" data-link-step="2">
          <div class="hf-link-dir" id="hf-link-dir-2">A 本地入队</div>
          <div class="hf-link-text" id="hf-link-txt-2">请求写入 SQ，尚未发网</div>
        </div>
        <div class="hf-link-card" data-link-step="3">
          <div class="hf-link-dir" id="hf-link-dir-3">A ══► B（数据面）</div>
          <div class="hf-link-text" id="hf-link-txt-3">直写 4 KB 载荷并回 RC ACK</div>
        </div>
        <div class="hf-link-card" data-link-step="4">
          <div class="hf-link-dir" id="hf-link-dir-4">A 网卡 ──► CQ</div>
          <div class="hf-link-text" id="hf-link-txt-4">写入本地完成回执 CQE</div>
        </div>
      </div>
      <div class="hf-col">
        <div class="hf-host-title"><span class="hf-dot"></span>主机 B（被写入端）</div>
        <div class="hf-box" data-steps="1,3">
          <div class="hf-box-title">目标缓冲区 MR（VA + rkey）</div>
          <div class="hf-box-desc">开启远程写权限，供 A 端直接写入</div>
        </div>
        <div class="hf-box" data-steps="3">
          <div class="hf-box-title">B 的 RNIC 网卡</div>
          <div class="hf-box-desc">校验地址范围与 rkey 后 DMA 直写内存</div>
        </div>
        <div class="hf-box is-bypass" data-bypass-step="3">
          <div class="hf-box-title">B 的 CPU 与接收队列 RQ</div>
          <div class="hf-box-desc">普通单边 Write 全程旁路，不打扰 B 端应用</div>
        </div>
      </div>
    </div>
  </div>
  <div class="hf-explain">
    <div class="hf-explain-head" id="hf-explain-title">步骤 1 / 4：准备 MR 与远程写授权</div>
    <div id="hf-explain-body">A 与 B 各自把缓冲区注册成 MR 并配置好可靠连接 QP；B 通过控制通道提前把目标内存地址 VA 和远程密钥 rkey 交给 A。</div>
  </div>
</div>

<script>
(function () {
  var root = document.getElementById("hf-rdma-demo");
  if (!root) return;
  var info = {
    1: {
      title: "步骤 1 / 4：准备 MR 与远程写授权",
      body: "A 与 B 各自把缓冲区注册成 MR 并配置好可靠连接 QP；B 通过控制通道提前把目标内存地址 VA 和远程密钥 rkey 交给 A。"
    },
    2: {
      title: "步骤 2 / 4：A 在用户态提交工作请求 WR",
      body: "A 的应用调用 ibv_post_send()，指定源地址、lkey、4 KB 长度、目标地址和 rkey，直接入本地发送队列 SQ 形成 WQE（绕过内核）。"
    },
    3: {
      title: "步骤 3 / 4：两端网卡硬件直搬 4 KB（B 端零参与）",
      body: "A 网卡凭 lkey 通过 DMA 读出 4 KB 发出；B 网卡校验 VA、rkey 与写权限后直接 DMA 写入目标内存并返回 ACK，B 的 CPU 与 RQ 全程不参与。"
    },
    4: {
      title: "步骤 4 / 4：A 轮询本地 CQ 确认写入完成",
      body: "A 网卡收到 B 返回的硬件层 ACK 后往本地 CQ 写入 CQE；A 的应用从 CQ 读出完成记录，即可安全复用源缓冲区。"
    }
  };
  var current = 1;
  var timer = null;
  var tabs = root.querySelectorAll("[data-step-btn]");
  var boxes = root.querySelectorAll("[data-steps]");
  var bypassBox = root.querySelector("[data-bypass-step]");
  var links = root.querySelectorAll("[data-link-step]");
  var autoBtn = root.querySelector('[data-nav="auto"]');
  var titleEl = document.getElementById("hf-explain-title");
  var bodyEl = document.getElementById("hf-explain-body");
  function render(step) {
    current = step;
    for (var i = 0; i < tabs.length; i++) {
      var s = Number(tabs[i].getAttribute("data-step-btn"));
      tabs[i].classList.toggle("is-active", s === step);
    }
    for (var j = 0; j < boxes.length; j++) {
      var list = boxes[j].getAttribute("data-steps").split(",");
      boxes[j].classList.toggle("is-lit", list.indexOf(String(step)) !== -1);
    }
    if (bypassBox) {
      bypassBox.classList.toggle("is-lit-muted", step === 3);
    }
    for (var k = 0; k < links.length; k++) {
      var ls = Number(links[k].getAttribute("data-link-step"));
      links[k].classList.toggle("is-lit", ls === step);
    }
    titleEl.textContent = info[step].title;
    bodyEl.textContent = info[step].body;
  }
  function stopAuto() {
    if (timer) {
      clearInterval(timer);
      timer = null;
    }
    if (autoBtn) {
      autoBtn.classList.remove("is-playing");
      autoBtn.textContent = "自动播放";
    }
  }
  for (var i = 0; i < tabs.length; i++) {
    tabs[i].addEventListener("click", function () {
      stopAuto();
      render(Number(this.getAttribute("data-step-btn")));
    });
  }
  root.querySelector('[data-nav="prev"]').addEventListener("click", function () {
    stopAuto();
    render(current === 1 ? 4 : current - 1);
  });
  root.querySelector('[data-nav="next"]').addEventListener("click", function () {
    stopAuto();
    render(current === 4 ? 1 : current + 1);
  });
  autoBtn.addEventListener("click", function () {
    if (timer) {
      stopAuto();
      return;
    }
    autoBtn.classList.add("is-playing");
    autoBtn.textContent = "暂停播放";
    timer = setInterval(function () {
      render(current === 4 ? 1 : current + 1);
    }, 2000);
  });
  render(1);
})();
</script>

---

## 3. 内嵌 HTML 流程图 vs Mermaid：怎么选？

| 对比维度 | Mermaid 文本画图 | 内嵌 HTML / CSS / SVG |
| --- | --- | --- |
| **写作成本** | 极低，几行语法即可成图 | 较高，需要编写结构标签与样式 |
| **排版可控性** | 依赖自动布局，偶发高分屏缩放/文字截断 | **像素级完全可控**，可自定义配色、徽章与响应式横滑 |
| **交互能力** | 静态 SVG | **可点击切换状态、动画与分步演示** |
| **依赖与加载** | 需加载外部 `mermaid.min.js` | **零外部依赖**，首屏即渲染 |

### 在本博客内嵌 HTML 流程图的 3 个小坑提醒

1. **HTML 块内部不要留空行**：CommonMark 在遇到空行时会提前结束 `<div>` 块，把后面的缩进标签误认成代码块；把整段 `<div class="...">...</div>` 写紧凑即可 100% 原样输出。
2. **自定义样式加独立前缀**：像本文统一用 `.hf-` 前缀，并避免在图表内使用 `<p>` 或带 `<thead>` 的 `<table>`，以免命中主题正文的 `p { margin: 1.6em 0 }` 或自动表格包裹插件。
3. **避开前置过滤器的触发字符**：内嵌 `<style>`、HTML 与 `<script>` 中尽量不要出现 `$`、`~`、`**` 或模板字符串插值，就能和平共处于同一套 KaTeX / Markdown 渲染链路下。
