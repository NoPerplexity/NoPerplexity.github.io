'use strict';

// Convert fenced ```mermaid code blocks into <pre class="mermaid"> before Marked/Highlight runs,
// and lazy-load Mermaid on post pages only when diagrams are present.

const MERMAID_PLACEHOLDER_PREFIX = 'HEXOMERMAIDPLACEHOLDER';

function escapeHtml(str) {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

hexo.extend.filter.register('before_post_render', function (data) {
  if (!data || typeof data.content !== 'string') return data;
  if (!data.content.includes('```mermaid')) return data;

  const store = [];
  data.content = data.content.replace(/```mermaid[ \t]*\r?\n([\s\S]*?)```/g, (_, diagram) => {
    const idx = store.length;
    store.push(diagram.trim());
    return `\n\n${MERMAID_PLACEHOLDER_PREFIX}${idx}END\n\n`;
  });

  if (store.length > 0) {
    data._mermaidStore = store;
  }

  return data;
}, 5);

hexo.extend.filter.register('after_post_render', function (data) {
  if (!data || !Array.isArray(data._mermaidStore) || !data._mermaidStore.length) {
    return data;
  }

  const store = data._mermaidStore;
  const restore = (text) => {
    if (typeof text !== 'string') return text;
    return text.replace(
      new RegExp(`(?:<p>)?${MERMAID_PLACEHOLDER_PREFIX}(\\d+)END(?:<\\/p>)?`, 'g'),
      (_, idx) =>
        `<div class="mermaid-wrap"><pre class="mermaid">${escapeHtml(store[Number(idx)] || '')}</pre></div>`
    );
  };

  data.content = restore(data.content);
  if (data.excerpt) data.excerpt = restore(data.excerpt);
  if (data.more) data.more = restore(data.more);
  delete data._mermaidStore;

  return data;
});

hexo.extend.injector.register(
  'head_end',
  () =>
    '<style>' +
    '.article-entry .mermaid-wrap{margin:1.25em 0;padding:16px 12px;overflow-x:auto;text-align:center;background:#fafafa;border:1px solid #e6e6e6;border-radius:3px;}' +
    '.article-entry .mermaid-wrap pre.mermaid{margin:0;padding:0;background:transparent;border:none;font-family:inherit;line-height:1.4;}' +
    '.article-entry .mermaid-wrap svg{max-width:100%;height:auto;}' +
    '.article-entry .mermaid-wrap p{margin:0;line-height:1.45;}' +
    '.article-entry .mermaid-wrap .edgeLabel foreignObject{overflow:visible;}' +
    '</style>',
  'post'
);

hexo.extend.injector.register(
  'body_end',
  () =>
    '<script>' +
    'document.addEventListener("DOMContentLoaded",function(){' +
    'if(!document.querySelector(".mermaid"))return;' +
    'var s=document.createElement("script");' +
    's.src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js";' +
    's.crossOrigin="anonymous";' +
    's.onload=function(){' +
    'if(!window.mermaid)return;' +
    'mermaid.initialize({startOnLoad:false,theme:"neutral",securityLevel:"loose",themeVariables:{fontSize:"14px",fontFamily:"-apple-system, BlinkMacSystemFont, \'Segoe UI\', \'PingFang SC\', \'Hiragino Sans GB\', \'Microsoft YaHei\', sans-serif"},flowchart:{htmlLabels:true,curve:"basis",padding:16,nodeSpacing:40,rankSpacing:56,wrappingWidth:420},sequence:{mirrorActors:false,messageMargin:36,boxMargin:12}});' +
    'mermaid.run({querySelector:".mermaid"});' +
    '};' +
    'document.body.appendChild(s);' +
    '});' +
    '</script>',
  'post'
);
