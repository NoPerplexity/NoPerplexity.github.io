'use strict';

// Protect LaTeX math segments from Marked (which otherwise strips \\ and turns _ into <em>)
// and inject KaTeX auto-render across pages (including homepage excerpts and posts).

const MATH_PLACEHOLDER_PREFIX = 'HEXOKATEXMATHPLACEHOLDER';

function escapeHtmlForMath(str) {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

hexo.extend.filter.register('before_post_render', function (data) {
  if (!data || typeof data.content !== 'string') return data;
  if (!data.content.includes('$')) return data;

  const store = [];
  const stash = (raw) => {
    const idx = store.length;
    store.push(raw);
    return `${MATH_PLACEHOLDER_PREFIX}${idx}END`;
  };

  // Match fenced code blocks, inline code, display math ($$...$$), or inline math ($...$).
  // Code matches are returned untouched; math matches are stashed before Marked runs.
  const tokenPattern =
    /(```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]+`)|(\$\$[\s\S]+?\$\$)|(\$(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)\$)/g;

  data.content = data.content.replace(tokenPattern, (match, code, displayMath, inlineMath) => {
    if (code) return code;
    if (displayMath) return stash(displayMath);
    if (inlineMath) return stash(inlineMath);
    return match;
  });

  if (store.length > 0) {
    data._katexMathStore = store;
  }

  return data;
});

hexo.extend.filter.register('after_post_render', function (data) {
  if (!data || !Array.isArray(data._katexMathStore) || !data._katexMathStore.length) {
    return data;
  }

  const store = data._katexMathStore;
  const restore = (text) => {
    if (typeof text !== 'string') return text;
    return text.replace(
      new RegExp(`${MATH_PLACEHOLDER_PREFIX}(\\d+)END`, 'g'),
      (_, idx) => escapeHtmlForMath(store[Number(idx)] || '')
    );
  };

  data.content = restore(data.content);
  if (data.excerpt) data.excerpt = restore(data.excerpt);
  if (data.more) data.more = restore(data.more);
  delete data._katexMathStore;

  return data;
});

hexo.extend.injector.register(
  'head_end',
  () =>
    '<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous">' +
    '<style>.article-entry .katex-display{overflow-x:auto;overflow-y:hidden;padding:4px 0;margin:1.1em 0;}</style>',
  'default'
);

hexo.extend.injector.register(
  'body_end',
  () =>
    '<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>' +
    '<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous"></script>' +
    '<script>' +
    'document.addEventListener("DOMContentLoaded",function(){' +
    'function run(){if(typeof renderMathInElement!=="function")return;' +
    'var entries=document.querySelectorAll(".article-entry, #post-toc");' +
    'if(!entries.length)return;' +
    'var opts={delimiters:[' +
    '{left:"$$",right:"$$",display:true},' +
    '{left:"$",right:"$",display:false},' +
    '{left:"\\\\[",right:"\\\\]",display:true},' +
    '{left:"\\\\(",right:"\\\\)",display:false}' +
    '],throwOnError:false};' +
    'for(var i=0;i<entries.length;i++){renderMathInElement(entries[i],opts);}}' +
    'if(typeof renderMathInElement==="function"){run();}else{window.addEventListener("load",run);}' +
    '});' +
    '</script>',
  'default'
);
