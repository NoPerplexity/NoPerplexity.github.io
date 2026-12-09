'use strict';

// Override Landscape theme's default centered serif blockquote style
// with a clean left-bordered technical callout style across posts and excerpts.

hexo.extend.injector.register(
  'head_end',
  () =>
    '<style>' +
    '.article-entry blockquote{' +
    'font-family:inherit;font-size:0.95em;text-align:left;' +
    'margin:1.25em 0;padding:0.75em 1.1em;' +
    'border-left:4px solid #258fb8;background:#f6f8fa;color:#555;' +
    'border-radius:0 3px 3px 0;' +
    '}' +
    '.article-entry blockquote p{margin:0.4em 0;}' +
    '.article-entry blockquote p:first-child{margin-top:0;}' +
    '.article-entry blockquote p:last-child{margin-bottom:0;}' +
    '</style>',
  'default'
);
