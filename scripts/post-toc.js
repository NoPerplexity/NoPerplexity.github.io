'use strict';

hexo.extend.injector.register(
  'head_end',
  () => {
    const root = (hexo.config.root || '/').replace(/\/?$/, '/');
    return `<link rel="stylesheet" href="${root}css/post-toc.css">`;
  },
  'post'
);

hexo.extend.injector.register(
  'body_end',
  () => {
    const root = (hexo.config.root || '/').replace(/\/?$/, '/');
    return `<script defer src="${root}js/post-toc.js"></script>`;
  },
  'post'
);
