'use strict';

// Wrap rendered Markdown tables in a scrollable container and override
// Landscape theme's `.article-entry td { padding: 10px 0 }` (0px horizontal padding)
// without affecting `.highlight` code-block layout tables.

const TABLE_RE = /(?<!<div class="table-wrap">)<table(?:\s[^>]*)?>\s*<thead>[\s\S]*?<\/table>/g;

function wrapTables(html) {
  if (typeof html !== 'string' || !html.includes('<thead')) return html;
  return html.replace(TABLE_RE, (match) => `<div class="table-wrap">${match}</div>`);
}

hexo.extend.filter.register('after_post_render', function (data) {
  if (!data) return data;
  data.content = wrapTables(data.content);
  if (data.excerpt) data.excerpt = wrapTables(data.excerpt);
  if (data.more) data.more = wrapTables(data.more);
  return data;
});

hexo.extend.injector.register(
  'head_end',
  () =>
    '<style>' +
    '.article-entry .table-wrap{margin:1.5em 0;overflow-x:auto;-webkit-overflow-scrolling:touch;}' +
    '.article-entry .table-wrap table{width:100%;margin:0;border-collapse:collapse;border-spacing:0;font-size:0.94em;line-height:1.65;border:1px solid #dfe2e5;}' +
    '.article-entry .table-wrap th,.article-entry .table-wrap td{padding:10px 14px;border:1px solid #dfe2e5;vertical-align:top;}' +
    '.article-entry .table-wrap th:not([align]),.article-entry .table-wrap td:not([align]){text-align:left;}' +
    '.article-entry .table-wrap thead th{background:#f6f8fa;font-weight:600;color:#333;border-bottom:2px solid #d0d7de;white-space:nowrap;}' +
    '.article-entry .table-wrap tbody tr:nth-child(even){background:#fafbfc;}' +
    '.article-entry .table-wrap th:first-child,.article-entry .table-wrap td:first-child{min-width:7.5em;}' +
    '</style>',
  'default'
);
