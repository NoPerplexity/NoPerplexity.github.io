'use strict';

// Prevent GFM single-tilde strikethrough (~text~) from accidentally striking out
// numeric ranges and approximations like "~350 GB/s ... ~50 GB/s" or "4~5 ms ... 30%~40%".
// Double-tilde strikethrough (~~text~~), fenced code blocks, inline code,
// Mermaid blocks (priority 5), and KaTeX math (priority 10) are preserved untouched.

hexo.extend.filter.register(
  'before_post_render',
  function (data) {
    if (!data || typeof data.content !== 'string') return data;
    if (!data.content.includes('~')) return data;

    const pattern = /(```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]+`|~~)|(~)/g;
    data.content = data.content.replace(pattern, (match, keep, single) => {
      if (keep) return keep;
      return '\\~';
    });

    return data;
  },
  15
);
