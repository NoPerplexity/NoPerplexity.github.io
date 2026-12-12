'use strict';

// Work around CommonMark / Marked's whitespace-centric flanking delimiter rules
// when `**...**` touches CJK characters alongside Unicode punctuation or symbols
// (e.g. `沿**输出维度（列）**均分` or `想象成**“两层套娃快递包装”**`).
// Runs after mermaid.js (5), katex.js (10), and escape-single-tilde.js (15).

const isSpace = (ch) => /\s/.test(ch);
const isPunct = (ch) => /[\p{P}\p{S}]/u.test(ch);

function prevChar(str, idx) {
  if (idx <= 0) return ' ';
  const code = str.charCodeAt(idx - 1);
  if (code >= 0xdc00 && code <= 0xdfff && idx >= 2) {
    return str.slice(idx - 2, idx);
  }
  return str[idx - 1];
}

function nextChar(str, idx) {
  if (idx >= str.length) return ' ';
  const code = str.charCodeAt(idx);
  if (code >= 0xd800 && code <= 0xdbff && idx + 1 < str.length) {
    return str.slice(idx, idx + 2);
  }
  return str[idx];
}

function findClosingBackticks(line, startIdx, tickLen) {
  let j = startIdx;
  while (j < line.length) {
    if (line[j] === '`') {
      let m = 1;
      while (j + m < line.length && line[j + m] === '`') m++;
      if (m === tickLen) return j + m;
      j += m;
    } else {
      j++;
    }
  }
  return -1;
}

function fixLine(line) {
  if (!line.includes('**')) return line;

  const isTableRow = /^\s*\|/.test(line);
  const tokens = [];

  let i = 0;
  while (i < line.length) {
    const ch = line[i];

    if (ch === '\\' && i + 1 < line.length) {
      i += 2;
      continue;
    }

    if (ch === '`') {
      let k = 1;
      while (i + k < line.length && line[i + k] === '`') k++;
      const closeEnd = findClosingBackticks(line, i + k, k);
      if (closeEnd !== -1) {
        i = closeEnd;
      } else {
        i += k;
      }
      continue;
    }

    if (isTableRow && ch === '|') {
      tokens.push({ type: 'sep' });
      i++;
      continue;
    }

    if (ch === '*') {
      let starLen = 1;
      while (i + starLen < line.length && line[i + starLen] === '*') starLen++;
      if (starLen === 2) {
        tokens.push({
          type: 'delim',
          pos: i,
          before: prevChar(line, i),
          after: nextChar(line, i + 2),
        });
      }
      i += starLen;
      continue;
    }

    i++;
  }

  if (tokens.length < 2) return line;

  const replacements = [];
  let open = null;

  for (const tok of tokens) {
    if (tok.type === 'sep') {
      open = null;
      continue;
    }

    const canOpen = !isSpace(tok.after);
    const canClose = !isSpace(tok.before);

    if (open === null) {
      if (canOpen) {
        open = tok;
      }
      continue;
    }

    if (canClose && tok.pos > open.pos + 2) {
      const openFails =
        isPunct(open.after) && !isSpace(open.before) && !isPunct(open.before);
      const closeFails =
        isPunct(tok.before) && !isSpace(tok.after) && !isPunct(tok.after);
      if (openFails || closeFails) {
        replacements.push({ start: open.pos, text: '<strong>' });
        replacements.push({ start: tok.pos, text: '</strong>' });
      }
      open = null;
    } else if (!canClose && canOpen) {
      open = tok;
    }
  }

  if (replacements.length === 0) return line;

  let out = line;
  for (let r = replacements.length - 1; r >= 0; r--) {
    const { start, text } = replacements[r];
    out = out.slice(0, start) + text + out.slice(start + 2);
  }
  return out;
}

function fixCjkBold(content) {
  if (typeof content !== 'string' || !content.includes('**')) return content;

  const hasCRLF = content.includes('\r\n');
  const lines = content.split(/\r?\n/);

  let inFence = false;
  let fenceChar = '';
  let fenceLen = 0;

  for (let idx = 0; idx < lines.length; idx++) {
    const line = lines[idx];

    if (!inFence) {
      const openMatch = line.match(/^ {0,3}(`{3,}|~{3,})/);
      if (openMatch) {
        inFence = true;
        fenceChar = openMatch[1][0];
        fenceLen = openMatch[1].length;
        continue;
      }
      lines[idx] = fixLine(line);
    } else {
      const closeMatch = line.match(/^ {0,3}(`{3,}|~{3,})\s*$/);
      if (
        closeMatch &&
        closeMatch[1][0] === fenceChar &&
        closeMatch[1].length >= fenceLen
      ) {
        inFence = false;
        fenceChar = '';
        fenceLen = 0;
      }
    }
  }

  return lines.join(hasCRLF ? '\r\n' : '\n');
}

hexo.extend.filter.register(
  'before_post_render',
  function (data) {
    if (!data || typeof data.content !== 'string') return data;
    data.content = fixCjkBold(data.content);
    return data;
  },
  20
);
