/* What a text of a record can hold: the rule of _text.py for the browser, so that a draft and an answer look as the
 * text will look when it is published. tests/test__text.py compares the two.
 *
 * window.AI_LEARN_TEXT = {
 *   MARKS                        the sentence that tells a model about the marks
 *   blocks(text)                 paragraphs, lists, tables, headings and code: [kind, first, parts]
 *   words(text)                  bold and slanted words and code: ['', words] or [mark, parts]
 *   render(root, text, options)  shows a text. options.heading is the tag of a heading, options.plain(words) gives
 *                                the nodes for words without a mark
 * }
 * Everything is made of nodes and text, so nothing in a text is ever run.
 */
(() => {
  'use strict';
  const ITEM = /^[ \t]{0,3}(?:[-*\u2022]|([1-9][0-9]{0,2})[.)])[ \t]+(\S.*)$/, ROW = /^[ \t]*\|/, RULE = /^(:?)-+(:?)$/;
  const FENCE = /^[ \t]{0,3}(`{3,}|~{3,})([^`]*)$/, HEADING = /^[ \t]{0,3}#{1,6}[ \t]+(\S.*)$/;
  const TASK = /^\[([ xX])\][ \t]+(\S[^]*)$/;
  const WORDS = /`[^`\n]+`|\*\*[^ \t\n*](?:[^*\n]*[^ \t\n*])?\*\*|\*[^ \t\n*](?:[^*\n]*[^ \t\n*])?\*/g;
  // A star behind the end of a name or a number multiplies, it marks nothing: x**2, 2*3.
  const BEFORE = /[A-Za-z0-9_)\]*\\]/, AFTER = /[A-Za-z0-9_*]/;
  const SIDES = {'': '', ':': 'left', '-:': 'right', ':-:': 'center'};
  /** What a model is told, so that it writes only what is shown. */
  const MARKS = 'Write plain text. These marks are shown as what they are: lists, check boxes (- [ ] and - [x]), a table (cells between bars, below its head a row of dashes), **bold**, *slanted*, `code`, and code between two lines of three backticks. Use one only where it helps the reader. HTML, links and pictures are not shown.';
  const TAGS = {bold: 'strong', slanted: 'em'};

  /** The cells of a line that begins with a bar. A bar after a backslash is a letter. */
  function cells(line) {
    const found = [...line.trim().slice(1).matchAll(/((?:\\\||[^|])*)(?:\||$)/g)].map(cell => cell[1].replaceAll('\\|', '|').trim());
    return found.slice(0, -1);
  }
  function code(lines, at) {
    const fence = FENCE.exec(lines[at]);
    if (!fence) return null;
    const last = line => line.startsWith(fence[1]) && [...line].every(sign => sign === fence[1][0]);
    let end = at + 1;
    while (end < lines.length && !last(lines[end].trim())) end += 1;
    return [['code', 0, [lines.slice(at + 1, end).join('\n').replace(/\n+$/, '')]], end + 1];
  }
  function heading(lines, at) {
    const words = HEADING.exec(lines[at])?.[1].trimEnd().replace(/(?<!#)#+$/, '').trimEnd();
    return words ? [['heading', 0, [words]], at + 1] : null;
  }
  /** A row with too few cells is filled up. One with too many keeps the rest, bars and all, in its last cell. */
  function table(lines, at) {
    if (at + 1 >= lines.length || !ROW.test(lines[at]) || !ROW.test(lines[at + 1])) return null;
    const head = cells(lines[at]), rules = cells(lines[at + 1]).map(cell => RULE.exec(cell)), width = head.length;
    if (!width || rules.length !== width || !rules.every(Boolean)) return null;
    const rows = [];
    let end = at + 2;
    for (; end < lines.length && ROW.test(lines[end]); end += 1) {
      const row = cells(lines[end]);
      rows.push([...Array.from({length: width - 1}, (_, place) => row[place] ?? ''), row.slice(width - 1).join(' | ')]);
    }
    return [['table', 0, [rules.map(rule => SIDES[rule[1] + (rule[2] && '-:')]), head, ...rows]], end];
  }
  function blocks(text) {
    const lines = String(text || '').replaceAll('\r\n', '\n').split('\n'), found = [];
    for (let at = 0, fresh = true; at < lines.length;) {
      const line = lines[at];
      if (!line.trim()) { fresh = true; at += 1; continue; }
      const read = code(lines, at) || table(lines, at) || heading(lines, at);
      if (read) { found.push(read[0]); fresh = true; at = read[1]; continue; }
      const item = ITEM.exec(line), kind = !item ? 'text' : item[1] ? 'numbers' : 'bullets', last = found[found.length - 1];
      if (item && last?.[0] === kind && (kind === 'bullets' || Number(item[1]) === last[1] + last[2].length)) last[2].push(item[2].trim());
      else if (item) found.push([kind, Number(item[1] || 0), [item[2].trim()]]);
      else if (fresh) found.push(['text', 0, [line.trim()]]);
      else last[2][last[2].length - 1] += `\n${line.trim()}`;
      fresh = false; at += 1;
    }
    return found;
  }
  function words(text) {
    const parts = [], find = new RegExp(WORDS);
    let start = 0;
    for (let found = find.exec(text); found; found = find.exec(text)) {
      const [all] = found, size = all.startsWith('**') ? 2 : 1, isCode = all[0] === '`', end = found.index + all.length;
      if (!isCode && (BEFORE.test(text.slice(Math.max(found.index - 1, 0), found.index)) || (size === 1 && AFTER.test(text.slice(end, end + 1))))) {
        find.lastIndex = found.index + size;
        continue;
      }
      if (found.index > start) parts.push(['', text.slice(start, found.index)]);
      const inner = all.slice(size, -size);
      parts.push(isCode ? ['code', inner] : [size === 2 ? 'bold' : 'slanted', words(inner)]);
      start = end;
    }
    if (start < text.length) parts.push(['', text.slice(start)]);
    return parts;
  }

  function render(root, text, {heading: tag = '', plain = value => [value]} = {}) {
    const make = (name, className, nodes = []) => {
      const node = document.createElement(name);
      if (className) node.className = className;
      node.append(...nodes);
      return node;
    };
    const inline = value => nodesOf(words(value));
    const nodesOf = parts => parts.flatMap(([mark, inner]) => !mark ? plain(inner) : [mark === 'code' ? make('code', 'literal', [inner]) : make(TAGS[mark], '', nodesOf(inner))]);
    function listItem(item) {
      const task = TASK.exec(item);
      if (!task) return make('li', '', inline(item));
      // It shows a state, so it is a picture and no switch. Its sign stays in the page for a copy.
      const done = task[1] !== ' ', check = make('span', 'learn-check', [done ? '[x]' : '[ ]']);
      check.setAttribute('role', 'img');
      check.setAttribute('aria-label', done ? 'Done' : 'Not done');
      return make('li', 'learn-task', [check, ' ', ...inline(task[2])]);
    }
    const show = {
      text: (_, [value]) => make('p', '', inline(value)),
      code: (_, [value]) => make('pre', '', [value]),
      heading: (_, [value]) => tag ? make(tag, '', inline(value)) : make('p', 'rubric', inline(value)),
      bullets: (_, items) => make('ul', '', items.map(listItem)),
      numbers(first, items) {
        const list = make('ol', '', items.map(listItem));
        if (first > 1) list.setAttribute('start', first);
        return list;
      },
      table(_, [sides, head, ...rows]) {
        const row = (name, line) => make('tr', '', line.map((cell, place) => make(name, sides[place] && `learn-${sides[place]}`, inline(cell))));
        return make('div', 'learn-table', [make('table', '', [make('thead', '', [row('th', head)]), make('tbody', '', rows.map(line => row('td', line)))])]);
      },
    };
    root.replaceChildren(...blocks(text).map(([kind, first, parts]) => show[kind](first, parts)));
  }
  window.AI_LEARN_TEXT = {MARKS, blocks, words, render};
})();
