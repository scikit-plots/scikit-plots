// An answer while it is written: what is finished stays, whatever follows, and
// drawing leaves the page time to breathe.
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, got, want) { if (got === want) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name + '\n  got  ' + got + '\n  want ' + want); fail++; } }
const cut = (start, end) => { const a = js.indexOf(start); if (a < 0) throw new Error('not found: ' + start); return js.slice(a, js.indexOf(end, a)); };
const fn = (name) => cut(`    function ${name}(`, '\n    }\n') + '\n    }\n';
const c = vm.createContext({ console, URL, window: {}, location: { origin: '' }, _pageUrl: () => '', _generatedArtifactSafePath: (path) => path });
vm.runInContext(fn('_escapeHtml') + fn('_unescapeHtml') + fn('_isOwnPage') + fn('_wholeAddress') + fn('_parseCodeFenceInfo') + cut('    var _MD_FENCE_RE', '\n') + '\n' + fn('_mdOpenCode') + fn('_mdPlain') + fn('_mdSettled') + fn('_mdToHtml'), c);

// ── What is finished ────────────────────────────────────────────────────────

const at = (text) => text.slice(c._mdSettled(text));
t('a paragraph is finished when the next one begins', at('One.\n\nTwo'), 'Two');
t('not before', at('One.\n\n'), 'One.\n\n');
t('nor when a list may follow', at('One.\n\n- '), 'One.\n\n- ');
t('a number may become an item', at('1. a\n\n2'), '1. a\n\n2');
t('or a year', at('One.\n\n2026 was'), '2026 was');
t('a word in bold is no item', at('1. a\n\n**b'), '**b');
t('an indented line belongs to the item', at('1. a\n\n   b'), '1. a\n\n   b');
t('code is not finished before its end', at('One.\n\n```py\na\n\nb'), '```py\na\n\nb');
t('then it is', at('```py\na\n\nb\n```\n\nTwo'), 'Two');
t('nor a fence of tildes', at('~~~\na\n\nb'), '~~~\na\n\nb');
t('an indented one belongs to its item', at('1. a\n\n   ~~~\nb\n   ~~~\n'), '1. a\n\n   ~~~\nb\n   ~~~\n');
t('nor a formula', at('One.\n\n\\[ a\n\nb'), '\\[ a\n\nb');
t('then it is, too', at('\\[ a\n\nb \\]\n\nTwo'), 'Two');
t('a formula in code is code', at('`\\[` x\n\nTwo'), 'Two');

// The property itself, for random texts: every prefix, whatever follows.
let seed = 20261223;
const rnd = (n) => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed % n; };
const pick = (a) => a[rnd(a.length)];
const LINE = ['a **b** c', '- one', '* two', '+ x', '1. one', '2. two', '10) ten', '   in the item', '    deep', '> quote', '>more', '# Head', '## Two ##', '---', '***',
  '| a | b |', '|---|:-:|', '| 1 | 2 |', '```', '```python', '````', '~~~', '   ```', '  ~~~', '`code` x', 'a ` b', 'x ``` y', '\\[', '\\]', '\\( a \\)', '\\(', '`\\[`',
  '- [ ] task', '- [x] done', '2026. That year', '1', '-', 'https://a.example/b_c_d', '[t](https://a.example)', '~~old~~ new', 'a\\*b', '<br>', '**open', '_x_', '\t- tab', '```js file=a.js', 'text:'];
let texts = 0, places = 0, wrong = '';
for (let k = 0; k < 6000 && !wrong; k++) {
  const lines = []; for (let i = 3 + rnd(12); i; i--) { lines.push(pick(LINE)); if (rnd(3) === 0) lines.push(rnd(5) ? '' : '  '); }
  const all = c._mdPlain(lines.join(rnd(20) ? '\n' : '\r\n')), whole = c._mdToHtml(all);
  texts++;
  const seen = new Set();
  for (let n = 1; n <= all.length; n++) {
    const p = c._mdSettled(all.slice(0, n));
    if (!p || seen.has(p)) continue;
    seen.add(p); places++;
    if (c._mdToHtml(all.slice(0, p)) + c._mdToHtml(all.slice(p)) !== whole) { wrong = JSON.stringify([all, n, p]); break; }
  }
}
t(`${texts} random texts, ${places} finished places: both parts are the whole`, wrong, '');
t('and there were enough of them', places > 3000, true);

// A long answer in many pieces is finished step by step, not all at its end.
const unit = (n) => `## Step ${n}\n\nUse \`x\`, then **y**:\n\n| a | b |\n|---|---|\n| ${n} | 2 |\n\n\`\`\`python\nx = ${n}\n\nprint(x)\n\`\`\`\n\n1. one\n2. two\n\n`;
const long = Array.from({ length: 60 }, (_, i) => unit(i)).join('');
let from = 0, most = 0;
for (let n = 40; n < long.length; n += 40) { from += c._mdSettled(long.slice(from, n)); most = Math.max(most, n - from); }
t('the unfinished rest stays short: ' + most, most < 200, true);

// ── Drawing ─────────────────────────────────────────────────────────────────

const plain = (html) => html.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#039;/g, "'").replace(/&amp;/g, '&');
/** The few parts of a page that _growingAnswer uses. Markup is kept as text. */
class Node { constructor(kind, data) { this.kind = kind; this.data = data || ''; this.kids = []; this.parentNode = null; }
  get firstChild() { return this.kids[0] || null; }
  get lastElementChild() { return this.kids.filter((k) => k.kind === 'markup').pop() || null; }
  get nextSibling() { const k = this.parentNode.kids; return k[k.indexOf(this) + 1] || null; }
  insertBefore(n, b) { if (n.parentNode) n.parentNode.removeChild(n); const i = b ? this.kids.indexOf(b) : this.kids.length; this.kids.splice(i, 0, n); n.parentNode = this; return n; }
  appendChild(n) { return this.insertBefore(n, null); }
  removeChild(n) { this.kids.splice(this.kids.indexOf(n), 1); n.parentNode = null; return n; }
  appendData(more) { this.data += more; }
  set innerHTML(v) { this.kids.slice().forEach((k) => this.removeChild(k)); if (v) this.appendChild(new Node('markup', v)); }
  set textContent(v) { this.innerHTML = ''; if (v) this.appendChild(new Node('text', v)); }
  querySelectorAll() { const m = /<code>([^<]*)<\/code><\/pre>$/.exec(this.data); if (!m) return []; if (!this.code) { this.code = new Node('code'); this.code.appendChild(new Node('text', plain(m[1]))); } return [this.code]; }
  text() { return this.kids.map((k) => (k.code ? k.data.replace(/<code>[^<]*<\/code><\/pre>$/, `<code>${k.code.kids[0].data}</code></pre>`) : k.data)).join(''); } }
let now = 0, due = [], draws = 0, cost = 0, settled = 0;
Object.assign(c, { performance: { now: () => now }, setTimeout: (f, ms) => { due.push({ f, at: now + ms }); return due.length; }, clearTimeout: (i) => { if (i) due[i - 1] = null; },
  document: { createElement: () => new Node('box'), createComment: () => new Node('mark'), createTextNode: (d) => new Node('text', d) }, _enhanceCodeBlocks: () => { draws++; now += cost; } });
vm.runInContext(cut('    var _endShownAt', '\n') + '\n' + fn('_growingAnswer') + fn('_keepEnd') + fn('_showEnd'), c);
/** Let the time pass until *until*, as a page does. */
const pass_ = (until) => { for (;;) { const next = due.filter(Boolean).filter((d) => d.at <= until).sort((a, b) => a.at - b.at)[0]; if (!next) break; due[due.indexOf(next)] = null; now = Math.max(now, next.at); next.f(); } now = Math.max(now, until); };
const make = () => { now = 0; due = []; draws = 0; settled = 0; const b = new Node('bubble'); return [b, c._growingAnswer({ scrollTo() {} }, b, () => { settled++; })]; };

let [b, g] = make();
g.wait('Thinking…');
t('a word while there is no answer', b.text(), 'Thinking…');
g.show('One.\n\nTw'); pass_(50);
t('it goes when the answer begins', b.text(), c._mdToHtml('One.\n\nTw'));
const first = b.kids[0];
g.wait('Thinking…');
t('and does not come back', b.text(), c._mdToHtml('One.\n\nTw'));
g.show('One.\n\nTwo.\n\nThree'); pass_(500);
t('a finished part stays the same element', b.kids[0], first);
g.finish('One.\n\nTwo.\n\nThree.');
t('and at the end', b.kids[0], first);
t('nothing else is left behind', b.text(), c._mdToHtml('One.\n\nTwo.\n\nThree.'));

// A list that is cut in two would be two lists. The end notices it.
const right = c._mdSettled, items = '- a\n- b\n- c';
c._mdSettled = (text) => Math.min(4, text.length);
[b, g] = make();
g.show(items); pass_(50);
t('(this one is wrong while it is written)', b.text() === c._mdToHtml(items), false);
g.finish(items);
t('should a part ever be wrong, the end is still right', b.text(), c._mdToHtml(items));
c._mdSettled = right;

[b, g] = make();
g.show('Code:\n\n```py\na = 1\n'); pass_(50);
const code = b.lastElementChild.querySelectorAll('code')[0].kids[0], drawn = draws;
g.show('Code:\n\n```py\na = 1\nb < 2\n\nc'); pass_(500);
t('code that grows gets its new letters', code.data, 'a = 1\nb < 2\n\nc');
t('without being drawn again', draws, drawn);
g.show('Code:\n\n```py\na = 1\nb < 2\n\nc\n```\n\nEnd'); pass_(900);
t('until it is complete', b.text(), c._mdToHtml('Code:\n\n```py\na = 1\nb < 2\n\nc\n```\n\nEnd'));
t('which is told, for the files in it', settled > 1, true);

// Whatever is on its way, the page shows it as the renderer would. Letters that
// were added to code stand there as they are, so the picture escapes them.
const looks = (bubble) => bubble.kids.map((k) => (k.code ? k.data.replace(/<code>[^<]*<\/code><\/pre>$/, () => `<code>${c._escapeHtml(k.code.kids[0].data)}</code></pre>`) : k.data)).join('');
const live = (all, step) => {
  [b, g] = make();
  for (let n = step; n <= all.length; n += step) { g.show(all.slice(0, n)); pass_(now + 60); if (looks(b) !== c._mdToHtml(all.slice(0, n))) return JSON.stringify([all.slice(Math.max(0, n - 60), n), looks(b).slice(-160)]); }
  return '';
};
t('the text after a piece of code is not written into it', live('Run:\n\n```py\nx = 1\n```\nUse `x` in the **next** step.\n\n```\nend\n```\n\nDone.', 1), '');
t('nor after tildes, or in a list', live('~~~\na < b\n~~~\nThen this.\n\n1. one\n\n   ```sh\n   ls\n   ```\n   and `more`\n2. two', 1), '');
t('a fence of four holds one of three', live('````md\n```py\nx\n```\n````\nAfter `it`.', 1), '');
let drawnTexts = 0, bad = '';
for (let k = 0; k < 1500 && !bad; k++) {
  const lines = []; for (let i = 3 + rnd(10); i; i--) { lines.push(pick(LINE)); if (rnd(3) === 0) lines.push(''); }
  bad = live(c._mdPlain(lines.join('\n')), 1 + rnd(9)); drawnTexts++;
}
t(`${drawnTexts} random texts look right at every step`, bad, '');

// 2,000 pieces a second for ten seconds, each drawing 30 ms: a slow computer.
[b, g] = make(); cost = 30;
let answer = '';
for (let ms = 0; ms < 10000; ms += 1) { answer += 'ab '; g.show(answer); if (now <= ms) pass_(ms); }
t('a fast model: drawing takes at most a fifth of the time, ' + draws + ' times', draws * cost <= 10000 / 5 + 2 * cost && draws > 40, true);
cost = 0;
g.stop(); const before = draws; pass_(now + 5000);
t('nothing is drawn after the end', draws, before);

// ── The end stays in view for a reader who is there ─────────────────────────

const body = { scrollHeight: 1000, clientHeight: 400, top: 600, get scrollTop() { return this.top; }, set scrollTop(v) { throw new Error('this glides'); },
  scrollTo(o) { if (o.behavior === 'instant') this.top = Math.min(o.top, this.scrollHeight - this.clientHeight); } };
const grow = () => c._keepEnd(body, () => { body.scrollHeight += 100; });
c._showEnd(body);
body.scrollHeight += 300;                     // the lines about the work, before the first word
grow(); t('the end comes into view with the first word', body.top, 1000);
grow(); t('and stays there', body.top, 1100);
body.clientHeight = 340; grow(); t('also when the field for the question grows', body.top, 1260);
body.top = 1250; grow(); t('ten pixels up: the reader reads, nothing moves', body.top, 1250);
body.top = 1300; grow(); t('nor when they read on, past the old end', body.top, 1300);
body.top = body.scrollHeight - body.clientHeight; grow(); t('back at the end it follows again', body.top, body.scrollHeight - body.clientHeight);
t('there is one way to go there', /scrollTop = (?:body|panelBody)\.scrollHeight/.test(js), false);

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
