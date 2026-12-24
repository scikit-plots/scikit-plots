// Number n stands beside line n. The numbers began beside the name of the language, and
// the line break at the end of a block was counted as one line more.
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8');
let n = 0, f = 0;
const ok = (cond, msg) => cond ? n++ : (f++, console.error('FAIL ' + msg));
const take = (from, to) => js.slice(js.indexOf(from), js.indexOf(to, js.indexOf(from)));

class El {
  constructor(tag) { this.tag = tag; this.children = []; this.className = ''; this.attrs = {}; this.style = { setProperty: (k, v) => { this.attrs[k] = v; } }; }
  get firstChild() { return this.children[0] || null; }
  get nextSibling() { return null; }
  appendChild(el) { return this.insertBefore(el, null); }
  insertBefore(el, before) {
    if (el.parentNode) el.parentNode.children = el.parentNode.children.filter((x) => x !== el);
    this.children.splice(before ? this.children.indexOf(before) : this.children.length, 0, el);
    el.parentNode = this;
    return el;
  }
  setAttribute(k, v) { this.attrs[k] = v; }
  set textContent(text) { this.children = text ? [Object.assign(new El('#text'), { data: String(text) })] : []; }
  get textContent() { return this.tag === '#text' ? this.data : this.children.map((c) => c.textContent).join(''); }
  querySelector(selector) {
    for (const child of this.children) {
      if (child.className === selector.slice(1)) return child;
      const found = child.querySelector(selector);
      if (found) return found;
    }
    return null;
  }
}
const c = vm.createContext({ document: { createElement: (tag) => new El(tag) } });
vm.runInContext(take('    function _attachmentLineCount(', '    function _readAttachmentText(') +
  take('    function _buildLineNumberedSheet(', '    // ── In-place file preview'), c);

// ── How many lines ───────────────────────────────────────────────────────
for (const [text, want] of [
  ['', 0], ['a', 1], ['a\n', 1], ['a\nb', 2], ['a\nb\n', 2], ['a\r\nb\r\n', 2], ['a\rb\r', 2],
  ['\n', 1], ['a\n\n', 2], ['a\n\n\n', 3], ['\n\na', 3],
]) ok(c._attachmentLineCount(text) === want, `${JSON.stringify(text)} has ${want} line(s), not ${c._attachmentLineCount(text)}`);
ok(c._attachmentLineCount(null) === 0 && c._attachmentLineCount(undefined) === 0, 'no text has no line');

// ── The numbers and what stands above them ───────────────────────────────
function sheet(text, lang) {
  const parent = new El('div'), pre = new El('pre');
  if (lang) { const label = new El('span'); label.className = 'ai-md-code-lang'; label.textContent = lang; pre.appendChild(label); }
  const code = new El('code'); code.textContent = text; pre.appendChild(code); parent.appendChild(pre);
  const before = pre.textContent, made = c._buildLineNumberedSheet(pre, text, 'x');
  ok(pre.textContent === before && made.children[1] === pre, 'the code keeps its text and stands after the numbers');
  return made.children[0];
}
const named = sheet('a\nb\n', 'python');
ok(named.children.length === 2 && named.children[0].className === 'ai-md-code-lang' && named.children[0].textContent === '\u00a0',
  'above the numbers is the line of the language, empty');
ok(named.children[1].textContent === '1\n2', 'two lines have the numbers 1 and 2');
ok(named.attrs['aria-hidden'] === 'true', 'nobody hears any of it');
const plain = sheet('a\nb\n', '');
ok(plain.children.length === 1 && plain.textContent === '1\n2', 'a block without a language has no line above');
ok(sheet('x\n'.repeat(9)).attrs['--ai-gutter-digits'] === '1', 'nine lines need room for one digit');
ok(sheet('', 'python').textContent === '\u00a0', 'an empty block has no number');

// ── One way to count ─────────────────────────────────────────────────────
// Three places still split a text by themselves. They choose how high a box is; no reader sees the number.
const own = js.split('\n').filter((line) => /\.split\([^)]*\\n[^)]*\)\.length/.test(line) && !line.includes('return text.replace('));
ok(own.length === 3 && own.every((line) => /^\s*var (lines = text \? text\.split\('\\n'\)|lineCount = String\(text )/.test(line)),
  'no place that shows a number counts by itself: ' + own.map((line) => line.trim()).join(' / '));

console.log(`${n} passed, ${f} failed`); if (f) process.exit(1);
