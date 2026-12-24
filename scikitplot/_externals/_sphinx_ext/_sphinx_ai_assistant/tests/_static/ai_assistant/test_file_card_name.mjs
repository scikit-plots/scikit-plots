// The card of a file shows its name. The section of the cards is a container, and a
// container counts as 0 px wide for its parent: the answer was as wide as its text.
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8'), css = fs.readFileSync(process.argv[3], 'utf8');
let n = 0, f = 0;
const ok = (cond, msg) => cond ? n++ : (f++, console.error('FAIL ' + msg));
const take = (from, to) => js.slice(js.indexOf(from), js.indexOf(to, js.indexOf(from)));
const plain = css.replace(/\/\*[\s\S]*?\*\//g, '');
const rule = (selector) => plain.split(selector + ' {').slice(1).map((rest) => rest.split('}')[0]).join('\n');

// ── The width of the answer ──────────────────────────────────────────────
const surfaces = plain.match(/([^{}]+)\{\s*container-type: inline-size;\s*container-name: ai-artifact-surface;/)[1]
  .split(',').map((s) => s.trim());
ok(surfaces.length > 0, 'the containers are found');
const wide = rule(`.ai-assistant-panel-bubble--assistant:has(${surfaces.join(', ')})`);
ok(/align-self: stretch/.test(wide) && /max-width: none/.test(wide), 'an answer takes the width for every container it can hold');

// ── The parts of a path ──────────────────────────────────────────────────
class El {
  constructor() { this.children = []; this.className = ''; this.text = ''; }
  appendChild(child) { this.children.push(child); return child; }
  set textContent(text) { this.text = text; }
  get textContent() { return this.text + this.children.map((c) => c.textContent).join(''); }
}
const c = vm.createContext({ document: { createElement: () => new El() } });
vm.runInContext(take('    function _appendPathParts(', '    function _appendChangedFileSummary('), c);
const parts = (path) => {
  const el = new El();
  c._appendPathParts(el, path);
  ok(el.textContent === path, 'the parts are the path, letter by letter: ' + path);
  return el.children[0].children.map((p) => p.textContent);
};
const same = (path, want) => ok(JSON.stringify(parts(path)) === JSON.stringify(want), 'the parts of ' + path);
same('src/app.py', ['src', '/app.py']);
same('a/b/c/d.txt', ['a/b/c', '/d.txt']);
same('README', ['README']);
same('/app.py', ['/app.py']);
same('docs/<b>.txt', ['docs', '/<b>.txt']);
ok(!/innerHTML/.test(take('    function _appendPathParts(', '    function _appendChangedFileSummary(')), 'a name is never read as HTML');
ok(js.includes('_appendPathParts(name, entry.path);'), 'the card uses them');

// ── What gives way ───────────────────────────────────────────────────────
ok(/flex: 0 1 auto/.test(rule('.ai-md-artifact-folder')) && /min-width: 0/.test(rule('.ai-md-artifact-folder')), 'the folders give way');
ok(/flex: 0 0 auto/.test(rule('.ai-md-artifact-file')) && /max-width: 100%/.test(rule('.ai-md-artifact-file')), 'the filename does not, unless it is longer than the card');
ok(/direction: ltr/.test(rule('.ai-md-artifact-path')), 'a path reads from left to right on every page');
ok(/direction: ltr/.test(rule('.ai-assistant-panel-diff-stat')), 'and so do its numbers');

console.log(`${n} passed, ${f} failed`); if (f) process.exit(1);
