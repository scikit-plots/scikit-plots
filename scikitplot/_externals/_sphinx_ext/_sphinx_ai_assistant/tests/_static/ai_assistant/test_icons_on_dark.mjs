// In dark mode the theme puts a white ground behind every picture of a page. Our
// icons do without it, and an icon that nobody knows keeps it.
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8'), css = fs.readFileSync(process.argv[3], 'utf8');
let n = 0, f = 0;
const ok = (cond, msg) => cond ? n++ : (f++, console.error('FAIL ' + msg));
const take = (from, to) => js.slice(js.indexOf(from), js.indexOf(to, js.indexOf(from)));
const c = vm.createContext({ atob, getStaticAssetUrl: (name) => 'https://docs.example/_static/' + name });
vm.runInContext(take('    var _ICONS_ON_DARK = {', '    // ── Widget placement'), c);
const file = (name) => c._iconOnDark('https://docs.example/_static/' + name);
const svg = (inner, attrs = '') => 'data:image/svg+xml;base64,' + btoa(`<svg viewBox="0 0 8 8"${attrs}>${inner}</svg>`);

// ── Files ────────────────────────────────────────────────────────────────
ok(file('claude.svg') === 'lighter' && file('ai-panel.svg') === 'inverted' && file('file-pdf.svg') === 'as-it-is', 'our files are known');
ok(file('claude.svg?v=3') === 'lighter', 'also with a version');
ok(file('our-logo.svg') === '' && file('constructor.svg') === '' && file('claude.png') === '', 'a file of the site keeps the ground');
ok(c._iconOnDark('https://elsewhere.example/claude.svg') === '', 'also one of the same name from elsewhere');
const wrong = Object.entries(c._ICONS_ON_DARK).filter(([name, look]) => {
  const text = fs.readFileSync(new URL('./' + name + '.svg', 'file://' + fs.realpathSync(process.argv[2])), 'utf8');
  const seen = c._iconOnDark('data:image/svg+xml;base64,' + Buffer.from(text).toString('base64'));
  return seen && seen !== look;
});
ok(wrong.length === 0, 'the list says what the files are: ' + wrong.map(([name]) => name).join(', '));

// ── An SVG as a data address ─────────────────────────────────────────────
ok(c._iconOnDark(svg('<path fill="#888"/>')) === 'lighter', 'grey gets lighter');
ok(c._iconOnDark(svg('<path/>')) === 'inverted' && c._iconOnDark(svg('<path stroke="currentColor" fill="none"/>')) === 'inverted', 'black turns light');
ok(c._iconOnDark(svg('<path fill="#4285F4"/>')) === 'as-it-is', 'a clear colour stays');
ok(c._iconOnDark(svg('<path fill="#00205b"/>')) === '', 'a dark colour keeps the ground');
ok(c._iconOnDark(svg('<path fill="#111"/><path fill="#fff"/>')) === '', 'and so does an icon with several');
ok(c._iconOnDark(svg('<style>path{fill:red}</style><path/>')) === '' && c._iconOnDark(svg('<path fill="url(#a)"/>')) === '', 'or one whose colours are elsewhere');
ok(c._iconOnDark('data:image/svg+xml,%3Csvg%3E%3Cpath fill="%23888"/%3E%3C/svg%3E') === 'lighter', 'written in the other way');
ok(c._iconOnDark('data:image/svg+xml;base64,***') === '' && c._iconOnDark('data:image/svg+xml,%E0%A4%A') === '', 'one that cannot be read');
ok(c._iconOnDark('data:image/png;base64,AAAA') === '' && c._iconOnDark('') === '', 'or is no SVG');

// ── The picture ──────────────────────────────────────────────────────────
const img = { attrs: {}, classes: new Set(), classList: { toggle(name, on) { img.classes[on ? 'add' : 'delete'](name); } }, setAttribute(k, v) { img.attrs[k] = v; } };
c._setIcon(img, 'https://docs.example/_static/file-pdf.svg');
ok(img.classes.has('dark-light') && img.attrs['data-on-dark'] === 'as-it-is' && img.src.endsWith('file-pdf.svg'), 'the theme is told that the icon fits both modes');
c._setIcon(img, 'https://docs.example/_static/other.svg');
ok(!img.classes.has('dark-light') && img.attrs['data-on-dark'] === '', 'and not of one that is unknown');
ok(!/(?:mainIcon|dropIcon|icon|iconEl)\.src = (?!origSrc)/.test(js.replace("iconEl.src           = getStaticAssetUrl('checked.svg')", '')), 'every icon of the button goes this way');
for (const look of ['lighter', 'inverted']) ok(new RegExp(`\\[data-theme="dark"\\] \\.ai-assistant-container img\\[data-on-dark="${look}"\\] \\{ filter:`).test(css), look + ' has its rule, in dark mode only');

console.log(`${n} passed, ${f} failed`);
if (f) process.exit(1);
