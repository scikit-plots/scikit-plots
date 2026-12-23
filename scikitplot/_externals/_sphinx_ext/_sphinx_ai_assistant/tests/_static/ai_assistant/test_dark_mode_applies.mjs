// A rule for dark mode has to wait for the mark that a page really has, and text
// on a colour of the theme has to change with that colour.
import fs from 'node:fs';

const css = fs.readFileSync(process.argv[3], 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
let n = 0, f = 0;
const ok = (cond, msg) => cond ? n++ : (f++, console.error('FAIL ' + msg));

const rules = css.split('}').map((part) => {
    const at = part.lastIndexOf('{');
    if (at < 0) return null;
    const head = part.slice(0, at);
    return { selector: head.slice(head.lastIndexOf('{') + 1).trim(), body: part.slice(at + 1) };
}).filter(Boolean);
const lineOf = (rule) => rule.selector.replace(/\s+/g, ' ').slice(0, 100);

// ── The mark ─────────────────────────────────────────────────────────────
// PyData writes data-theme on <html>, Furo on <body>. Neither writes
// data-bs-theme: 388 rules waited for it and no reader ever saw one of them.
const lost = rules.filter((r) => /\[data-(?:bs-theme|mode)\b|\.dark\b/.test(r.selector));
ok(lost.length === 0, 'every rule waits for a mark that pages have: ' + lost.map(lineOf).join(' | '));
const dark = rules.filter((r) => /\[data-theme="dark"\]/.test(r.selector));
ok(dark.length > 50, 'the rules for dark mode are there');
ok(dark.every((r) => r.selector.split(',').every((s) => /^\s*\[data-theme="dark"\]/.test(s))),
   'a list of selectors is for dark mode as a whole or not at all');

// ── Text on a colour of the theme ────────────────────────────────────────
// The primary colour is dark in light mode and light in dark mode. White text
// on it had a contrast of 2.5 in dark mode; 4.5 is needed.
const value = (body, name) => (body.match(new RegExp('(?:^|[;\\s])' + name + '\\s*:\\s*([^;]+)')) || ['', ''])[1];
const ground = (body) => value(body, 'background-color') || value(body, 'background');
const filled = (kind) => rules.filter((r) => new RegExp('^\\s*var\\(\\s*--pst-color-' + kind + '\\s*[,)]').test(ground(r.body)) && value(r.body, 'color'));
for (const kind of ['primary', 'danger']) {
    const all = filled(kind);
    ok(all.length > 0, 'controls with the ' + kind + ' colour are found');
    const wrong = all.filter((r) => !value(r.body, 'color').includes('--pst-color-' + kind + '-text'));
    ok(wrong.length === 0, 'text on the ' + kind + ' colour takes its partner: ' + wrong.map(lineOf).join(' | '));
}
const bubble = rules.find((r) => r.selector === '.ai-assistant-panel-bubble--user' && value(r.body, 'color'));
ok(bubble && value(bubble.body, 'color').includes('--pst-color-primary-text'), 'the question of the reader too');

// ── Colours that the script asks for ─────────────────────────────────────
ok(dark.some((r) => /--ai-github-accent\s*:/.test(r.body)), 'the black of GitHub is not black on dark');

console.log(`${n} passed, ${f} failed`);
if (f) process.exit(1);
