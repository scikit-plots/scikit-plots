// The row of buttons under the question field, and what a low panel does. How it
// looks in many windows is measured by the browser cases panel.low-window,
// panel.phone-on-its-side, panel.dragged-small and panel.row-while-listening.
import fs from 'node:fs';
const src = fs.readFileSync(process.argv[2], 'utf8');
const css = fs.readFileSync(process.argv[3], 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
let passed = 0, failed = 0;
function eq(got, want, name) {
  const [a, b] = [JSON.stringify(got), JSON.stringify(want)];
  if (a === b) passed++; else { failed++; console.error(`FAIL ${name}\n  got  ${a}\n  want ${b}`); }
}
const extract = (name) => { const at = src.indexOf(`function ${name}(`); return src.slice(at, src.indexOf('\n    }\n', at) + 6); };
const rules = (selector) => css.split(/\n(?=\S)/).filter((r) => r.startsWith(selector + ' {'));

// -- how much room the panel has
function panel(max, { height = '', rem = 16 } = {}) {
  const input = { rows: 2, resized: 0 }, root = {};
  const node = { _box: { height: parseFloat(height) }, attrs: {}, max,
    getAttribute(k) { return this.attrs[k] ?? null; }, setAttribute(k, v) { this.attrs[k] = v; }, removeAttribute(k) { delete this.attrs[k]; } };
  const run = new Function('window', 'document', '_autoResizeInput', `${extract('_fitRoom')} return _fitRoom;`)(
    { getComputedStyle: (e) => (e === root ? { fontSize: rem + 'px' } : { maxHeight: node.max }) },
    { documentElement: root, getElementById: () => input }, (e) => { e.resized++; });
  run(node);
  return { node, input, again: () => { run(node); return node.attrs['data-room'] ?? null; }, get room() { return node.attrs['data-room'] ?? null; } };
}
eq(panel('884px').room, null, 'a usual window');
eq(panel('576px').room, null, 'from 36rem on there is room enough');
eq([panel('575px').room, panel('575px').input.rows], ['low', 1], 'a low window');
eq(panel('287px').room, 'least', 'a page at 400 %');
eq(panel('884px', { height: '320px' }).room, 'low', 'a panel that was dragged small');
eq(panel('884px', { height: '700px' }).room, null, 'or not so small');
eq(panel('633px', { rem: 24 }).room, 'low', 'large text needs more room');
eq(panel('none').room, null, 'no limit is no lack');
{
  const p = panel('374px');
  p.again();
  eq(p.input.resized, 1, 'nothing happens while nothing changes');
  p.node.max = '884px';
  eq([p.again(), p.input.rows, p.input.resized], [null, 2, 2], 'turned upright again');
}
eq(/window\.addEventListener\('resize', function \(\) \{ _fitRoom\(panel\); \}/.test(src), true, 'a short conversation keeps its size, so the window is watched, too');
eq(/e\.target === panel && e\.propertyName === 'max-height'\) _fitRoom\(panel\)/.test(src), true, 'and the end of the movement that follows');

// -- one place decides, and it is the stylesheet
eq(/data-footer-compact|_footerElementWidth|_syncFooterActionFit/.test(src + css), false, 'no script measures the row');
for (const selector of ['.ai-assistant-panel-footer-actions', '.ai-assistant-panel-footer-actions-right', '.ai-assistant-panel-inline-model-picker',
  '.ai-assistant-panel-inline-picker-texts', '.ai-assistant-panel-footer-btn--send.has-text']) {
  eq(rules(selector).length, 1, selector + ' is defined once');
}
eq(/flex-wrap/.test(rules('.ai-assistant-panel-footer-actions')[0] + rules('.ai-assistant-panel-footer-actions-right')[0]), false, 'the row never wraps');
eq(/\.ai-assistant-panel-inline-picker-texts:has\(> \[data-effort="default"\]\) \{ flex-wrap: wrap; \}/.test(css), true, 'the word "Default" gives way to the name');
eq(/ai-assistant-panel-inline-picker-effort[^{]*\{[^}]*display:\s*none/.test(css), false, 'an effort that somebody chose stays');
{
  const gone = [...css.matchAll(/@container ai-panel-footer ([^{]+) \{\s*\.ai-assistant-panel-inline-picker-(\w+) \{ display: none; \}/g)].map((m) => [m[2], m[1]]);
  eq(gone, [['more', '(max-width: 16rem)'], ['chev', '(min-width: 20.01rem) and (max-width: 24rem)'], ['more', '(max-width: 20rem)']],
    'the arrow that only decorates goes before the one that opens the short list');
}
{
  const button = extract('_buildInlineModelPicker');
  eq([button.indexOf('texts.appendChild(lbl)') < button.indexOf("'ai-assistant-panel-inline-picker-effort', texts)"),
    button.indexOf("'ai-assistant-panel-inline-picker-effort', texts)") < button.indexOf('btn.appendChild(chev)')], [true, true], 'name, effort, chevron');
}

// -- what goes in a low panel is somewhere else, too
{
  const low = css.split('}').filter((rule) => rule.trim().startsWith('.ai-assistant-panel[data-room] ') && rule.endsWith('{ display: none; '))
    .flatMap((rule) => rule.split('{')[0].split(',').map((one) => one.trim().split('.ai-assistant-').pop()));
  eq(low, ['panel-subbar', 'panel-speak-row', 'panel-footer-credit', 'panel-footer-note-long'], 'what a low panel leaves out');
  eq(/\.ai-assistant-panel\[data-room\] \.ai-assistant-panel-footer-note-short \{ display: inline; \}/.test(css), true, 'the notice about mistakes stays, shorter');
}

console.log(`${passed} passed, ${failed} failed`);
if (failed) process.exit(1);
