// The small buttons of the panel have an area for a finger around them.
//
// They were 14 to 32 px high on a touch screen. What a press really hits is
// measured in a browser (case `panel.pressed-with-a-finger`); this keeps the rule
// itself whole.
//
// Usage: node <this file> <path to ai-assistant.js>   (defaults to the runtime)
import assert from 'node:assert/strict';
import fs from 'node:fs';

const js = fs.readFileSync(process.argv[2] || new URL('../../../_static/ai-assistant.js', import.meta.url), 'utf8');
const css = fs.readFileSync(new URL('../../../_static/ai-assistant.css', import.meta.url), 'utf8');
const from = css.indexOf('/* ── Room for a finger');
const part = css.slice(from, css.indexOf('\n}\n', from)).replace(/\/\*[^]*?\*\//g, '');

assert.match(part, /^\s*@media \(pointer: coarse\) \{\s*:where\(/, 'only on a touch screen; a position a button has is kept');
const list = part.slice(part.indexOf(':where(') + 7, part.indexOf(') {\n        position'));
const buttons = list.split(',').map((s) => s.trim());
for (const selector of buttons) {
  for (const name of selector.match(/\.[\w-]+/g)) assert.ok(js.includes(name.slice(1)), `${name} is not in the script`);
}
assert.match(part, /inset: min\(0px, \(100% - 2\.75rem\) \/ 2\) calc\(-1 \* var\(--reach, 0px\)\);/, 'up to 44px high, never less than the button');

// How far each reaches to its sides: known, and only for buttons of the list.
const reach = [...part.matchAll(/\n    ([^{}]+?)\s*\{ --reach: ([^;]+); \}/g)].flatMap(([, names, size]) => names.split(',').map((n) => [n.trim(), size]));
assert.equal(reach.length, 11);
for (const [name, size] of reach) {
  assert.ok(buttons.includes(name) || name === '.ai-assistant-panel-header-menu', name);
  assert.ok(parseFloat(size) * (size.endsWith('rem') ? 16 : 1) <= 13, `${name}: ${size}`);
}
// A button that clips what is outside it has no area around it.
assert.match(part, /\.ai-assistant-panel-subbar-right \{ overflow: clip visible; \}/);
assert.match(part, /button:not\(\[data-overflow-hidden\]\) \{ overflow: visible; \}/);
// Several lines of buttons: the area of one would lie over the next line.
assert.match(part, /--choices > \.ai-assistant-panel-bubble-action \{ min-height: 2\.75rem; \}/);

// With a mouse, too, no control is smaller than 24 x 24 px (case `panel.pressed-with-a-mouse`).
const start = css.indexOf('/* ── Room for a mouse'), least = css.slice(start, from).replace(/\/\*[^]*?\*\//g, '');
assert.ok(start > 0 && start < from, 'before the larger one, which wins on a touch screen');
assert.doesNotMatch(least, /@media/, 'for every pointer');
assert.match(least, /inset: min\(0px, \(100% - 24px\) \/ 2\);/);
assert.match(least, /isolation: isolate;[^}]*z-index: -1;/, 'behind a check box or a link in it, never over it');
for (const [name] of least.match(/:where\(([^)]*)\)/)[1].matchAll(/\.[\w-]+/g)) assert.ok(js.includes(name.slice(1)), `${name} is not in the script`);
assert.match(least, /-subbar-right > button,\s*\.ai-assistant-mic-perm-settings-copy \{ min-height: 24px; \}/, 'these clip what is outside them');
assert.match(least, /-mover::after \{ inset-inline: -7px -3px; \}/, 'the button for the menu, right beside it, keeps its own 24px');
console.log('1 passed, 0 failed');  // a wrong rule ends the run
