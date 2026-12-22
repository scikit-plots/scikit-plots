// The keyboard in the model list. Until 2026-12 one arrow key chose a model,
// closed the list and lost the focus.
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, got, want) { if (got === want) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name + ': ' + got); fail++; } }
function cut(from, to) { const i = js.indexOf(from), j = js.indexOf(to, i); if (i < 0 || j < 0) throw new Error('not found: ' + from); return js.slice(i, j); }

// What closes the list.
const on = {}; let closed = 0;
vm.runInNewContext(cut('        // ── Close model sheet on row selection', "        sendBtn.addEventListener('pointerdown'"),
  { modelSheet: { addEventListener: (n, f) => { on[n] = f; } }, _closeSheet: () => { closed++; } });
const at = (...inside) => ({ closest: (s) => inside.includes(s), matches: (s) => inside.includes(s) });
const ROW = '.ai-assistant-panel-model-row', INFO = '.ai-assistant-panel-model-info', RADIO = ROW + ' input[type="radio"]';
const after = (name, event) => { closed = 0; on[name]({ preventDefault() {}, ...event }); return closed; };
t('a press on a row closes', after('click', { detail: 1, target: at(ROW) }), 1);
t('an arrow key does not', after('click', { detail: 0, target: at(ROW) }), 0);
t('the information link does not', after('click', { detail: 1, target: at(ROW, INFO) }), 0);
t('a press beside the rows does not', after('click', { detail: 1, target: at() }), 0);
t('Enter on a model closes', after('keydown', { key: 'Enter', target: at(RADIO) }), 1);
t('Enter on a button of the row does not', after('keydown', { key: 'Enter', target: at(ROW) }), 0);
t('another key does not', after('keydown', { key: 'ArrowDown', target: at(RADIO) }), 0);

// The order of the rows.
function sort(have, want, checked, focused) {
  const row = Object.fromEntries([...have].map((n) => [n, { n, focus() { doc.activeElement = this; } }]));
  const doc = { activeElement: focused ? row[focused] : null }; let moves = 0;
  const bodyEl = { children: [...have].map((n) => row[n]), contains: (e) => bodyEl.children.includes(e),
    appendChild(e) { moves++; bodyEl.children = bodyEl.children.filter((c) => c !== e).concat(e); if (doc.activeElement === e) doc.activeElement = 'body'; } };
  vm.runInNewContext(cut('            var order = pageSlice.map(', '            // 7. Empty state'),
    { pageSlice: [...want].map((n) => ({ row: row[n] })), checkedRow: checked ? row[checked] : null, bodyEl, document: doc });
  return { order: bodyEl.children.map((r) => r.n).filter((n) => want.includes(n) || n === checked).join(''), moves, focus: doc.activeElement && doc.activeElement.n };
}
t('nothing moves when the order is right', sort('abcd', 'abc', 'b', 'b').moves, 0);
t('so the focus stays', sort('abcd', 'abc', 'b', 'b').focus, 'b');
t('another order is applied', sort('abc', 'cab', 'a').order, 'cab');
t('and the focus comes back', sort('abc', 'cab', 'a', 'a').focus, 'a');
t('the chosen model of another page is first', sort('abcd', 'ab', 'd').order, 'dab');

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
