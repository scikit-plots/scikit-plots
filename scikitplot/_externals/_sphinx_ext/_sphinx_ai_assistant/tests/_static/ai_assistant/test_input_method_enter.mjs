// Enter confirms a word in a Japanese, Chinese or Korean input method. Until
// 2026-12 it also sent the unfinished question. The browser case
// `panel.input-method` (tools/maint_tools/docs_stack_ui_data) shows it in the
// page; here the rule holds for every Enter handler, also a future one.
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, ok) { if (ok) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name); fail++; } }

const start = js.indexOf('function _inComposition(e) {');
const inComposition = vm.runInNewContext('(' + js.slice(start, js.indexOf('\n    }', start) + 6) + ')');
t('a key inside a composition', inComposition({ key: 'Enter', isComposing: true, keyCode: 13 }));
t('Safari: the composition has ended, the key code tells', inComposition({ key: 'Enter', isComposing: false, keyCode: 229 }));
t('an ordinary Enter', !inComposition({ key: 'Enter', isComposing: false, keyCode: 13 }));
t('an event without these fields', !inComposition({ key: 'Enter' }));

// A handler is safe when its condition asks, when it needs Ctrl or Command,
// when it is the "Enter or Space" of a button, or when its caller has asked.
const lines = js.split('\n');
const open = [];
lines.forEach((line, i) => {
  if (!/\.key === 'Enter'/.test(line)) return;
  const asks = /_inComposition\(/.test(line);
  const button = /=== 'Enter' \|\| \w+\.key === ' '/.test(line);
  const chord = /ctrlKey \|\| \w+\.metaKey/.test(line);
  const before = lines.slice(Math.max(0, i - 3), i).join('\n');
  const askedAbove = /if \(_inComposition\(e\)\) return;/.test(before);
  const slash = /e\.key === 'Tab' \|\| \(e\.key === 'Enter'/.test(line);
  if (!(asks || button || chord || askedAbove || slash)) open.push((i + 1) + ': ' + line.trim());
});
t('no Enter handler forgets the input method ' + open.join(' | '), open.length === 0);

const composer = js.indexOf("input.addEventListener('keydown', function (e) {\n            if (_inComposition(e)) return;\n            if (_handleSlashCommandKeydown(e)) return;");
t('the slash menu is asked only after the composition', composer > 0);
t('the slash menu has no other caller', js.split('_handleSlashCommandKeydown(e)').length === 3);
t('one definition, no copy of the condition', js.split('keyCode === 229').length === 2);

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
