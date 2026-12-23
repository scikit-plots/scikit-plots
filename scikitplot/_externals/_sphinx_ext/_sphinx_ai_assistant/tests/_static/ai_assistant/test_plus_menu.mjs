// The + menu offers only what works, and says what is true.
import fs from 'node:fs';
const src = fs.readFileSync(process.argv[2], 'utf8');
const css = fs.readFileSync(process.argv[3], 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
let passed = 0, failed = 0;
function ok(cond, name) { if (cond) passed++; else { failed++; console.error('FAIL ' + name); } }
const extract = (name) => { const at = src.indexOf(`function ${name}(`); return src.slice(at, src.indexOf('\n        }\n', at) + 10); };

// -- the entry for scripts of the page
for (const on of [true, false]) {
  const label = {}, item = {};
  new Function('integrationLabel', 'integrationItem', '_feedbackDomIntegrationEnabled',
    `${extract('_syncIntegrationItem')} _syncIntegrationItem();`)(label, item, on);
  ok(label.hidden === !on && item.hidden === !on, on ? 'it is there when the page may have events' : 'and gone when a press would do nothing');
}
ok(extract('_openAttachMenu').includes('_syncIntegrationItem();'), 'it is looked up every time the menu opens');
ok(/\.ai-assistant-panel-attach-menu-item\[hidden\] \{ display: none; \}/.test(css), 'a hidden entry takes no room');
ok(/if \(!_feedbackDomIntegrationEnabled\) return;\s+panel\.dispatchEvent\(new CustomEvent\('ai-assistant-attach'/.test(src), 'a press asks for the permission again');
ok(!src.includes('Attachment integration is off'), 'no entry that only says it is off');

// -- a key that a phone does not have: the last rule wins, so order matters
{
  const shown = css.lastIndexOf('.ai-assistant-panel-attach-menu-shortcut {\n');
  const gone = css.indexOf('.ai-assistant-panel-attach-menu-shortcut { display: none; }');
  ok(shown > 0 && gone > shown, 'the touch rule comes after the one that shows the keys');
}

// -- the words
ok(!/safe text may|stay local\.|staged files ·|Direct files need/.test(src), 'nothing says that only text leaves the computer');
ok(src.includes('Nothing is sent before you press Send.'), 'what is true for every file');

console.log(`${passed} passed, ${failed} failed`);
if (failed) process.exit(1);
