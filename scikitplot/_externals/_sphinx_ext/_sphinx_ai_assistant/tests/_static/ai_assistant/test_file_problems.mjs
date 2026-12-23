// A file that cannot go to a model: the reader learns why and what helps, not
// "please retry", which never helps here.
import fs from 'node:fs';
const src = fs.readFileSync(process.argv[2], 'utf8');
let passed = 0, failed = 0;
function ok(cond, name) { if (cond) passed++; else { failed++; console.error('FAIL ' + name); } }
const cut = (from, to) => { const at = src.indexOf(from); return src.slice(at, src.indexOf(to, at) + to.length); };

const say = new Function(`
  function _sanitizeDiagnosticText(t) { return String(t); }
  ${cut('var _SAFE_PROXY_ERROR_CODE_RE =', '\n')}
  ${cut('function _safeErrorDiagnostic(', '\n    }\n')}
  ${cut('var _FILE_PROBLEMS = {', '\n    };\n')}
  ${cut('function _requestFailureDisplayText(', '\n    }\n')}
  return { say: _requestFailureDisplayText, known: Object.keys(_FILE_PROBLEMS) };`)();

const thrown = [...new Set([...src.matchAll(/new Error\('(AI_RESOURCE_\w+)'\)/g)].map((m) => m[1]))];
ok(thrown.length >= 11, 'the reasons are found in the script');
const texts = new Set();
for (const code of thrown) {
  const text = say.say(new Error(code));
  texts.add(text);
  ok(!/retry/i.test(text), code + ' does not ask for the same again');
  ok(/ Nothing was sent\.$/.test(text), code + ' says that nothing left the browser');
  ok(/Ask without|Attach|Choose another|Save it/i.test(text), code + ' says what helps');
}
ok(texts.size === thrown.length, 'every reason has words of its own');
ok(say.known.every((code) => thrown.includes(code)), 'and none is kept that cannot happen');
ok(/Please retry/.test(say.say(new Error('something else'))), 'an unknown problem is still one to try again');

console.log(`${passed} passed, ${failed} failed`);
if (failed) process.exit(1);
