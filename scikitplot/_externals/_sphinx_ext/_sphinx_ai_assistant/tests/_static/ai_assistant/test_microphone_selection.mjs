// Regression harness: microphone rows must select immediately.
//
// Run 58 coupled radio selection to a temporary getUserMedia verification
// promise. On real browsers/pseudo devices that promise can fail or resolve
// differently, leaving the visible radio stuck on "Default" even though the
// user clicked another row. Selection is a routing preference; capture
// verification belongs to recording time.
import fs from 'node:fs';

const src = fs.readFileSync(process.argv[2], 'utf8');

function extract(name) {
  const i = src.indexOf('function ' + name + '(');
  if (i < 0) throw new Error('not found: ' + name);
  let depth = 0, started = false;
  for (let j = i; j < src.length; j++) {
    if (src[j] === '{') { depth++; started = true; }
    else if (src[j] === '}') { depth--; if (started && depth === 0) return src.slice(i, j + 1); }
  }
  throw new Error('unbalanced: ' + name);
}

let pass = 0, fail = 0;
const t = (name, got, want) => {
  if (got === want) pass++;
  else { fail++; console.log(`  FAIL ${name}\n       got  ${JSON.stringify(got)}\n       want ${JSON.stringify(want)}`); }
};

const body = extract('_selectMicDevice');
t('selection performs no capture', body.includes('getUserMedia('), false);

// Execute the actual function with tiny dependency stubs. The critical
// guarantee is synchronous commit before this call returns. What is recorded
// then runs in test_microphone.mjs.
let done = [];
globalThis._mic = { wanted: false };
globalThis._setMicDevice = (id) => { done.push(id); };
globalThis._stopListening = () => { done.push('stop'); };
globalThis._listen = () => { done.push('listen'); };
const select = (0, eval)('(' + body + ')');

for (const id of ['communications', 'physical-device-123', 'default']) {
  done = [];
  select(id);
  t(id + ' commits immediately', done.join(), id);
}
_mic.wanted = true; done = [];
select('physical-device-123');
t('while somebody speaks the new one takes over', done.join(), 'physical-device-123,stop,listen');

// UI state remains ordinary radio semantics and the whole selected row receives
// a persistent visual treatment, not only the tiny check icon.
t('rows retain role radio', src.includes("item.setAttribute('role', 'radio')"), true);
t('checked state is synchronized centrally',
  src.includes("items[i].setAttribute('aria-checked', active ? 'true' : 'false')"), true);

console.log(`${pass} passed, ${fail} failed`);
if (fail) process.exit(1);
