// The conversation that goes with a question: long turns are shortened, and what
// is missing is marked. The bounds are those of the proxy itself.
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8');
const root = process.argv[4] || path.dirname(path.dirname(process.argv[2]));
const py = fs.readFileSync(path.join(root, '_hf_spaces_proxy', '_space', '_utils', '_chat_contract.py'), 'utf8');
let pass = 0, fail = 0;
function t(name, got, want) { if (got === want) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name + '\n  got  ' + got + '\n  want ' + want); fail++; } }
const cut = (start, end) => { const a = js.indexOf(start); if (a < 0) throw new Error('not found: ' + start); return js.slice(a, js.indexOf(end, a)); };
const fn = (name) => cut(`    function ${name}(`, '\n    }\n') + '\n    }\n';
const number = (name) => Number(new RegExp(`^${name} = ([\\d_]+)`, 'm').exec(py)[1].replace(/_/g, ''));
const proxy = { maxTurns: number('MAX_HISTORY_TURNS'), maxTurnChars: number('MAX_HISTORY_TURN_CHARS'), maxTotalChars: number('MAX_HISTORY_TOTAL_CHARS') };

const c = vm.createContext({ _transcript: [] });
vm.runInContext(cut('    var _CHAT_HISTORY_FALLBACK', '\n') + '\n' + fn('_chatTurnText') + fn('_chatHistoryForRequest'), c);
const local = c._CHAT_HISTORY_FALLBACK;
const plan = (turns, bounds) => { c._transcript = turns.map(([role, text]) => ({ role, text })); return c._chatHistoryForRequest(bounds, true); };
const q = (text) => ['user', text], a = (text) => ['assistant', text];

let got = plan([q('One?'), a('1'), q('Two?')], proxy);
t('a short conversation goes as it is', JSON.stringify(got), '{"turns":[{"role":"user","content":"One?"},{"role":"assistant","content":"1"}],"chars":5,"dropped":0,"shortened":0}');

const long = '## Step 1\n' + 'x'.repeat(9000) + '\n## Step 9\nThe end.';
for (const [name, bounds] of [['proxy', proxy], ['local', local]]) {
  got = plan([q('How?'), a(long), q('Explain step 9 of that.')], bounds);
  const text = got.turns[1].content, [, head, missing, tail] = /^([^]*)\n\[… (\d+) characters left out …\]\n([^]*)$/.exec(text);
  t(`${name}: the long answer goes with the next question`, got.turns.length + ' ' + got.dropped + ' ' + got.shortened, '2 0 1');
  t(`${name}: it begins as it began, and ends as it ended`, head.startsWith('## Step 1\n') + ' ' + tail.endsWith('## Step 9\nThe end.'), 'true true');
  t(`${name}: the mark counts what is missing`, head.length + Number(missing) + tail.length, long.length);
  t(`${name}: it fits and uses the room`, text.length <= bounds.maxTurnChars && text.length > bounds.maxTurnChars - 40, true);
}
got = plan([q('Read my file. ' + 'y'.repeat(20000)), a('Read.'), q('And?')], proxy);
t('so does a long question with a file in it', got.turns.map((turn) => turn.role).join(' '), 'user assistant');
t('an error is no turn, and neither is an empty answer', JSON.stringify(plan([q('One?'), ['error', 'No.'], q('Two?'), a(''), q('Three?')], proxy).turns.map((turn) => turn.content)), '["One?","Two?"]');

// Any conversation: what goes is the end of it, in order and without a gap, and
// the proxy accepts it.
let seed = 20261223;
const rnd = (n) => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed % n; };
let wrong = '', cutTurns = 0, leftOut = 0;
for (let k = 0; k < 4000 && !wrong; k++) {
  const turns = Array.from({ length: 2 * rnd(12) }, (_, i) => [i % 2 ? 'assistant' : 'user', i + ':' + (rnd(3) ? '😀é漢a' : 'b').repeat(rnd(4) ? rnd(300) : rnd(3000)) + ':' + i]);
  const bounds = rnd(2) ? proxy : { maxTurns: 1 + rnd(12), maxTurnChars: 200 + rnd(6000), maxTotalChars: 200 + rnd(30000) };
  got = plan([...turns, q('now')], bounds);
  const sent = turns.slice(turns.length - got.turns.length);
  cutTurns += got.shortened; leftOut += got.dropped;
  const bad = got.turns.length + got.dropped !== turns.length || got.turns.length > bounds.maxTurns
    || got.chars !== got.turns.reduce((n, turn) => n + turn.content.length, 0) || got.chars > bounds.maxTotalChars
    || got.turns.some((turn, i) => turn.role !== sent[i][0] || turn.content.length > bounds.maxTurnChars || !turn.content.isWellFormed()
      || !turn.content.startsWith(sent[i][1].slice(0, 9)) || !turn.content.endsWith(sent[i][1].slice(-20)))
    || got.shortened !== got.turns.filter((turn, i) => turn.content !== sent[i][1]).length;
  if (bad) wrong = JSON.stringify([bounds, turns.map((turn) => turn[1].length), got.turns.map((turn) => turn.content.length), got.dropped]);
}
t('4000 random conversations fit, end where they ended and have no gap', wrong, '');
t(`and enough of them had to be cut (${cutTurns} turns shortened, ${leftOut} left out)`, cutTurns > 1000 && leftOut > 1000, true);

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
