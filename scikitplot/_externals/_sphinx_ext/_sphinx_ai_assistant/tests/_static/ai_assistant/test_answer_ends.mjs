// How an answer ended, and the rest of one that was cut: joined, it is the
// answer that would have come in one go.
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, got, want) { if (got === want) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name + '\n  got  ' + JSON.stringify(got) + '\n  want ' + JSON.stringify(want)); fail++; } }
const cut = (start, end) => { const a = js.indexOf(start); if (a < 0) throw new Error('not found: ' + start); return js.slice(a, js.indexOf(end, a)); };
const fn = (name) => cut(`    function ${name}(`, '\n    }\n') + '\n    }\n';
const c = vm.createContext({});
vm.runInContext(cut('    var _ANSWER_ENDS', '\n    };') + '\n    };\n' + cut('    var _MD_FENCE_RE', '\n') + '\n' + fn('_mdPlain') + fn('_mdOpenCode') + fn('_answerEnd') + fn('_answerEndMark') + fn('_answerTextToKeep') + fn('_answerJoiner'), c);

// ── What the provider says ──────────────────────────────────────────────────

for (const [said, mark] of [['stop', ''], ['length', 'length'], ['MAX_TOKENS', 'length'], ['max_tokens', 'length'], ['model_length', 'length'], ['content_filter', 'filtered'], ['tool_calls', ''], [null, ''], [undefined, '']]) t(`finish_reason ${said}`, c._answerEnd(said), mark);
t('a stored mark is one of ours', [c._answerEndMark('left'), c._answerEndMark('constructor'), c._answerEndMark('<b>'), c._answerEndMark(null)].join(), 'left,,,');

// ── An answer that leaves the panel ─────────────────────────────────────────

const kept = (text, end, role = 'assistant') => c._answerTextToKeep({ role, text, end });
t('a complete answer is kept as it is', kept('Done.', undefined), 'Done.');
t('a question, too, whatever is written in it', kept('Why?', 'length', 'user'), 'Why?');
t('an unfinished one says so', kept('Half', 'length'), 'Half\n\n[This answer reached the length limit.]');
t('also behind open code', kept('```py\nx = 1', 'stopped'), '```py\nx = 1\n```\n\n[You stopped this answer.]');
t('and behind code in a list', kept('1. one\n\n   ~~~\n   ls\n', 'stopped'), '1. one\n\n   ~~~\n   ls\n   ~~~\n\n[You stopped this answer.]');
t('closed code needs nothing', kept('```py\nx\n```\nAnd', 'length'), '```py\nx\n```\nAnd\n\n[This answer reached the length limit.]');
t('and one without a word', kept('', 'left'), '[The page was left before the answer began.]');

// ── The rest of an answer ───────────────────────────────────────────────────

const join = (part, rest) => c._answerJoiner(part)(rest, true);
t('the last line again', join('One.\n\nThe learning rate is', 'The learning rate is 0.1.'), 'One.\n\nThe learning rate is 0.1.');
t('the last sentence of a long line', join('A long line. It goes on. The learning rate is', 'The learning rate is 0.1.'), 'A long line. It goes on. The learning rate is 0.1.');
t('after half a word', join('A.\nThe learning ra', 'The learning rate is 0.1.'), 'A.\nThe learning rate is 0.1.');
t('a line that is written anew', join('A.\nThe result shows that the model', 'The result shows a better model.'), 'A.\nThe result shows a better model.');
t('nothing is repeated: the space that providers drop', join('The learning rate', 'is 0.1.'), 'The learning rate is 0.1.');
t('or that came along', join('The learning rate', ' is 0.1.'), 'The learning rate is 0.1.');
t('no space before a full stop, nor in Chinese', join('Done', '.') + join('学习', '率'), 'Done.学习率');
t('the next heading gets its own line', join('One is done.', '## Two\n\nText'), 'One is done.\n\n## Two\n\nText');
t('a part that ends with a line break', join('- one\n- two\n', '- two\n- three'), '- one\n- two\n- three');
t('and nothing of it again', join('- one\n- two\n', '- three'), '- one\n- two\n- three');
const code = 'Here:\n\n```python\ndef f(x):\n    if x > 1:\n        retu';
const whole = 'Here:\n\n```python\ndef f(x):\n    if x > 1:\n        return x\n    return 1\n```\n\nThat is all.';
t('code: the last line again, its indent dropped', join(code, 'return x\n    return 1\n```\n\nThat is all.'), whole);
t('code: with its indent', join(code, '        return x\n    return 1\n```\n\nThat is all.'), whole);
t('code: a new fence does not belong to it', join(code, '```python\n        return x\n    return 1\n```\n\nThat is all.'), whole);
t('code: nor what is said before it', join(code, "Here's the rest of the code:\n\n```python\n        return x\n    return 1\n```\n\nThat is all."), whole);
t('code: all of it once more', join(code, '```python\ndef f(x):\n    if x > 1:\n        return x\n    return 1\n```\n\nThat is all.'), whole);
t('code: a fence without a language that opens it again', join(code, '```\n        return x\n    return 1\n```\n\nThat is all.'), whole);
t('code: or that ends it', join('```sh\npip install scikit-plots', '```\n\nThen restart.'), '```sh\npip install scikit-plots\n```\n\nThen restart.');
t('code: the end of the last line and the fence', join('```sh\nmake al', 'make all\n```\n\nDone:\n\n```sh\nls\n```'), '```sh\nmake all\n```\n\nDone:\n\n```sh\nls\n```');
t('code: two equal lines are two lines', join('```js\nf(() => {\n  g(() => {\n  })\n', '  })\n})\n```'), '```js\nf(() => {\n  g(() => {\n  })\n})\n```');
t('an empty part of the rest changes nothing', join('Half', ''), 'Half');

// A model that repeats the last line, or the last sentence, and goes on, for
// every place where an answer can be cut. The provider drops the space at the
// beginning, or does not. Joined, it is the whole answer.
const LONG = ['# Plan\n\nUse **this**, then that. A second sentence is here. A third one follows it, with `code` in it.\n\n',
  '| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |\n\n', '```python file=src/a.py\n"""Doc."""\n\nimport sys\n\n\nclass A:\n    def f(self):\n        return {\n            "a": 1,\n        }\n\n    def g(self):\n        return {\n            "a": 1,\n        }\n```\n\n',
  '1. one\n2. two\n   - deep\n   - deeper\n\n', 'Unicode: café, Größe, привет мир, 学习率 and 😀 end.\n\n', '```sh\nmake\nmake\nmake test\n```\n\nThe end of it.'].join('');
let places = 0, wrong = [];
for (const strip of [true, false]) for (let n = 1; n < LONG.length; n++) {
  if (/[\ud800-\udbff]/.test(LONG[n - 1])) continue;
  const part = LONG.slice(0, n), end = part.trimEnd();
  if (!end) continue;
  const line = end.lastIndexOf('\n') + 1;
  let rest = LONG.slice(line);
  if (strip) rest = rest.trimStart();
  places++;
  const got = join(part, rest);
  if (got !== LONG && wrong.length < 3) wrong.push([part.slice(-40), rest.slice(0, 40), got.slice(line - 5, line + 60)]);
}
t(`cut at ${places} places, the joined answer is the whole one`, JSON.stringify(wrong), '[]');

// While it arrives, what is shown only grows, and ends as the whole.
let steps = 0; wrong = [];
for (let n = 40; n < LONG.length - 420 && !wrong.length; n += 7) {
  const part = LONG.slice(0, n), rest = LONG.slice(part.trimEnd().lastIndexOf('\n') + 1).trimStart(), grow = c._answerJoiner(part);
  let last = part;
  for (let k = 1; k <= rest.length; k += 9) {
    const now = grow(rest.slice(0, k), false);
    steps++;
    if (now !== part && !(now.startsWith(last === part ? part.trimEnd() : last) || now === last)) { wrong.push([n, k, last.slice(-30), now.slice(-30)]); break; }
    last = now;
  }
  if (grow(rest, true) !== LONG) wrong.push([n, 'end']);
}
t(`${steps} steps of writing never take a letter back`, JSON.stringify(wrong), '[]');

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
