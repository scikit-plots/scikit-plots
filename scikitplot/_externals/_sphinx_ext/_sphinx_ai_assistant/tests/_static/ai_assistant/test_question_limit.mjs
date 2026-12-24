// A question that is too long is never cut. Until 2026-12 the panel sent the
// first 4,000 characters and dropped the rest: after a pasted error that was
// the actual question.
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, ok) { if (ok) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name); fail++; } }
function take(name) {
  const from = js.indexOf('    function ' + name + '(');
  return js.slice(from, js.indexOf('\n    }\n', from) + 7);
}
const value = (name) => Number(js.match(new RegExp('var ' + name + ' = (\\d+);'))[1]);

const LIMIT = value('_QUESTION_MAX_CHARS'), FILE = value('_ATTACHMENT_MAX_FILE_CONTEXT_CHARS');
const elements = {};
const element = (extra) => Object.assign({ attributes: {}, setAttribute(k, v) { this.attributes[k] = v; }, textContent: '', hidden: true, focus() { this.focused = true; } }, extra);
const count = element(), attach = element(), notes = [], staged = [];
elements['ai-assistant-panel-question-limit'] = element({ querySelector: (s) => (/count/.test(s) ? count : attach) });
elements['ai-assistant-panel-question-limit-status'] = element();
const input = elements['ai-assistant-panel-input'] = element({ value: '' });
const box = elements['ai-assistant-panel-question-limit'], spoken = elements['ai-assistant-panel-question-limit-status'];
const context = vm.createContext({
  document: { getElementById: (id) => elements[id] || null },
  _ATTACHMENT_MAX_FILE_CONTEXT_CHARS: FILE, _ATTACHMENT_MAX_FILES: 4, _composerAttachments: [], _QUESTION_MAX_CHARS: LIMIT,
  File: function (parts, name, options) { this.text = parts.join(''); this.name = name; this.type = options.type; },
  showNotification: (text) => notes.push(text), showProblem: (text) => notes.push(text), _updateSendBtnState() {}, Promise,
  _queueComposerFiles: (files) => { if (!context.refuse) context._composerAttachments.push(...files); staged.push(files); return Promise.resolve(); },
});
vm.runInContext(['_countLabel', '_questionAsTextParts', '_attachLongQuestion', '_updateQuestionLimit'].map(take).join('\n'), context);

const limit = (n) => { input.value = 'x'.repeat(n); return context._updateQuestionLimit(input); };
t('a short question shows nothing', limit(20) === true && box.hidden && spoken.textContent === '');
t('close to the limit the count is shown', limit(LIMIT - 1) === true && !box.hidden && count.textContent === '3,999 of 4,000 characters' && attach.hidden);
t('exactly the limit is sent', limit(LIMIT) === true);
t('one more is not', limit(LIMIT + 1) === false && count.textContent === 'Too long to send: 4,001 of 4,000 characters.' && !attach.hidden && input.attributes['aria-invalid'] === 'true');
const said = spoken.textContent;
t('a screen reader hears each state once', (limit(LIMIT + 2), spoken.textContent === said) && !/4,00[12]/.test(said));
t('blanks around the question do not count', (input.value = ' '.repeat(50) + 'x'.repeat(LIMIT) + '\n\n', context._updateQuestionLimit(input)) === true);
t('back to a short question', limit(1) === true && box.hidden && input.attributes['aria-invalid'] === 'false');

const parts = context._questionAsTextParts;
for (const text of ['a', 'line 1\n'.repeat(5000), 'x'.repeat(FILE * 3 + 7), '😀'.repeat(FILE), 'y'.repeat(FILE - 501) + '😀z']) {
  const out = parts(text);
  t(`nothing is lost in ${out.length} part(s)`, out.join('') === text && out.every((p) => p.length > 0 && p.length <= FILE - 500));
  t('no character is split', out.every((p) => p.isWellFormed()));
}
t('parts end at a line', parts('line 1\n'.repeat(5000)).slice(0, -1).every((p) => p.endsWith('\n')));
t('no text, no part', parts('').length === 0);

input.value = 'word '.repeat(1000);
await context._attachLongQuestion();
t('one press attaches the text and empties the field', staged[0].length === 1 && staged[0][0].name === 'pasted-text.txt' && staged[0][0].text === 'word '.repeat(1000) && input.value === '' && input.focused);
context.refuse = true; input.value = 'keep me '.repeat(900);
await context._attachLongQuestion();
t('the text stays when it could not be attached', input.value === 'keep me '.repeat(900));
context.refuse = false; input.value = 'z'.repeat(FILE * 4);
const before = staged.length; await context._attachLongQuestion();
t('no room for all parts: nothing is attached, the reader is told', staged.length === before && input.value.length === FILE * 4 && /needs 5 files and there is room for 3/.test(notes.at(-1)));

const submit = js.slice(js.indexOf('async function handleAIPanelSubmit(request)'));
t('sending asks first, before the slash command cuts its text', submit.indexOf('if (!given && !_updateQuestionLimit(input))') > 0 && submit.indexOf('if (!given && !_updateQuestionLimit(input))') < submit.indexOf('_parseSkillCreatorCommand('));
t('no question is cut', !/\[truncated\]'/.test(submit.slice(0, 12000)));

// This class has no rule in the style sheet, so "hidden" text was shown.
t('text for screen readers uses the class that hides it', !js.includes('ai-assistant-panel-sr-only'));

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
