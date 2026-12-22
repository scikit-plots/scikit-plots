// "Ask again" and "Edit" leave the text the reader is writing alone. Until
// 2026-12 both wrote into the text field, and a second press paid twice.
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, ok) { if (ok) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name); fail++; } }
function take(name) {
  const from = js.indexOf('    function ' + name + '(');
  return js.slice(from, js.indexOf('\n    }\n', from) + 7);
}

const input = { value: '', focus() {} }, note = { hidden: true };
const sent = [], notes = [];
let finish;
const context = vm.createContext({
  document: { getElementById: (id) => (id === 'ai-assistant-panel-input' ? input : id === 'ai-assistant-panel-edit-note' ? note : null) },
  _splitQuestionWithAttachments: (q) => { const [question, attachmentContext = ''] = q.split('|'); return { question, attachmentContext }; },
  _turnContextDrift: (q) => (q === 'moved' ? 'The page changed.' : ''),
  showNotification: (text) => notes.push(text), _updateSendBtnState() {},
  _setComposerReplayAttachmentContext(v) { context._composerReplayAttachmentContext = v; },
  handleAIPanelSubmit: (request) => { sent.push(request); return new Promise((ok, no) => { finish = { ok, no }; }); },
});
vm.runInContext("var _askingAgain = null, _parkedDraft = null, _panelActiveRequestToken = null, _composerReplayAttachmentContext = '';\n" +
  ['_askAgain', '_editQuestion', '_finishEditing', '_updateEditNote'].map(take).join('\n'), context);
const settle = () => new Promise((r) => setTimeout(r));

input.value = 'my draft'; context._composerReplayAttachmentContext = 'my file';
context._askAgain('old|file text');
t('the question is sent with its attached text', sent[0].text === 'old' && sent[0].attachmentContext === 'file text');
t('the text field and its files stay', input.value === 'my draft' && context._composerReplayAttachmentContext === 'my file');
context._askAgain('old|file text');
t('a second press sends nothing and says why', sent.length === 1 && /being answered/.test(notes.at(-1)));
context._askAgain('other');
t('another question can be asked meanwhile', sent.length === 2);
finish.no(new Error('x')); await settle();
context._askAgain('other');
t('after a failure it can be asked again', sent.length === 3);
finish.ok(); await settle();
context._panelActiveRequestToken = { cancelled: false, question: 'first' };
context._askAgain('first');
t('nor while its first answer is being written', sent.length === 3);
context._panelActiveRequestToken.cancelled = true;
context._askAgain('first');
t('a stopped answer can be asked for again', sent.length === 4);
finish.ok(); await settle();
context._askAgain('moved');
t('a changed context is told', notes.includes('The page changed.'));

context._editQuestion('old|file text');
t('Edit shows the question and says so', input.value === 'old' && context._composerReplayAttachmentContext === 'file text' && !note.hidden);
context._editQuestion('second');
context._finishEditing();
t('the draft comes back, also after two edits', input.value === 'my draft' && context._composerReplayAttachmentContext === 'my file' && note.hidden);
input.value = 'typed later'; context._finishEditing();
t('without an edit nothing is put back', input.value === 'typed later');
sent.at(-1).onEdit();
t('"Edit message" of the privacy check opens the question', input.value === 'moved' && !note.hidden);

const submit = js.slice(js.indexOf('async function handleAIPanelSubmit(request)'), js.indexOf('// ── Activity timeline / legacy typing fallback'));
t('the submit empties the field only for its own text', !/^ {8}input\.value = ''/m.test(submit) && !/^ {8}_clearComposerAttachments\(\)/m.test(submit));
t('a button event is not taken for a question', submit.includes("typeof request.text === 'string'"));
t('no other control writes a question of the conversation into the field', js.split('input.value = replay.question').length === 2);

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
