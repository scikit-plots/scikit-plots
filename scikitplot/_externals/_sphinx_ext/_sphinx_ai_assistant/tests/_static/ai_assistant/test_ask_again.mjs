// A question is asked again, or changed, where it stands. The new answer takes
// the place of the old one, and the arrows lead back to it.
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, ok) { if (ok) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name); fail++; } }
function take(name) {
  const from = js.indexOf('    function ' + name + '(');
  if (from < 0) throw new Error('missing ' + name);
  return js.slice(from, js.indexOf('\n    }\n', from) + 7);
}

// ── As much of a page as this needs ──────────────────────────────────────
class El {
  constructor(tag) { this.tag = tag; this.kids = []; this.at = null; this.attrs = {}; this.on = {}; this.className = ''; this.style = {}; this.value = ''; this.text = ''; }
  get isConnected() { return this === body || Boolean(this.at && this.at.isConnected); }
  get nextSibling() { return this.at ? this.at.kids[this.at.kids.indexOf(this) + 1] || null : null; }
  get nextElementSibling() { return this.nextSibling; }
  get textContent() { return this.text + this.kids.map((kid) => kid.textContent).join(''); }
  set textContent(text) { this.kids = []; this.text = String(text); }
  append(...kids) { kids.forEach((kid) => { kid.remove(); kid.at = this; this.kids.push(kid); }); }
  appendChild(kid) { this.append(kid); return kid; }
  remove() { if (this.at) { this.at.kids.splice(this.at.kids.indexOf(this), 1); this.at = null; } }
  setAttribute(name, value) { this.attrs[name] = String(value); }
  removeAttribute(name) { delete this.attrs[name]; }
  hasAttribute(name) { return name in this.attrs; }
  addEventListener(type, run) { this.on[type] = run; }
  press(type, event = {}) { return this.on[type]({ target: this, preventDefault() {}, stopPropagation() { event.stopped = true; }, ...event }); }
  all() { return this.kids.flatMap((kid) => [kid, ...kid.all()]); }
  is(one) {
    const step = one.match(/data-version-step(?:="(-?1)")?/);
    if (step) return 'data-version-step' in this.attrs && (!step[1] || this.attrs['data-version-step'] === step[1]) && !(one.includes(':not(:disabled)') && this.disabled);
    return this.className.split(' ').includes(one.slice(1));
  }
  querySelector(one) { return this.all().find((kid) => kid.is(one)) || null; }
  focus() { focused = this; }
  setSelectionRange() {}
  scrollIntoView() {}
}
let focused = null;
const body = new El('body');

const sent = [], notes = [];
let finish;
const c = vm.createContext({
  document: { getElementById: (id) => (id === 'ai-assistant-panel-body' ? body : null), createElement: (tag) => new El(tag) },
  _splitQuestionWithAttachments: (q) => { const [question, attachmentContext = ''] = q.split('|'); return { question, attachmentContext }; },
  _turnContextDrift: (q) => (q === 'moved' ? 'The page changed.' : ''), showNotification: (text) => notes.push(text), showProblem: (text) => notes.push(text),
  _giveKeyboard: (some) => { focused = some.find(Boolean); }, _inComposition: (e) => Boolean(e.composing),
  _saveTranscript() { c.saved = c._transcript.map((one) => one.text).join(' '); }, _saveFeedbackState() {}, _forgetAnswerFiles: (some) => { c.forgotten = some.length; },
  handleAIPanelSubmit: (request) => { sent.push(request); return new Promise((ok, no) => { finish = { ok, no }; }); },
});
vm.runInContext(`var _transcript = [], _feedbackStore = {}, _feedbackGivenSet = new Set(), _unsavedComments = {}, _panelActiveRequestToken = null, _questionOnItsWay = null;
  var _answerRuns = () => Boolean(_panelActiveRequestToken && !_panelActiveRequestToken.cancelled);
  var _askingAgain = null, _versions = new WeakMap(), _questionBubbles = new WeakMap(), _editedTexts = new WeakMap();\n` +
  ['_withVersions', '_takeTurns', '_setVersionAside', '_showVersion', '_appendVersionButtons', '_askAgain', '_editQuestion'].map(take).join('\n'), c);
const settle = () => new Promise((r) => setTimeout(r));

/** A question and its answer, as the panel draws them. */
function say(question, answer, versions = null) {
  const entry = { role: 'user', text: question }, bubble = new El('div'), row = new El('div'), pencil = new El('button'), reply = new El('div');
  if (versions) c._versions.set(entry, versions);
  pencil.className = 'ai-assistant-panel-bubble-action--edit'; row.append(pencil); bubble.text = question; reply.text = answer;
  c._transcript.push(entry); c._questionBubbles.set(entry, bubble); c._appendVersionButtons(row, entry); body.append(bubble, row, reply);
  if (answer) c._transcript.push({ role: 'assistant', text: answer });
  return entry;
}
const list = () => c._transcript.map((one) => one.text).join(' ');
const page = () => body.kids.filter((kid) => kid.text).map((kid) => kid.text).join(' ');
const rowOf = (entry) => c._questionBubbles.get(entry).nextElementSibling;
const arrow = (entry, step) => rowOf(entry).querySelector(`[data-version-step="${step}"]`);

// ── Versions ─────────────────────────────────────────────────────────────
const one = say('Q1', 'A1'), two = say('Q2', 'A2'), three = say('Q3', 'A3');
c._feedbackStore[0] = 'first'; c._feedbackStore[1] = 'second'; c._feedbackGivenSet.add(0); c._feedbackGivenSet.add(1);
c._unsavedComments[0] = 'to A1'; c._unsavedComments[1] = 'to A2';
let set = c._setVersionAside(two);
t('the old answer and all after it leave the conversation', list() === 'Q1 A1');
t('and the page', page() === 'Q1 A1');
t('the later question is not lost silently', /later question went with the earlier version/.test(notes.at(-1)));
t('the next answer does not inherit the rating of the old one', !(1 in c._feedbackStore) && !c._feedbackGivenSet.has(1));
t('and no comment that was typed for it', Object.keys(c._unsavedComments).join() === '0');
t('the answer before keeps its rating', c._feedbackStore[0] === 'first' && c._feedbackGivenSet.has(0));
const again = say('Q2b', 'A2b', set);
t('the question says which version it is', rowOf(again).textContent.includes('2 / 2'));
t('there is no later one', arrow(again, 1).disabled && !arrow(again, -1).disabled);
c._feedbackStore[1] = 'new'; c._feedbackGivenSet.add(1);

arrow(again, -1).press('click');
t('back: the conversation is the old one, whole', list() === 'Q1 A1 Q2 A2 Q3 A3' && page() === 'Q1 A1 Q2 A2 Q3 A3');
t('that is what is stored', c.saved === list());
t('with its own rating and typed comment', c._feedbackStore[1] === 'second' && c._unsavedComments[1] === 'to A2' && c._unsavedComments[0] === 'to A1');
t('the old question has the arrows too', rowOf(two).textContent.includes('1 / 2'));
t('the keyboard goes on from there', focused === arrow(two, 1));
arrow(two, 1).press('click');
t('and forth', list() === 'Q1 A1 Q2b A2b' && page() === 'Q1 A1 Q2b A2b' && c._feedbackStore[1] === 'new');
t('arrows are there once', rowOf(again).all().filter((kid) => kid.is('.ai-assistant-panel-versions')).length === 1);

c._panelActiveRequestToken = { cancelled: false, question: 'x' };
arrow(again, -1).press('click');
t('not while an answer is written', list() === 'Q1 A1 Q2b A2b' && /still being written/.test(notes.at(-1)));
c._panelActiveRequestToken = null;
t('files are forgotten in all versions', c._withVersions(c._transcript).filter((e) => e.text === 'A3').length === 1 && c._withVersions(c._transcript).length === 8);

set = c._setVersionAside(again);
const failed = say('Q2c', '', set);
t('a third version', rowOf(failed).textContent.includes('3 / 3'));
set = c._setVersionAside(failed);
const better = say('Q2d', 'A2d', set);
t('a version without an answer is not kept', rowOf(better).textContent.includes('3 / 3') && c.forgotten === 1);
t('the first question of all can be replaced', (c._setVersionAside(one), list() === '' && page() === ''));
t('a question that has gone meanwhile is asked at the end', c._setVersionAside(three) === null);
const alone = say('Q9', '');
t('nothing to go back to: no arrows', c._setVersionAside(alone) === null);

// ── Asking again ─────────────────────────────────────────────────────────
const old = { role: 'user', text: 'old|file text' }, other = { role: 'user', text: 'other' };
c._askAgain(old);
t('the question is sent with its attached text', sent[0].text === 'old' && sent[0].attachmentContext === 'file text');
t('and takes its own place', sent[0].replaces === old);
c._askAgain(old);
t('a second press sends nothing and says why', sent.length === 1 && /being answered/.test(notes.at(-1)));
c._askAgain(other);
t('another question can be asked meanwhile', sent.length === 2);
finish.no(new Error('x')); await settle();
c._askAgain(other);
t('after a failure it can be asked again', sent.length === 3);
finish.ok(); await settle();
c._panelActiveRequestToken = { cancelled: false, question: 'first' };
c._askAgain({ role: 'user', text: 'first' });
t('nor while its first answer is being written', sent.length === 3);
c._panelActiveRequestToken.cancelled = true;
c._askAgain({ role: 'user', text: 'first' });
t('a stopped answer can be asked for again', sent.length === 4);
finish.ok(); await settle();
c._askAgain({ role: 'user', text: 'moved' });
t('a changed context is told', notes.includes('The page changed.'));
finish.ok(); await settle(); c._panelActiveRequestToken = null;

// ── Changing it ──────────────────────────────────────────────────────────
const asked = say('What is it?|a file', 'It.'), bubble = c._questionBubbles.get(asked);
const field = () => bubble.querySelector('.ai-assistant-panel-question-edit-text');
const key = (name, more = {}) => { const e = { key: name, target: field(), ...more }; field().at.press('keydown', e); return e; };
c._editQuestion(asked);
t('the question is changed where it stands', field().value === 'What is it?' && focused === field() && 'data-editing' in bubble.attrs);
c._editQuestion(asked);
t('a second press opens no second editor', bubble.kids.length === 1);
field().value = 'What is that?';
const escape = key('Escape');
t('Escape closes only the editor', !field() && escape.stopped && !('data-editing' in bubble.attrs));
t('and the keyboard is at the pencil again', focused && focused.className.includes('--edit'));
c._editQuestion(asked);
t('what was written is still there', field().value === 'What is that?');
let count = sent.length;
key('Enter', { composing: true }); key('Enter', { shiftKey: true });
t('a word of an input method, or a new line, sends nothing', sent.length === count);
key('Enter');
t('Enter asks it, with its file, in its place', sent.length === count + 1 && sent.at(-1).text === 'What is that?' && sent.at(-1).attachmentContext === 'a file' && sent.at(-1).replaces === asked);
key('Enter');
t('once', sent.length === count + 1);
finish.ok(); await settle();
t('a question that was not taken can be changed further', field() && !field().at.hasAttribute('aria-busy'));
field().value = '   '; key('Enter');
t('nothing is no question', sent.length === count + 1);
bubble.querySelector('.ai-assistant-panel-question-edit-cancel').press('click');
c._editQuestion(asked);
t('Cancel drops the change', field().value === 'What is it?');
set = c._setVersionAside(asked);
t('the old question comes back without the editor', !field() && !('data-editing' in bubble.attrs));
c._askAgain({ role: 'user', text: 'moved' });
t('"Edit message" of the privacy check has a place to go', typeof sent.at(-1).onEdit === 'function');

const submit = js.slice(js.indexOf('async function handleAIPanelSubmit(request)'), js.indexOf('// ── Activity timeline / legacy typing fallback'));
t('the submit empties the field only for its own text', !/^ {8}input\.value = ''/m.test(submit) && !/^ {8}_clearComposerAttachments\(\)/m.test(submit));
t('a button event is not taken for a question', submit.includes("typeof request.text === 'string'"));
t('room is made only when the question really goes', submit.indexOf('_setVersionAside(given.replaces)') > submit.indexOf("_endRunningAnswer('superseded'"));
t('no control writes a question of the conversation into the text field', !js.includes('input.value = replay.question'));

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
