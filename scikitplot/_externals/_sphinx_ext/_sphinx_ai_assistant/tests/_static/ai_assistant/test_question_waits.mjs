// While an answer is written the reader can write on. One button sends and stops,
// Enter lets the next question wait, and what is typed is never lost or sent twice.
import fs from 'node:fs';
const src = fs.readFileSync(process.argv[2], 'utf8');
let passed = 0, failed = 0;
function eq(got, want, name) {
  const [a, b] = [JSON.stringify(got), JSON.stringify(want)];
  if (a === b) passed++; else { failed++; console.error(`FAIL ${name}\n  got  ${a}\n  want ${b}`); }
}
function extract(name) {
  const at = src.search(new RegExp(`(?:async )?function ${name}\\(`));
  if (at < 0) throw new Error('missing ' + name);
  return src.slice(at, src.indexOf('\n    }\n', at) + 6);
}
/** Text of the panel from *start* to the line that ends with *end*. */
function part(start, end) {
  const at = src.indexOf(start);
  if (at < 0) throw new Error('missing ' + start);
  return src.slice(at, src.indexOf(end, at) + end.length);
}
function element(id) {
  return { id, value: '', hidden: true, attrs: {}, classes: new Set(), innerHTML: '', title: '',
    hasAttribute(k) { return k in this.attrs; },
    toggleAttribute(k, on) { if (on) this.attrs[k] = ''; else delete this.attrs[k]; },
    setAttribute(k, v) { this.attrs[k] = v; },
    classList: { toggle(c, on) { if (on) this.of.classes.add(c); else this.of.classes.delete(c); } },
    focus() { this.doc.activeElement = this; }, blur() { this.doc.activeElement = this.doc.body; } };
}
const press = part("sendBtn.addEventListener('click', function () {", '\n        });');
function panel({ touch = false } = {}) {
  const document = { body: { id: 'body' }, nodes: {}, getElementById(id) { return this.nodes[id] || null; } };
  document.activeElement = document.body;
  for (const id of ['input', 'send', 'wait-note', 'body']) {
    const e = element('ai-assistant-panel-' + id);
    e.doc = document; e.classList.of = e; document.nodes[e.id] = e;
  }
  const calls = [];
  const clock = { now: 1000 };
  const api = new Function('document', 'window', 'calls', 'clock', `
    var _heard = 'a phrase', listens = true;
    function _stopListening() { listens = false; }
    var _panelActiveRequestToken = null, _attachmentStagePending = 0, _composerReplayAttachmentContext = '', sent = null;
    var ICONS = { send: 'SEND', stopSquare: 'STOP' }, Date = { now: function () { return clock.now; } };
    function _composerAttachmentUsableCount() { return 0; }
    function _updateQuestionLimit() {}
    function _autoResizeInput() {}
    function _hideTypingIndicator() {}
    function _updateAttachmentStageUi() {}
    function _endRunningAnswer() { if (!_answerRuns()) return false; _panelActiveRequestToken.cancelled = true; return true; }
    function _sendQuestion(given) { calls.push(given ? given.text : 'field'); return new Promise(function (done) { sent = sent || done; }); }
    ${extract('_answerRuns')}
    ${part('var _questionWaits = ', ';')}
    ${part('var _questionOnItsWay = ', ';')}
    ${['_setQuestionWaits', '_composerAfterAnswer', '_stopActivePanelResponse', '_updateSendBtnState', '_composerAfterQuestion', 'handleAIPanelSubmit'].map(extract).join('\n')}
    var sendBtn = document.getElementById('ai-assistant-panel-send'), input = document.getElementById('ai-assistant-panel-input');
    var listener; sendBtn.addEventListener = function (_type, run) { listener = run; };
    ${press}
    return {
      press: function () { listener(); }, submit: handleAIPanelSubmit, after: _composerAfterQuestion, waits: _setQuestionWaits,
      begin: function () { _panelActiveRequestToken = {}; _questionOnItsWay = null; _composerAfterQuestion(input); },
      end: function () { _panelActiveRequestToken = null; _composerAfterAnswer(); if (sent) sent(); },
      speaks: function () { return !!_heard || listens; }, waiting: function () { return _questionWaits; }, runs: _answerRuns, update: _updateSendBtnState,
    };`)(document, { matchMedia: () => ({ matches: touch }) }, calls, clock);
  const [input, send, note] = ['input', 'send', 'wait-note'].map(id => document.nodes['ai-assistant-panel-' + id]);
  return { ...api, input, send, note, calls, clock, document,
    look: () => [send.innerHTML, send.attrs['aria-label'], send.classes.has('has-text')] };
}

// -- one button
{
  const p = panel();
  p.input.value = 'A question'; p.update();
  p.press();
  eq(p.calls, ['field'], 'the button sends what is in the field');
  p.input.value = ''; p.begin();
  eq(p.look(), ['STOP', 'Stop this answer', true], 'while an answer is written it stops it');
  p.clock.now += 100; p.press();
  eq(p.runs(), true, 'the second press of a double click stops nothing');
  p.input.value = 'The next one'; p.update();
  eq(p.look()[0], 'STOP', 'also when the next question is written');
  p.clock.now += 1000; p.press();
  eq([p.runs(), p.calls.length], [false, 1], 'a press ends the answer and sends nothing');
}
{
  const p = panel();
  p.input.value = 'Sent with Enter'; p.submit(); p.begin();
  p.clock.now += 100; p.press();
  eq(p.runs(), false, 'after Enter the first press on the button stops at once');
}
{
  const p = panel();
  p.begin(); p.input.value = 'Written meanwhile'; p.clock.now += 5000;
  p.end();
  eq(p.look(), ['SEND', 'Send question', true], 'after the answer it sends again');
  p.clock.now += 100; p.press();
  eq(p.calls, [], 'a press that was meant for Stop does not send');
  p.clock.now += 1000; p.press();
  eq(p.calls, ['field'], 'the next one does');
}
// -- one question at a time
{
  const p = panel();
  p.submit(); p.submit();
  eq(p.calls, ['field'], 'Enter twice before the question is on its way is one question');
  p.submit({ text: 'Ask again' });
  eq(p.calls, ['field', 'Ask again'], 'a question from elsewhere is another one');
  eq(p.speaks(), false, 'it goes as it stands: the microphone ends, and words that come later are not added');
  const q = panel(); q.submit({ text: 'Ask again' });
  eq(q.speaks(), true, 'a question from elsewhere leaves the one that is being spoken alone');
  p.begin(); p.submit();
  eq(p.calls.length, 3, 'once it is in the conversation the next can go to its check');
  p.end(); await Promise.resolve(); await Promise.resolve();
  p.submit();
  eq(p.calls.length, 3, 'the end of the first does not free the second, which is still on its way');
}
// -- the keyboard
{
  const p = panel();
  p.send.focus(); p.begin();
  eq(p.document.activeElement.id, 'ai-assistant-panel-input', 'after a press on Send the reader can write on');
  const other = { id: 'copy' }; p.document.activeElement = other; p.end();
  eq(p.document.activeElement, other, 'the end of an answer does not take the keyboard away');
  p.document.activeElement = other; p.begin();
  eq(p.document.activeElement, other, 'nor does a question from elsewhere');
  const phone = panel({ touch: true });
  phone.input.focus(); phone.begin();
  eq(phone.document.activeElement.id, 'body', 'on a phone the keyboard goes, because it covers the answer');
}
// -- the note
{
  const p = panel();
  p.waits(true);
  eq([p.waiting(), p.note.hidden], [true, false], 'a question that waits is said');
  p.waits(false);
  eq([p.waiting(), p.note.hidden], [false, true], 'and no longer when it does not');
}

console.log(`${passed} passed, ${failed} failed`);
if (failed) process.exit(1);
