// Speaking a question: what is heard goes into the question like typed text, and
// the microphone is open only while the reader wants it. The functions of the panel
// run here with a stand-in for the speech service of the browser and a clock that
// the test moves.
import fs from 'node:fs';
const src = fs.readFileSync(process.argv[2], 'utf8');
let passed = 0, failed = 0;
function eq(got, want, name) {
  const [a, b] = [JSON.stringify(got), JSON.stringify(want)];
  if (a === b) passed++; else { failed++; console.error(`FAIL ${name}\n  got  ${a}\n  want ${b}`); }
}
/** The text of the panel from *start* up to *end*. */
function part(start, end) {
  const at = src.indexOf(start), to = src.indexOf(end, at);
  if (at < 0 || to < 0) throw new Error('missing ' + start);
  return src.slice(at, to);
}
const engine = part('    /** A microphone that heard no word for so long', '    /**\n     * Create an AudioContext and connect');
const space = part('        if (hasSpeech && micSpaceShortcut) {', '        _keepKeyboardIn(panel);');
const pressed = part("            micBtnEl.addEventListener('pointerdown'", '            // Click-toggle mode') +
  part("            micBtnEl.addEventListener('click', function (e) {", '            // ── Expand button');
const tick = () => new Promise((done) => setImmediate(done));

function element(id) {
  const listeners = {};
  return { id, attrs: {}, hidden: false, listeners, style: {},
    setAttribute(k, v) { this.attrs[k] = v; }, toggleAttribute(k, on) { if (on) this.attrs[k] = ''; else delete this.attrs[k]; },
    addEventListener(type, run) { (listeners[type] ||= []).push(run); },
    fire(type, event = {}) { for (const run of listeners[type] || []) run({ type, preventDefault() {}, ...event }); },
    append() {}, setPointerCapture() {}, focus() { this.doc.activeElement = this; } };
}
/** A text field that keeps its caret as the specification of setRangeText says. */
function field() {
  return Object.assign(element('ai-assistant-panel-input'), { value: '', selectionStart: 0, selectionEnd: 0, events: 0,
    type(text, caret = text.length) { this.value = text; this.selectionStart = this.selectionEnd = caret; },
    setRangeText(text, start, end, mode) {
      this.value = this.value.slice(0, start) + text + this.value.slice(end);
      const move = text.length - (end - start);
      if (mode === 'end') this.selectionStart = this.selectionEnd = start + text.length;
      else for (const side of ['selectionStart', 'selectionEnd']) if (this[side] > end) this[side] += move;
    },
    dispatchEvent() { this.events++; } });
}

function page({ touch = false, language = 'en-US', takesTrack = true, secure = true, silentEnd = false, refuse = null, hold = false, chosen = '' } = {}) {
  const at = { now: 1000, timers: new Map(), next: 1 }, told = [], opened = [], made = [], shown = [];
  const input = field(), mic = element('ai-assistant-panel-mic'), panel = element('panel');
  mic.closest = () => mic;
  const doc = { body: element('body'), visibilityState: 'visible', listeners: {},
    getElementById: (id) => id === 'ai-assistant-panel-input' ? input : null,
    addEventListener(type, run) { this.listeners[type] = run; } };
  doc.activeElement = doc.body; input.doc = mic.doc = doc;
  class Recognition {
    constructor() { this.results = []; this.running = false; made.push(this); }
    start(...args) {
      if (args.length && takesTrack && !(args[0] && args[0].kind === 'audio')) throw new TypeError('not a track');
      if (this.running) throw new Error('started already');
      this.running = true; this.track = args[0] && args[0].kind ? args[0].name : null;
    }
    ready() { this.onstart(); }
    say(text, isFinal) {
      const last = this.results.length - 1, one = Object.assign([{ transcript: text }], { isFinal });
      const index = last >= 0 && !this.results[last].isFinal ? last : last + 1;
      this.results[index] = one; if (this.onresult) this.onresult({ resultIndex: index, results: this.results });
    }
    stop() { this.stopped = true; }
    abort() { this.aborted = true; }
    end(error) { this.running = false; if (error) this.onerror({ error }); if (!silentEnd && this.onend) this.onend(); }
  }
  const navigator = { language, mediaDevices: { getUserMedia: (what) => {
    const name = what.audio.deviceId ? what.audio.deviceId.exact : 'system'; opened.push(name);
    const track = { kind: 'audio', name, stop() { opened.push(name + ' closed'); } };
    return refuse ? Promise.reject({ name: refuse }) : Promise.resolve({ getAudioTracks: () => [track], getTracks: () => [track] }); } } };
  const api = new Function('window', 'document', 'navigator', 'setTimeout', 'clearTimeout', 'Event', 'showNotification',
    'micBtnEl', 'panel', 'shown', 'opened', `
    var hasSpeech = true, micSpaceShortcut = true, _micHoldMode = ${hold}, _micDeviceId = '${chosen}';
    function _hapticFeedback() {} function _syncMicDeviceUI() {} function _dismissSpeakBanner() {}
    function _setMicActiveState(active) { shown.push(active); }
    function _setMicPopupOpen(open) { shown.push('options'); }
    function _connectWebAudio(stream) { opened.push('level of ' + stream.getTracks()[0].name); }
    ${engine}
    ${pressed}
    ${space}
    return { mic: _mic, listen: _listen, stop: _stopListening, choose: function (id) { _micDeviceId = id; if (_mic.wanted) { _stopListening(); _listen(); } },
      send: function () { _heard = null; _stopListening(); }, can: _canSpeak };`)(
    Object.assign(element('window'), { webkitSpeechRecognition: Recognition, isSecureContext: secure, matchMedia: () => ({ matches: touch }) }), doc, navigator,
    (run, ms) => { at.timers.set(at.next, { run, when: at.now + ms }); return at.next++; }, (id) => at.timers.delete(id),
    class { constructor(type) { this.type = type; } }, (text) => told.push(text), mic, panel, shown, opened);
  const wait = (ms) => {
    const end = at.now + ms;
    for (;;) {
      const due = [...at.timers].filter(([, t]) => t.when <= end).sort((a, b) => a[1].when - b[1].when)[0];
      if (!due) break;
      at.timers.delete(due[0]); at.now = due[1].when; due[1].run();
    }
    at.now = end;
  };
  const click = (detail = 1) => mic.fire('click', { detail });
  const key = (type, more) => panel.fire(type, { key: ' ', target: mic, timeStamp: at.now, stopPropagation() {}, ...more });
  return { ...api, input, button: mic, doc, told, opened, made, shown, wait, click, key,
    now: () => made[made.length - 1], on: () => api.mic.wanted,
    down: () => mic.fire('pointerdown', { button: 0, pointerId: 1 }), up: () => { mic.fire('pointerup'); click(); },
    speak(...words) { click(); this.now().ready(); for (const w of words) this.now().say(w, true); } };
}

// -- on and off
{
  const p = page();
  eq([p.on(), p.made.length], [false, 0], 'nothing runs before the first press');
  p.click();
  eq([p.on(), p.shown], [true, [true]], 'a press shows at once that it listens');
  p.now().ready(); p.now().say('what is', false); p.click();
  eq([p.on(), p.shown.at(-1), p.now().stopped], [false, false, true], 'the next press ends it');
  p.now().say('what is a ROC curve', true); p.now().end();
  eq([p.input.value, p.mic.state], ['what is a ROC curve', 'off'], 'the last words still arrive');
}
{
  const p = page({ hold: true });
  p.down(); p.now().ready(); p.now().say('while held', true); p.up();
  eq([p.on(), p.now().stopped, p.made.length, p.input.value], [false, true, 1, 'while held'], '"Hold to record": until it is let go');
  p.now().end(); p.click(0);
  eq(p.on(), true, 'Enter has nothing to hold and switches');
}
{
  const p = page();
  p.key('keydown'); p.now().ready(); p.key('keydown', { repeat: true }); p.wait(400);
  eq([p.on(), p.made.length], [true, 1], 'Space listens while it is held');
  p.key('keyup');
  eq(p.on(), false, 'and ends when it is let go');
  const q = page();
  q.key('keydown'); q.now().ready(); q.wait(100); q.key('keyup');
  eq(q.on(), true, 'a short press on Space switches on');
  q.wait(3000); q.key('keydown'); q.wait(100); q.key('keyup');
  eq(q.on(), false, 'and off');
}
{
  const p = page({ hold: true });
  p.down(); p.up(); p.now().ready();
  eq([p.now().aborted, p.mic.state], [true, 'ending'], 'let go while the browser asked for permission: it does not listen afterwards');
  p.now().say('nobody asked', true);
  eq(p.input.value, '', 'and nothing is written');
}
{
  const p = page();
  p.speak(); p.click(); p.click();
  eq(p.made.length, 1, 'the browser first ends the last one');
  p.now().end();
  eq([p.made.length, p.on()], [2, true], 'then it listens again');
  const q = page({ silentEnd: true });
  q.speak(); q.click(); q.now().end(); q.click(); q.wait(1500);
  eq([q.made.length, q.made[0].aborted, q.made[0].onend], [2, true, null], 'a browser that never says so does not lock the button');
}
{
  const p = page();
  p.speak('one'); p.wait(29000); p.now().say('two', true); p.wait(29000);
  eq(p.on(), true, 'it goes on while somebody speaks');
  p.wait(1000);
  eq(p.on(), false, 'a forgotten microphone goes off');
  const q = page();
  q.speak(); q.doc.visibilityState = 'hidden'; q.doc.listeners.visibilitychange();
  eq(q.on(), false, 'and so does one that nobody sees');
}

// -- the words
{
  const p = page();
  p.input.type('How do I a ROC curve?', 8);
  p.speak('draw');
  eq(p.input.value, 'How do I draw a ROC curve?', 'they go where the caret is');
  p.now().say('nicely', true);
  eq([p.input.value, p.input.selectionStart, p.input.events], ['How do I draw nicely a ROC curve?', 20, 2], 'the next ones follow, and the caret with them');
}
{
  const p = page();
  p.input.type('What is a rock curve?'); p.input.selectionStart = 10; p.input.selectionEnd = 14;
  p.speak('ROC');
  eq(p.input.value, 'What is a ROC curve?', 'they replace selected text');
}
{
  const p = page();
  p.speak(); p.now().say('what', false); p.now().say('what is a rock', false); p.now().say('what is a ROC curve', true);
  eq(p.input.value, 'what is a ROC curve', 'a phrase that becomes clear is written once');
  p.input.type('What is a ROC curve?'); p.now().say('in short', true);
  eq(p.input.value, 'What is a ROC curve? in short', 'a correction of the reader stays');
  p.now().say('and how', false); p.input.type('What is a ROC curve? In short, and how'); p.now().say('and how do I draw it', true);
  eq(p.input.value, 'What is a ROC curve? In short, and how do I draw it', 'also one before the phrase that is not finished');
  p.now().say('with colours', false); p.input.type('What is a ROC curve?'); p.now().say('with colours please', true);
  eq(p.input.value, 'What is a ROC curve?', 'a phrase that the reader deleted does not come back');
  p.now().say('Thanks', true);
  eq(p.input.value, 'What is a ROC curve? Thanks', 'the next one does');
}
{
  const p = page({ language: 'ja-JP' });
  p.speak('こんにちは', '世界');
  eq(p.input.value, 'こんにちは世界', 'no space where the language has none');
}
{
  const p = page();
  p.speak('what is it'); p.now().say('and', false); p.input.type(''); p.send();
  p.now().say('and why', true); p.now().end();
  eq([p.input.value, p.on()], ['', false], 'words that come after the question was sent are dropped');
}

// -- the keyboard
{
  const p = page(); p.doc.activeElement = p.button; p.speak('a question'); p.click(); p.now().end();
  eq(p.doc.activeElement.id, 'ai-assistant-panel-input', 'afterwards Enter sends what was said');
  const q = page(); const other = element('other'); q.doc.activeElement = other; q.speak('a question'); q.click(); q.now().end();
  eq(q.doc.activeElement.id, 'other', 'a reader who is busy elsewhere stays there');
  const t = page({ touch: true }); t.speak('a question'); t.click(); t.now().end();
  eq(t.doc.activeElement.id, 'body', 'no touch keyboard covers the conversation');
  const n = page(); n.speak(); n.click(); n.now().end();
  eq(n.doc.activeElement.id, 'body', 'without a word nothing moves');
}

// -- what can go wrong
{
  for (const [error, words] of [['no-speech', 'Nothing was heard'], ['audio-capture', 'No microphone'], ['network', 'cannot be reached'], ['not-allowed', 'is blocked']]) {
    const p = page(); p.click(); p.now().end(error);
    eq([p.told.length, p.told[0] && p.told[0].includes(words), p.on()], [1, true, false], error + ' is said in words');
    eq(p.shown.includes('options'), error === 'not-allowed', 'the options with the help open for a blocked one: ' + error);
  }
  const p = page({ secure: false }); p.click(); p.now().end('not-allowed');
  eq(p.told[0], 'Browsers give the microphone only to pages with https.', 'the address is named as the reason');
  const q = page(); q.speak(); q.click(); q.now().end('aborted'); q.click(); q.now().ready(); q.click(); q.now().end('no-speech');
  eq(q.told, [], 'nothing is said when the reader ended it');
}

// -- the microphone and its level
{
  const p = page(); p.speak(); await tick();
  eq([p.mic.choosable, p.now().track, p.opened], [true, null, ['system', 'level of system']], 'the level bars show the sound');
  p.click(); p.now().end();
  eq(p.opened.at(-1), 'system closed', 'and the microphone is closed at once afterwards');
  p.click(); p.now().ready(); p.click(); await tick();
  eq(p.opened.at(-1), 'system closed', 'also when the reader ended it before it was open');
  const phone = page({ takesTrack: false }); phone.speak(); await tick();
  eq([phone.mic.choosable, phone.opened], [false, []], 'a browser that cannot share the microphone keeps it for itself');
  phone.now().onspeechstart(); const heard = phone.mic.hears; phone.now().onspeechend();
  eq([heard, phone.mic.hears], [true, false], 'the bars move there when somebody speaks');
}
{
  const p = page({ chosen: 'headset' }); p.click(); await tick();
  eq([p.now().track, p.opened], ['headset', ['headset']], 'the chosen microphone is heard');
  p.now().ready();
  eq(p.opened.at(-1), 'level of headset', 'and its level is shown');
  p.choose('desk'); p.now().end(); await tick();
  eq([p.now().track, p.opened.at(-1), p.on()], ['desk', 'desk', true], 'another one is used at once');
  const old = page({ chosen: 'headset', takesTrack: false }); old.click(); await tick();
  eq([old.now().track, old.opened], [null, ['headset', 'headset closed']], 'a browser that takes none gets its own');
  old.now().ready(); old.click(); old.now().end(); old.click();
  eq(old.opened.length, 2, 'and is not asked again');
}
{
  const p = page({ chosen: 'gone', refuse: 'OverconstrainedError' }); p.click(); await tick();
  eq([p.told.length, p.told[0].includes('not connected'), p.on()], [1, true, false], 'one that is not connected is said');
  const q = page({ chosen: 'headset', refuse: 'NotAllowedError' }); q.click(); await tick();
  eq(q.told[0].includes('blocked'), true, 'and one that is blocked');
}
{
  const p = page();
  eq([p.can({}), p.can({ panelSpeakBanner: false })], [true, false], 'a site can do without');
}

console.log(`${passed} passed, ${failed} failed`);
if (failed) process.exit(1);
