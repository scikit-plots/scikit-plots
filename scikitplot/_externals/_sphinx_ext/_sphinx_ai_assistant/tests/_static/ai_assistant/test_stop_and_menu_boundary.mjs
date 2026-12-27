// Runs the code that "Stop" and the answer menu run. From 2026-09-13 to
// 2026-12-22 both held lines of the other: "Stop" failed on an unknown name
// before it could end the request, and the menu ignored its boundary. Tests
// that looked for text in the source stayed green.
import fs from 'node:fs';
const src = fs.readFileSync(process.argv[2], 'utf8');
let passed = 0, failed = 0;
function ok(cond, name) { if (cond) passed++; else { failed++; console.error('FAIL ' + name); } }
function extract(name) {
  // A function of the panel ends at the first line that closes its indent.
  const start = src.indexOf('    function ' + name + '(');
  if (start < 0) throw new Error('missing ' + name);
  return src.slice(start, src.indexOf('\n    }\n', start) + 7);
}

// ── Stop ─────────────────────────────────────────────────────────────────
function stop({ streaming = false, words = 'Half', before = false, running = true, reason = '' } = {}) {
  const seen = { aborts: 0, reader: 0, focus: 0, finished: '', kept: '', unanswered: 0, button: 0 };
  const nodes = {
    'ai-assistant-panel-body': { id: 'body' },
    'ai-assistant-panel-input': { focus() { seen.focus++; } },
  };
  const activity = { state: 'running' };
  const token = { cancelled: before };
  const run = new Function('document', 'seen', 'activity', 'token', 'running', 'streaming', 'words', 'reason', `
    var _panelActiveRequestController = running
      ? { abort: function () { seen.aborts++; } } : null;
    var _fetchAbortController = null;
    var _activeTurnActivity = running ? activity : null;
    var _panelActiveRequestToken = running ? token : null;
    var _panelActiveStreamOwner = streaming
      ? { activity: activity, keep: function () { seen.kept = words && activity.end + ' ' + activity.state; return !!words; },
        reader: { cancel: function () { seen.reader++; return Promise.resolve(); } } } : null;
    var _attachmentStagePending = 0;
    function _activityAddStep() {}
    function _activityFinish(a, state) { a.state = state; seen.finished = state; }
    function _hideTypingIndicator(body) { seen.typing = body.id; }
    function _updateAttachmentStageUi() {}
    function _updateSendBtnState() { seen.button++; }
    function _keepUnanswered(a) { if (a.end) seen.unanswered++; }
    ${extract('_composerAfterAnswer')}
    ${extract('_endRunningAnswer')}
    ${extract('_stopActivePanelResponse')}
    return reason ? _endRunningAnswer(reason, '') : _stopActivePanelResponse();
  `);
  let result;
  try {
    result = run({ getElementById: id => nodes[id] || null }, seen, activity, token, running, streaming, words, reason);
  } catch (err) { ok(false, 'Stop does not fail: ' + err.message); }
  return { ...seen, result, token, activity };
}
const plain = stop();
ok(plain.result === true && plain.aborts === 1, 'Stop ends the request');
ok(plain.token.cancelled && plain.finished === 'cancelled', 'the turn is marked as cancelled');
ok(plain.button === 1 && plain.typing === 'body', 'the button sends again and the typing dots are gone');
ok(plain.focus === 0, 'the keyboard stays where the reader has it');
const live = stop({ streaming: true });
ok(live.reader === 1 && live.aborts === 1, 'a streamed answer is closed as well');
ok(live.kept === 'stopped cancelled' && live.unanswered === 0, 'and what it has written stays, with its mark');
ok(stop({ streaming: true, words: '' }).unanswered === 1 && plain.unanswered === 1, 'without a word, the question says why');
const again = stop({ streaming: true, before: true });
ok(again.result === true && again.aborts + again.reader === 0 && again.kept === '', 'a second press finds nothing to end, and does not close the panel');
ok(stop({ streaming: true, reason: 'left' }).kept === 'left cancelled', 'leaving the page keeps the text, too');
ok(stop({ streaming: true, reason: 'superseded' }).kept === 'stopped cancelled', 'and so does a newer question');
const cleared = stop({ streaming: true, reason: 'conversation-cleared' });
ok(cleared.kept === '' && cleared.unanswered === 0 && cleared.aborts === 1 && cleared.reader === 1, 'a new chat ends it and keeps nothing of it');
const idle = stop({ running: false });
ok(idle.result === false && idle.button === 0, 'nothing to stop: nothing changes');

// ── The menu and its boundary ────────────────────────────────────────────
const rect = (left, top, width, height) =>
  ({ left, top, width, height, right: left + width, bottom: top + height });
function maxHeight(listHeight, call) {
  const box = r => ({ getBoundingClientRect: () => r });
  const document = {
    getElementById: id => id === 'ai-assistant-panel-body' ? box(rect(900, 100, 360, listHeight)) : null,
    querySelector: sel => sel === '.ai-assistant-panel' ? box(rect(900, 0, 360, 800)) : null,
  };
  const popup = {
    style: { setProperty() {} }, setAttribute() {}, getAttribute: () => 'true',
    closest: () => box(rect(1000, 200, 60, 24)),
    getBoundingClientRect: () => rect(0, 0, 200, Math.min(400, parseFloat(popup.style.maxHeight) || 400)),
  };
  new Function('document', 'window', 'popup',
    extract('_positionAnchoredPopupWithinPanelBody') + '\n' + extract('_positionBubbleMoreMenuWithinPanelBody') + '\n' + call
  )(document, { innerWidth: 1280, innerHeight: 800 }, popup);
  return parseFloat(popup.style.maxHeight);
}
const anyMenu = "_positionAnchoredPopupWithinPanelBody(popup, { wrapperSelector: '.x' });";
const answerMenu = '_positionBubbleMoreMenuWithinPanelBody(popup);';
ok(maxHeight(160, anyMenu) === 144, 'a menu stays inside the conversation');
ok(maxHeight(160, answerMenu) === 144, 'the menu More, too, however low the conversation is');
ok(maxHeight(552, answerMenu) === 536, 'and it uses the whole height of a tall one');

console.log(`${passed} passed, ${failed} failed`);
process.exit(failed ? 1 : 0);
