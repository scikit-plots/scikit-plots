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
function stop({ streaming = false, aborted = false, running = true } = {}) {
  const seen = { aborts: 0, reader: 0, focus: 0, finished: '' };
  const nodes = {
    'ai-assistant-panel-body': { id: 'body' },
    'ai-assistant-panel-input': { disabled: true, focus() { seen.focus++; } },
    'ai-assistant-panel-send': { disabled: true },
  };
  const activity = { state: 'running' };
  const token = { cancelled: false };
  const run = new Function('document', 'seen', 'activity', 'token', 'running', 'streaming', 'aborted', `
    var _panelActiveRequestController = running
      ? { signal: { aborted: aborted }, abort: function () { seen.aborts++; } } : null;
    var _activeTurnActivity = running ? activity : null;
    var _panelActiveRequestToken = running ? token : null;
    var _panelActiveStreamOwner = streaming
      ? { activity: activity, reader: { cancel: function () { seen.reader++; return Promise.resolve(); } } } : null;
    var _attachmentStagePending = 0;
    function _activityAddStep() {}
    function _activityFinish(a, state) { a.state = state; seen.finished = state; }
    function _hideTypingIndicator(body) { seen.typing = body.id; }
    function _updateAttachmentStageUi() {}
    function _updateSendBtnState() {}
    ${extract('_panelUnlockComposerAfterCancel')}
    ${extract('_stopActivePanelResponse')}
    return _stopActivePanelResponse();
  `);
  let result;
  try {
    result = run({ getElementById: id => nodes[id] || null }, seen, activity, token, running, streaming, aborted);
  } catch (err) { ok(false, 'Stop does not fail: ' + err.message); }
  return { ...seen, result, token, input: nodes['ai-assistant-panel-input'], send: nodes['ai-assistant-panel-send'] };
}
const plain = stop();
ok(plain.result === true && plain.aborts === 1, 'Stop ends the request');
ok(plain.token.cancelled && plain.finished === 'cancelled', 'the turn is marked as cancelled');
ok(plain.input.disabled === false && plain.send.disabled === false, 'the reader can type and send again');
ok(plain.focus === 1 && plain.typing === 'body', 'focus is back and the typing dots are gone');
const live = stop({ streaming: true });
ok(live.reader === 1 && live.aborts === 1, 'a streamed answer is closed as well');
ok(stop({ aborted: true }).aborts === 0, 'a second press ends it once');
const idle = stop({ running: false });
ok(idle.result === false && idle.input.disabled === true, 'nothing to stop: nothing changes');

// ── The menu and its boundary ────────────────────────────────────────────
const rect = (left, top, width, height) =>
  ({ left, top, width, height, right: left + width, bottom: top + height });
function maxHeight(options) {
  const box = r => ({ getBoundingClientRect: () => r });
  const document = {
    getElementById: id => id === 'ai-assistant-panel-body' ? box(rect(900, 100, 360, 160)) : null,
    querySelector: sel => sel === '.ai-assistant-panel' ? box(rect(900, 0, 360, 800)) : null,
  };
  const popup = {
    style: { setProperty() {} }, setAttribute() {}, getAttribute: () => 'true',
    closest: () => box(rect(1000, 200, 60, 24)),
    getBoundingClientRect: () => rect(0, 0, 200, Math.min(400, parseFloat(popup.style.maxHeight) || 400)),
  };
  new Function('document', 'window', 'popup', 'options',
    extract('_positionAnchoredPopupWithinPanelBody') + '\n_positionAnchoredPopupWithinPanelBody(popup, options);'
  )(document, { innerWidth: 1280, innerHeight: 800 }, popup, { wrapperSelector: '.x', ...options });
  return parseFloat(popup.style.maxHeight);
}
ok(maxHeight({}) < 160, 'a menu stays inside the conversation by default');
ok(maxHeight({ boundarySelector: '.ai-assistant-panel' }) > 700, 'the answer menu may use the whole panel');

console.log(`${passed} passed, ${failed} failed`);
process.exit(failed ? 1 : 0);
