// The panel can be moved and changed at every edge, and never leaves the window.
//
// Dragging its head selected the text of the page behind it, and the panel stayed.
// Runs the functions of the real file over a window of 1000 x 800 px.
//
// Usage: node <this file> <path to ai-assistant.js>   (defaults to the runtime)
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2] || new URL('../../../_static/ai-assistant.js', import.meta.url), 'utf8');
const css = fs.readFileSync(new URL('../../../_static/ai-assistant.css', import.meta.url), 'utf8');
const code = js.slice(js.indexOf('    var _PANEL_BOX_KEY ='), js.indexOf('    // ── R5: feedback block'));
const EDGE = 5, TOP = 12;  // 0.3rem and 0.7rem of 16.67px, in whole px
let blocks = 0;
const block = (run) => { run(); blocks += 1; };

class Target {
  constructor() { this.on = []; this.set = new Set(); this.classList = { contains: (x) => this.set.has(x), add: (...n) => n.forEach((x) => this.set.add(x)), remove: (...n) => n.forEach((x) => this.set.delete(x)) }; this.children = []; this.attributes = {}; }
  addEventListener(type, run) { this.on.push([type, run]); }
  removeEventListener(type, run) { this.on = this.on.filter(([t, r]) => t !== type || r !== run); }
  send(type, more = {}) { const event = { type, button: 0, isPrimary: true, pointerId: 1, target: this, stopped: false, preventDefault() { this.prevented = true; }, stopPropagation() {}, stopImmediatePropagation() { this.stopped = true; }, ...more }; this.on.filter(([t]) => t === type).forEach(([, run]) => run(event)); return event; }
  setAttribute(k, v) { this.attributes[k] = v; }
  getAttribute(k) { return this.attributes[k] ?? null; }
  appendChild(c) { this.children.push(c); }
  insertBefore(c) { this.children.unshift(c); }
  setPointerCapture(id) { this.captured = id; }
  closest() { return null; }
}

/** A panel in a window; its box follows the numbers as the stylesheet does it. */
function open({ store = {}, phone = false, width = 360, height = 500 } = {}) {
  const win = { w: 1000, h: 800 }, timers = [];
  const document = Object.assign(new Target(), { body: new Target(), documentElement: { get clientWidth() { return win.w; } }, createElement: () => new Target() });
  const window = Object.assign(new Target(), { getComputedStyle: () => ({ fontSize: '16.6667px' }), matchMedia: () => ({ matches: phone }) });
  Object.defineProperties(window, { innerHeight: { get: () => win.h }, innerWidth: { get: () => win.w } });
  const context = vm.createContext({ document, window, ICONS: {}, JSON, Math, Object, Number, isFinite, parseFloat, setTimeout: (run) => timers.push(run), _ssGet: (k) => store[k] ?? null, _ssSet: (k, v) => { store[k] = v; } });
  vm.runInContext(code, context);
  const panel = new Target(), props = {};
  panel.style = { setProperty: (k, v) => { props[k] = parseFloat(v); }, removeProperty: (k) => { delete props[k]; } };
  panel.getBoundingClientRect = () => {
    const w = props['--ai-panel-width'] ?? width, h = props['--ai-panel-height'] ?? height;
    const right = win.w - Math.max(EDGE, Math.min(props['--ai-panel-right'] ?? EDGE, win.w - w - EDGE));
    const bottom = win.h - Math.max(EDGE, Math.min(props['--ai-panel-bottom'] ?? EDGE, win.h - h - TOP));
    return { left: right - w, right, top: bottom - h, bottom, width: w, height: h };
  };
  const head = Object.assign(new Target(), { closest: (s) => (s.includes('panel-header') ? head : null) });
  context._restorePanelBox(panel); context._attachResizer(panel); context._attachMover(panel, head); context._attachStepAside(panel);
  panel.set.add('ai-assistant-panel--open');
  const question = new Target();
  panel.contains = (el) => el === panel || el === question;
  panel.focus = () => { document.activeElement = panel; };
  document.elementFromPoint = (x, y) => { const r = panel.getBoundingClientRect(); return x >= r.left && x <= r.right && y >= r.top && y <= r.bottom ? panel : document; };
  /** The keyboard comes to something at *left*, *top* of the page: with Tab, or by *how*. The box of the panel after that. */
  function stop(left, top, across = 100, down = 20, how = { key: 'Tab' }) {
    const at = { left, top, width: across, height: down }, el = Object.assign(new Target(), { getClientRects: () => [at], getBoundingClientRect: () => at });
    document.activeElement = el;
    document.send(how.key ? 'keydown' : 'pointerdown', { target: el, ...how });
    document.send('focusin', { target: el, relatedTarget: null });
    while (timers.length) timers.shift()();
    return box();
  }
  /** The keyboard comes back to the panel. */
  function back(from = null) { document.activeElement = question; document.send('focusin', { target: question, relatedTarget: from }); return box(); }
  const box = () => { const r = panel.getBoundingClientRect(); return [r.left, r.top, r.width, r.height].join(' '); };
  /** Press *host* (the event goes to *target*), move by each step, let go. */
  function drag(host, steps, { target = host, end = 'pointerup', at = {} } = {}) {
    host.send('pointerdown', { clientX: 500, clientY: 400, target, ...at });
    steps.forEach(([x, y]) => document.send('pointermove', { clientX: 500 + x, clientY: 400 + y }));
    if (end) document.send(end);
  }
  return { stop, back, question, panel, head, handle: head.children[0], edges: panel.children, props, store, win, document, window, box, drag, timers, move: (...steps) => drag(panel, steps, { target: head }) };
}

block(() => {
  const p = open();
  assert.equal(p.box(), '635 295 360 500', 'the corner');
  p.move([-100, -50], [-200, -120]);
  assert.equal(p.box(), '435 175 360 500');
  assert.deepEqual(JSON.parse(p.store['ai-assistant-panel-box']), { right: 205, bottom: 125 }, 'kept for this tab');
  p.move([-5000, -5000]);
  assert.equal(p.box(), `${EDGE} ${TOP} 360 500`, 'never outside');
  p.move([5000, 5000]);
  assert.equal(p.box(), '635 295 360 500');
});

// A press is no movement, and only the head moves the panel.
block(() => {
  const p = open();
  p.move([2, 1]);
  assert.deepEqual(p.props, {});
  assert.equal(p.timers.length, 0, 'the press stays a press');
  p.drag(p.panel, [[-100, 0]], { target: new Target() });
  assert.deepEqual(p.props, {}, 'the conversation is not a handle');
  const button = Object.assign(new Target(), { closest: (s) => (s.includes('panel-header') ? p.head : button) });
  p.drag(p.panel, [[-100, 0]], { target: button });
  assert.deepEqual(p.props, {}, 'a button in the head stays a button');
  p.handle.closest = (s) => (s.includes('panel-header') ? p.head : p.handle);
  p.drag(p.panel, [[-100, 0]], { target: p.handle });
  assert.equal(p.box(), '535 295 360 500', 'the handle moves it');
  for (const at of [{ button: 2 }, { isPrimary: false }]) { p.drag(p.panel, [[-100, 0]], { target: p.head, at }); }
  assert.equal(p.box(), '535 295 360 500', 'another button, a second finger');
});

// Escape and a lost pointer put it back, and nothing is left behind.
block(() => {
  for (const end of ['Escape', 'pointercancel']) {
    const p = open({ store: { 'ai-assistant-panel-box': '{"right":100}' } });
    const always = p.document.on.length;
    p.drag(p.panel, [[-100, 0]], { target: p.head, end: null });
    assert.ok(p.document.body.set.has('ai-assistant-moving'));
    assert.equal(p.panel.captured, 1);
    assert.ok(p.document.send('dragstart').prevented, 'a link of the page, now below the pointer, is not dragged');
    p.document.send('pointermove', { pointerId: 2, clientX: 0, clientY: 0 });
    assert.equal(p.box(), '440 295 360 500', 'another finger');
    if (end === 'Escape') assert.ok(p.document.send('keydown', { key: 'Escape' }).stopped, 'and does not close the panel');
    else p.document.send(end);
    assert.equal(p.box(), '540 295 360 500', end);
    assert.equal(p.document.body.set.size + p.document.on.length, always);
    assert.equal(p.store['ai-assistant-panel-box'].includes('200'), false);
  }
});

// Letting go is no click on what is below the pointer.
block(() => {
  const p = open();
  p.move([-100, 0]);
  assert.ok(p.window.send('click').prevented);
  p.timers.forEach((run) => run());
  assert.ok(!p.window.send('click').prevented);
});

// Without dragging: to the other side, step by step, and back.
block(() => {
  const p = open();
  p.panel._moveAcross();
  assert.equal(p.box(), `${EDGE} 295 360 500`);
  p.win.w = 1400;
  assert.equal(p.box(), `${EDGE} 295 360 500`, 'also at the left of a wider window');
  p.panel._moveAcross();
  assert.equal(p.box(), '1035 295 360 500');
  const key = (name, more) => p.handle.send('keydown', { key: name, ...more });
  assert.ok(key('ArrowLeft').prevented);
  key('ArrowUp');
  assert.equal(p.box(), '1011 271 360 500');
  key('ArrowRight', { shiftKey: true }); key('ArrowDown', { shiftKey: true });
  assert.equal(p.box(), '1035 295 360 500');
  assert.ok(!key('Tab').prevented);
  key('ArrowLeft'); key('Home');
  assert.equal(p.box(), '1035 295 360 500');
  p.move([-100, -100]);
  p.panel.send('dblclick', { target: p.head });
  assert.equal(p.box(), '1035 295 360 500', 'a double press on the head');
  assert.equal(p.store['ai-assistant-panel-box'], '{}');
});

// Each edge changes the size, and the opposite edge stays where it is.
block(() => {
  const start = () => { const p = open(); p.move([-300, -100]); return p; };  // 335 195 360 500
  const cases = [[0, [-50, -40], '285 155 410 540'], [1, [-50, -40], '285 195 410 500'], [2, [-50, -40], '335 155 360 540'],
    [3, [50, 40], '335 195 410 500'], [4, [50, 40], '335 195 360 540'],
    [0, [900, 900], '395 375 300 320'], [3, [-900, 0], '335 195 300 500'], [4, [0, -900], '335 195 360 320'],
    [0, [-900, -900], `${EDGE} ${TOP} 690 683`], [3, [900, 0], '335 195 660 500'], [4, [0, 900], '335 195 360 600']];
  for (const [edge, step, wanted] of cases) {
    const p = start();
    p.drag(p.edges[edge], [step]);
    assert.equal(p.box(), wanted, `edge ${edge} by ${step}`);
  }
});

// What a tab remembers is checked, and has no effect where there is no other place.
block(() => {
  assert.equal(open({ store: { 'ai-assistant-panel-box': '{"right":105,"bottom":55,"width":400,"height":400}' } }).box(), '495 345 400 400');
  for (const bad of ['', '{', 'null', '[]', '{"right":"x","width":null}']) assert.deepEqual(open({ store: { 'ai-assistant-panel-box': bad } }).props, {}, bad);
  const phone = open({ phone: true });
  phone.move([-100, 0]);
  assert.deepEqual(phone.props, {});
  const large = open();
  large.panel.setAttribute('data-maximized', 'true');
  large.move([-100, 0]);
  assert.deepEqual(large.props, {});
  large.panel.send('dblclick', { target: large.head });
  assert.deepEqual(large.props, {});
});

// The keyboard is never at something that the panel covers: the panel steps aside.
block(() => {
  const p = open();
  assert.equal(p.stop(100, 400), '635 295 360 500', 'nothing is covered');
  assert.equal(p.stop(700, 400, 100, 20, { how: 'mouse' }), '635 295 360 500', 'only for the keyboard');
  assert.equal(p.stop(700, 400), `${EDGE} 295 360 500`, 'to the other side');
  assert.equal(p.stop(700, 600), `${EDGE} 295 360 500`, 'and it stays there while that is enough');
  assert.equal(p.stop(100, 400), '635 295 360 500', 'back, where that frees what has the keyboard');
  p.stop(700, 400);
  assert.equal(p.back(), '635 295 360 500', 'and back with the keyboard');
  assert.deepEqual(p.store, {}, 'nothing of it is remembered');
  assert.equal(p.stop(600, 400), `${EDGE} 295 360 500`, 'a part is covered, and need not be');
  p.back();
  assert.equal(p.stop(200, 400, 750), '635 295 360 500', 'wider than the room beside it: a part is seen from everywhere');
  p.panel.set.clear();
  assert.equal(p.stop(700, 400), '635 295 360 500', 'closed');
});

// It goes back to the place that the reader chose, unless the reader chose another one since.
block(() => {
  const p = open();
  p.move([-300, -100]);  // 335 195
  const chosen = p.store['ai-assistant-panel-box'];
  assert.equal(p.stop(400, 300), '635 195 360 500', 'at the same height');
  assert.equal(p.stop(650, 300), `${EDGE} 195 360 500`, 'its own place covers a part of this one');
  assert.equal(p.back(), '335 195 360 500');
  assert.equal(p.store['ai-assistant-panel-box'], chosen);
  p.stop(400, 300);
  p.move([-100, 0]);
  assert.equal(p.back(), '535 195 360 500', 'the new place');
  assert.equal(p.stop(700, 300), `${EDGE} 195 360 500`);
  p.document.send('pointerdown', { target: p.question });
  assert.equal(p.back(), `${EDGE} 195 360 500`, 'never away from under a finger');
  p.document.send('keydown', { key: 'a', target: p.question });
  assert.equal(p.back(p.question), `${EDGE} 195 360 500`, 'nor while the reader goes on in it');
});

// A video is a frame: the page is not told that it has the keyboard, only that the window lost it.
block(() => {
  const at = { left: 700, top: 400, width: 100, height: 80 };
  for (const [tagName, key, wanted] of [['IFRAME', 'Tab', EDGE], ['A', 'Tab', 635], ['IFRAME', 'x', 635]]) {
    const p = open();
    p.document.activeElement = Object.assign(new Target(), { tagName, getClientRects: () => [at], getBoundingClientRect: () => at });
    p.document.send('keydown', { key });
    p.window.send('blur');
    while (p.timers.length) p.timers.shift()();
    assert.equal(p.box(), `${wanted} 295 360 500`, `${tagName} ${key}`);
  }
});

// It looks when the page has come to rest.
block(() => {
  const p = open(), way = [900, 700, 500, 500], el = new Target();
  const at = () => ({ left: 700, top: way.length > 1 ? way.shift() : way[0], width: 100, height: 20 });
  Object.assign(el, { getBoundingClientRect: at, getClientRects: () => [{ left: 700, top: way[0], width: 100, height: 20 }] });
  p.document.activeElement = el;
  p.document.send('keydown', { key: 'Tab' }); p.document.send('focusin', { target: el });
  p.timers.shift()(); p.timers.shift()();
  assert.equal(p.box(), '635 295 360 500', 'on its way');
  while (p.timers.length) p.timers.shift()();
  assert.equal(p.box(), `${EDGE} 295 360 500`);
  p.back(); way.splice(0, 9, ...Array.from({ length: 90 }, (_, i) => 400 + i % 2));
  p.document.activeElement = el;
  p.document.send('keydown', { key: 'Tab' }); p.document.send('focusin', { target: el });
  let looks = 0;
  while (p.timers.length) { p.timers.shift()(); looks += 1; }
  assert.ok(looks < 30, 'something that never rests is looked at all the same');
  p.back(); p.document.send('keydown', { key: 'Tab' }); p.document.send('focusin', { target: el });
  p.document.activeElement = p.question;
  while (p.timers.length) p.timers.shift()();
  assert.equal(p.box(), '635 295 360 500', 'the keyboard is somewhere else by now');
});

// Where it is wider and higher than half the window no side is free: the keyboard stays with it.
block(() => {
  for (const [how, none] of [[{ width: 600, height: 600 }, true], [{ phone: true }, true], [{}, false], [{ width: 600, height: 300 }, false], [{ width: 300, height: 700 }, false]]) {
    assert.equal(open(how).panel._leavesNoRoom(), none, JSON.stringify(how));
  }
  const p = open({ width: 600, height: 600 });
  const before = p.box();
  assert.equal(p.stop(700, 400), before);
  assert.equal(p.document.activeElement, p.panel, 'taken back from what is covered');
  assert.equal(p.stop(350, 400, 200), before);
  assert.notEqual(p.document.activeElement, p.panel, 'a part of it is seen');
  const large = open();
  large.panel.setAttribute('data-maximized', 'true');
  assert.ok(large.panel._leavesNoRoom());
  const low = open({ width: 600, height: 300 });
  assert.equal(low.stop(450, 600), `395 ${TOP} 600 300`, 'low and wide: it goes up');
  assert.equal(low.back(), '395 495 600 300');
});

// The stylesheet keeps the panel inside the window by itself.
block(() => {
  for (const rule of ['bottom: var(--_bottom);', 'right: var(--_right);', 'width: var(--ai-panel-width, 360px);', 'height: var(--ai-panel-height, auto);',
    'max-width: calc(100% - 0.3rem - var(--_right));', 'max-height: calc(100dvh - 0.7rem - var(--_bottom));']) assert.ok(css.includes(rule), rule);
  assert.match(css, /--_right: max\(0\.3rem, min\(var\(--ai-panel-right, 0\.3rem\), 100% - var\(--ai-panel-width, 360px\) - 0\.3rem\)\);/);
  assert.doesNotMatch(js, /panel\.style\.(width|height|right|bottom)/, 'one way to give it a size');
});
// Nothing lies over the handle: not the edge, not the corner.
block(() => {
  const rules = css.replace(/\/\*[\s\S]*?\*\//g, '');
  const level = (name) => Number(new RegExp(`(?:^|\\n)\\.ai-assistant-panel-${name}[^{}]*\\{[^}]*z-index:\\s*(\\d+)`).exec(rules)[1]);
  for (const edge of ['resizer', 'resizer-left', 'resizer-top']) assert.ok(level('mover') > level(edge), edge);
});
console.log(`${blocks} passed, 0 failed`);  // a wrong block ends the run
