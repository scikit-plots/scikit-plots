// The keyboard stays in an open sheet or dialog, and nothing behind it has it.
//
// Tab left an open sheet for the page behind it, and Escape was dead there.
// Runs the functions of the real file over a small stand-in for the page.
//
// Usage: node <this file> <path to ai-assistant.js>   (defaults to the runtime)
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2] || new URL('../../../_static/ai-assistant.js', import.meta.url), 'utf8');
const take = (name) => {
  const from = js.indexOf(`    function ${name}(`);
  return js.slice(from, js.indexOf('\n    }\n', from) + 7);
};
/** The part of the panel that follows the sheets: from its list to its key listener. */
const sheetsPart = js.slice(js.indexOf('        var _besideSheets ='), js.indexOf('_keepTabIn(event, panel);') + '_keepTabIn(event, panel);\n        });\n'.length);
let blocks = 0;
const block = (run) => { run(); blocks += 1; };

const document = { activeElement: null };
class El {
  constructor(name, more = {}, children = []) {
    Object.assign(this, { name: '', label: name, tabIndex: 0, isConnected: true, parentElement: null, children, attributes: {}, listeners: {} }, more);
    children.forEach((child) => { child.parentElement = this; });
  }
  get path() { return this.parentElement ? [...this.parentElement.path, this.parentElement.children.indexOf(this)] : []; }
  all() { return this.children.flatMap((c) => [c, ...c.all()]); }
  querySelectorAll() { return this.all().filter((c) => c.tabIndex !== undefined && !c.part); }
  querySelector() { return this.text || null; }
  contains(el) { for (; el; el = el.parentElement) { if (el === this) return true; } return false; }
  closest(selector) {
    for (let el = this, below = null; el; below = el, el = el.parentElement) {
      if (selector.includes('[inert]') && el.inert) return el;
      if (selector.includes('details:not([open]) > :not(summary)') && el.closed && below && !below.summary) return below;
    }
    return null;
  }
  getClientRects() { return this.hidden ? [] : [1]; }
  compareDocumentPosition(other) {
    if (this === other) return 0;
    if (this.contains(other)) return 20;
    if (other.contains(this)) return 10;
    const a = this.path, b = other.path, i = a.findIndex((n, k) => n !== b[k]);
    return a[i] < b[i] ? 4 : 2;
  }
  getAttribute(key) { return this.attributes[key] ?? null; }
  setAttribute(key, value) { this.attributes[key] = value; }
  addEventListener(type, run) { this.listeners[type] = run; }
  focus() { document.activeElement = this; }
}
const part = (name, children, more) => new El(name, { part: true, ...more }, children);

let observed = [];
const context = vm.createContext({
  document, window: { getComputedStyle: () => ({ visibility: 'visible' }) },
  Node: { DOCUMENT_POSITION_PRECEDING: 2, DOCUMENT_POSITION_FOLLOWING: 4 },
  MutationObserver: class { constructor(run) { this.run = run; } observe(el, what) { observed.push({ el, what, run: this.run }); } },
});
vm.runInContext(['_canTakeKeyboard', '_keepTabIn'].map(take).join('\n'), context);

/** Press Tab on *el* in *root*: where the keyboard is put, or 'browser' when the browser may go on. */
function tab(root, el, more = {}) {
  let prevented = false;
  document.activeElement = el;
  context._keepTabIn({ key: 'Tab', preventDefault() { prevented = true; }, ...more }, root);
  return prevented ? document.activeElement.label : 'browser';
}
const back = { shiftKey: true };

block(() => {
  const [a, b, c] = ['a', 'b', 'c'].map((n) => new El(n));
  const page = new El('link'), root = part('dialog', [a, b, c]);
  part('body', [page, root]);
  assert.equal(tab(root, a), 'browser');
  assert.equal(tab(root, b), 'browser');
  assert.equal(tab(root, c), 'a', 'after the last comes the first');
  assert.equal(tab(root, a, back), 'c', 'before the first comes the last');
  assert.equal(tab(root, c, back), 'browser');
  assert.equal(tab(root, root), 'browser', 'from the dialog itself into it');
  assert.equal(tab(root, root, back), 'c');
  assert.equal(tab(root, page), 'a', 'from the page into the dialog');
  const inner = new El('inner'), text = new El('text', {}, [inner]);
  assert.equal(tab(part('dialog', [text]), inner, back), 'browser', 'back to the text around it');
  for (const other of [{ key: 'Enter' }, { ctrlKey: true }, { altKey: true }, { metaKey: true }, { defaultPrevented: true }]) {
    assert.equal(tab(root, c, other), 'browser', JSON.stringify(other));
  }
});

// What nobody can use is not the last control.
block(() => {
  for (const off of [{ hidden: true }, { disabled: true }, { tabIndex: -1 }, { inert: true }]) {
    const [a, b, z] = [new El('a'), new El('b'), new El('z', off)];
    assert.equal(tab(part('dialog', [a, b, z]), b), 'a', JSON.stringify(off));
  }
  const summary = new El('summary', { summary: true });
  const root = part('dialog', [new El('a'), part('details', [summary, part('content', [new El('hidden')])], { closed: true })]);
  assert.equal(tab(root, summary), 'a', 'what a closed section holds');
  assert.equal(tab(part('dialog', []), new El('x')), 'dialog', 'nothing to use: the dialog');
});

// A group of radio buttons is one stop.
block(() => {
  const radio = (n, checked) => new El(n, { type: 'radio', name: 'model', form: null, checked });
  const list = [radio('one', false), radio('two', true), radio('three', false)], a = new El('a');
  const root = part('dialog', [a, ...list]);
  assert.equal(tab(root, list[1]), 'a');
  assert.equal(tab(root, a, back), 'two', 'the chosen one');
  list[1].checked = false;
  assert.equal(tab(root, list[0]), 'a', 'none chosen: the first stands for all');
});

// Only what can be seen can have the keyboard.
block(() => {
  observed = [];
  const parts = Object.fromEntries(['header', 'subbar', 'body', 'footer'].map((n) => [n, part(n, [new El(`${n} button`)])]));
  const text = new El('text', { querySelector: () => null });
  const list = new El('list', { querySelector: () => 'a button' });
  const sheets = [part('privacy', [new El('close')], { text }), part('models', [new El('pick'), new El('close')], { text: list })];
  const menu = part('menu', [new El('entry')]);
  const panel = part('panel', [...Object.values(parts), ...sheets, menu]);
  let room = true;
  panel._leavesNoRoom = () => !room;
  Object.assign(context, parts, { speakBannerEl: null, panel, _allPanelSheets: () => sheets });
  vm.runInContext(`(function () {${sheetsPart}}());`, context);
  const inert = () => panel.children.filter((c) => c.inert).map((c) => c.label).join(' ');
  /** The state changes; whoever changed it, the observer says so. */
  const set = (sheet, open) => { sheet.attributes['data-open'] = open; observed.filter((o) => o.el === sheet).forEach((o) => o.run()); };

  assert.equal(inert(), 'privacy models', 'closed sheets');
  assert.ok(observed.every((o) => o.what.attributeFilter[0] === 'data-open') && observed.length === 2);
  set(sheets[0], 'true');
  assert.equal(inert(), 'header subbar body footer models', 'an open sheet covers the conversation, not the menu');
  assert.equal(text.attributes.tabindex, '0', 'a text is scrolled with the keys');
  document.activeElement = menu.children[0];
  panel.listeners.keydown({ key: 'Tab', preventDefault() {} });
  assert.equal(document.activeElement.label, 'close', 'Tab goes round the sheet and its menu');
  set(sheets[0], 'false');
  assert.equal(inert(), 'privacy models', 'a sheet that closes itself gives the conversation back');
  set(sheets[1], 'true');
  assert.equal(list.attributes.tabindex, undefined, 'controls are enough');
  set(sheets[1], 'false');
  menu.children[0].hidden = true;
  document.activeElement = parts.footer.children[0];
  panel.listeners.keydown({ key: 'Tab', preventDefault() { assert.fail('without a sheet the page can be reached'); } });
  room = false;
  panel.listeners.keydown({ key: 'Tab', preventDefault() {} });
  assert.equal(document.activeElement.label, 'header button', 'a panel that leaves no room beside it covers the page, so Tab goes round in it');
});

// Opening and closing do not wait for the observer: the keyboard moves at once.
block(() => {
  for (const name of ['_openSheet', '_closeSheet']) {
    const from = js.indexOf(`        function ${name}(`), code = js.slice(from, js.indexOf('\n        }\n', from));
    assert.ok(code.includes('_syncSheets();') && code.indexOf('_syncSheets();') < code.search(/_giveKeyboard|requestAnimationFrame/), name);
  }
  assert.equal(js.split('_keepTabIn(e, dialog);').length - 1, 5, 'every dialog of its own keeps the keyboard by the same rule');
  const css = fs.readFileSync(new URL('../../../_static/ai-assistant.css', import.meta.url), 'utf8');
  const rule = (selector) => css.slice(css.indexOf(`\n${selector} {`), css.indexOf('}', css.indexOf(`\n${selector} {`)));
  assert.match(rule('.ai-assistant-panel-subbar-right > button[data-overflow-hidden]'), /visibility:\s+hidden/, 'a button that is folded away');
  assert.match(rule('.ai-assistant-mic-popup'), /visibility: hidden/);
  assert.match(rule('.ai-assistant-mic-popup[data-pinned="true"]'), /visibility: visible/);
});
console.log(`${blocks} passed, 0 failed`);  // a wrong block ends the run
