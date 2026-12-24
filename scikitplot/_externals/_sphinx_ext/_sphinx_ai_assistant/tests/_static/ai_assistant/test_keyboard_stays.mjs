// The keyboard stays in the panel when the control that has it goes away, and
// goes back to what opened the panel when it closes.
//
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

function page() {
  const listeners = [];
  let timers = [];
  class El {
    constructor(name, control = true, children = []) {
      Object.assign(this, { name, control, children, hidden: false, disabled: false, parentElement: null, attributes: {}, open: true });
      children.forEach((child) => { child.parentElement = this; });
      this.classList = { contains: () => this.open };
    }
    get isConnected() { return this === body || Boolean(this.parentElement && this.parentElement.isConnected); }
    get shown() { return !this.hidden && (this === body || Boolean(this.parentElement && this.parentElement.shown)); }
    closest() { return null; }
    getClientRects() { return this.isConnected && this.shown ? [1] : []; }
    contains(el) { for (; el; el = el.parentElement) { if (el === this) return true; } return false; }
    matches() { return this.control; }
    querySelectorAll() { return this.children.flatMap((c) => [...(c.control ? [c] : []), ...c.querySelectorAll()]); }
    sibling(step) { const all = this.parentElement ? this.parentElement.children : []; return all[all.indexOf(this) + step] || null; }
    get nextElementSibling() { return this.sibling(1); }
    get previousElementSibling() { return this.sibling(-1); }
    setAttribute(key, value) { this.attributes[key] = value; }
    addEventListener(type, run) { listeners.push({ at: this, type, run }); }
    focus() { document.activeElement = this; fire('focusin', this); }
    remove() { const all = this.parentElement.children; all.splice(all.indexOf(this), 1); this.parentElement = null; }
  }
  const document = { activeElement: null, addEventListener: (type, run) => listeners.push({ at: document, type, run }) };
  function fire(type, target, more = {}) {
    listeners.filter((l) => l.type === type && (l.at === document || l.at.contains(target))).forEach((l) => l.run({ target, ...more }));
  }
  const names = {};
  const el = (name, control, children) => (names[name] = new El(name, control, children));
  const row = (n) => el(`row${n}`, false, [el(`pick${n}`), el(`delete${n}`)]);
  const panel = el('panel', false, [
    el('head', false, [el('maximize'), el('collapse')]),
    el('list', false, [row(1), row(2), row(3)]),
    el('text', false),
  ]);
  names.collapse.hidden = true;
  const body = new El('body', false);
  document.body = body;
  for (const child of [el('link'), panel]) { body.children.push(child); child.parentElement = body; }
  const context = vm.createContext({
    document, window: { getComputedStyle: () => ({ visibility: 'visible' }) },
    setTimeout: (run) => { timers.push(run); },
  });
  vm.runInContext(['_canTakeKeyboard', '_giveKeyboard', '_keepKeyboardIn'].map(take).join('\n'), context);
  context._keepKeyboardIn(panel);
  return {
    names, context, document,
    at: () => document.activeElement.name,
    /** Press a control; then the browser drops the keyboard if it is gone. */
    press(name, effect, more = { key: 'Enter' }) {
      names[name].focus();
      fire('keydown', names[name], more);
      effect();
      const now = document.activeElement;
      if (!now.isConnected || !now.shown || now.disabled) { document.activeElement = body; }
      while (timers.length) { const all = timers; timers = []; all.forEach((run) => run()); }
      return document.activeElement.name;
    },
    fire,
  };
}

// A control that hides itself hands over to the nearest one that is left.
{
  const p = page(), { names } = p;
  assert.equal(p.press('maximize', () => { names.maximize.hidden = true; names.collapse.hidden = false; }), 'collapse');
  assert.equal(p.press('pick2', () => { names.pick2.disabled = true; }), 'delete2');
  assert.equal(p.press('delete2', () => names.row2.remove()), 'pick3', 'the next row');
  assert.equal(p.press('delete3', () => names.row3.remove()), 'pick1', 'the last row: the one before');
  assert.equal(p.press('delete1', () => names.row1.remove()), 'collapse', 'an empty list: what is before it');
  assert.equal(p.press('collapse', () => { names.head.hidden = true; }), 'panel', 'nothing left: the panel itself');
  assert.equal(names.panel.attributes.tabindex, '-1');
}

// It moves nothing that is not lost.
{
  const p = page(), { names, document } = p;
  assert.equal(p.press('pick1', () => {}), 'pick1');
  assert.equal(p.press('pick1', () => names.link.focus()), 'link', 'somebody chose another place');
  assert.equal(p.press('delete3', () => { document.activeElement = document.body; }, { key: 'Tab' }), 'body', 'Tab leaves the panel');
  names.panel.open = false;
  assert.equal(p.press('pick1', () => { names.pick1.hidden = true; }), 'body', 'a closed panel takes nothing');
  names.panel.open = true;
  names.pick2.focus();
  p.fire('pointerdown', names.link);
  document.activeElement = document.body;
  p.fire('focusout', names.pick2, { relatedTarget: null });
  assert.equal(p.press('link', () => { document.activeElement = document.body; }), 'body', 'a click on the page leaves the panel');
}

// The first that can take it gets it.
{
  const { names, context, at } = page();
  names.pick1.disabled = true;
  names.pick2.hidden = true;
  assert.equal(context._giveKeyboard([null, names.pick1, names.pick2, names.pick3, names.link]), true);
  assert.equal(at(), 'pick3');
  assert.equal(context._giveKeyboard([null, undefined, names.pick1]), false);
}
console.log('3 passed, 0 failed');  // the three blocks above; a wrong one ends the run
