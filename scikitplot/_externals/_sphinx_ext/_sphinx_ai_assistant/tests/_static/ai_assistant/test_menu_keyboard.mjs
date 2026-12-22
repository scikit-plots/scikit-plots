// One keyboard for every menu of the assistant. Until 2026-12 each of nine
// menus had its own keys or none, and Escape closed the panel around it.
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

/** A page with elements that are written as [name, attributes, children]. */
function page(tree) {
  const listeners = [];
  let timers = [];
  const names = {};
  class El {
    constructor([name, attributes = {}, children = []]) {
      Object.assign(this, { name, attributes: { ...attributes }, parentElement: null, isConnected: true, disabled: false });
      this.children = children.map((child) => new El(child));
      this.children.forEach((child) => { child.parentElement = this; });
      names[name] = this;
    }
    getAttribute(key) { return key in this.attributes ? this.attributes[key] : null; }
    setAttribute(key, value) { this.attributes[key] = value; }
    get shown() { return !(this.getAttribute('data-open') === 'false') && (!this.parentElement || this.parentElement.shown); }
    getClientRects() { return this.shown ? [1] : []; }
    is(selector) {
      const role = this.getAttribute('role') || '', popup = this.getAttribute('aria-haspopup');
      return {
        'button[aria-haspopup="menu"], button[aria-haspopup="true"]': popup === 'menu' || popup === 'true',
        'button[aria-haspopup]': popup !== null,
        '[role="menu"]': role === 'menu',
        'button, a[href], [role^="menuitem"]': popup !== null || role.startsWith('menuitem'),
      }[selector];
    }
    closest(selector) { for (let el = this; el; el = el.parentElement) { if (el.is(selector)) return el; } return null; }
    contains(el) { for (; el; el = el.parentElement) { if (el === this) return true; } return false; }
    all(selector) { return this.children.flatMap((c) => [...(c.is(selector) ? [c] : []), ...c.all(selector)]); }
    querySelectorAll(selector) { assert.notEqual(this.is(selector), undefined, selector); return this.all(selector); }
    querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
    focus() { document.activeElement = this; }
    click() { fire('click', { target: this }); if (this.toggles) { names[this.toggles].setAttribute('data-open', names[this.toggles].shown ? 'false' : 'true'); } run(); }
  }
  const body = new El(['body', {}, tree]);
  const document = {
    activeElement: body, querySelectorAll: (q) => body.querySelectorAll(q),
    getElementById: (id) => names[id] || null, addEventListener: (type, fn) => listeners.push([type, fn]),
  };
  function fire(type, event) { listeners.filter(([t]) => t === type).forEach(([, fn]) => fn(event)); }
  function run() { while (timers.length) { const now = timers; timers = []; now.forEach((fn) => fn()); } }
  const context = vm.createContext({
    document, window: { getComputedStyle: () => ({ visibility: 'visible' }) }, setTimeout: (fn) => timers.push(fn),
    _isTextEntryTarget: (el) => el.getAttribute('role') === 'textbox',
  });
  vm.runInContext(`var _menuKeyboardBound = false;${['_canTakeKeyboard', '_giveKeyboard', '_bindMenuKeyboard'].map(take).join('\n')}`, context);
  context._bindMenuKeyboard(); context._bindMenuKeyboard();
  assert.equal(listeners.length, 2, 'bound once');
  return {
    names, at: () => document.activeElement.name,
    /** Press a key: [where the keyboard is, whether the panel behind still sees the key]. */
    key(key) {
      const event = { key, target: document.activeElement, seen: true, preventDefault() {}, stopImmediatePropagation() { this.seen = false; } };
      fire('keydown', event); run();
      return [document.activeElement.name, event.seen];
    },
  };
}
const item = (name, more = {}) => [name, { role: 'menuitem', ...more }];

function simple() {
  const p = page([['row', {}, [['button', { 'aria-haspopup': 'true' }],
    ['menu', { role: 'menu', 'data-open': 'false' }, [item('one'), ['part', { role: 'menu', 'data-open': 'false' }, [item('hidden')]], item('two'), item('three')]]]],
  ['question', { role: 'textbox' }]]);
  p.names.button.toggles = 'menu';
  return p;
}

// Opening goes to the first entry; the arrows walk in a circle, past what is folded.
{
  const p = simple();
  p.names.button.focus(); p.names.button.click();
  assert.equal(p.at(), 'one');
  assert.equal(p.names.button.getAttribute('aria-expanded'), 'true');
  assert.deepEqual(['ArrowDown', 'ArrowDown', 'ArrowDown', 'ArrowUp', 'Home', 'End'].map((key) => p.key(key)[0]),
    ['two', 'three', 'one', 'three', 'one', 'three']);
  p.names.part.setAttribute('data-open', 'true');
  p.key('Home');
  assert.equal(p.key('ArrowDown')[0], 'hidden', 'an unfolded part belongs to the menu');
  assert.equal(p.key('ArrowDown')[0], 'two', 'and leads on');
}

// Escape closes this menu only, and goes back. Without a menu it is left to the panel.
{
  const p = simple();
  p.names.button.click();
  assert.deepEqual(p.key('Escape'), ['button', false]);
  assert.equal(p.names.menu.shown, false);
  assert.equal(p.names.button.getAttribute('aria-expanded'), 'false');
  assert.deepEqual(p.key('Escape'), ['button', true]);
  assert.deepEqual(p.key('ArrowDown'), ['button', true], 'arrows scroll when no menu is open');
  p.names.button.click(); p.names.row.focus();
  assert.deepEqual(p.key('ArrowDown'), ['row', true], 'beside a menu the arrows still scroll');
  assert.deepEqual(p.key('Escape'), ['button', false], 'also when the keyboard is elsewhere');
  p.names.button.click(); p.names.question.focus();
  assert.deepEqual(p.key('Escape'), ['question', true], 'a text field keeps its keys: the slash commands need them');
  p.names.button.toggles = null; p.names.button.focus();
  assert.deepEqual(p.key('Escape'), ['button', false]);
  assert.equal(p.names.menu.shown, false, 'a button that only opens does not keep the menu open');
}

// Several buttons for one menu, and a menu inside a menu.
{
  const p = page([['first', { 'aria-haspopup': 'menu', 'aria-controls': 'menu' }], ['second', { 'aria-haspopup': 'menu', 'aria-controls': 'menu' }],
    ['menu', { role: 'menu', 'data-open': 'false' }, [item('one'), item('more', { 'aria-haspopup': 'true', 'aria-controls': 'inner' }),
      ['inner', { role: 'menu', 'data-open': 'false' }, [item('deep'), item('deeper')]]]]]);
  p.names.first.toggles = p.names.second.toggles = 'menu'; p.names.more.toggles = 'inner';
  p.names.second.click();
  assert.deepEqual(['first', 'second'].map((name) => p.names[name].getAttribute('aria-expanded')), ['false', 'true']);
  p.names.more.focus(); p.names.more.click();
  assert.equal(p.at(), 'deep');
  p.names.more.focus();
  assert.equal(p.key('ArrowDown')[0], 'one', 'the outer circle leaves the inner entries out');
  p.names.deep.focus();
  assert.equal(p.key('ArrowUp')[0], 'deeper', 'the inner menu has its own circle');
  assert.equal(p.key('Escape')[0], 'more');
  assert.equal(p.names.menu.shown, true);
  assert.equal(p.key('Escape')[0], 'second', 'back to the button that was used');
}

// Every menu can be found from its button, and no entry has a state a menu entry cannot have.
{
  assert.equal((js.match(/'aria-controls', 'ai-assistant-panel-hamburger-menu'/g) || []).length, 3);
  assert.ok(/setAttribute\('aria-controls', 'ai-assistant-dropdown'\)/.test(js));
  assert.ok(!/(bookmarkMenuBtn|listenBtn)\.setAttribute\('aria-pressed'/.test(js));
}
console.log('4 passed, 0 failed');  // the four blocks above; a wrong one ends the run
