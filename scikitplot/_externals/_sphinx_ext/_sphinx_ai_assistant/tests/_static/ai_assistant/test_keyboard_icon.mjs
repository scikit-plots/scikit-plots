// A picture of a keyboard opens the list of the shortcuts, and a right click is the browser's.
//
// The small keyboard under the title of the panel, and the row with the keys at the end
// of the menu, had the name and the actions of the button Minimize: a press hid the
// panel. A right click on them, and on Minimize, closed it. The browser cases
// `panel.keyboard-icon*` (tools/maint_tools/docs_stack_ui_data) show it in the page; here
// the parts of the real file run over a small stand-in for it.
//
// Usage: node <this file> <path to ai-assistant.js>   (defaults to the runtime)
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import { extract } from './_shipped.mjs';

const js = fs.readFileSync(process.argv[2] || new URL('../../../_static/ai-assistant.js', import.meta.url), 'utf8');
const css = fs.readFileSync(new URL('../../../_static/ai-assistant.css', import.meta.url), 'utf8');

let passed = 0;
const t = (name, run) => { run(); passed += 1; console.log('ok - ' + name); };

/** The text of *src* from *start* to *end*, both included. */
function cut(src, start, end) {
  const from = src.indexOf(start), to = src.indexOf(end, from);
  assert.ok(from >= 0 && to > from, `not in the script: ${start}`);
  return src.slice(from, to + end.length);
}
const panel = extract(js, 'createAIPanel');

class El {
  constructor(tag) { Object.assign(this, { tag, children: [], attributes: {}, listeners: {}, dataset: {}, title: '' }); }
  setAttribute(key, value) { this.attributes[key] = String(value); }
  getAttribute(key) { return this.attributes[key] ?? null; }
  appendChild(child) { this.children.push(child); return child; }
  addEventListener(type, run) { assert.equal(typeof run, 'function', `${type} without an action`); (this.listeners[type] ??= []).push(run); }
  querySelector() { return null; }
  focus() {}
  all() { return this.children.flatMap((c) => [c, ...c.all()]); }
  find(name) { return this.all().find((c) => c.className === name) || null; }
  /** Send an event: true when our code keeps the browser from doing its own. */
  send(type, more = {}) {
    let prevented = false;
    (this.listeners[type] || []).forEach((run) => run({ target: this, currentTarget: this, preventDefault() { prevented = true; }, ...more }));
    return prevented;
  }
  /** A key as the browser gives it: Enter and Space press a real button. */
  key(key) { if (!this.send('keydown', { key }) && this.tag === 'button') this.send('click'); }
}

/** The panel's own parts with the setting *shortcut*, and what they did. */
function page(shortcut = 'Alt+Shift+A') {
  const did = [];
  const space = vm.createContext({
    did, _cfg: () => ({ panelShortcut: shortcut }), _parseShortcut: (spec) => (spec ? () => true : null),
    ICONS: {}, document: { createElement: (tag) => new El(tag), createTextNode: () => new El('text') },
    _hapticFeedback() {}, _shortcutGlyph: (token) => token, _shortcutSpoken: (token) => token, _hasMacKeys: () => false,
    _isTouchDevice: () => true, _attachLongPress: (el) => { did.push(`long press on ${el.className}`); },
    minimizeAIPanel: () => { did.push('minimize'); }, closeAIPanel: () => { did.push('close'); },
    _openSheet: (sheet, opener) => { did.push(['open', sheet, opener]); },
    leftCluster: new El('div'), wrap: new El('div'), idSuffix: 'terms',
  });
  const functions = ['_shortcutLabel', '_appendShortcutKeys', '_createShortcutCaps', '_shortcutSpokenList', '_menuItemByHook', '_createIconBtn', '_buildHamburgerMenu'];
  // `shortcutsSheet` is empty while the icon is made, as in createAIPanel: the sheet comes later.
  vm.runInContext([
    ...functions.map((name) => extract(js, name)),
    cut(js, '    var _MENU_ITEMS = [', '\n    ];\n'),
    'var shortcutsSheet;',
    cut(panel, '        var kbdLabel = _shortcutLabel();', '            leftCluster.appendChild(hint);\n        }\n'),
    cut(panel, "        var minimizeBtn = _createIconBtn('minimize'", ';\n'),
    cut(panel, "        minimizeBtn.addEventListener('click'", '        /**').slice(0, -'        /**'.length),
    cut(panel, '            var minimizeBtn2 = _createIconBtn(', '            wrap.appendChild(minimizeBtn2);\n'),
    "shortcutsSheet = 'the list';",
  ].join('\n'), space);
  const menu = space._buildHamburgerMenu({ onKeyboardShortcuts: () => { did.push('open from the menu'); } });
  return {
    did, menu, icon: space.leftCluster.find('ai-assistant-panel-kbd-hint'), row: menu.find('ai-assistant-panel-hamburger-kbd-row'),
    minimize: space.minimizeBtn, minimizeInSheet: space.wrap.children[0],
  };
}
const NAME = 'Keyboard shortcuts';

t('the icon is a button with the name of what it opens, to see and to hear', () => {
  const { icon } = page();
  assert.equal(icon.tag, 'button');
  assert.equal(icon.type, 'button');
  assert.equal(icon.getAttribute('aria-label'), NAME);
  assert.equal(icon.title, NAME);
});

t('a press on the icon opens the list and tells it where the keyboard goes back to', () => {
  for (const press of [(el) => el.send('click'), (el) => el.key('Enter'), (el) => el.key(' ')]) {
    const { icon, did } = page();
    did.length = 0;
    press(icon);
    assert.equal(did.length, 1, String(did));
    assert.deepEqual([did[0][0], did[0][1], did[0][2] === icon], ['open', 'the list', true]);
  }
});

t('the icon has no second meaning for a long press', () => {
  assert.deepEqual(page().did, []);
});

t('the row with the keys at the end of the menu opens the same list', () => {
  for (const press of [(el) => el.send('click'), (el) => el.key('Enter'), (el) => el.key(' ')]) {
    const { menu, row, did } = page();
    menu.setAttribute('data-open', 'true');
    assert.equal(row.getAttribute('role'), 'menuitem');
    assert.equal(row.getAttribute('aria-label'), NAME);
    assert.equal(row.title, NAME);
    did.length = 0;
    press(row);
    assert.deepEqual(did, ['open from the menu']);
    assert.equal(menu.getAttribute('data-open'), 'false', 'the menu is closed');
  }
});

t('only the button that the shortcut presses says so', () => {
  const { icon, row, minimize } = page('Ctrl+Alt+K');
  assert.equal(minimize.getAttribute('aria-keyshortcuts'), 'Ctrl+Alt+K');
  for (const el of [icon, row]) assert.equal(el.getAttribute('aria-keyshortcuts'), null);
});

t('Minimize minimizes, and its name says only that', () => {
  const p = page();
  for (const el of [p.minimize, p.minimizeInSheet]) {
    p.did.length = 0;
    el.send('click');
    assert.deepEqual(p.did, ['minimize']);
    assert.equal(el.getAttribute('aria-label'), 'Minimize panel');
    assert.equal(el.title, 'Minimize panel');
  }
});

t('a right click is left to the browser, everywhere', () => {
  const p = page();
  for (const name of ['icon', 'row', 'minimize', 'minimizeInSheet']) {
    p.did.length = 0;
    assert.equal(p[name].send('contextmenu', { shiftKey: false }), false, name);
    assert.deepEqual(p.did, [], name);
  }
  assert.ok(!js.includes("'contextmenu'"), 'no other part of the script takes it');
  assert.ok(!js.includes('Right-click:'), 'and no name promises something for it');
});

t('a site without a shortcut has no icon, no row and no key on Minimize', () => {
  const { icon, row, minimize } = page('');
  assert.deepEqual([icon, row, minimize.getAttribute('aria-keyshortcuts')], [null, null, null]);
});

t('only a device without a mouse and with a finger has no icon', () => {
  const rules = css.replace(/\/\*[^]*?\*\//g, '');
  const hides = [...rules.matchAll(/(@media[^{]*\{\s*)?([^{}]*\.ai-assistant-panel-kbd-hint)\s*\{\s*display:\s*none;\s*\}/g)].map((m) => [m[1]?.trim() ?? '', m[2].trim()]);
  assert.deepEqual(hides, [
    ['@media (hover: none) and (pointer: coarse) {', '.ai-assistant-panel-kbd-hint'],
    ['', '[data-narrow="true"] .ai-assistant-panel-kbd-hint'],
  ]);
  // The first one stands behind the rule that shows the icon, else it does nothing.
  assert.ok(rules.indexOf('.ai-assistant-panel-kbd-hint {\n    display: inline-flex;') < rules.indexOf('@media (hover: none) and (pointer: coarse) {\n    .ai-assistant-panel-kbd-hint'));
});

t('both look as before: a button brings no frame and no ground of its own', () => {
  for (const name of ['.ai-assistant-panel-kbd-hint', '.ai-assistant-panel-hamburger-kbd-row']) {
    const from = css.indexOf(`\n${name} {`), rule = css.slice(from, css.indexOf('\n}', from));
    assert.match(rule, /\n    border: 0;/, name);
    assert.match(rule, /\n    background: none;/, name);
  }
});
console.log(`${passed} passed, 0 failed`);  // a wrong part ends the run
