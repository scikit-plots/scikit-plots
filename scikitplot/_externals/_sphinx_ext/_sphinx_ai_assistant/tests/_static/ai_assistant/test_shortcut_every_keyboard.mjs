// The shortcut opens the panel on every keyboard, and only when it is meant.
//
// It compared the typed letter alone. Option+Shift+A types "Å" on a Mac, and the
// same keys type "Ф" on a Cyrillic keyboard, so nothing happened there. The browser
// cases `panel.shortcut-*` (tools/maint_tools/docs_stack_ui_data) show it in the
// page; here the functions of the real file get the keys of many keyboards.
//
// Usage: node <this file> <path to ai-assistant.js>   (defaults to the runtime)
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2] || new URL('../../../_static/ai-assistant.js', import.meta.url), 'utf8');
/** The part of the file from the input method to the hint: the shortcut and nothing else. */
const from = js.indexOf('    function _inComposition(e) {');
const part = js.slice(from, js.indexOf('    // ── The size and the place of the panel', from));
const glyph = js.slice(js.indexOf('    function _shortcutGlyph('), js.indexOf('\n    }\n', js.indexOf('    function _shortcutGlyph(')) + 7);
assert.ok(from > 0 && part.length > 0 && glyph.length > 0, 'the functions of the shortcut are in the file');

let passed = 0;
const t = (name, run) => { run(); passed += 1; console.log('ok - ' + name); };

class El {
  constructor(tag) { this.tag = tag; this.children = []; this.text = ''; }
  set textContent(value) { this.text = value; }
  get textContent() { return this.text + this.children.map((c) => c.textContent).join(''); }
  appendChild(child) { this.children.push(child); return child; }
}

/** A page with the setting *shortcut* on *platform*. `press` tells what a key did. */
function page(shortcut, platform = 'Win32') {
  let toggled = 0;
  let listener = null;
  const context = vm.createContext({
    navigator: { platform },
    document: {
      addEventListener(type, run) { assert.equal(type, 'keydown'); assert.equal(listener, null, 'one listener'); listener = run; },
      createElement: (tag) => new El(tag),
      createTextNode: (text) => ({ textContent: text }),
    },
    _cfg: () => ({ panelShortcut: shortcut }),
    toggleAIPanel() { toggled += 1; },
  });
  vm.runInContext(glyph + part, context);
  context._bindShortcut();
  return {
    context,
    bound: () => listener !== null,
    /** 'opens', 'kept' (the page does not get the key, and nothing opens) or 'free'. */
    press(keys, key, code, more = {}) {
      const before = toggled;
      let prevented = false;
      const { altGraph = false, ...rest } = more;
      if (listener) {
        listener({
          key, code, keyCode: 0, repeat: false, isComposing: false,
          altKey: keys.includes('Alt'), ctrlKey: keys.includes('Ctrl'),
          shiftKey: keys.includes('Shift'), metaKey: keys.includes('Meta'),
          getModifierState: (name) => name === 'AltGraph' && altGraph,
          preventDefault() { prevented = true; },
          ...rest,
        });
      }
      if (toggled > before) { assert.ok(prevented, 'the page does not get the key too'); return 'opens'; }
      return prevented ? 'kept' : 'free';
    },
  };
}
const AS = ['Alt', 'Shift'];

t('the letter, as before: US, German and French keyboards', () => {
  const p = page('Alt+Shift+A');
  assert.equal(p.press(AS, 'A', 'KeyA'), 'opens');
  assert.equal(p.press(AS, 'A', 'KeyQ'), 'opens', 'AZERTY: the letter A lies where Q is on a US keyboard');
});

t('a key that types no Latin letter counts by its place', () => {
  const p = page('Alt+Shift+A');
  for (const [who, key] of [['Mac', '\u00c5'], ['Cyrillic', '\u0424'], ['Greek', '\u0391'], ['Arabic', '\u0650'], ['Hebrew', '\u05e9'], ['a dead key', 'Dead'], ['a key without a name', 'Unidentified']]) {
    assert.equal(p.press(AS, key, 'KeyA'), 'opens', who);
    assert.equal(p.press(AS, key, 'KeyS'), 'free', who + ': another key');
  }
});

t('a Latin letter says what it is: its place does not count', () => {
  assert.equal(page('Alt+Shift+A').press(AS, 'Q', 'KeyA'), 'free', 'AZERTY: Alt+Shift+Q is not the shortcut');
  assert.equal(page('Alt+1').press(['Alt'], '2', 'Digit1'), 'free');
});

t('the modifiers must fit exactly', () => {
  const p = page('Alt+Shift+A');
  for (const keys of [[], ['Alt'], ['Shift'], ['Ctrl', 'Shift'], ['Alt', 'Shift', 'Ctrl'], ['Alt', 'Shift', 'Meta']]) {
    assert.equal(p.press(keys, '\u00c5', 'KeyA'), 'free', keys.join('+') || 'no modifier');
  }
});

t('digits and the space bar', () => {
  assert.equal(page('Alt+Shift+1').press(AS, '!', 'Digit1'), 'opens', 'Shift+1 types an exclamation mark');
  const p = page('Ctrl+Shift+Space');
  assert.equal(p.press(['Ctrl', 'Shift'], ' ', 'Space'), 'opens', 'the example of our own settings page');
  assert.equal(page('Alt+Space').press(['Alt'], '\u00a0', 'Space'), 'opens', 'Option+Space on a Mac types a hard space');
});

t('punctuation and named keys have no place: what they type counts', () => {
  const slash = page('Ctrl+/');
  assert.equal(slash.press(['Ctrl'], '/', 'Slash'), 'opens');
  assert.equal(slash.press(['Ctrl'], '-', 'Slash'), 'free', 'German: this key types a hyphen');
  assert.equal(slash.press(['Ctrl'], '.', undefined), 'free', 'a key without a code');
  assert.equal(page('Alt+F2').press(['Alt'], 'F2', 'F2'), 'opens');
});

t('AltGr writes: it is no shortcut', () => {
  const p = page('Ctrl+Alt+A');
  assert.equal(p.press(['Ctrl', 'Alt'], '\u0105', 'KeyA', { altGraph: true }), 'free', 'Polish: AltGr+A types a letter');
  assert.equal(p.press(['Ctrl', 'Alt'], '\u0444', 'KeyA'), 'opens', 'Cyrillic: Ctrl and Alt themselves');
  const { context } = p;
  const old = { key: '\u0444', code: 'KeyA', ctrlKey: true, altKey: true, shiftKey: false, metaKey: false };
  assert.equal(context._parseShortcut('Ctrl+Alt+A')(old), true, 'an event without getModifierState');
});

t('a Mac has no AltGr: Firefox reports it there for every Option key', () => {
  const firefox = { altGraph: true };
  const p = page('Alt+Shift+A', 'MacIntel');
  assert.equal(p.press(AS, '\u00c5', 'KeyA', firefox), 'opens', 'US keyboard');
  assert.equal(p.press(AS, '\u0424', 'KeyA', firefox), 'opens', 'Russian keyboard');
  assert.equal(p.press(AS, '\u00cd', 'KeyS', firefox), 'free', 'another key');
  assert.equal(page('Alt+1', 'MacIntel').press(['Alt'], '\u00a1', 'Digit1', firefox), 'opens');
  assert.equal(page('Alt+Space', 'MacIntel').press(['Alt'], '\u00a0', 'Space', firefox), 'opens');
  assert.equal(page('Ctrl+Alt+A', 'Linux x86_64').press(['Ctrl', 'Alt'], '\u0105', 'KeyA', firefox), 'free', 'AltGr is there on other computers');
});

t('the keys of an input method belong to it', () => {
  const p = page('Alt+Shift+A');
  assert.equal(p.press(AS, 'Process', 'KeyA', { isComposing: true }), 'free');
  assert.equal(p.press(AS, 'Process', 'KeyA', { keyCode: 229 }), 'free');
});

t('a key that is held down opens once and types nothing', () => {
  const p = page('Alt+Shift+A');
  assert.equal(p.press(AS, '\u00c5', 'KeyA'), 'opens');
  assert.equal(p.press(AS, '\u00c5', 'KeyA', { repeat: true }), 'kept');
  assert.equal(p.press(AS, 'A', 'KeyA', { repeat: true }), 'kept');
  assert.equal(p.press(AS, 'S', 'KeyS', { repeat: true }), 'free', 'another key goes to the page');
});

t('switched off, or without a modifier: no listener at all', () => {
  for (const spec of ['', '  ', 'A', 'Shift+A', 'Alt+Shift']) assert.equal(page(spec).bound(), false, JSON.stringify(spec));
});

t('the hint names the keys that the keyboard has', () => {
  const hint = (platform, spec) => {
    const { context } = page(spec, platform);
    const el = new El('span');
    context._appendShortcutKeys(el, spec);
    return { all: el.textContent, caps: el.children.filter((c) => c.tag === 'kbd').map((c) => c.textContent) };
  };
  assert.deepEqual(hint('MacIntel', 'Alt+Shift+A'), { all: '\u2325\u21e7A', caps: ['\u2325', '\u21e7', 'A'] });
  assert.deepEqual(hint('Win32', 'Alt+Shift+A'), { all: 'Alt+Shift+A', caps: ['Alt', 'Shift', 'A'] });
  assert.deepEqual(hint('Linux x86_64', 'Ctrl + /'), { all: 'Ctrl+/', caps: ['Ctrl', '/'] });
});

t('no other place writes the keys of the shortcut by itself', () => {
  assert.equal(js.split("kbdLabel.split('+').forEach").length, 1);
  assert.equal(js.split('_appendShortcutKeys(').length, 4, 'one definition, two callers');
});

console.log(`${passed} passed, 0 failed`);
