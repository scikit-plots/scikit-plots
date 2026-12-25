// "Ask about this": what a reader marks on the page goes with the next question.
// Until 2026-12 the panel never read it, and opening the panel took the mark away.
import fs from 'node:fs';
import { shipped } from './_shipped.mjs';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function is(name, got, want) { if (JSON.stringify(got) === JSON.stringify(want)) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name + '\n  got  ' + JSON.stringify(got) + '\n  want ' + JSON.stringify(want)); fail++; } }

/** A page with one marked text. `inside`: what the beginning of the mark stands in. */
function page(text, { inside = [], content = true, focus = 'BODY', headings = ['Guide¶', 'Options #'], after = 2, cfg = {}, box = { left: 100, top: 200, bottom: 220, right: 400 }, coarse = false, panel = null, high = 800 } = {}) {
  const added = [], said = [], made = [], timers = [], heard = {};
  const from = { nodeType: 1, closest: (what) => (inside.some((one) => what.split(',').map((x) => x.trim()).includes(one)) ? {} : null) };
  const range = { startContainer: { nodeType: 3, parentElement: from }, getClientRects: () => [box], getBoundingClientRect: () => box };
  const state = { marked: text !== null };
  const element = () => ({
    style: {}, listeners: {}, children: [], hidden: false, offsetWidth: 140, offsetHeight: 32,
    appendChild(x) { this.children.push(x); return x; }, addEventListener(k, f) { this.listeners[k] = f; }, contains(x) { return x === this; },
  });
  const c = shipped(js, ['_markedText', '_takeMarkedText', '_hideMarkedOffer', '_offerMarkedText', '_bindMarkedText', '_hasChip'], {
    _MARKED_NAME: 'Marked text - ', _markedOffer: null, _cfg: () => cfg, Node: { DOCUMENT_POSITION_FOLLOWING: 4, DOCUMENT_POSITION_CONTAINED_BY: 16 },
    window: {
      getSelection: () => ({ rangeCount: state.marked ? 1 : 0, isCollapsed: !state.marked, getRangeAt: () => range, toString: () => text, removeAllRanges: () => { state.marked = false; } }),
      matchMedia: () => ({ matches: coarse }), innerHeight: high, scrollX: 0, scrollY: 1000,
    },
    document: {
      activeElement: { tagName: focus }, documentElement: { clientWidth: 1000 }, createElement: element,
      body: { appendChild: (x) => made.push(x) }, addEventListener: (k, f) => { heard[k] = f; },
    },
    _resolveContentElement: () => ({ contains: () => content, querySelectorAll: () => headings.map((h, i) => ({ textContent: h, compareDocumentPosition: () => (i < after ? 4 : 2) })) }),
    _currentContextPageTitle: () => 'Guide', File: class { constructor(parts, name, how) { this.text = parts.join(''); this.name = name; this.type = how.type; this.size = this.text.length; } },
    _composerAttachments: added, _attachmentSafeName: (x) => x, _tellScreenReader: (x) => said.push(x),
    _queueComposerFiles: ([one]) => added.push({ name: one.file.name, size: one.file.size, text: one.file.text, sourceKind: one.sourceKind }),
    ICONS: { sparkleRight2NovaUpDown: '' }, _hapticFeedback() {}, _openAIPanel: () => c._takeMarkedText(),
    _aiPanelEl: panel && { getBoundingClientRect: () => panel }, _panelState: () => (panel ? 'open' : 'idle'),
    setTimeout: (f) => { timers.push(f); return timers.length; }, clearTimeout: (id) => { if (id) timers[id - 1] = null; },
  });
  return { c, added, said, made, heard, state, tick() { while (timers.length) { const f = timers.shift(); if (f) f(); } }, get offer() { return made[0] && !made[0].hidden ? [parseInt(made[0].style.left, 10), parseInt(made[0].style.top, 10) - 1000] : null; } };
}
const read = (...all) => { const got = page(...all).c._markedText(); return got && got.text; };

// ── What is read ────────────────────────────────────────────────────────────

is('the text, with the place it comes from', read('Set ax to draw.\n'), 'The reader marked this on the page “Guide”, section “Options”, and asks about it:\n\nSet ax to draw.\n');
is('the first section has the name of the page: once', read('One line.', { after: 1 }), 'The reader marked this on the page “Guide”, and asks about it:\n\nOne line.\n');
is('a page without headings', read('One line.', { headings: [] }), 'The reader marked this on the page “Guide”, and asks about it:\n\nOne line.\n');
is('code keeps its lines and its first indent', read('\n    a = 1\n    b = 2\n', { inside: ['pre'], headings: [] }).split('it:\n\n')[1], '```\n    a = 1\n    b = 2\n```\n');
is('code that holds a fence', read('```\nx\n```', { inside: ['pre'], headings: [] }).split('it:\n\n')[1], '````\n```\nx\n```\n````\n');

is('nothing marked', read(null), null);
is('one letter is no question', [read(' a '), read('\n\n')], [null, null]);
is('a menu of the site', read('Home', { content: false }), null);
is('our own controls', read('Copy page', { inside: ['[class*="ai-assistant-"]'] }), null);
is('a text that is being written', [read('draft', { inside: ['[contenteditable]'] }), read('draft', { focus: 'TEXTAREA' }), read('draft', { focus: 'INPUT' })], [null, null, null]);
is('a site that does not want it', read('Some text', { cfg: { panelAskAboutMarked: false } }), null);

const name = (text) => page(text).c._markedText().name;
is('the name is the beginning', [name('plot_roc draws\n one line.'), name('x'.repeat(70))], ['Marked text - plot_roc draws one line.md', 'Marked text - ' + 'x'.repeat(60) + '….md']);
const { _attachmentSafeName, _markedWords } = shipped(js, ['_attachmentSafeName', '_markedWords'], { _MARKED_NAME: 'Marked text - ' });
const shown = (text) => _markedWords({ name: _attachmentSafeName(name(text)) });
is('the words are shown as they were marked, slashes too', [shown('precision/recall, and/or 50 km/h'), shown('\\n in C:\\data')], ['“precision/recall, and/or 50 km/h”', '“\\n in C:\\data”']);

// ── To the question ─────────────────────────────────────────────────────────

let p = page('Some text');
is('it is taken once', [p.c._takeMarkedText(), p.added.length, p.added[0].sourceKind, p.state.marked, p.said.length], [true, 1, 'marked', false, 1]);
is('and not again when nothing is marked', [p.c._takeMarkedText(), p.added.length], [false, 1]);
p.state.marked = true; p.c._takeMarkedText();
is('the same text does not go twice', p.added.length, 1);
is('it is a line, a file is a card', [p.c._hasChip({ kind: 'text', sourceKind: 'marked' }), p.c._hasChip({ kind: 'page' }), p.c._hasChip({ kind: 'text', sourceKind: 'zip' })], [true, true, false]);

// ── The button ──────────────────────────────────────────────────────────────

const at = (how) => { const q = page('Some text', how); q.c._offerMarkedText(); return q.offer; };
is('below the end of the text', at({}), [100, 226]);
is('a finger: below the marks of the system', at({ coarse: true }), [100, 252]);
is('no room below: above', at({ high: 240 }), [100, 162]);
is('never outside the window', [at({ box: { left: 950, top: 200, bottom: 220 } }), at({ box: { left: -50, top: 5000, bottom: 5020 } })], [[852, 226], [8, 760]]);
is('beside the open panel, not below it', at({ box: { left: 580, top: 200, bottom: 220 }, panel: { left: 640, right: 1000, top: 10, bottom: 790 } }), [492, 226]);
is('a panel at the left', at({ panel: { left: 5, right: 365, top: 10, bottom: 790 } }), [373, 226]);
is('a panel that is somewhere else', at({ panel: { left: 5, right: 365, top: 400, bottom: 790 } }), [100, 226]);

p = page('Some text'); p.c._bindMarkedText();
p.heard.pointerdown({ target: {} }); p.heard.selectionchange(); p.tick();
is('not while the mouse is still marking', p.offer, null);
p.heard.pointerup(); p.tick();
is('when it is let go', p.offer !== null, true);
p.heard.pointerdown({ target: p.made[0] });
is('pressing the button does not hide it', p.offer !== null, true);
let kept = 0; for (const kind of ['pointerdown', 'mousedown']) p.made[0].listeners[kind]({ preventDefault: () => kept++ });
is('nor take the mark away', kept, 2);
p.made[0].listeners.click();
is('it opens the panel, which takes the text', [p.added.length, p.offer], [1, null]);
p.state.marked = true; p.heard.selectionchange(); p.tick(); p.heard.keydown({ key: 'Escape' });
is('Escape hides it', p.offer, null);
p.heard.selectionchange(); p.tick(); p.state.marked = false; p.heard.selectionchange(); p.tick();
is('and so does taking the mark away', [p.offer, p.made.length], [null, 1]);
p = page('Some text', { cfg: { panelAskAboutMarked: false } }); p.c._bindMarkedText();
is('switched off, it listens to nothing', Object.keys(p.heard), []);

is('opening the panel takes it, coming back with a page does not', /if \(!again\) _takeMarkedText\(\);/.test(js), true);

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
