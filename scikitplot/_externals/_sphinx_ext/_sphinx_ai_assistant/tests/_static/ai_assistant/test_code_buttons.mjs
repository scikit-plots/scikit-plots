// The buttons of a piece of code. Until 2026-12 each piece had a second card
// below the answer, with the same download under another name.
import fs from 'node:fs';
import { shipped } from './_shipped.mjs';

const js = fs.readFileSync(process.argv[2], 'utf8'), css = fs.readFileSync(process.argv[3], 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
let pass = 0, fail = 0;
function is(name, got, want) { if (JSON.stringify(got) === JSON.stringify(want)) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name + '\n  got  ' + JSON.stringify(got) + '\n  want ' + JSON.stringify(want)); fail++; } }

/** As much of an element as these functions use. */
class El {
  constructor(tag) { this.tag = tag; this.kids = []; this.at = {}; this.on = {}; this.className = ''; this.own = ''; }
  get firstChild() { return this.kids[0] || null; }
  get textContent() { return this.own + this.kids.map((k) => k.textContent).join(''); } set textContent(v) { this.own = v; this.kids = []; }
  appendChild(k) { k.parentNode = this; this.kids.push(k); return k; } append(...all) { all.forEach((k) => this.appendChild(k)); }
  remove() { this.parentNode.kids = this.parentNode.kids.filter((k) => k !== this); }
  setAttribute(k, v) { this.at[k] = v; } getAttribute(k) { return this.at[k] ?? null; } hasAttribute(k) { return k in this.at; }
  addEventListener(k, f) { this.on[k] = f; }
  is(what) { const [, tag, cls] = /^(\w*)(?:\.([\w-]+))?$/.exec(what); return (!tag || tag === this.tag) && (!cls || this.className.split(' ').includes(cls)); }
  all() { return this.kids.flatMap((k) => [k, ...k.all()]); }
  querySelectorAll(what) { return this.all().filter((k) => k.is(what)); } querySelector(what) { return this.querySelectorAll(what)[0] || null; }
  closest(what) { for (let e = this; e; e = e.parentNode) if (e.is(what)) return e; return null; }
}
const make = (tag, cls, ...kids) => { const e = new El(tag); e.className = cls || ''; e.append(...kids); return e; };
/** An answer. Each piece: [language, lines, path, open]. */
function answer(pieces, { asked = 'How do I plot?', end = false } = {}) {
  const bubble = make('div', 'ai-assistant-panel-bubble'); bubble._asked = asked;
  if (end) bubble.setAttribute('data-end', 'cut');
  for (const [lang, lines, path, open] of pieces) {
    const code = make('code'); code.own = Array.from({ length: lines }, (_, i) => 'line ' + i).join('\n');
    const pre = make('pre', 'ai-md-pre', code);
    if (lang) pre.setAttribute('data-lang', lang); if (path) pre.setAttribute('data-artifact-path', path); if (open) pre.setAttribute('data-open', 'true');
    bubble.append(make('div', 'ai-md-file-sheet', make('div', 'ai-md-pre-wrap', pre, make('div', 'ai-md-code-toolbar'))));
  }
  return bubble;
}
const saved = [], shown = [], menus = [];
const c = shipped(js, ['_artifactNameSlug', '_artifactNameFromHeading', '_artifactNameFromQuestion', '_artifactContextualFilename', '_unnamedCode', '_codeFile', '_downloadAllCode', '_previewCode', '_codeCard', '_finishCode', '_buildCodeMenu'], {
  document: { createElement: (tag) => new El(tag) }, _CODE_CARD_MIN_LINES: Number(/var _CODE_CARD_MIN_LINES = (\d+);/.exec(js)[1]),
  _splitQuestionWithAttachments: (text) => ({ question: text }), _ARTIFACT_NAME_MAX_CHARS: 48, _ARTIFACT_NAME_RESERVED: /^con$/, _LANG_EXT: { python: 'py', bash: 'sh' }, _transcript: [{ role: 'user', text: 'A later question' }],
  _generatedArtifactSafePath: (p) => (p.includes('..') ? '' : p), _generatedArtifactLedger: {}, _generatedArtifactIsAvailable: () => false, _fileOverflowItems: () => [], _promoteSnippetToFile: () => null, _generatedArtifactContinueEditing() {},
  _syncExplicitCodeArtifacts: () => ['named'], _collapseArtifactPreBlocks() {}, _numberRemainingCodeBlocks() {},
  _attachmentLineCount: (t) => t.split('\n').length, _utf8ByteLength: (t) => t.length, _isoFileStamp: () => 'now', _artifactNameSlugPreservingExtension: (x) => x,
  _buildZipBlob: (all) => all.map((f) => f.name), _downloadBlob: (content, type, name) => saved.push([name, content]), _openAttachmentPreview: (item, from) => shown.push([item.name, item.sheet, from]),
  _buildOverflowMenu: (label, items, cls) => { const b = make('button', cls); b.setAttribute('aria-label', label); menus.push({ button: b, items }); return b; },
  _decorateIconButton: (b, _icon, text) => { b.own = text; return b; }, _buildArtifactSegmentGroup: (name, a, b) => make('span', 'ai-md-artifact-group', a, b),
  ICONS: { termsOfService: '', exportTxt: '', terms: '', gitMark: '', chevronDown: '' }, window: { prompt: () => 'mine.py' },
});
const cards = (a) => a.querySelectorAll('.ai-md-artifact-card').map((x) => x.getAttribute('aria-label'));
const more = (a) => a.querySelectorAll('.ai-md-pre-wrap').map((w) => w.querySelectorAll('.ai-md-code-more-btn').length);

// ── Who gets a card, who a menu ─────────────────────────────────────────────

let a = answer([['bash', 1], ['python', 14], ['python', 15], ['python', 40, 'src/a.py']]);
is('the files that the answer names are told', c._finishCode(a), ['named']);
is('a card: long code without a name', cards(a), ['Preview how-do-i-plot-3.py']);
is('a menu: every piece without a name', more(a), [1, 1, 1, 0]);
c._finishCode(a);
is('drawn twice: the same', [cards(a).length, more(a), a.querySelectorAll('.ai-md-artifact-list').length], [1, [1, 1, 1, 0], 1]);
a = answer([['bash', 1]]); c._finishCode(a);
is('one command: no list at all', a.querySelector('.ai-md-artifact-list'), null);
a = answer([['python', 20], ['python', 20, '', true]], { end: true }); c._finishCode(a);
is('half a piece of an answer that broke off: neither', [cards(a), more(a)], [['Preview how-do-i-plot.py'], [1, 0]]);

// ── One name ────────────────────────────────────────────────────────────────

const names = (b) => b.querySelectorAll('.ai-md-pre-wrap').map((w) => c._codeFile(w).name);
is('numbered only when there are several, without the named ones', [names(answer([['python', 1]])), names(answer([['bash', 1], ['python', 1, 'src/a.py'], ['', 1]]))], [['how-do-i-plot.py'], ['how-do-i-plot-1.sh', 'src/a.py', 'how-do-i-plot-2.txt']]);
is('of the question of this answer, not of the last one', names(answer([['python', 1]], { asked: 'First question' })), ['first-question.py']);
is('while it is written: of the last one', names(answer([['python', 1]], { asked: undefined })), ['how-do-i-plot.py']);
{ const b = answer([['python', 1]]); delete b._asked; is('without a question of its own', names(b), ['a-later-question.py']); }

// ── What the buttons do ─────────────────────────────────────────────────────

menus.length = 0; a = answer([['python', 20], ['bash', 2]]); c._finishCode(a);
a.querySelector('.ai-md-artifact-card').on.click(); a.querySelector('.ai-md-artifact-download-label').on.click();
is('the card shows, and gives the keyboard back to itself', [shown[0][0], shown[0][1], shown[0][2] === a.querySelector('.ai-md-artifact-card')], ['how-do-i-plot-1.py', false, true]);
is('its small part saves', saved.pop()[0], 'how-do-i-plot-1.py');
const items = menus[1].items(), press = (label) => items.find((x) => x.label.startsWith(label)).run();
is('what the card offered is in the menu', items.map((x) => x.label), ['Open in a sheet', 'Save as\u2026', 'Track as file\u2026', 'Continue editing', 'Download all code']);
press('Open'); is('a sheet, and the keyboard goes back to the menu button', [shown[1][0], shown[1][1], shown[1][2] === menus[1].button], ['how-do-i-plot-2.sh', true, true]);
press('Save'); is('save under another name', saved.pop(), ['mine.py', 'line 0\nline 1']);
press('Download all'); is('all pieces, under their names', saved.pop(), ['snippets-now.zip', ['how-do-i-plot-1.py', 'how-do-i-plot-2.sh']]);
menus.length = 0; c._finishCode(answer([['python', 2]]));
is('one piece: nothing to collect', menus[0].items().some((x) => x.label === 'Download all code'), false);

// ── The menu and the buttons on the screen ──────────────────────────────────

const menu = js.slice(js.indexOf('function _buildOverflowMenu('), js.indexOf('function _fileOverflowItems('));
is('the sheet does not cut the menu off, and the keyboard finds it', [menu.includes("(btn.closest('.ai-md-file-sheet') || btn).parentNode.appendChild(menu);"), menu.includes("btn.setAttribute('aria-controls', menu.id);")], [true, true]);
is('the buttons are always visible', /\.ai-md-code-toolbar[^{]*\{[^}]*opacity/.test(css), false);
is('every piece has a line above the code, where the buttons stand', js.includes("'<span class=\"ai-md-code-lang\">' + (lang || 'text') + '</span>'"), true);

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
