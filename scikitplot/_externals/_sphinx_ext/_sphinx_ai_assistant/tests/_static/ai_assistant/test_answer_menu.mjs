// "More" below an answer. Until 2026-12 each answer held the whole menu with the
// list of all models, also while it was closed.
import fs from 'node:fs';
import { shipped } from './_shipped.mjs';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function is(name, got, want) { if (JSON.stringify(got) === JSON.stringify(want)) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name + '\n  got  ' + JSON.stringify(got) + '\n  want ' + JSON.stringify(want)); fail++; } }

/** As much of an element as these functions use. */
class El {
  constructor(tag) { this.tag = tag; this.kids = []; this.at = {}; this.on = {}; this.className = ''; this.own = ''; this.hidden = false; this.style = {}; this.classList = { add: (c) => { this.className += ' ' + c; } }; }
  get firstChild() { return this.kids[0] || null; } get lastChild() { return this.kids[this.kids.length - 1] || null; }
  get textContent() { return this.own + this.kids.map((k) => k.textContent).join(''); } set textContent(v) { this.own = v; this.kids = []; }
  set innerHTML(v) { this.kids = []; }
  appendChild(k) { if (k.up) k.up.kids = k.up.kids.filter((x) => x !== k); k.up = this; this.kids.push(k); return k; } append(...all) { all.forEach((k) => this.appendChild(k)); }
  insertBefore(k) { k.up = this; this.kids.unshift(k); return k; } insertAdjacentHTML() {}
  remove() { this.up.kids = this.up.kids.filter((k) => k !== this); this.up = null; this.gone = true; if (this.onGone) this.onGone(); }
  setAttribute(k, v) { this.at[k] = v; } getAttribute(k) { return this.at[k] ?? null; }
  addEventListener(k, f) { this.on[k] = f; } contains(x) { for (let e = x; e; e = e.up) if (e === this) return true; return false; }
  all() { return this.kids.flatMap((k) => [k, ...k.all()]); }
  querySelector(what) { const [, k, v] = /\[([\w-]+)="([^"]*)"\]/.exec(what); return this.all().find((e) => e.at[k] === v) || null; }
}
const said = [], marks = new Set(), heard = {};
const state = { active: 'b', models: ['a', 'b', 'c', 'd', 'e', 'f', 'g'], store: true };
const c = shipped(js, ['_bindAnswerMenuDismiss', '_answerMenuEntry', '_answerMenuModel', '_addModelChoice', '_addBookmark', '_buildBubbleMore'], {
  document: { createElement: (tag) => new El(tag), addEventListener: (k, f) => { (heard[k] ||= []).push(f); } }, window: { speechSynthesis: {} },
  _openAnswerMenu: null, _answerMenuDismissBound: false, ICONS: new Proxy({}, { get: () => '' }), _cfg: () => ({}),
  _quickModelMenu: () => ({ models: state.models.map((id) => ({ id, label: id.toUpperCase(), model: 'wire/' + id })), active: state.active, total: state.models.length }),
  _findModel: (all, id) => all.find((m) => m.id === id), _modelHint: (m) => (m.id === 'a' ? '' : 'Lab'), _providerColor: () => '',
  _selectQuickModel: (id) => { state.active = id; said.push('model ' + id); }, _giveKeyboard: ([el]) => said.push('keyboard ' + (el.getAttribute('aria-label') || el.textContent)),
  _positionBubbleMoreMenuWithinPanelBody: (m) => said.push('placed ' + m.getAttribute('data-open')), _schedulePinnedFeedbackPopupPosition() {}, _ensureFeedbackPopupBoundaryObservers() {},
  _dispatchAssistantEvent: (e) => said.push(e.name + ' ' + e.detail.opener.getAttribute('aria-label')), CustomEvent: class { constructor(name, { detail }) { this.name = name; this.detail = detail; } },
  _panelTTSToggle: (b, text) => { said.push('speaks ' + text); b.setAttribute('data-speech', 'true'); }, _questionWithoutFiles: (asked) => 'typed:' + asked.text, _shareAnswer: (text, q, _b, _btn, n) => said.push(['shares', text, q, n].join(' ')),
  _answerBookmarkId: (a, q) => a + q, _isAnswerBookmarked: (id) => marks.has(id), _setAnswerBookmarked: (id, on) => { if (state.store) { if (on) marks.add(id); else marks.delete(id); } return state.store; }, showNotification: (m) => said.push(m), showProblem: (m) => said.push(m),
});
const make = (n) => c._buildBubbleMore({ text: 'A' + n, asked: { text: 'Q' + n }, bubble: {}, answerIndex: n });
const press = (el) => { el.on.click({}); return said.splice(0); };
const menu = (more) => more.kids[1] || null, entries = (more) => menu(more).kids.filter((k) => k.at.role === 'menuitem').map((k) => k.textContent);
const entry = (more, text) => menu(more).all().find((k) => k.tag === 'button' && k.textContent.includes(text));

// ── There only while it is open ─────────────────────────────────────────────

const first = make(1), second = make(2);
is('closed: one button and nothing else', [first.all().filter((k) => k.tag === 'button').length, first.kids.length], [1, 1]);
is('open: placed when it is in the page', [press(first.kids[0]), first.kids[0].at['aria-expanded']], [['placed true'], 'true']);
is('what is in it; to ask again is at the question', entries(first), ['Change model', 'Listen', 'Share', 'Bookmark answer']);
press(second.kids[0]);
is('one at a time', [menu(first), first.kids[0].at['aria-expanded'], !!menu(second)], [null, 'false', true]);
press(second.kids[0]);
is('the same button closes it', menu(second), null);
press(first.kids[0]); heard.pointerdown[0]({ target: menu(first).kids[0] });
is('a press inside leaves it', !!menu(first), true);
heard.pointerdown[0]({ target: new El('p') });
is('a press elsewhere closes it', menu(first), null);
heard.pointerdown[0]({ target: new El('p') });
is('one listener for all answers', heard.pointerdown.length, 1);
press(first.kids[0]); first.on.focusout({ relatedTarget: null });
is('a browser that does not say where the keyboard goes', !!menu(first), true);
first.on.focusout({ relatedTarget: new El('a') });
is('going on by Tab closes it', menu(first), null);
press(first.kids[0]); menu(first).onGone = () => first.on.focusout({ relatedTarget: new El('a') }); press(first.kids[0]);
is('taking it away does not close it twice', menu(first), null);

// ── The models ──────────────────────────────────────────────────────────────

press(first.kids[0]);
const list = menu(first).kids[1], models = () => list.kids.filter((k) => k.at['data-model-id']);
is('folded', [list.hidden, menu(first).kids[0].at['aria-expanded']], [true, 'false']);
is('it unfolds, is placed again, and the keyboard goes to the model that is used', [press(entry(first, 'Change model')), list.hidden], [['placed true', 'keyboard BLab \u00b7 wire/b'], false]);
is('the used one first, none twice, none left out', models().map((k) => k.at['data-model-id']), ['b', 'a', 'c', 'd', 'e', 'f', 'g']);
is('marked', models().map((k) => k.at['aria-checked']), ['true', 'false', 'false', 'false', 'false', 'false', 'false']);
is('who answers and its name, without a gap', models().slice(0, 2).map((k) => k.kids[1].kids[1].textContent), ['Lab \u00b7 wire/b', 'wire/a']);
is('the way to all says how many', list.lastChild.textContent, 'View all 7 models\u2026Search, edit, or add models');
is('a choice closes the menu, and the keyboard is at its button', [press(models()[2]), menu(first)], [['model c', 'keyboard More actions'], null]);
press(second.kids[0]);
is('another answer knows the choice', menu(second).kids[1].kids[1].at['data-model-id'], 'c');
is('the settings of models, and back to this button', [press(menu(second).kids[1].lastChild), menu(second)], [['ai-assistant-open-model-configuration More actions'], null]);
state.models = ['b']; press(first.kids[0]);
is('a few models', menu(first).kids[1].lastChild.kids[0].kids[0].textContent, 'Model configuration\u2026'); press(first.kids[0]);
state.models = []; press(first.kids[0]);
is('no models: no such entry', entries(first), ['Listen', 'Share', 'Bookmark answer']);

// ── Listen, share, bookmark ─────────────────────────────────────────────────

is('listen', press(entry(first, 'Listen')), ['speaks A1']);
press(first.kids[0]); press(first.kids[0]);
is('it still says that it speaks after the menu was closed', entry(first, 'Listen').at['data-speech'], 'true');
is('share gives the question as the panel shows it, not all that the AI got', press(entry(first, 'Share')), ['shares A1 typed:Q1 1']);
const alone = c._buildBubbleMore({ text: 'A9', asked: null, bubble: {}, answerIndex: 9 });
press(alone.kids[0]);
is('an answer without its question can be shared too', press(entry(alone, 'Share')), ['shares A9  9']);
press(alone.kids[0]); press(first.kids[0]);
press(entry(first, 'Bookmark')); press(first.kids[0]); press(first.kids[0]);
is('a bookmark is known when the menu is opened again', entries(first)[2], 'Remove bookmark');
press(entry(first, 'Remove'));
is('and can be taken back', [entries(first)[2], marks.size], ['Bookmark answer', 0]);
state.store = false;
is('a browser that does not keep it says so', [press(entry(first, 'Bookmark')), entries(first)[2]], [['Bookmark could not be saved in this browser.'], 'Bookmark answer']);

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
