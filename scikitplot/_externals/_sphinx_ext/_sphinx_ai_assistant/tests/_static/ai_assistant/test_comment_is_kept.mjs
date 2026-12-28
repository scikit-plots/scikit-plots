// A comment that a reader typed below an answer is not lost: not by a thumb, not by "Edit", not by a reload, not by "Withdraw".
import fs from 'node:fs';
import { shipped } from './_shipped.mjs';
const src = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
const t = (name, got, want = true) => { if (JSON.stringify(got) === JSON.stringify(want)) { pass++; console.log('ok   ' + name); } else { fail++; console.log(`  FAIL ${name}\n       got  ${JSON.stringify(got)}\n       want ${JSON.stringify(want)}`); } };

class Node {
  constructor(tag) { this.tag = tag; this.children = []; this.attrs = {}; this.on = {}; this.className = ''; this.value = ''; this.text = ''; this.classList = { add: (c) => { this.className += ' ' + c; } }; }
  setAttribute(k, v) { this.attrs[k] = String(v); } getAttribute(k) { return this.attrs[k] ?? null; }
  appendChild(node) { this.children.push(node); return node; }
  addEventListener(event, fn) { (this.on[event] ||= []).push(fn); }
  fire(event) { (this.on[event] || []).forEach((fn) => fn({})); }
  set innerHTML(html) { if (html === '') this.children = []; } get innerHTML() { return ''; }
  set textContent(text) { this.text = text; } get textContent() { return this.text; }
  all() { return [this, ...this.children.flatMap((node) => node.all())]; }
  querySelectorAll(what) { return this.all().filter((node) => node !== this && (what === 'button' ? node.tag === 'button' : node.className.split(' ').includes(what.slice(1)))); }
  scrollIntoView() {}
}
const THUMB = { up: { value: 1, slug: 'helpful', title: 'Helpful' }, down: { value: -1, slug: 'not_helpful', title: 'Not helpful' } };
const FACES = [{ emoji: 'a', value: 'bad', title: 'Bad' }, { emoji: 'b', value: 'fine', title: 'Fine' }, { emoji: 'c', value: 'great', title: 'Great' }];
let ids = 0;
/** A page with *answers* answers; *tab* is its storage. */
function page(tab = {}, { answers = 2, config = {}, reviewEnabled = true } = {}) {
  const p = { blocks: [], said: [], sent: [], kept: 0, offered: 0 };
  const names = ['_saveRating', '_rateWithThumb', '_noteComment', '_commentOf', '_drawFeedbackBlock', '_rebuildFeedbackFormIn', '_buildFeedbackBlock', '_showFeedbackThanks', '_syncFeedbackRatingControls',
    '_feedbackLineageFromPrior', '_ratingsToKeep', '_saveRatingsInTab', '_saveFeedbackState', '_loadFeedbackState', '_takeRatings', '_saveTyped', '_clearFeedbackAfterWithdrawal'];
  p.run = shipped(src, names, { window: { crypto: { randomUUID: () => 'id-' + ++ids } }, _cfg: () => ({ panelFeedbackOptions: FACES, ...config }), Set,
    document: { createElement: (tag) => new Node(tag), querySelectorAll: () => [], querySelector: (what) => p.blocks[/index="(\d+)"/.exec(what)[1]] || null },
    _feedbackStore: {}, _feedbackGivenSet: new Set(), _unsavedComments: {}, _commentWasTyped: false, _FEEDBACK_LINEAGE_MAX_IDS: 1000, _CONTRIBUTION_NOTE_MAX_CHARS: 2000, _FEEDBACK_STATE_KEY: 'ratings', _FEEDBACK_DEFAULTS: FACES,
    _sessionId: 's', _transcript: [1], _persistEnabled: () => true, _ssGet: (k) => tab[k] ?? null, _ssSet: (k, v) => { tab[k] = v; return true; }, _ssDel: (k) => { delete tab[k]; },
    _redactSecrets: (text) => ({ text, findings: /sk-/.test(text) ? [1] : [] }), _contributionQaAtIndex: (i) => i < answers, _getConversationId: () => 'chat', _keepOpenChat: () => { p.kept++; }, _saveDraft() { p.drafted = true; },
    _deriveDefaultScale: () => [-1, 0, 1], _getFeedbackTier: () => 1, _buildModelInfo: () => null, _sanitizePage: (x) => x, _pageUrl: () => 'p', _dispatchFeedbackIntegrationEvent() {}, _getActiveFeedbackReview: () => null, _feedbackReviewEnabled: reviewEnabled, _dispatchAssistantEvent() {},
    _appendFeedbackSendOffer: () => { p.offered++; }, _queueFeedbackReview: (detail) => p.sent.push([detail.ratingValue, detail.message, detail.editCount]), showProblem: (text) => p.said.push(text) });
  p.run._loadFeedbackState();
  p.draw = () => { for (let i = 0; i < answers; i++) p.blocks[i] = p.run._buildFeedbackBlock(i, 'A' + i, 'Q' + i); };
  p.draw();
  const find = (i, name) => p.blocks[i].querySelectorAll('.ai-assistant-panel-feedback-' + name);
  p.field = (i = 0) => find(i, 'text').map((node) => node.value);
  p.type = (text, i = 0) => { const field = find(i, 'text')[0]; field.value = text; field.fire('input'); };
  p.face = (n, i = 0) => find(i, 'btn')[n].fire('click');
  p.pressed = (i = 0) => find(i, 'btn').findIndex((node) => node.attrs['aria-pressed'] === 'true');
  p.send = (i = 0) => find(i, 'submit')[0].fire('click');
  p.edit = (i = 0) => find(i, 'edit-btn')[0].fire('click');
  p.thumb = (which, i = 0) => p.run._rateWithThumb(THUMB[which], i, 'A' + i, 'Q' + i);
  p.rating = (i = 0) => { const one = p.run._feedbackStore[i]; return one ? [one.ratingValue, one.message, one.ratingMode] : null; };
  p.leave = () => p.run._saveTyped();
  p.withdrawn = () => p.run._clearFeedbackAfterWithdrawal(0, 'A0', 'Q0');    // what every button does after the service said yes
  return p;
}
const WORDS = 'It misses the units.';

let tab = {}, p = page(tab);
for (const which of ['up', 'down']) {
  p = page(); p.type(WORDS); p.thumb(which);
  t(`typed, then a thumb (${which}): the rating is saved, the form stays with the comment and the rating`, [p.rating(), p.field(), p.pressed()], [[THUMB[which].value, '', 'quick'], [WORDS], which === 'up' ? 2 : 0]);
  p.send();
  t(`... and its button saves both, as a change of the first`, [p.rating(), p.field(), p.sent], [[THUMB[which].value, WORDS, 'quick'], [], [[THUMB[which].value, '', 0], [THUMB[which].value, WORDS, 1]]]);
}
p = page(); p.thumb('up');
t('nothing typed: a thumb is enough, as before', [p.rating(), p.field()], [[1, '', 'quick'], []]);
p.thumb('up'); t('the same thumb again changes nothing', p.sent.length, 1);
p.thumb('down'); t('the other one changes the rating', [p.rating(), p.sent.at(-1)], [[-1, '', 'quick'], [-1, '', 1]]);

p = page(); p.type(WORDS); p.face(2); p.send(); p.thumb('down');
t('a saved comment stays with the new rating', [p.rating(), p.field()], [[-1, WORDS, 'quick'], []]);
p.edit(); t('"Edit" shows it, once', [p.field(), p.pressed()], [[WORDS], 0]);
p.type('It misses the units and the axis.'); p.thumb('up');
t('a changed comment stays in the form, the saved one is what it was', [p.field(), p.rating()], [['It misses the units and the axis.'], [1, WORDS, 'quick']]);
p.type(''); p.send(); t('an emptied comment is taken away', p.rating(), [1, '', 'quick']);
p = page(); p.type('x'); p.type(''); p.thumb('up'); t('typed and deleted again: nothing is left to save', [p.field(), p.rating()], [[], [1, '', 'quick']]);
p = page(); p.type(WORDS); p.send(); t('without a rating nothing is saved, and the words stay', [p.said, p.field(), p.rating()], [['Choose a rating before saving feedback.'], [WORDS], null]);
p = page(); p.type(WORDS); p.type('Other', 1); p.thumb('up', 1);
t('each answer has its own', [p.field(0), p.rating(0), p.field(1), p.rating(1)[0]], [[WORDS], null, ['Other'], 1]);
p.run._rebuildFeedbackFormIn(p.blocks[0], 0, 'A0', 'Q0');
t('the feedback center opens the form: one, with the words', p.field(0), [WORDS]);
p = page(); p.type(WORDS); p.face(2); p.send(); p.run._rebuildFeedbackFormIn(p.blocks[0], 0, 'A0', 'Q0');
t('... and of a rated answer with its comment and rating', [p.field(), p.pressed()], [[WORDS], 2]);
p.send(); t('saving that is a change of the earlier one', p.sent.at(-1), [1, WORDS, 1]);

// Whoever only writes does not change the rating. The +1 of a thumb is the best there is; that of a face is one of five.
const wide = { config: { panelFeedbackScale: [-5, 1, 5] } };
const whole = (one) => { const { ratingValue: value, ratingTitle: title, ratingMode: mode, ratingScaleMin: min, ratingScaleMax: max, message } = one.run._feedbackStore[0]; return [value, title, mode, min, max, message]; };
p = page({}, wide); p.thumb('up'); p.edit(); p.type(WORDS); p.send();
t('a comment to a thumb: it stays a thumb', whole(p), [1, 'Helpful', 'quick', -1, 1, WORDS]);
p.edit(); p.face(1); p.send(); t('... until a face is pressed, also the one with the same number', whole(p), [1, 'Fine', 'panel', -5, 5, WORDS]);
p.edit(); p.type('Other'); p.send(); t('a comment to a face: it stays that face', whole(p), [1, 'Fine', 'panel', -5, 5, 'Other']);
tab = {}; p = page(tab, wide); p.type(WORDS); p.thumb('down'); p.leave(); p = page(tab, wide); p.send();
t('... the same on the next page', whole(p), [-1, 'Not helpful', 'quick', -1, 1, WORDS]);
p = page({}, { config: { panelFeedbackScale: [-10, 5, 10] } }); p.thumb('up'); p.edit(); p.type(WORDS); p.send();
t('no face has the number of the thumb: the comment is saved all the same', [p.said, whole(p)], [[], [1, 'Helpful', 'quick', -1, 1, WORDS]]);

// What the feedback center shows is what stands in the form.
p = page(); t('no comment', p.run._commentOf(0), '');
p.type(WORDS); t('a typed one', p.run._commentOf(0), WORDS);
p.face(2); p.send(); t('a saved one', p.run._commentOf(0), WORDS);
p.edit(); p.type(''); t('an emptied one: not the one before', p.run._commentOf(0), '');
t('and none of another answer', p.run._commentOf(1), '');

// "Withdraw feedback" takes the rating back, and never the words.
const sentWith = (text, store = {}) => { const one = page(store); if (text) one.type(text); one.face(2); one.send(); return one; };
tab = {}; p = sentWith(WORDS, tab); p.withdrawn();
t('withdrawn: the comment is in the form, the rating is gone, nothing is sent', [p.field(), p.rating(), p.pressed(), p.sent.length], [[WORDS], null, -1, 1]);
t('... also on the next page', [page(tab).field(), page(tab).rating()], [[WORDS], null]);
p.type(WORDS + ' And the axis.'); p.face(0); p.send();
t('... corrected and sent again: a first rating, with all the words', [p.sent.at(-1), p.field()], [[-1, WORDS + ' And the axis.', 0], []]);
p = sentWith(WORDS); p.edit(); p.type('Changed since.'); p.withdrawn(); t('changed after it was sent: the newer one stays', p.field(), ['Changed since.']);
p = sentWith(WORDS); p.edit(); p.type(''); p.withdrawn(); t('emptied after it was sent: it does not come back', [p.field(), p.run._unsavedComments], [[''], {}]);
p = sentWith(''); p.withdrawn(); t('without a comment: an empty form, and nothing is noted', [p.field(), p.rating(), p.run._unsavedComments], [[''], null, {}]);
p = sentWith(WORDS); p.blocks[0] = null; p.withdrawn(); p.draw(); t('the answer is not on the page: its form has the words later', p.field(), [WORDS]);
tab = {}; p = sentWith('my key is sk-123', tab); p.withdrawn();
t('one with a key stays on the page and is not kept, as every typed one', [p.field(), page(tab).field(), JSON.stringify(tab).includes('sk-')], [['my key is sk-123'], [''], false]);

// The next page.
tab = {}; p = page(tab); p.type(WORDS); p.leave();
let next = page(tab);
t('typed, then a reload: the words are in the form', [next.field(), next.rating(), next.run._feedbackGivenSet.size], [[WORDS], null, 0]);
next.type(''); next.leave(); t('deleted there, they do not come back', page(tab).field(), ['']);
tab = {}; p = page(tab); p.type(WORDS); p.thumb('up'); next = page(tab);
t('typed, a thumb, then a reload: both', [next.field(), next.rating()], [[WORDS], [1, '', 'quick']]);
next.send(); t('and saved together there', [next.rating(), next.field(), page(tab).rating()], [[1, WORDS, 'quick'], [], [1, WORDS, 'quick']]);
tab = {}; p = page(tab); p.type('my key is sk-123'); p.leave();
t('a comment with a key stays on the page and is not kept', [p.field(), page(tab).field(), JSON.stringify(tab).includes('sk-')], [['my key is sk-123'], [''], false]);
tab = {}; p = page(tab); p.leave(); t('nothing typed: nothing is written, the question is', [Object.keys(tab), p.kept, p.drafted], [[], 0, true]);
tab = {}; p = page(tab); p.type(WORDS); p.leave(); t('a comment to an answer that is gone goes', page(tab, { answers: 0 }).run._unsavedComments, {});
tab = {}; p = page(tab, { answers: 300 });
for (let i = 0; i < 300; i++) { p.type('x'.repeat(2000), i); p.face(2, i); p.send(i); }
next = page(tab, { answers: 300 });
t('300 long comments are all there on the next page', [tab.ratings.length > 500000, next.rating(0)[1].length, next.rating(299)[1].length], [true, 2000, 2000]);
for (const bad of ['{"0":{"unsaved":5}}', '{"0":{"unsaved":{"x":1}}}', '{"-1":{"unsaved":"x"}}', '{"a":{"unsaved":"x"}}', '[]', '{"0":null}', '{"half']) t('damaged: ' + bad, page({ ratings: bad }).field(), ['']);
t('a very long one that somebody put there is cut', page({ ratings: JSON.stringify({ 0: { unsaved: 'x'.repeat(9000) } }) }).field()[0].length, 2000);

// Whether a rating was sent is known on the next page too: only one that was not is offered.
tab = {}; p = page(tab); p.thumb('up'); p.thumb('down', 1); p.run._feedbackStore[1].sent = true; p.leave(); p.run._saveFeedbackState();
next = page(tab); t('a rating keeps whether it was sent, and its page', [0, 1].map((i) => [next.run._feedbackStore[i].sent, next.run._feedbackStore[i].page]), [[false, 'p'], [true, 'p']]);
const older = page({ ratings: tab.ratings.replace('"sent":true', '"sent":"yes"').replace('"sent":false,', '') }).run;
t('damaged, or of an older version: nobody knows', [0, 1].map((i) => String(older._feedbackStore[i].sent)), ['undefined', 'undefined']);
older._saveFeedbackState(); t('... also not on the page after that', /"sent"/.test(JSON.stringify(older._ratingsToKeep())), false);
for (const on of [false, true]) { p = page({}, { reviewEnabled: on }); p.thumb('up'); t(`a saved rating asks for its offer (switch for all: ${on})`, p.offered > 0); }

// One place for one thing.
t('one place saves a rating, one builds the form', [src.split('_feedbackStore[answerIndex] = ').length - 1, src.split("className = 'ai-assistant-panel-feedback-text'").length - 1], [1, 1]);
console.log(`\n${pass} passed, ${fail} failed`); process.exit(fail ? 1 : 0);
