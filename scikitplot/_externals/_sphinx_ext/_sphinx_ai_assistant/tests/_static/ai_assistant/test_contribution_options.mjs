// "Content & privacy" is one policy: the presets, the boxes, what is sent and what
// the sheet says about it agree in every scope. The policy leaves out by default.
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, ok) { if (ok) pass++; else { console.error('FAIL ' + name); fail++; } }
function take(name) { const from = js.indexOf('    function ' + name + '('); return js.slice(from, js.indexOf('\n    }\n', from) + 7); }
const from = js.indexOf('    var _REVIEW_CONTENT = {');
const store = new Map();
function fresh() {
  const ctx = vm.createContext({
    _contributionModelAttribution: (model) => model || null,
    localStorage: { getItem: (key) => store.get(key) ?? null, setItem: (key, value) => store.set(key, value) },
  });
  vm.runInContext("var _feedbackReviewContentPreset = 'standard', _feedbackReviewContentOptions = null, _FEEDBACK_REVIEW_CONTENT_KEY = 'k';\n" +
    js.slice(from, js.indexOf('\n    };\n', from) + 8) + ['_reviewContentPreset', '_applyContributionContentOptions', '_applyFeedbackReviewContentOptions',
      '_contributionContents', '_loadFeedbackReviewContent', '_keepFeedbackReviewContent'].map(take).join('\n'), ctx);
  return ctx;
}
const ctx = fresh();
const model = { id: 'm', provider: 'p', model: 'MODEL' };
const qa = (n) => ({ recordType: 'qa', query: 'Q', answer: 'A', model, ts: 777, ratingValue: 1, ratingLabel: 'yes', feedbackId: 'ID' + n, prevFeedbackIds: [], message: 'COMMENT' });
const payloads = {
  qa: () => ({ page: 'PAGE', model, records: [qa(1)] }),
  // Answers of several models: the envelope names none, each record its own.
  rated: () => ({ page: 'PAGE', model: null, records: [qa(1), qa(2)] }),
  conversation: () => ({ page: 'PAGE', model: null, records: [{ recordType: 'conversation', ts: 777, message: 'NOTE', messages: [
    { role: 'user', content: 'Q', ts: 777 }, { role: 'assistant', content: 'A', ts: 777, model, feedback: { ratingValue: 1, note: 'COMMENT' } }] }] }),
};
// What each option decides: a mark in the data and the words in the sheet.
const marks = {
  includeModel: [/MODEL/, /name of the model/], includeRatings: [/"ratingValue":1/, /ratings/],
  includeNotes: [/COMMENT|NOTE/, /comments|your note/], includeTimestamps: [/777/, /times/], includeSafeSourcePage: [/PAGE/, /address of this page/],
};
const names = Object.keys(marks);
for (const [scope, make] of Object.entries(payloads)) {
  // Every combination of the boxes, the presets among them.
  for (let mask = 0; mask < 2 ** names.length; mask += 1) {
    const options = Object.fromEntries(names.map((name, bit) => [name, !!(mask & (1 << bit))]));
    const input = make(), before = JSON.stringify(input);
    const out = ctx._applyContributionContentOptions(input, options), sent = JSON.stringify(out), said = ctx._contributionContents(out);
    const wrong = names.filter((name) => {
      // A comment belongs to its rating and goes only with it.
      const expected = name === 'includeNotes' && !options.includeRatings ? options.includeNotes && scope === 'conversation' : options[name];
      return marks[name][0].test(sent) !== expected || marks[name][1].test(said) !== expected;
    });
    t(`${scope} ${JSON.stringify(options)}: ${wrong}`, !wrong.length);
    t(`${scope}: the conversation itself is not changed`, JSON.stringify(input) === before);
    t(`${scope}: the same again gives the same`, JSON.stringify(ctx._applyContributionContentOptions(out, options)) === sent);
  }
}
t('Minimal says that nothing else is sent', /Nothing else/.test(ctx._contributionContents(ctx._applyContributionContentOptions(payloads.qa(), ctx._reviewContentPreset('contribution', 'minimal')))));

for (const kind of ['feedback', 'contribution']) {
  const [minimal, standard, complete] = ['minimal', 'standard', 'complete'].map((name) => ctx._reviewContentPreset(kind, name));
  const on = (options) => Object.keys(options).filter((key) => options[key]);
  t(`${kind}: each preset holds the one before`, on(minimal).every((key) => standard[key]) && on(standard).every((key) => complete[key]));
  t(`${kind}: Complete has all, Minimal nothing`, on(complete).length === Object.keys(complete).length && !on(minimal).length);
  t(`${kind}: Standard leaves out the times and the address, and nothing else`, Object.keys(standard).filter((key) => !standard[key]).sort().join() === 'includeSafeSourcePage,includeTimestamps');
  t(`${kind}: no name and a wrong one are Standard`, [undefined, null, 'nonsense'].every((name) => JSON.stringify(ctx._reviewContentPreset(kind, name)) === JSON.stringify(standard)));
}
const rating = () => ({ consentAt: 1, ts: 2, message: 'COMMENT', page: 'PAGE', feedbackId: 'ID', feedbackChainId: 'ID', prevFeedbackId: 'ID', prevFeedbackIds: ['ID'], editCount: 1, query: 'Q', answer: 'A', model, ratingValue: 1 });
t('a rating without options is Standard', JSON.stringify(ctx._applyFeedbackReviewContentOptions(rating())) ===
  JSON.stringify(ctx._applyFeedbackReviewContentOptions(rating(), ctx._reviewContentPreset('feedback', 'standard'))));
const plain = ctx._applyFeedbackReviewContentOptions(rating());
t('Standard of a rating: the comment, no time, no page', plain.message === 'COMMENT' && plain.ts === null && !('consentAt' in plain) && plain.page === '');
// _dataset/deduplicate.py drops the earlier rating only when the later one names it.
t('Standard says which rating it replaces', plain.feedbackId === 'ID' && plain.prevFeedbackIds.length === 1 && plain.editCount === 1);
const least = ctx._applyFeedbackReviewContentOptions(rating(), ctx._reviewContentPreset('feedback', 'minimal'));
t('Minimal of a rating holds only what the service needs', least.feedbackId === null && least.message === '' && !/PAGE|"ID"/.test(JSON.stringify(least)) && least.ratingValue === 1 && least.query === 'Q');

// The choice for ratings is there after a reload, because the switch for them is.
const later = () => { const next = fresh(); next._loadFeedbackReviewContent(); return next; };
t('nothing stored is Standard', later()._feedbackReviewContentPreset === 'standard');
ctx._keepFeedbackReviewContent('minimal', ctx._reviewContentPreset('feedback', 'minimal'));
t('Minimal stays Minimal', later()._feedbackReviewContentPreset === 'minimal' && later()._feedbackReviewContentOptions.includeNotes === false);
ctx._keepFeedbackReviewContent('custom', { includeNotes: false, includeSafeSourcePage: true });
t('own boxes stay, and what is not known is left out', JSON.stringify(later()._feedbackReviewContentOptions) ===
  JSON.stringify({ includeNotes: false, includeTimestamps: false, includeSafeSourcePage: true, includeIdentifiers: false }));
for (const bad of ['{', 'null', '7', '[]', '{"preset":"all"}', '{"preset":"custom","options":{"includeNotes":"yes","includeTimestamps":1,"includeSafeSourcePage":"yes","__proto__":{"includeNotes":true}}}']) {
  store.set('k', bad);
  const { _feedbackReviewContentOptions: options } = later(), usual = ctx._reviewContentPreset('feedback', 'standard');
  t(`a changed storage never sends more than Standard: ${bad}`, Object.keys(usual).every((key) => usual[key] || !options[key]));
}

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
