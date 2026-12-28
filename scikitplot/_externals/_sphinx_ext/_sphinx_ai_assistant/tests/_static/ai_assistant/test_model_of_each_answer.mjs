// A contributed answer names the model that wrote it, or none. Until the end of 2026 it named the model
// that was chosen at the moment of the contribution, and an answer was filed under the model that
// was chosen when it ended.
import fs from 'node:fs';
import { shipped } from './_shipped.mjs';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, got, want = true) {
  if (JSON.stringify(got) === JSON.stringify(want)) { pass++; console.log('ok   ' + name); }
  else { fail++; console.error(`  FAIL ${name}\n       got  ${JSON.stringify(got)}\n       want ${JSON.stringify(want)}`); }
}

// What the site has configured. A name for people and an address are never a part of a contribution.
const site = (id) => ({ id, provider: 'demo', model: 'demo/' + id, label: 'Private ' + id, endpoint: 'https://internal.test/?token=SECRET' });
const WRITER = site('writer'), SHORT = site('short');
const sent = (model) => model && { id: model.id, provider: model.provider, model: model.model };
const from = js.indexOf('    var _REVIEW_CONTENT = {');
const POLICY = (0, eval)('(' + js.slice(from + 26, js.indexOf('\n    };\n', from) + 6) + ')');

const NAMES = ['_feedbackReviewModelAttribution', '_contributionModelAttribution', '_sameModel', '_reviewContentPreset', '_applyContributionContentOptions',
  '_contributionContents', '_contributionQaAtIndex', '_contributionQaRecord', '_buildRatedContributionRecords', '_buildWholeConversationContributionRecord',
  '_buildDatasetContributionPayload', '_storagePreviewModel', '_contributionSavedJsonStructure', '_recordMessage', '_appendPanelMessage', '_buildModelInfo',
  '_panelApiCall', '_panelLocalStubReply', '_panelStubReply'];
/** A panel in which *chosen* is the model of now. `p.ask` asks a question, `p.answer` is an answer that ends now. */
function panel(chosen = WRITER) {
  const body = { querySelector: () => null }, p = { chosen };
  p.run = shipped(js, NAMES, {
    _REVIEW_CONTENT: POLICY, _CONTRIBUTION_SCHEMA_VERSION: 4, _CONTRIBUTION_CONSENT_VERSION: '2.0.0', _FEEDBACK_LINEAGE_MAX_IDS: 1000, _TRANSCRIPT_MAX_TURNS_DEFAULT: 100,
    _LOCAL_HOSTILE_STUB_REPLY: 'hostile', _transcript: [], _feedbackStore: {}, _versions: new Map(), _cfg: () => ({}), _getActiveModel: () => p.chosen, _readerServer: () => false,
    _questionWithoutFiles: (entry) => (entry ? entry.text : ''), _hadAttachments: () => false, _sanitizePage: (page) => page, _pageUrl: () => 'https://docs.test/page',
    _activityPersistSummary: () => null, _answerEndMark: (end) => end, _saveTranscript() {}, _ensureFirstMessagePrivacyBanner() {}, _keepEnd() {}, _renderBubble() {}, _showEnd() {},
    document: { getElementById: () => body }, _modelEndpoint: () => '', _isBuiltInStubModel: (model) => !!model && model.stub === true, _stubModeName: () => 'hostile', _stubModeArg: () => '',
    _panelTurnEnsureActive() {}, _panelTurnDelay: async () => {}, _activityResponseStarted() {},
  });
  p.answers = () => p.run._transcript.filter((entry) => entry.role === 'assistant');
  p.models = () => p.answers().map((entry) => sent(entry.model));
  p.ask = (text) => { p.run._appendPanelMessage(text, 'user'); return { model: p.chosen }; };
  p.answer = (activity, text) => p.run._appendPanelMessage(text, 'assistant', undefined, { activity });
  p.rate = (index) => { p.run._feedbackStore[index] = { ratingValue: 1, feedbackId: 'f' + index, prevFeedbackIds: [] }; };
  p.payload = (scope, options, answerIndex) => p.run._buildDatasetContributionPayload(scope, { answerIndex }, '', options);
  p.preview = (payload) => p.run._contributionSavedJsonStructure(payload).map((row) => [row.model && row.model.model, row.modelEvidence]);
  return p;
}
/** One answer of each of *models*, all rated. `null` is an answer whose model nobody knows. */
function chat(...models) {
  const p = panel();
  models.forEach((model, index) => { p.chosen = model; p.answer(p.ask('Q' + index), 'A' + index); p.rate(index); });
  return p;
}
const names = (payload) => payload.records.map((record) => record.model && record.model.model);

// -- What is sent ---------------------------------------------------------------
let p = chat(WRITER, SHORT), payload = p.payload('rated');
t('two rated answers of two models: two names', names(payload), ['demo/writer', 'demo/short']);
t('... the envelope, which has room for one, names none', payload.model, null);
t('... the preview shows what is sent', p.preview(payload), [['demo/writer', 'client_reported_per_record'], ['demo/short', 'client_reported_per_record']]);
t('... and the sheet says that names go along', /the name of the model/.test(p.run._contributionContents(payload)));
t('... only the name goes, no address and no label', payload.records[0].model, sent(WRITER));
payload = p.payload('qa', undefined, 0);
t('This Q&A after a switch: the model of the answer, in the record and the envelope', [names(payload), payload.model], [['demo/writer'], sent(WRITER)]);
t('Whole conversation names the model of each answer', p.payload('conversation').records[0].messages.filter((one) => one.role === 'assistant').map((one) => one.model.model), ['demo/writer', 'demo/short']);
t('... and has none in the envelope', p.payload('conversation').model, null);

payload = chat(WRITER, WRITER).payload('rated');
t('one model for all: an older service reads it in the envelope', [names(payload), payload.model], [['demo/writer', 'demo/writer'], sent(WRITER)]);
p = chat(null, WRITER); p.chosen = SHORT; payload = p.payload('rated');
t('an answer without a known model gets no name, also not in the envelope', [names(payload), payload.model], [[null, 'demo/writer'], null]);
t('... and it is sent, with the field that says so', 'model' in payload.records[0]);
t('... the preview says that nothing is known', p.preview(payload)[0], [null, null]);
p = chat(null); p.chosen = SHORT; payload = p.payload('rated');
t('nothing is known at all: nobody is named', [names(payload), payload.model, p.run._contributionContents(payload)], [[null], null, 'The question and the answer. Also ratings.']);
payload = chat({ ...WRITER, model: 'x'.repeat(600) }).payload('rated');
t('a name that is too long is no name', [names(payload), payload.model], [[null], null]);
payload = chat({ ...WRITER, provider: 'one' }, { ...WRITER, provider: 'two' }).payload('rated');
t('the same model at two providers is not the same', payload.model, null);

p = chat(WRITER, SHORT);
for (const scope of ['qa', 'rated', 'conversation']) {
  payload = p.payload(scope, { includeModel: false }, 0);
  t(`"Model and provider" is off, ${scope}: no name leaves the page`, /demo|writer|short/.test(JSON.stringify(payload)), false);
  t(`... and neither the sheet nor the preview shows one (${scope})`, [/name of the model/.test(p.run._contributionContents(payload)), p.preview(payload).flat().some(Boolean)], [false, false]);
}

// -- Where the name of an answer comes from ----------------------------------------
p = panel(WRITER);
let turn = p.ask('Q'); p.chosen = SHORT; p.answer(turn, 'A');
t('the reader switches while the answer is written: it keeps the model that was asked', p.models(), [sent(WRITER)]);

const rest = (model, text, first = WRITER) => {
  const one = panel(first);
  one.answer(one.ask('Q'), 'half');
  one.run._recordMessage('assistant', text, model, undefined, { activity: { model, continues: one.answers()[0] } });
  return [one.answers().length, one.answers()[0].text, ...one.models()];
};
t('the same model writes the rest: it wrote all of it', rest(WRITER, 'half and half'), [1, 'half and half', sent(WRITER)]);
t('another model writes the rest: nobody wrote all of it', rest(SHORT, 'half and half'), [1, 'half and half', null]);
t('the other one wrote nothing new: the first one wrote all of it', rest(SHORT, 'half'), [1, 'half', sent(WRITER)]);
t('a known model behind an unknown one: still not known', rest(SHORT, 'half and half', null), [1, 'half and half', null]);

const nameless = (id) => ({ id, label: 'Private ' + id });
{
  const one = panel(nameless('a'));
  one.answer(one.ask('Q'), 'half');
  one.run._recordMessage('assistant', 'half and half', nameless('b'), undefined, { activity: { continues: one.answers()[0] } });
  t('two models without a full name are not the same one', one.answers()[0].model, null);
}

const STUB = { ...site('stub'), stub: true };
/** The model of an answer from *how*, while the reader chooses another one. */
async function answered(chosen, how) {
  const one = panel(chosen), activity = {};
  one.ask('Q');
  const running = how(one, activity).catch((error) => error);
  one.chosen = SHORT;
  await running;
  return one.models()[0] ?? sent(activity.model) ?? null;
}
t('a question to the service keeps the model that it goes to', await answered(WRITER, (one, activity) => one.run._panelApiCall('Q', {}, null, [], activity)), sent(WRITER));
t('a site with one model in the old setting: that one', await answered(null, (one, activity) => one.run._panelApiCall('Q', { panelApiModel: 'claude-x' }, null, [], activity)), { id: 'claude-x', provider: 'anthropic', model: 'claude-x' });
t('an answer of the browser itself has the name of its test model', await answered(STUB, (one, activity) => one.run._panelLocalStubReply('Q', {}, null, STUB, activity)), sent(STUB));
t('the words "stub mode" are by nobody', await answered(WRITER, (one, activity) => one.run._panelStubReply('Q', activity)), null);

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
