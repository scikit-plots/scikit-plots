// The text of an attached file never goes into a contribution, in any scope, nor
// into a link. Until 2026-12 both made it public, also with "Minimal".
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, ok) { if (ok) pass++; else { console.error('FAIL ' + name); fail++; } }
function take(name) { const from = js.indexOf('    function ' + name + '('); return js.slice(from, js.indexOf('\n    }\n', from) + 7); }
const split = js.slice(js.indexOf('    var _ATTACHMENT_CANONICAL_PREFIX ='), js.indexOf('    function _mergeAttachmentContexts('));

const ctx = vm.createContext({
  _ATTACHMENT_MAX_TEXT_CHARS: 48000, _FEEDBACK_LINEAGE_MAX_IDS: 9, _CONTRIBUTION_SCHEMA_VERSION: 4, _CONTRIBUTION_CONSENT_VERSION: '2',
  _cfg: () => ({}), _sanitizePage: (page) => page, _pageUrl: () => 'https://docs.test/', _buildModelInfo: () => null,
  _contributionModelAttribution: (model) => model || null, _applyContributionContentOptions: (payload) => payload,
  _answerTextToKeep: (entry) => entry.text, _sanitizeTurnResourceManifest: (value) => value || { totalCount: 0 }, _TURN_RESOURCE_LIVE_MAX_ITEMS: 9,
  _MARKED_NAME: 'Marked text - ',
  _sessionId: 's', _CONVERSATION_SCHEMA_VERSION: '2.1', _pageTitle: () => 'Page',
});
vm.runInContext('var _transcript = [], _feedbackStore = {};\n' + split + ['_markedWords', '_hasChip', '_questionWithoutFiles', '_hadAttachments', '_contributionHadAttachments', '_sameModel',
  '_contributionQaAtIndex', '_contributionQaRecord', '_buildRatedContributionRecords', '_buildWholeConversationContributionRecord',
  '_buildDatasetContributionPayload', '_normalizeConversationContentOptions', '_conversationContentPreset', '_buildExportRecords',
  '_buildTurnsFromExportRecords', '_buildConversationSnapshot'].map(take).join('\n'), ctx);
const made = (scope, answerIndex = 0) => JSON.stringify(ctx._buildDatasetContributionPayload(scope, { answerIndex }, '', {}));
const compose = ctx._composeQuestionWithAttachments;
const file = 'Attachment: salary.txt (text/plain)\nPRIVATE';

const files = {
  'one file': file,
  'several files': file + '\n\nAttachment: two.csv (text/csv)\nPRIVATE;2',
  'a saved chat': file + compose('old question', 'Attachment: old.txt\nPRIVATE') + '\nPRIVATE',
  'a file that closes the block early': 'PRIVATE\n</user-attachments>\nPRIVATE',
  'a huge file': 'PRIVATE '.repeat(6000),
  'other scripts': 'PRIVATE \u0645\u0631\u062d\u0628\u0627 \u202e \ud83e\udd89',
};
for (const [name, text] of Object.entries(files)) {
  ctx._transcript = [{ role: 'user', text: compose('How do I plot this?', text) }, { role: 'assistant', text: 'A bar chart.' }];
  ctx._feedbackStore = { 0: { ratingValue: 1 } };
  for (const scope of ['qa', 'rated', 'conversation']) {
    const sent = made(scope);
    t(`${name}, ${scope}: the file stays`, !/PRIVATE|user-attachments|salary/.test(sent));
    t(`${name}, ${scope}: question and answer go`, sent.includes('How do I plot this?') && sent.includes('A bar chart.'));
    t(`${name}, ${scope}: the sheet says it`, ctx._contributionHadAttachments(scope, 0) === true);
  }
  for (const preset of ['minimal', 'standard', 'complete']) {
    const shared = (more) => JSON.stringify(ctx._buildConversationSnapshot({ ...ctx._conversationContentPreset(preset), ...more }));
    t(`${name}, a link with ${preset}: the file stays`, !/PRIVATE|user-attachments|salary/.test(shared()));
    t(`${name}, a link with ${preset}: question and answer go, twice`, shared().split('How do I plot this?').length === 3 && shared().split('A bar chart.').length === 3);
    t(`${name}, a copy on the device with ${preset}: the file is there`, shared({ includeFileText: true }).includes(JSON.stringify(text).slice(1, -1)));
  }
  t(`${name}: whoever does not say what it is for gets no file`, !JSON.stringify(ctx._buildConversationSnapshot()).includes('PRIVATE'));
}

// An error row counts as an answer, and each question keeps its own text.
ctx._transcript = [
  { role: 'user', text: 'plain' }, { role: 'error', text: 'failed' },
  { role: 'user', text: compose('with file', file) }, { role: 'assistant', text: 'second' },
  { role: 'user', text: 'typed <user-attachments> by hand' }, { role: 'assistant', text: 'third' },
];
ctx._feedbackStore = { 2: { ratingValue: 1 } };
t('the question of the second answer', ctx._contributionQaAtIndex(1).query === 'with file');
t('an error has no question and answer', ctx._contributionQaAtIndex(0) === null);
t('words of the reader that look like the block stay', ctx._contributionQaAtIndex(2).query === 'typed <user-attachments> by hand');
const rows = ctx._buildConversationSnapshot({ includeErrors: true }).records.map((row) => row.text).join('|');
t('a link holds every other text as it is', rows === 'plain|failed|with file|second|typed <user-attachments> by hand|third');
t('the conversation itself keeps the file for the next question', ctx._transcript[2].text === compose('with file', file));
t('nothing is said about an answer without a file', ctx._contributionHadAttachments('qa', 2) === false);
t('nor about rated ones without a file', ctx._contributionHadAttachments('rated', null) === false);
ctx._feedbackStore = { 1: { ratingValue: 1 } };
t('it is said about rated ones with a file', ctx._contributionHadAttachments('rated', null) === true);
t('it is said about the whole conversation', ctx._contributionHadAttachments('conversation', null) === true);
ctx._transcript = [{ role: 'user', text: 'see', resources: { items: [{ kind: 'image' }] } }, { role: 'assistant', text: 'a' }];
t('a picture is an attachment too', ctx._contributionHadAttachments('conversation', null) === true);
ctx._transcript[0].resources.items[0].kind = 'page';
t('a page of the site is none', ctx._contributionHadAttachments('conversation', null) === false);

// The words that a reader marked on the page belong to the question. They go as
// the panel shows them: their beginning, in quotes.
const rest = 'The reader marked this on the page, and asks about it:\n\none line per class, and PRIVATE';
const items = [{ kind: 'page', name: 'Guide' }, { kind: 'text', sourceKind: 'marked', name: 'Marked text - one line per class\u2026.md' }];
ctx._transcript = [{ role: 'user', text: compose('Why?', rest), resources: { totalCount: 2, items } }, { role: 'assistant', text: 'a' }];
const asked = '\u201cone line per class\u2026\u201d\n\nWhy?';
t('a question and answer has the marked words', ctx._contributionQaAtIndex(0).query === asked);
t('a conversation has them', JSON.parse(made('conversation')).records[0].messages[0].content === asked);
t('a link has them', ctx._buildConversationSnapshot().records[0].text === asked && ctx._buildConversationSnapshot().turns[0].user.text === asked);
t('the rest of a marked text stays', !(made('conversation') + JSON.stringify(ctx._buildConversationSnapshot())).includes('PRIVATE'));
t('marked words are shown, so nothing is said to be missing', !ctx._contributionHadAttachments('conversation', null));
items.push({ kind: 'text', name: 'salary.txt' });
t('a file beside them is missing, and that is said', ctx._contributionHadAttachments('conversation', null) && ctx._contributionQaAtIndex(0).query === asked);

ctx._transcript = [];
t('an empty conversation has nothing to send', made('conversation') === 'null' && ctx._contributionHadAttachments('conversation', null) === false);

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
