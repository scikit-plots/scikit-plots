// The text of an attached file never goes into a contribution, in any scope, and
// the sheet says so. Until 2026-12 it became public, also with "Minimal".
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
});
vm.runInContext('var _transcript = [], _feedbackStore = {};\n' + split + ['_questionWithoutFiles', '_hadAttachments', '_contributionHadAttachments',
  '_contributionQaAtIndex', '_contributionQaRecord', '_buildRatedContributionRecords', '_buildWholeConversationContributionRecord',
  '_buildDatasetContributionPayload'].map(take).join('\n'), ctx);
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
t('nothing is said about an answer without a file', ctx._contributionHadAttachments('qa', 2) === false);
t('nor about rated ones without a file', ctx._contributionHadAttachments('rated', null) === false);
ctx._feedbackStore = { 1: { ratingValue: 1 } };
t('it is said about rated ones with a file', ctx._contributionHadAttachments('rated', null) === true);
t('it is said about the whole conversation', ctx._contributionHadAttachments('conversation', null) === true);
ctx._transcript = [{ role: 'user', text: 'see', resources: { items: [{ kind: 'image' }] } }, { role: 'assistant', text: 'a' }];
t('a picture is an attachment too', ctx._contributionHadAttachments('conversation', null) === true);
ctx._transcript[0].resources.items[0].kind = 'page';
t('a page of the site is none', ctx._contributionHadAttachments('conversation', null) === false);
ctx._transcript = [];
t('an empty conversation has nothing to send', made('conversation') === 'null' && ctx._contributionHadAttachments('conversation', null) === false);

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
