// A rating stays in the browser until the reader presses "Send". Until 2026-12
// one press on a thumb sent question, answer and attached files, with a consent
// that nobody had given.
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, ok) { if (ok) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name); fail++; } }
function take(name) { const from = js.indexOf('    function ' + name + '('); return js.slice(from, js.indexOf('\n    }\n', from) + 7); }

class Node { constructor(tag) { this.tag = tag; this.kids = []; this.on = {}; } appendChild(n) { this.kids.push(n); } addEventListener(n, f) { this.on[n] = f; } }
const asked = [];
const context = vm.createContext({
  document: { createElement: (tag) => new Node(tag) }, Date, Object, JSON,
  _FEEDBACK_REVIEW_SCHEMA_VERSION: 1, _FEEDBACK_REVIEW_CONSENT_VERSION: '2.0.0', _FEEDBACK_TRAINING_CONSENT_VERSION: '1.0.0',
  _FEEDBACK_LINEAGE_MAX_IDS: 9, _CONTRIBUTION_NOTE_MAX_CHARS: 99, _CONTRIBUTION_MAX_MESSAGE_CHARS: 9999,
  _feedbackReviewContentOptions: {}, _applyFeedbackReviewContentOptions: (p) => p, _sanitizePage: (p) => p,
  _feedbackReviewModelAttribution: (m) => m, _contributionQaAtIndex: () => ({ query: 'why?|SECRET FILE', answer: 'because', model: { provider: 'p', model: 'm' }, ts: 5 }),
  _splitQuestionWithAttachments: (q) => ({ question: q.split('|')[0] }),
  _resolveFeedbackReviewEndpoint: () => context.endpoint, _getActiveFeedbackReview: () => context.active,
  _newOperationEnvelope: () => ({ then(f) { f(null); return { catch() {} }; } }), _operationHeaders: () => ({}),
  _remotePost: (url, token, payload) => asked.push(payload),
  _refreshFeedbackThanksIfVisible() {}, showNotification() {},
});
vm.runInContext("var _feedbackReviewEnabled = false, _feedbackReviewGrantedAt = null, _feedbackStore = { 0: { ratingValue: -1, ts: 5, message: '' } }, endpoint = 'https://proxy/review', active = null;\n" +
  ['_queueFeedbackReview', '_appendFeedbackSendOffer', '_feedbackReviewPayload', '_feedbackReviewPayloadIssue', '_feedbackReviewFingerprint', '_feedbackReviewRequest'].map(take).join('\n'), context);
const offer = (cfg = {}) => { const box = new Node('div'); context._appendFeedbackSendOffer(box, 0, '', '', cfg); return box.kids[0]; };
const detail = { answerIndex: 0, ratingValue: -1, ts: 5, message: '' };

context._queueFeedbackReview(detail, 0, '', '', {});
t('saving a rating sends nothing', asked.length === 0);
let shown = offer();
t('it offers to send, and says that it becomes public', shown && /public/.test(shown.kids[0].textContent) && /Send to/.test(shown.kids[1].textContent) && asked.length === 0);
const before = Date.now(); shown.kids[1].on.click();
t('one press sends that one', asked.length === 1 && asked[0].ratingValue === -1 && asked[0].answer === 'because');
t('the time of consent is the time of the press', asked[0].consentAt >= before);
t('the button cannot be pressed twice', shown.kids[1].disabled === true);
t('attached files are left out', asked[0].query === 'why?');
t('the next rating is private again', (context._queueFeedbackReview(detail, 0, '', '', {}), asked.length === 1));

context.active = { fingerprint: context._feedbackReviewFingerprint(context._feedbackReviewPayload(detail)) };
t('what was sent is not offered again', !offer());
context._feedbackStore[0].ratingValue = 1;
t('a changed rating is offered as a change', /change/.test(offer().kids[1].textContent));
context.active = null;
t('a site can leave the offer out', !offer({ panelFeedbackReviewDefault: false }));
context.endpoint = '';
t('without a review service there is no offer', !offer());
context.endpoint = 'https://proxy/review'; context._feedbackReviewEnabled = true; context._feedbackReviewGrantedAt = 77;
context._queueFeedbackReview(detail, 0, '', '', {});
t('the switch for all ratings still works', asked.length === 2 && asked[1].consentAt === 77);

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
