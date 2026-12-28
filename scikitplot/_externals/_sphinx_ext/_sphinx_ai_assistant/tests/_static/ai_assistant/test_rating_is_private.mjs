// A rating stays in the browser until the reader presses "Send". Until 2026-12
// one press on a thumb sent question, answer and attached files, with a consent
// that nobody had given. A rating that did not go is offered until it has gone.
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, ok) { if (ok) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name); fail++; } }
function take(name) { const from = js.indexOf('    function ' + name + '('); return js.slice(from, js.indexOf('\n    }\n', from) + 7); }

class Node { constructor(tag) { this.tag = tag; this.kids = []; this.on = {}; } appendChild(n) { this.kids.push(n); } addEventListener(n, f) { this.on[n] = f; } }
const asked = [], questions = [], methods = [];
const settled = () => new Promise((done) => setTimeout(done));
const context = vm.createContext({
  document: { createElement: (tag) => new Node(tag) }, Date, Object, JSON,
  _FEEDBACK_REVIEW_SCHEMA_VERSION: 1, _FEEDBACK_REVIEW_CONSENT_VERSION: '2.0.0', _FEEDBACK_TRAINING_CONSENT_VERSION: '1.0.0',
  _FEEDBACK_LINEAGE_MAX_IDS: 9, _CONTRIBUTION_NOTE_MAX_CHARS: 99, _CONTRIBUTION_MAX_MESSAGE_CHARS: 9999,
  _feedbackReviewContentOptions: {}, _applyFeedbackReviewContentOptions: (p) => p, _sanitizePage: (p) => p,
  _feedbackReviewModelAttribution: (m) => m, _contributionQaAtIndex: () => ({ query: 'why?|SECRET FILE', answer: 'because', model: { provider: 'p', model: 'm' }, ts: 5 }),
  _splitQuestionWithAttachments: (q) => ({ question: q.split('|')[0] }),
  _resolveFeedbackReviewEndpoint: () => context.endpoint, _getActiveFeedbackReview: () => context.active,
  _newOperationEnvelope: () => ({ then(f) { f(null); return { catch() {} }; } }), _operationHeaders: () => ({}),
  // The service answers when the test calls `answered`.
  _remotePost: (url, token, payload, how) => { asked.push(payload); methods.push(how.method || 'POST'); context.request = how; },
  _saveFeedbackState: () => { context.saved += 1; }, saved: 0, _rememberActiveFeedbackReview: () => null, _forgetActiveFeedbackReview() {}, _readActiveFeedbackReviews: () => ({}), _writeActiveFeedbackReviews() {},
  _dispatchAssistantEvent() {}, CustomEvent: class {},
  _refreshFeedbackThanksIfVisible: () => { context.drawn += 1; }, showNotification() {}, showProblem: (text) => { context.problems.push(text); }, drawn: 0, problems: [], Set,
  _getConversationId: () => context.chat, chat: 'one',
  // The reader's answer to the question about private data; it is asked with what is typed.
  _privacyPreflightReview: async (value, options) => { questions.push([value, options]); return context.answer(value); },
  answer: (value) => ({ action: 'continue', value }),
});
vm.runInContext("var _feedbackReviewEnabled = false, _feedbackReviewGrantedAt = null, _feedbackStore = { 0: { feedbackId: 'first', ratingValue: -1, ts: 5, message: '', sent: false } }, endpoint = 'https://proxy/review', active = null, _ratingsOnTheirWay = new Set();\n" +
  ['_queueFeedbackReview', '_appendFeedbackSendOffer', '_feedbackReviewPayload', '_feedbackReviewPayloadIssue', '_feedbackReviewFingerprint', '_feedbackReviewRequest', '_sendFeedbackReview', '_noteFeedbackReviewEnded', '_reviewEnd', '_inAWhile', '_refusalText'].map(take).join('\n'), context);
const offer = (cfg = {}) => { const box = new Node('div'); context._appendFeedbackSendOffer(box, 0, '', '', cfg); return box.kids[0]; };
const detail = { answerIndex: 0, feedbackId: 'first', ratingValue: -1, ts: 5, message: '', sent: false };
const said = () => (offer() ? offer().kids.map((kid) => kid.textContent).join('|') : 'nothing');
const answered = async (how, value = {}) => { context.request[how](value); await settled(); };

context._queueFeedbackReview(detail, 0, '', '', {});
t('saving a rating sends nothing', asked.length === 0);
let shown = offer();
t('it offers to send, and says that it becomes public', shown && /public/.test(shown.kids[0].textContent) && /Send to/.test(shown.kids[1].textContent) && asked.length === 0);
const before = Date.now(); shown.kids[1].on.click(); await settled();
t('one press sends that one', asked.length === 1 && asked[0].ratingValue === -1 && asked[0].answer === 'because');
t('the time of consent is the time of the press', asked[0].consentAt >= before);
t('the button cannot be pressed twice', shown.kids[1].disabled === true);
t('attached files are left out', asked[0].query === 'why?');
t('nothing is offered while it is on its way', !offer());
await answered('onSuccess');
t('what was sent is noted with the rating, and kept', context._feedbackStore[0].sent === true && context.saved === 1);
t('it says so and is not offered again, also without a receipt of the service', said() === 'Sent to the maintainers.');
t('the next rating is private again', (context._queueFeedbackReview(detail, 0, '', '', {}), await settled(), asked.length === 1));

context.active = { fingerprint: context._feedbackReviewFingerprint(context._feedbackReviewPayload(detail)) };
context._feedbackStore[0] = { ...detail };
t('a rating that is in an open review is not offered', !offer());
context._feedbackStore[0] = { ...detail, feedbackId: 'second', ratingValue: 1 };
t('a changed rating is offered as a change', /^You changed this rating\..*\|Send the change$/.test(said()));
context.active = { fingerprint: 'sent with another setting' }; context._feedbackStore[0] = { ...detail, sent: true };
t('... and one that was sent, when only what goes along was changed, is not called changed', /^You changed what goes along with a rating\..*\|Send the change$/.test(said()));
context.active = null; context._feedbackStore[0] = { ...detail, sent: undefined };
t('a rating of an older version, which does not know it, is offered', /Send to/.test(said()));
context._feedbackReviewEnabled = true;
t('... but not with the switch for all ratings, which has sent it', said() === 'nothing');
context._feedbackReviewEnabled = false; context._feedbackStore[0] = { ...detail };
t('a site can leave the offer out', !offer({ panelFeedbackReviewDefault: false }));
context.endpoint = '';
t('without a review service there is no offer', !offer());
context.endpoint = 'https://proxy/review'; context._feedbackReviewEnabled = true; context._feedbackReviewGrantedAt = 77;
context._queueFeedbackReview(detail, 0, '', '', {}); await settled();
t('the switch for all ratings still works', asked.length === 2 && asked[1].consentAt === 77);

// Sending makes public what was typed, so the reader is asked first, also with the switch on.
const one = (id, more = {}) => (context._feedbackStore[0] = { ...detail, feedbackId: id, message: 'mail jane@x.net', ...more });
const press = async (rating) => {
  asked.length = methods.length = questions.length = context.drawn = context.problems.length = 0;
  context._queueFeedbackReview({ ...rating, answerIndex: 0 }, 0, '', '', {}); await settled();
};
await press(one('a'));
t('the question is about the three texts and nothing else', JSON.stringify(questions[0][0]) === JSON.stringify({ query: 'why?', answer: 'because', message: 'mail jane@x.net' }));
t('it says that everybody can read it', /everybody can read/.test(questions[0][1].destination));
t('with the switch on, too, nothing is offered on the way', !offer());
await answered('onError', { status: 503 });
t('a rating that did not arrive is offered again, and that is said', !!offer() && context.drawn === 1 && /^The service did not confirm your rating\. It is saved in this browser, and you can send it later\.$/.test(context.problems[0]));
await press(one('a1')); await answered('onError', { status: 422, reason: 'This text (message) looks like it holds a GitHub token. Remove it and send again.', retryAfter: 0 });
t('a refusal says why, and where the rating is', !!offer() && context.problems[0] === 'Your rating was not sent: This text (message) looks like it holds a GitHub token. Remove it and send again. It is saved in this browser.');
await press(one('a1')); await answered('onError', { status: 429, reason: 'Rate limit exceeded for feedback reviews.', retryAfter: 3600 });
t('and when to try again', /reviews\. Try again in an hour\. It is saved/.test(context.problems[0]));
await press(one('a1')); await answered('onError', { status: 503, reason: 'Feedback was accepted into review lifecycle but its repository review could not be opened. Retry the same action.' });
t('one that the service has and could not finish is not called "not sent"', /^Sending your rating is not finished: Feedback was accepted/.test(context.problems[0]));
await press(one('a2')); await answered('onError', { status: 409, reason: 'Feedback review is no longer open for updates.' });
t('a closed review is told as such', !!offer() && /closed.*as a new one/.test(context.problems[0]));
context.answer = (value) => ({ action: 'cancel', value });
await press(one('b'));
t('"Do not send" sends nothing', asked.length === 0 && !context._feedbackStore[0].sent);
t('it can be sent later, also with the switch on', !!offer() && context.drawn === 1);
context.answer = (value) => ({ action: 'redact', value: { ...value, message: 'mail [redacted]' } });
await press(context._feedbackStore[0]);
t('"Redact" sends the text without it', asked.length === 1 && asked[0].message === 'mail [redacted]' && asked[0].ratingValue === -1);
await answered('onSuccess');
t('what has arrived is not offered any more', said() === 'Sent to the maintainers.' && context._feedbackStore[0].sent === true);
context.active = { receiptId: 'r', deleteToken: 't', fingerprint: 'old' };
await press(one('c'));
t('a change is asked about too, and changes the same review', questions.length === 1 && methods[0] === 'PUT' && asked[0].message === 'mail [redacted]');
context.active = null; one('d'); context._feedbackStore[0] = { ...detail, feedbackId: 'newer' }; context.saved = 0;
await answered('onSuccess');
t('an answer about an older rating says nothing about the newer one', !context._feedbackStore[0].sent && context.saved === 0 && !!offer());
context.answer = (value) => { context.chat = 'two'; return { action: 'continue', value }; };
await press(one('e'));
t('a chat that was left while the question was open sends nothing', asked.length === 0);
t('the chat that is open now is not touched', context.drawn === 0 && !!offer());
context.answer = () => { throw new Error('broken'); };
await press(one('f'));
t('a question that cannot be asked sends nothing, and says so', asked.length === 0 && context.problems.length === 1);
t('the rating can still be sent', context.drawn === 1 && !!offer());

// The box grows when a button comes. The list goes from 100 to 500.
const scrolled = (top, bottom) => {
  const how = [], box = { getAttribute: () => 'thanks', getBoundingClientRect: () => ({ top, bottom }), scrollIntoView: (x) => how.push(x.block) };
  const c = vm.createContext({ document: { querySelector: () => box, getElementById: () => ({ getBoundingClientRect: () => ({ top: 100, bottom: 500 }) }) }, _showFeedbackThanks: () => how.push('drawn'), _cfg: () => ({}) });
  vm.runInContext(take('_refreshFeedbackThanksIfVisible') + '_refreshFeedbackThanksIfVisible(0, "", "");', c);
  return how.join();
};
t('whoever sees the box sees its new button too', scrolled(400, 500) === 'drawn,nearest' && scrolled(100, 200) === 'drawn,nearest');
t('whoever reads something else is left alone', scrolled(480, 520) === 'drawn' && scrolled(-300, -200) === 'drawn' && scrolled(90, 200) === 'drawn');

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
