// When a service refuses, it says why. Until 2026-12 the page dropped that sentence
// and showed one of its own, which named no reason or a wrong one. In the feedback
// center a refused withdrawal even took the rating away, as if it were done.
import fs from 'node:fs';
import { shipped } from './_shipped.mjs';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function is(name, got, want) {
  if (JSON.stringify(got) === JSON.stringify(want)) { console.log('ok - ' + name); pass++; } else { console.error(`not ok - ${name}\n       ${JSON.stringify(got)}\n  want ${JSON.stringify(want)}`); fail++; }
}
/** Wait until *there* says so. A test that waits for ever is stopped from outside. */
const until = async (there) => { while (!there()) await new Promise(setImmediate); };

// -- What the page keeps of an answer ------------------------------------------
const w = shipped(js, ['_retryAfter', '_inAWhile', '_refusalText', '_remotePost', '_withdrawFeedbackReview', '_feedbackReviewStatus', '_sayWithdrawn', '_withdrawRating'], {
  _log() {}, _safeUrlForLog: () => '', _CONTROL_RESPONSE_MAX_BYTES: 1e6, CustomEvent: class {}, _dispatchAssistantEvent() {},
  _readResponseTextBounded: (r) => r.text(), _fetch: async () => w.answer(),
  _getActiveFeedbackReview: () => w.review, _feedbackReviewSlot: () => 'chat|feedback|0', _readActiveFeedbackReviews: () => ({}), _resolveFeedbackReviewEndpoint: () => 'https://ai.example/v1/feedback/review',
  _forgetActiveFeedbackReview: () => { w.review = null; }, _reviewEnd: () => '', _rememberActiveFeedbackReview() {},
  _clearFeedbackAfterWithdrawal: () => did.push('rating gone'), showProblem: (text) => did.push('! ' + text), showNotification: (text) => did.push(text),
});
const did = [];
const reply = (status, body, headers = {}) => () => new Response(typeof body === 'string' ? body : JSON.stringify(body), { status, headers });
const refused = (answer) => new Promise((onError, no) => {
  w.answer = answer;
  w._remotePost('https://ai.example/v1/x', '', {}, { onError, onSuccess: () => no(new Error('taken for a yes')) });
});
const kept = async (answer) => { const e = await refused(answer); return [e.status, e.reason, e.retryAfter]; };
is('the sentence of the service, and when to try again', await kept(reply(429, { detail: 'Rate limit\n exceeded.' }, { 'Retry-After': '3600' })), [429, 'Rate limit exceeded.', 3600]);
is('a page of the host is no reason', await kept(reply(502, '<h1>Bad gateway</h1>')), [502, '', 0]);
is('nor is a list of what is wrong with a request', await kept(reply(422, { detail: [{ loc: ['body'], msg: 'x' }] })), [422, '', 0]);
is('nor an empty answer', await kept(reply(503, '')), [503, '', 0]);
is('nor no answer', await kept(() => { throw new TypeError('Failed to fetch'); }), [0, '', 0]);
is('nor an answer that cannot be read', await kept(reply(200, 'hello')), [502, '', 0]);
const long = await refused(reply(422, { detail: 'word '.repeat(200) }));
is('a very long reason is cut', [long.reason.length <= 240, long.reason.endsWith('...')], [true, true]);
for (const odd of ['Wed, 21 Oct 2026 07:28:00 GMT', '-5', '1e3', '0', '999999999', 'soon']) {
  is(`"Retry-After: ${odd}" is left out`, (await kept(reply(429, { detail: 'No.' }, { 'Retry-After': odd })))[2], 0);
}

// -- What the reader is told ---------------------------------------------------
const say = (err, after) => w._refusalText(err, 'It was not sent', 'Try later.', after);
is('the reason stands behind what did not happen', say({ reason: 'It holds a key. Remove it.' }), 'It was not sent: It holds a key. Remove it.');
is('with the time, and with what is true now', say({ reason: 'Too many', retryAfter: 3600 }, 'It is kept.'), 'It was not sent: Too many. Try again in an hour. It is kept.');
is('without a reason the page speaks for itself', [say({ status: 502, reason: '' }, 'It is kept.'), say(null), say(undefined)], ['Try later.', 'Try later.', 'Try later.']);
is('a time in words', [1, 60, 61, 900, 2940, 3000, 3600, 5400, 7200, 86400].map((s) => w._inAWhile(s)),
  ['in a minute', 'in a minute', 'in 2 minutes', 'in 15 minutes', 'in 49 minutes', 'in an hour', 'in an hour', 'in 2 hours', 'in 2 hours', 'in 24 hours']);
// Who comes back when the page says so is not refused again.
const named = (text) => (/ (?:a minute|an hour)$/.test(text) ? 1 : Number(text.match(/\d+/)[0])) * (/hour/.test(text) ? 3600 : 60);
is('no time is named too early', Array.from({ length: 99999 }, (_, i) => i + 1).filter((s) => named(w._inAWhile(s)) < s), []);

// -- Taking a rating back, below the answer and in the feedback center -----------
async function withdraw(answer) {
  did.length = 0; w.answer = answer; w.review = { receiptId: 'r', deleteToken: 't' };
  const button = { disabled: false };
  w._withdrawRating(button, 0, 'A', 'Q', () => did.push('drawn'));
  const waits = button.disabled;
  await until(() => did.some((one) => one[0] === '!' || one === 'drawn'));
  return [waits, button.disabled, !!w.review, did.slice()];
}
is('a refused withdrawal keeps the rating and its receipt, says why, and can be pressed again',
  await withdraw(reply(410, { detail: 'Feedback review receipt expired.' })),
  [true, false, true, ['! Your rating was not withdrawn: Feedback review receipt expired.']]);
// The service can fail after it has removed the rating (503), and does not start again while
// that is open (409). See test_a_withdrawal_without_its_last_step_is_not_a_refusal.
for (const [status, detail] of [[503, 'Feedback removal completed but lifecycle confirmation failed.'], [409, 'Feedback review cannot be withdrawn in its current state.']]) {
  is(`${status}: one that may be done is not called "not withdrawn"`, await withdraw(reply(status, { detail })),
    [true, false, true, ['! Withdrawing your rating is not finished: ' + detail]]);
}
for (const [what, answer] of [['no answer', () => { throw new TypeError('Failed to fetch'); }], ['a page of the host', reply(502, '<h1>Bad gateway</h1>')]]) {
  is(`${what}: the page says neither yes nor no`, await withdraw(answer),
    [true, false, true, ['! The service did not confirm that your rating is withdrawn. Try again later.']]);
}
is('only one that is done takes the rating away', await withdraw(reply(200, { status: 'withdrawn' })),
  [true, true, false, ['rating gone', 'Feedback withdrawn. Local rating controls were reset.', 'drawn']]);
w.review = { receiptId: 'r', deleteToken: 't' }; w.answer = reply(503, { detail: 'Not now.' });
let state = null; w._feedbackReviewStatus(0, (res) => { state = res; }); await until(() => state);
is('a look at the review keeps the reason too', [state.error, state.status, state.reason], [true, 503, 'Not now.']);

// Every button goes through that one function, so none can take a refusal for a yes.
is('no button withdraws by itself', js.split('_withdrawFeedbackReview(').length - 1, 2);
is('three buttons do it: below the answer, in the center and in "Activity"', js.split('_withdrawRating(').length - 1, 4);

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
