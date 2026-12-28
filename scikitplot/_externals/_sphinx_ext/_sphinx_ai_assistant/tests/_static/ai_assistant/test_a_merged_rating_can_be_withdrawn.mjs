// Who looks how a review stands loses nothing by it. Until 2026-12 "Check review"
// threw the receipt of a merged rating away, and "Withdraw feedback" failed from
// then on. A changed rating did the same to the one before it.
//
// The box below an answer, the card in "Activity", the storage and the requests are
// the shipped ones. The service is small and answers as `/v1/feedback/review` in
// _server.py does. Contributions have their part in test_one_contribution_one_review.
import fs from 'node:fs';
import { shipped } from './_shipped.mjs';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, ok, got) {
  if (ok) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name + (got === undefined ? '' : '\n       ' + JSON.stringify(got))); fail++; }
}
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const settled = async () => { for (let i = 0; i < 10; i++) await new Promise(setImmediate); };

// -- The service ----------------------------------------------------------------
const BASE = 'https://ai.example/v1/feedback/review';
class Service {
  rows = new Map(); requests = []; count = 0;
  /** What becomes of the text of a merged one, for each repository. */
  removal = { main: 'removed-current-view', mirror: 'unknown-path' };
  of(id) { return this.rows.get(id); }
  answer(method, id, token, payload) {
    this.requests.push(method);
    if (method === 'POST') {
      const row = { id: String(++this.count).padStart(32, 'a'), token: 't'.repeat(42) + this.count, state: 'open', payload };
      this.rows.set(row.id, row);
      return [200, { status: 'in_review', receiptId: row.id, deleteToken: row.token, reviewRevision: 1, reviewProvider: 'github', reviewId: String(this.count) }];
    }
    const row = this.of(id);
    if (!row) return [404, 'Feedback review receipt not found.'];
    if (token !== row.token) return [403, 'Invalid feedback review management capability.'];
    const says = { open: 'in_review', merged: 'reviewed', closed: 'rejected' }[row.state] || row.state;
    const told = { status: says, reviewRevision: 1, reviewProvider: 'github', reviewId: String(Number(id.replace(/a/g, ''))), ...(['open', 'merged', 'closed'].includes(row.state) ? { reviewStatus: row.state } : {}) };
    if (method === 'GET') return [200, told];
    if (method === 'PUT') {
      if (row.state !== 'open') return [409, 'Feedback review is no longer open for updates.'];
      row.payload = payload;
      return [200, { ...told, reviewUpdate: 'updated' }];
    }
    if (row.state === 'expired') return [410, 'Feedback review receipt expired.'];
    const merged = row.state === 'merged';
    if (!['withdrawn', 'deleted'].includes(row.state)) row.state = merged ? 'withdrawn' : 'deleted';
    return [merged ? 202 : 200, { ...told, status: 'withdrawn', ...(merged ? { currentViewRemoval: this.removal } : {}) }];
  }
}

// -- The page -------------------------------------------------------------------
class El {
  constructor(tag) { Object.assign(this, { tag, kids: [], on: {}, attrs: {}, className: '', disabled: false }); }
  get textContent() { return this.kids.map((one) => (one instanceof El ? one.textContent : one)).join(''); }
  set textContent(text) { this.kids = text === '' ? [] : [String(text)]; }
  set innerHTML(text) { this.textContent = ''; }
  get classList() { return { add: (one) => { this.className += ' ' + one; }, remove() {} }; }
  setAttribute(name, value) { this.attrs[name] = String(value); }
  getAttribute(name) { return name in this.attrs ? this.attrs[name] : null; }
  appendChild(one) { this.kids.push(one); return one; }
  addEventListener(name, act) { this.on[name] = act; }
  all() { return this.kids.filter((one) => one instanceof El).flatMap((one) => [one, ...one.all()]); }
  querySelector(rule) { return this.all().find((one) => one.tag === rule || one.className.split(/\s+/).includes(rule.slice(1))) || null; }
  contains(one) { return this === one || this.all().includes(one); }
  focus() { El.focused = this; } getBoundingClientRect() { return { top: 0, bottom: 0 }; } scrollIntoView() {}
}

const REAL = ['_feedbackReviewSlot', '_readActiveFeedbackReviews', '_writeActiveFeedbackReviews', '_getActiveFeedbackReview', '_rememberActiveFeedbackReview',
  '_forgetActiveFeedbackReviewSlot', '_forgetActiveFeedbackReview', '_noteFeedbackReviewEnded', '_reviewEnd', '_reviewTrackingTerminal', '_feedbackReviewBadgeText',
  '_feedbackReviewFingerprint', '_feedbackReviewRequest', '_sendFeedbackReview', '_feedbackReviewStatus', '_withdrawFeedbackReview', '_checkRating', '_withdrawRating', '_sayWithdrawn',
  '_showFeedbackThanks', '_appendFeedbackSendOffer', '_queueFeedbackReview', '_refreshFeedbackThanksIfVisible', '_refusalText', '_inAWhile', '_activityCard']
  .filter((name) => js.includes('function ' + name + '('));      // the ones of an older script, to see these tests fail

/** The page with one answer below which a rating stands. *before*: the page that is reloaded. */
function open(service, before = null) {
  const stored = before ? before.stored : {}, box = new El('div');
  const page = { stored, chat: 'chat-1', endpoint: BASE, notes: [], lost: false, keeps: true };
  const given = {
    document: { createElement: (tag) => new El(tag), querySelector: () => box, getElementById: () => box, body: null, get activeElement() { return El.focused; } },
    _ACTIVE_FEEDBACK_REVIEW_KEY: 'reviews', _activeFeedbackReviewMemory: {}, _persistEnabled: () => page.keeps,
    _ssGet: (key) => stored[key] || '', _ssSet: (key, value) => { stored[key] = value; return true; },
    _getConversationId: () => page.chat, _resolveFeedbackReviewEndpoint: () => page.endpoint, _cfg: () => ({}),
    _feedbackStore: before ? before.space._feedbackStore : {}, _saveFeedbackState() {}, _ratingsOnTheirWay: new Set(),
    _feedbackReviewEnabled: false, _feedbackReviewGrantedAt: null,
    _feedbackReviewPayload: (detail) => ({ rating: detail.ratingValue }), _feedbackReviewPayloadIssue: () => '',
    _privacyPreflightReview: async (value) => ({ action: 'continue', value }), _newOperationEnvelope: async () => ({}), _operationHeaders: () => ({}),
    _remotePost: (url, _t, payload, how) => {
      const [status, said] = page.lost ? [0, ''] : service.answer(how.method || 'POST', url.slice(BASE.length + 1), (how.headers || {})['X-Feedback-Review-Token'], payload);
      setImmediate(() => (status >= 200 && status < 300 ? how.onSuccess(said) : how.onError({ status, reason: said, message: said })));
    },
    _clearFeedbackAfterWithdrawal: (index, answer, question) => { delete given._feedbackStore[index]; box.textContent = 'the empty form'; page.formFor = question + ' ' + answer; box.setAttribute('data-feedback-state', 'form'); },
    _rebuildFeedbackFormIn() {}, _dispatchAssistantEvent() {}, CustomEvent: class {},
    showNotification: (text) => page.notes.push(text), showProblem: (text) => page.notes.push('! ' + text),
    // What the sheet gives to a card in "Activity".
    _contributionsOnTheirWay: {}, context: {}, _contributionQaAtIndex: () => ({ query: 'Q', answer: 'A' }), _feedbackWorkspaceButton: (words) => { const one = new El('button'); one.textContent = words; return one; },
    _contributionEnd: () => null, _RATING_WITHOUT_RECEIPT: (/_RATING_WITHOUT_RECEIPT = '(.*)';/.exec(js) || [])[1], activeWorkspaceTab: 'activity', workspaceButtons: { activity: new El('button') },
    _armActivityForget() {}, _refreshActivityWorkspace() { page.drawn = true; }, _setWorkspaceTab(name) { page.tab = name; },
  };
  const space = page.space = shipped(js, REAL, given);
  const press = async (root, words) => { const one = root.all().find((el) => el.tag === 'button' && el.textContent === words); if (!one || one.disabled) return false; El.focused = one; one.on.click(); await settled(); return true; };
  return Object.assign(page, {
    space, box, said: () => box.textContent, press: (words) => press(box, words),
    buttons: () => box.all().filter((el) => el.tag === 'button').map((el) => el.textContent),
    draw() { box.textContent = ''; space._showFeedbackThanks(box, 0, 'A', 'Q', {}); },
    /** Rate the answer. Nothing leaves the browser by that. */
    rate(value) { space._feedbackStore[0] = { feedbackId: 'rating ' + value, ratingValue: value, sent: false }; page.draw(); },
    kept: () => Object.keys(space._readActiveFeedbackReviews()).length,
    cards() { return Object.entries(space._readActiveFeedbackReviews()).map(([slot, item]) => space._activityCard('Feedback', item, slot)); },
    async withdrawIn(text) { const card = page.cards().find((one) => text.test(one.textContent)); return !!card && press(card, 'Withdraw'); },
  });
}
/** One rating that was sent, and what became of its review. */
async function sent(state) {
  const service = new Service(), page = open(service);
  page.rate(1); await page.press('Send to the maintainers');
  const row = [...service.rows.values()][0]; row.state = state; service.requests.length = 0;
  return [service, page, row];
}
const CHECK = '↻ Check review', WITHDRAW = 'Withdraw feedback';

// -- A look takes nothing away --------------------------------------------------
for (const [state, words] of [['open', /^.*IN REVIEW · revision 1 · github #1/], ['merged', /REVIEWED · merged/], ['closed', /NOT ACCEPTED · repository review closed without merge/]]) {
  for (const where of ['the same page', 'a page that was loaded again']) {
    let [service, page, row] = await sent(state);
    await page.press(CHECK); await page.press(CHECK);
    if (where !== 'the same page') { page = open(service, page); page.draw(); }
    t(`${state}, ${where}: it says how the review stands`, words.test(page.said()) && (state === 'open' || !/IN REVIEW/.test(page.said())), page.said());
    t(`${state}, ${where}: the withdrawal is one DELETE, and it works`, await page.press(WITHDRAW) && same(service.requests, ['GET', 'GET', 'DELETE']) && ['withdrawn', 'deleted'].includes(row.state), [service.requests, row.state, page.notes]);
    t(`${state}, ${where}: the rating leaves the page, and so does its receipt`, page.kept() === 0 && !page.space._feedbackStore[0] && /^Feedback withdrawn/.test(page.notes.at(-1)), page.notes);
  }
}
{
  const [service, page] = await sent('merged');
  await page.press(CHECK);
  t('who pressed with the keyboard is still at that button', El.focused?.textContent === CHECK && page.box.contains(El.focused), El.focused?.textContent);
  const look = page.box.all().find((el) => el.textContent === CHECK); El.focused = look; service.requests.length = 0; look.on.click(); look.on.click();
  t('while it asks, the keyboard is not sent on to "Withdraw feedback"', !look.disabled && look.getAttribute('aria-disabled') === 'true'); await settled();
  t('and a second press asks nothing', same(service.requests, ['GET']), service.requests);
  const composer = new El('textarea'); page.box.all().find((el) => el.textContent === CHECK).on.click(); El.focused = composer; await settled();
  t('and who has gone on to write is left there', El.focused === composer);
  page.lost = true; await page.press(CHECK);
  t('without an answer the receipt and both buttons stay', page.kept() === 1 && same(page.buttons(), ['Edit feedback', CHECK, WITHDRAW]) && /^! /.test(page.notes.at(-1)), [page.buttons(), page.notes]);
}

// -- Nothing can be done any more -----------------------------------------------
for (const [state, words] of [['withdrawn', /withdrawn before/], ['deleted', /withdrawn before/], ['expired', /cannot be withdrawn here.*maintainers/]]) {
  const [, page] = await sent(state);
  await page.press(CHECK);
  t(`${state}: the receipt is gone, and no button that fails is left`, page.kept() === 0 && !page.buttons().includes(WITHDRAW) && !page.buttons().includes(CHECK), page.buttons());
  t(`${state}: the page says what that means`, words.test(page.notes.at(-1)), page.notes);
  t(`${state}: what it offers now is true`, state === 'expired' ? /Sent to the maintainers\.$/.test(page.said()) : /Saved in this browser only.*Send to the maintainers$/.test(page.said()), page.said());
  t(`${state}: the keyboard is not lost with the buttons`, El.focused?.textContent === 'Edit feedback' && page.box.contains(El.focused), El.focused?.textContent);
}
{
  const [service, page, row] = await sent('open');
  service.rows.delete(row.id); await page.press(CHECK);
  t('a service that does not know it ends it as well', page.kept() === 0 && !page.buttons().includes(WITHDRAW) && /cannot be withdrawn here/.test(page.notes.at(-1)), [page.buttons(), page.notes]);
}

// -- A changed rating after the merge -------------------------------------------
for (const looked of [true, false]) {
  const how = looked ? 'who has looked' : 'who has not looked', [service, page, first] = await sent('merged');
  if (looked) await page.press(CHECK);
  page.rate(-1);
  if (looked) {
    t(`${how} is told that a change goes into a new review`, /has ended, so this goes into a new one/.test(page.said()) && page.buttons().includes('Send as a new one'), page.said());
  } else {
    await page.press('Send the change');
    t(`${how} is told that the review is closed, and that the earlier one can be withdrawn`, /closed.*as a new one.*still withdraw the earlier one/.test(page.notes.at(-1)) && page.kept() === 1, page.notes);
    t(`${how} is not told that it is in review`, /REVIEW ENDED/.test(page.said()) && !/IN REVIEW/.test(page.said()), page.said());
  }
  await page.press('Send as a new one');
  const second = [...service.rows.values()][1];
  t(`${how}: the new rating has a review of its own, and the old one is as it was`, service.rows.size === 2 && second?.payload.rating === -1 && first.payload.rating === 1 && first.state === 'merged', service.requests);
  t(`${how}: both receipts are kept`, page.kept() === 2 && /IN REVIEW · revision 1 · github #2/.test(page.said()), [page.kept(), page.said()]);
  const later = open(service, page); later.draw();
  t(`${how}: also after a reload`, later.kept() === 2);
  await later.press(WITHDRAW);
  t(`${how}: withdrawing the new one leaves the old one, and says so`, second?.state === 'deleted' && first.state === 'merged' && later.kept() === 1 && /earlier rating.*Activity/.test(later.notes.at(-1)), later.notes);
  t(`${how}: "Activity" withdraws the old one`, await later.withdrawIn(/earlier rating/) && first.state === 'withdrawn' && later.kept() === 0 && later.drawn, [first.state, later.notes]);
}
{
  const [service, page, first] = await sent('merged');
  await page.press(CHECK); page.rate(-1); await page.press('Send as a new one');
  t('"Activity" can also withdraw the old one alone', await page.withdrawIn(/earlier rating/) && first.state === 'withdrawn' && page.kept() === 1 && page.space._feedbackStore[0]?.ratingValue === -1, [first.state, page.kept()]);
  t('and the rating that is shown stays in review', [...service.rows.values()][1]?.state === 'open' && /IN REVIEW/.test(page.said()), page.said());
  t('"Withdraw" of the one that is shown takes it from the page too', await page.withdrawIn(/^Feedback(?! ·)/) && page.kept() === 0 && !page.space._feedbackStore[0], page.kept());
  t('and the empty form knows its question and answer', page.formFor === 'Q A', page.formFor);
}
{
  const [service, page] = await sent('merged');
  await page.press(CHECK); page.rate(-1); page.lost = true; await page.press('Send as a new one');
  t('a new one that did not arrive leaves the old one below the answer', page.kept() === 1 && /REVIEWED · merged/.test(page.said()) && page.buttons().includes(WITHDRAW), page.said());
  page.lost = false; await page.press('Send as a new one');
  t('and it can be sent again', service.rows.size === 2 && page.kept() === 2, service.requests);
}

{
  const service = new Service(), page = open(service);
  page.keeps = false; page.rate(1); await page.press('Send to the maintainers'); const first = [...service.rows.values()][0]; first.state = 'merged';
  await page.press(CHECK); page.rate(-1); await page.press('Send as a new one');
  t('a page that may store nothing keeps both as long as it is open', page.kept() === 2 && !page.stored.reviews && await page.withdrawIn(/earlier rating/) && first.state === 'withdrawn' && page.kept() === 1, [page.kept(), page.stored]);
}

// -- "Activity" -----------------------------------------------------------------
{
  const [service, page, row] = await sent('merged');
  const words = () => page.cards().map((one) => one.all().filter((el) => el.tag === 'button').map((el) => el.textContent));
  t('of this chat: manage, withdraw, forget', same(words(), [['Manage', 'Withdraw', 'Forget']]), words());
  page.endpoint = 'https://other.example/v1/feedback/review';
  t('there is no button for a service that this page does not ask', same(words(), [['Manage', 'Forget']]), words());
  page.endpoint = BASE; page.chat = 'chat-2'; page.space._feedbackStore[0] = { feedbackId: 'of chat 2', ratingValue: 1 };
  t('of another chat: no "Manage", which would only say that it cannot', same(words(), [['Withdraw', 'Forget']]) && /another chat/.test(page.cards()[0].textContent), [words(), page.cards()[0].textContent]);
  t('it withdraws that one, and leaves the rating of this chat', await page.withdrawIn(/another chat/) && row.state === 'withdrawn' && page.kept() === 0 && page.space._feedbackStore[0]?.feedbackId === 'of chat 2' && service.requests.at(-1) === 'DELETE', [row.state, page.notes]);
}
{
  const [service, page] = await sent('open');
  page.endpoint = 'https://other.example/v1/feedback/review'; page.rate(-1);
  page.endpoint = BASE; const first = Object.values(page.space._readActiveFeedbackReviews())[0].receiptId;
  page.space._rememberActiveFeedbackReview({ receiptId: 'b'.repeat(32), deleteToken: 'x'.repeat(43) }, 'https://other.example/v1/feedback/review', 0, '');
  t('a rating for another service does not take the place of the first receipt', Object.values(page.space._readActiveFeedbackReviews()).some((one) => one.receiptId === first) && page.kept() === 2 && service.rows.size === 1);
}

// -- What a withdrawal has done -------------------------------------------------
for (const [removal, words] of [
  [{ main: 'removed-current-view' }, /^Feedback withdrawn\. .*no longer in the current data\. Earlier versions may still have it\./],
  [{ main: 'already-absent', mirror: 'unknown-path' }, /^Feedback withdrawn\. .*no longer in the current data/],
  [{ main: 'degraded' }, /^! Feedback withdrawn, but .*could not take .* out of the data.*maintainers.*github #1/],
  [{ main: 'removed-current-view', mirror: 'degraded' }, /^! Feedback withdrawn, but /],
  [{ main: 'unknown-path' }, /^! Feedback withdrawn, but /], [{}, /^! Feedback withdrawn, but /]]) {
  const [service, page] = await sent('merged');
  service.removal = removal; await page.press(WITHDRAW);
  t(`merged, and the service says ${JSON.stringify(removal)}`, words.test(page.notes.at(-1)), page.notes);
}
{
  const [, page] = await sent('open');
  await page.press(WITHDRAW);
  t('one that was never in the data is not told as taken out of it', page.notes.at(-1) === 'Feedback withdrawn. Local rating controls were reset.', page.notes);
}

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
