// One contribution is one review, whatever happens on the way, and its receipt
// belongs to what was sent. Until 2026-12 a lost answer led to a second review,
// and an answer that came late, a loaded code or another choice led to a review
// whose content was replaced with something else.
//
// The sheet, the storage and the requests are the shipped ones. The service is
// small and has the rules of `/v1/contribute` in _server.py; its own tests hold
// them in test_lifecycle_privacy_closure.py and review_text.py.
import fs from 'node:fs';
import { createHash, webcrypto } from 'node:crypto';
import { shipped } from './_shipped.mjs';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, ok, got) {
  if (ok) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name + (got === undefined ? '' : '\n       ' + JSON.stringify(got))); fail++; }
}
const settled = async () => { for (let i = 0; i < 20; i++) await new Promise(setImmediate); };

// -- The service ----------------------------------------------------------------
const DAY = 86400000, MINUTE = 60000;
class Service {
  /** The receipts it knows, and the repository with its reviews. */
  receipts = new Map(); repository = new Map(); down = false;
  requests = []; next = []; held = [];
  /** What becomes of the requests that come now, one after another; then they are answered. */
  will(...how) { this.next = how; }
  async fetch(url, { method, headers, body, signal }) {
    const how = this.next.shift() || 'answer', run = () => this.answer(method, url.split('/v1/contribute')[1].slice(1), headers, body);
    const stopped = new Promise((_, no) => signal?.addEventListener('abort', () => no(new DOMException('stopped', 'AbortError'))));
    this.requests.push(method);
    if (how === 'offline') throw new TypeError('no connection');
    if (how === 'late') { this.held.push(run); throw new TypeError('given up'); }
    if (typeof how === 'number') return this.reply(how, { detail: 'It says why.' });
    if (how === 'a page of the host') return { ...this.reply(503, ''), body: '<h1>Bad gateway</h1>' };
    if (how === 'slow') {
      // It is still leaving the computer. A request that is stopped now never arrives.
      const gone = () => new Promise((go) => { const act = () => go(run()); this.held.push(act); signal?.addEventListener('abort', () => { this.held = this.held.filter((one) => one !== act); }); });
      return Promise.race([gone(), stopped]);
    }
    const reply = run();
    if (how === 'lost') throw new TypeError('connection reset');
    if (how === 'held') await Promise.race([new Promise((go) => this.held.push(go)), stopped]);
    return reply;
  }
  /** Let the answers go that are held back, or the requests arrive that are still on their way. */
  async letGo() { for (const go of this.held.splice(0)) go(); await settled(); }
  /** The receipts were in its memory only. The reviews are in the repository. */
  restart() { this.receipts.clear(); }
  reply(status, value) { return { ok: status < 300, status, statusText: '', body: JSON.stringify(value) }; }
  says(row, more = {}) {
    const review = this.repository.get(row.id);
    return this.reply(200, { status: row.state, receiptId: row.id, reviewMode: 'provider-pr', reviewProvider: 'test', reviewRevision: row.revision,
      ...(review && row.state === 'quarantined' ? { reviewId: '7', reviewStatus: review.status } : {}), ...more });
  }
  /** Bring the text of *row* into its review, and open that when there is none. */
  publish(row) {
    if (this.down) return 503;
    const review = this.repository.get(row.id);
    if (!review) this.repository.set(row.id, { status: 'open', texts: [row.text] });
    else if (review.status !== 'open') return 409;
    else if (review.texts.at(-1) !== row.text) review.texts.push(row.text);
    row.bound = true;
    return 200;
  }
  answer(method, id, headers, body) {
    const hash = (token) => createHash('sha256').update(token || '').digest('hex');
    if (method === 'POST') {
      const identity = headers['X-AI-Resource-Id'], owner = headers['X-AI-Management-Token-Hash'], known = this.receipts.get(identity);
      if (Date.now() - Number(headers['X-AI-Operation-Created-At']) > DAY) return this.reply(409, { detail: 'too old' });
      if (known && (known.text !== body || known.owner !== owner)) return this.reply(409, { detail: 'used' });
      const row = known || { id: identity, owner, state: 'quarantined', text: body, revision: 1 };
      this.receipts.set(identity, row);
      const how = known && (known.bound || known.state !== 'quarantined') ? 200 : this.publish(row);
      return how === 200 ? this.says(row) : this.reply(how, { detail: 'no review' });
    }
    const row = this.receipts.get(id);
    if (!row) return this.reply(404, { detail: 'not found' });
    if (hash(headers['X-Contribution-Delete-Token']) !== row.owner) return this.reply(403, { detail: 'not yours' });
    if (method === 'GET') return this.says(row, this.down ? { reviewStatus: 'unknown' } : this.repository.has(id) ? {} : { reviewStatus: 'not-open' });
    if (method === 'DELETE') {
      if (row.state === 'expired') return this.reply(410, { detail: 'expired' });
      // A merged one is withdrawn from the training data, and a pending or a declined one is deleted.
      row.state = ['eligible', 'withdrawn'].includes(row.state) ? 'withdrawn' : 'deleted';
      if (this.repository.has(id)) this.repository.get(id).status = 'closed';
      return this.says(row);
    }
    if (row.state !== 'quarantined') return this.reply(409, { detail: 'ended' });
    const same = row.text === body, opens = !this.repository.has(id);
    if (same && !opens) return this.says(row, { reviewUpdate: 'unchanged' });
    if (!same) row.revision += 1;
    row.text = body;
    const how = this.publish(row);
    return how === 200 ? this.says(row, opens ? {} : { reviewUpdate: 'updated' }) : this.reply(how, { detail: 'no review' });
  }
  /** What everybody can read: for each review the texts of its revisions. */
  told() { return [...this.repository.values()].map((one) => one.texts.map((text) => JSON.parse(text).text)); }
  states() { return [...this.repository.values()].map((one) => one.status); }
}

// -- The page -------------------------------------------------------------------
class El {
  constructor(tag) { Object.assign(this, { tag, childNodes: [], on: {}, attrs: {}, dataset: {}, style: {}, className: '', id: '', value: '', checked: false, disabled: false, hidden: false }); }
  get children() { return this.childNodes.filter((one) => one instanceof El); }
  get firstChild() { return this.childNodes[0] || null; }
  get textContent() { return this.childNodes.map((one) => (one instanceof El ? one.textContent : one)).join(''); }
  set textContent(text) { this.childNodes = text === '' ? [] : [String(text)]; }
  set innerHTML(text) { this.textContent = ''; }
  get classList() {
    const all = () => this.className.split(/\s+/).filter(Boolean), put = (names) => { this.className = names.join(' '); };
    return { add: (one) => put([...new Set([...all(), one])]), remove: (one) => put(all().filter((each) => each !== one)), contains: (one) => all().includes(one), toggle() {} };
  }
  setAttribute(name, value) { this.attrs[name] = String(value); if (name === 'id') this.id = String(value); }
  getAttribute(name) { return name in this.attrs ? this.attrs[name] : null; }
  removeAttribute(name) { delete this.attrs[name]; }
  appendChild(one) { this.childNodes.push(one); if (one instanceof El) one.parent = this; return one; }
  append(...some) { this.childNodes.push(...some); }
  addEventListener(name, act) { (this.on[name] ||= []).push(act); }
  dispatch(name) { return Promise.all((this.on[name] || []).map((act) => act({ type: name, target: this, preventDefault() {}, stopPropagation() {} }))); }
  click() { return this.disabled ? Promise.resolve() : this.dispatch('click'); }
  focus() { El.focused = this; } scrollIntoView() {}
  remove() { this.parent.childNodes = this.parent.childNodes.filter((one) => one !== this); }
  contains(one) { return this === one || this.all((each) => each === one).length > 0; }
  all(test) { return this.children.flatMap((one) => [...(test(one) ? [one] : []), ...one.all(test)]); }
  querySelectorAll(rule) { return this.all((one) => (rule[0] === '.' ? one.classList.contains(rule.slice(1)) : one.tag === rule)); }
  querySelector(rule) { return this.querySelectorAll(rule)[0] || null; }
}

/** Real random numbers. The digest is ready at once, so no test waits for another thread. */
const crypto = {
  getRandomValues: (bytes) => webcrypto.getRandomValues(bytes), randomUUID: () => webcrypto.randomUUID(),
  subtle: { digest: async (_name, bytes) => createHash('sha256').update(bytes).digest() },
};

/** The names of the functions of the script that the sheet needs, and that this test is about. */
const REAL = ['_buildDatasetContributionSheet', '_contributionReviewSlot', '_readActiveContributionReviews', '_activeContributionReview',
  '_rememberActiveContributionReview', '_forgetActiveContributionReviewSlot', '_contributionSlotsOf', '_forgetActiveContributionReview',
  '_forgetAllActiveContributionReviews', '_deliverContribution', '_postTrainingContribution', '_putTrainingContribution', '_operationHeaders',
  '_deriveOperationManagement', '_noteContribution', '_contributionWhereabouts', '_stopContribution', '_newOperationEnvelope', '_base64UrlBytes', '_hexBytes', '_remotePost', '_retryAfter', '_inAWhile', '_refusalText', '_reviewEnd', '_reviewTrackingTerminal', '_safeUrlForLog', '_ssGet', '_ssSet']
  .filter((name) => js.includes('function ' + name + '('));      // the ones of an older script, to see these tests fail

/** A page of a site, with a chat of its own. *before*: the page that is reloaded. */
function open(service, before = null) {
  const stored = before ? before.stored : {};
  const given = {
    document: { createElement: (tag) => new El(tag), createTextNode: (text) => String(text), activeElement: null },
    window: { crypto }, TextEncoder, URL, btoa, atob, clearTimeout, ICONS: {},
    // A minute is over when the test says so.
    setTimeout: (act, wait) => { if (wait === MINUTE) page.waits.push(act); }, _CONTRIBUTION_TIMEOUT_MS: MINUTE, _log() {},
    location: { href: 'https://docs.example/guide.html' },
    sessionStorage: { getItem: (key) => (key in stored ? stored[key] : null), setItem: (key, value) => { if (page.full) throw new Error('full'); stored[key] = String(value); } },
    _ACTIVE_CONTRIBUTION_REVIEW_KEY: 'ai-assistant-active-contribution-review-v1', _activeContributionReviewMemory: {},
    _contributionsOnTheirWay: {}, AbortController,
    _CONTRIBUTION_CONSENT_VERSION: '2.0.0', _CONTRIBUTION_NOTE_MAX_CHARS: 99, _CONTRIBUTION_MAX_CLIENT_BYTES: 1e6, _CONTROL_RESPONSE_MAX_BYTES: 1e6,
    _readActiveFeedbackReviews: () => ({}), _forgetAllActiveFeedbackReviews: () => 0, _feedbackStore: {},
    _transcript: before ? before.space._transcript : [], _getConversationId: () => page.chat, _persistEnabled: () => page.keeps,
    _fetch: (url, how) => service.fetch(url, how), _readResponseTextBounded: async (reply) => reply.body,
    _resolveContributionEndpoint: () => page.endpoint,
    showNotification: (text) => { page.notes.push(text); }, showProblem: (text) => { page.notes.push(text); return { remove() { page.notes = page.notes.filter((one) => one !== text); } }; }, _copyAndSay: (text) => { page.copied = text; },
    // What is sent, in short: the choice and the texts in it. How it is built has its own tests.
    _buildDatasetContributionPayload: (scope, context) => {
      const answers = given._transcript.filter((one) => one.role !== 'user').map((one) => one.text);
      const text = scope === 'qa' ? answers[context.answerIndex] : (scope === 'rated' ? 'rated: ' : '') + answers.join(' + ');
      return text ? { text, records: [{ messages: answers }] } : null;
    },
    _privacyPreflightReview: async (value) => { page.asked += 1; await page.question; return { action: page.answer, value }; },
    _validateDatasetContributionPayload: () => '', _datasetContributionPayloadBytes: () => 1, _contributionHadAttachments: () => false,
    _reviewContentPreset: () => ({ includeNotes: true }), _buildReviewContentPrivacyControl: (_kind, _preset, _options, change) => { page.choose = (preset) => change(preset, { includeNotes: preset !== 'minimal' }); return { root: new El('div') }; }, _contributionContents: () => '',
    _contributionSavedJsonStructure: (payload) => [payload], _jsonlPreview: () => '', _formatByteSize: () => '', _utf8ByteLength: () => 1, _createIconBtn: () => new El('button'), _buildSheetHamburgerBtn: () => null,
  };
  const page = { space: null, stored, chat: before ? before.chat : 'chat-1', keeps: true, full: false, choose: null, endpoint: 'https://ai.example/v1/contribute', notes: [], waits: [], asked: 0, answer: 'continue', question: null, copied: '' };
  page.space = shipped(js, REAL, given);
  const sheet = page.sheet = page.space._buildDatasetContributionSheet();
  const one = (name) => sheet.querySelector('.ai-assistant-panel-contribution-' + name);
  const button = (words) => sheet.all((el) => el.tag === 'button' && el.textContent === words)[0];
  Object.assign(page, {
    say(text, ts) { given._transcript.push({ role: 'user', text: 'Q', ts }, { role: 'assistant', text, ts }); },
    /** Open the sheet as the panel does it: from the top, or below an answer. */
    show(detail = { scope: 'conversation' }) { sheet._setContext(detail); sheet.setAttribute('data-open', 'true'); },
    shut() { sheet.setAttribute('data-open', 'false'); },
    /** Another chat, or an earlier one again. */
    go(chat, messages = []) { page.shut(); page.chat = chat; given._transcript.splice(0, Infinity, ...messages); },
    button, state: () => one('submit').textContent + (one('submit').disabled ? '' : ' (can be pressed)'),
    card: () => one('result').textContent, press: async (words) => { await button(words)?.click(); await settled(); },
    async agree() { const box = one('consent').querySelector('input'); box.checked = true; await box.dispatch('change'); },
    /** Agree and press the button, without waiting for the answer. */
    async start() { await page.agree(); one('submit').click(); await settled(); },
    async load(code) { one('recovery-code').value = code; await page.press('Load private code'); },
    async activity(words) { sheet._setWorkspaceTab('activity'); await page.press(words); },
    /** A minute is over. */
    async minute() { page.waits.splice(0).forEach((over) => over()); await settled(); },
    beside: () => sheet.querySelector('.ai-assistant-panel-contribution-continuity').textContent,
    /** What "Activity" says of each one. */
    list() { sheet._setWorkspaceTab('activity'); const all = sheet.querySelectorAll('.ai-assistant-panel-feedback-activity-card').map((one) => one.textContent); sheet._setWorkspaceTab('contribution'); return all; },
    receipts: () => Object.values(page.space._readActiveContributionReviews()),
  });
  return page;
}
const begin = () => { const service = new Service(), page = open(service); page.say('axes', 1); page.show(); return [service, page]; };
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

// -- One contribution, one review ----------------------------------------------
{
  const [service, page] = begin();
  await page.start();
  t('a contribution opens one review', same(service.told(), [['axes']]) && /Submitted for review/.test(page.card()), service.told());
  t('the button changes it from now on', page.state() === 'Update existing review', page.state());
  t('the service never gets the right to withdraw in advance', service.requests.length === 1 && [...service.receipts.values()][0].owner.length === 64);
  await page.start();
  t('the same content makes no revision', same(service.told(), [['axes']]) && /no changes/.test(page.card()), service.told());
  page.say('legends', 2); page.show(); await page.start();
  t('a longer chat changes its review', same(service.told(), [['axes', 'axes + legends']]) && /Review updated/.test(page.card()), service.told());
}
for (const [what, how] of [['a lost answer', 'lost'], ['a page of the host in place of an answer', 'a page of the host']]) {
  const [service, page] = begin();
  service.will(how); await page.start();
  t(`${what}: unknown, and it can be sent again`, page.state() === 'Send again (can be pressed)' && /^Not confirmedIt is not known whether it has arrived/.test(page.card()), [page.state(), page.card()]);
  await page.start();
  t(`${what}: sent again it is still one review`, same(service.told(), [['axes']]) && page.state() === 'Update existing review', service.told());
}
{
  // It has taken the text and cannot open the review: "Retry the same submission."
  const [service, page] = begin();
  service.down = true; await page.start();
  const first = page.receipts()[0]?.receiptId;
  t('a service that could not finish says why, and that is not told as unknown', /^Not finishedThe service answered: no review\. “Send again” goes on with the same one\./.test(page.card()) && !/not known/.test(page.card()), page.card());
  t('its receipt stays, with the right to withdraw', page.state() === 'Send again (can be pressed)' && !!page.button('Delete pending / withdraw training use') && page.receipts().length === 1, page.state());
  t('the line at the button and "Activity" say the same', /could not finish it/.test(page.beside()) && page.list().every((one) => /Not finished · .*could not finish it/.test(one)), [page.beside(), page.list()]);
  const next = open(service, page); next.show();
  t('and after a reload', /^Not finishedThe service answered, but could not finish it\. “Send again”/.test(next.card()), next.card());
  page.shut(); await page.start();
  t('who has gone on is told what is not finished', /^Your contribution is not finished\. The service answered: no review\./.test(page.notes.at(-1)), page.notes);
  page.show(); service.down = false; await page.start();
  t('and sent again it is the same one', same(service.told(), [['axes']]) && service.repository.has(first), service.told());
}
{
  const [service, page] = begin();
  service.will('lost'); await page.start();
  page.shut(); page.show();
  t('the closed and opened sheet still knows it', page.state() === 'Send again' && /Not confirmed/.test(page.card()) && !!page.button('Delete pending / withdraw training use'), page.state());
  page.say('legends', 2); page.show(); await page.start();
  t('a chat that went on meanwhile changes that one', same(service.told(), [['axes', 'axes + legends']]), service.told());
}
{
  const [service, page] = begin();
  service.will('lost'); await page.start();
  const next = open(service, page); next.show();
  t('after a reload it is still known', next.state() === 'Send again' && /Not confirmed/.test(next.card()), next.state());
  await next.start();
  t('and sent again it is still one review', same(service.told(), [['axes']]) && /no changes/.test(next.card()), service.told());
}
{
  const [service, page] = begin();
  service.will('held'); page.start(); await settled();
  t('a page that is left before the answer comes has kept the receipt', page.receipts().length === 1 && page.receipts()[0]?.status === 'outcome_unknown', page.receipts().length);
  const next = open(service, page); next.show(); await next.start();
  t('so the next page goes on with the same review', same(service.told(), [['axes']]), service.told());
}
{
  const [service, page] = begin();
  service.will('offline'); await page.start();
  const first = page.receipts()[0]?.receiptId;
  service.will('offline'); await page.start(); service.will('answer', 'offline'); await page.start();
  t('without a connection it waits, however often', page.receipts().length === 1 && page.receipts()[0]?.receiptId === first && page.state() === 'Send again (can be pressed)', page.receipts().length);
  await page.start();
  t('one that never arrived is handed in with the same identity', same(service.told(), [['axes']]) && service.repository.has(first), service.told());
}
{
  const [service, page] = begin();
  service.will('late'); await page.start(); page.say('legends', 2); page.show(); await page.start();
  t('a changed text goes in when the first one has not arrived', same(service.told(), [['axes + legends']]), service.told());
  await service.letGo();
  t('a first request that comes after all makes no second review', same(service.told(), [['axes + legends']]), service.told());
}
{
  const [service, page] = begin();
  service.will('late'); await page.start(); page.say('legends', 2); page.show();
  const ask = service.answer.bind(service);
  service.answer = (method, ...rest) => { const said = ask(method, ...rest); if (method === 'PUT' && service.held.length) service.held.pop()(); return said; };
  await page.start();
  t('one that comes between the two questions is changed', same(service.told(), [['axes', 'axes + legends']]) && page.state() === 'Update existing review', service.told());
}
{
  const [service, page] = begin();
  service.will('offline'); await page.start();
  const old = page.receipts()[0] || { envelope: {} };
  old.envelope.operationCreatedAt -= 2 * DAY;      // the tab stayed open for two days
  await page.start();
  t('an identity that is too old is replaced, not sent for ever', same(service.told(), [['axes']]) && !service.repository.has(old.receiptId) && page.state() === 'Update existing review', service.told());
}
{
  const [service, page] = begin();
  service.will('held'); page.start(); await settled();
  t('without an answer the button waits', page.state() === 'Submitting…', page.state());
  await page.minute();
  t('but not longer than a minute', page.state() === 'Send again (can be pressed)' && /^On its way/.test(page.card()), [page.state(), page.card()]);
  await page.start();
  t('and then it is still one review', same(service.told(), [['axes']]) && page.state() === 'Update existing review', service.told());
}
for (const [what, how, words] of [['a refusal of the second try', ['answer', 429], /did not take it this time: It says why\. “Send again”.*same one/], ['something in between that knows nothing', [404, 404], /did not take it.*same one/], ['a text that is not accepted', ['answer', 422], /did not take it this time: It says why\./]]) {
  const [service, page] = begin();
  service.will('late'); await page.start(); const first = page.receipts()[0]?.receiptId;
  service.will(...how); await page.start();
  t(`${what} is told, and the first one is not forgotten`, page.state() === 'Send again (can be pressed)' && words.test(page.card()) && page.receipts()[0]?.receiptId === first, [page.state(), page.card()]);
  await service.letGo(); await page.start();
  t(`${what}: when the first one comes after all, it is still one review`, same(service.told(), [['axes']]), service.told());
}
for (const [status, words] of [422, 429, 413].map((one) => [one, /^Your contribution was not accepted: It says why\.$/])) {
  const [service, page] = begin();
  service.will(status); await page.start();
  t(`refused with ${status}: nothing is kept, and that is said`, page.receipts().length === 0 && words.test(page.card()) && page.state() === 'Submit for review (can be pressed)', [page.state(), page.card()]);
}
{
  const [service, page] = begin();
  await page.start(); service.will('offline'); page.say('legends', 2); page.show(); await page.start();
  t('a change that did not arrive leaves the review as it is', page.state() === 'Update existing review (can be pressed)' && /not known whether the change has arrived/.test(page.card()), page.state());
  await page.start();
  t('and goes to the same review with the next press', same(service.told(), [['axes', 'axes + legends']]), service.told());
}
{
  const [service, page] = begin();
  await page.start(); [...service.receipts.values()][0].state = 'eligible'; [...service.repository.values()][0].status = 'merged'; await page.start();
  t('a review that has ended is not changed any more', /no longer open/.test(page.card()) && page.state() === 'Submit for review (can be pressed)', page.card());
  await page.start();
  t('what comes after it is a new review', service.repository.size === 2, service.told());
}
{
  const [service, page] = begin();
  await page.agree(); let answer; page.question = new Promise((done) => { answer = done; });
  const submit = page.sheet.querySelector('.ai-assistant-panel-contribution-submit');
  submit.click(); submit.click(); await settled(); answer(); await settled();
  t('two quick presses are one contribution', same(service.told(), [['axes']]) && page.asked === 1, [service.told(), page.asked]);
}
{
  const [service, page] = begin();
  page.answer = 'cancel'; await page.start();
  t('"no" to the question about private data sends and keeps nothing', service.requests.length === 0 && page.receipts().length === 0 && page.state() === 'Submit for review (can be pressed)', page.state());
}
{
  const [service, page] = begin();
  service.will('held'); page.start(); await settled();
  t('on its way it cannot be sent again', page.state() === 'Submitting…', page.state());
  page.shut(); page.show(); await page.agree();
  t('also not when the sheet was closed and opened', page.state() === 'Submitting…' && /Submitting/.test(page.card()), page.state());
  page.shut(); await service.letGo();
  t('who has closed the sheet is told when it has arrived', page.notes.some((note) => /in review/.test(note)), page.notes);
  page.show();
  t('and finds the receipt there', page.state() === 'Update existing review' && /Submitted for review/.test(page.card()), page.state());
}

// -- A receipt belongs to what was sent ----------------------------------------
{
  const [service, page] = begin();
  service.will('held'); page.start(); await settled();
  page.go('chat-2', [{ role: 'user', text: 'Q', ts: 9 }, { role: 'assistant', text: 'maps', ts: 9 }]); await service.letGo();
  page.show();
  t('an answer that comes in another chat is not filed there', page.state() === 'Submit for review' && page.card() === '', page.state());
  await page.start();
  t('so the other chat gets its own review', same(service.told(), [['axes'], ['maps']]), service.told());
  page.go('chat-1', [{ role: 'user', text: 'Q', ts: 1 }, { role: 'assistant', text: 'axes', ts: 1 }]); page.show();
  t('and the first chat, opened again, has the receipt', page.state() === 'Update existing review', page.state());
}
{
  const [service, page] = begin();
  await page.press('Rated answersOnly answers you explicitly rated'); await page.start();
  await page.press('Whole conversationOne structured multi-turn JSON record');
  t('another choice does not show the card of the first', page.state() === 'Submit for review' && page.card() === '', [page.state(), page.card()]);
  await page.agree(); await page.press('Rated answersOnly answers you explicitly rated'); await page.press('Whole conversationOne structured multi-turn JSON record');
  t('who has agreed to one choice has not agreed to another', page.state() === 'Submit for review', page.state());
  await page.start();
  t('each choice has its own review', same(service.told(), [['rated: axes'], ['axes']]), service.told());
  await page.press('Delete pending / withdraw training use'); await page.press('Rated answersOnly answers you explicitly rated');
  t('withdrawing one leaves the other', same(service.states(), ['open', 'closed']) && page.state() === 'Update existing review' && page.receipts().length === 1, page.state());
}
{
  const [service, page] = begin();
  service.will('held', 'held'); page.start(); await settled();
  await page.press('Rated answersOnly answers you explicitly rated'); page.start(); await settled();
  t('two can be on their way at the same time', same(service.told(), [['axes'], ['rated: axes']]) && page.state() === 'Submitting…', page.state());
  service.held.shift()(); await settled();
  t('the answer for one is not shown below the other, but told', /^Submitting/.test(page.card()) && page.state() === 'Submitting…' && page.notes.length === 1, [page.card(), page.notes]);
  await service.letGo();
  t('each answer goes to its own receipt', page.receipts().every((one) => one.status === 'quarantined') && page.receipts().length === 2 && page.state() === 'Update existing review', page.receipts().length);
}
{
  const [service, page] = begin();
  await page.start(); await page.press('⎘ Copy private withdrawal code'); const code = page.copied;
  page.go('chat-2', [{ role: 'user', text: 'Q', ts: 9 }, { role: 'assistant', text: 'maps', ts: 9 }]); page.show();
  await page.load(code);
  t('a loaded code is no place for new content', page.state() === 'Submit for review' && /not for what is selected/.test(page.card()), [page.state(), page.card()]);
  await page.press('↻ Check status');
  t('it can be checked', /IN REVIEW/.test(page.card()) && page.state() === 'Submit for review', page.state());
  await page.start();
  t('the chat gets its own review', same(service.told(), [['axes'], ['maps']]), service.told());
  await page.load(code); await page.press('Delete pending / withdraw training use');
  t('it can be withdrawn, and nothing else is', same(service.states(), ['closed', 'open']) && page.state() === 'Update existing review', page.state());
}
{
  const [, page] = begin();
  await page.start(); await page.press('⎘ Copy private withdrawal code'); await page.load(page.copied);
  t('the code of the selected review shows that review', /Submitted for review/.test(page.card()) && page.state() === 'Update existing review', page.card());
}
{
  const [service, page] = begin();
  page.show({ scope: 'qa', answerIndex: 0 }); await page.start();
  page.go('chat-1', [{ role: 'user', text: 'Q', ts: 5 }, { role: 'assistant', text: 'axes, again', ts: 5 }]); page.show({ scope: 'qa', answerIndex: 0 }); await page.start();
  t('another version of an answer has its own review', same(service.told(), [['axes'], ['axes, again']]), service.told());
  page.go('chat-1', [{ role: 'user', text: 'Q', ts: 1 }, { role: 'assistant', text: 'axes', ts: 1 }]); page.show({ scope: 'qa', answerIndex: 0 });
  t('the first version still has its receipt', page.state() === 'Update existing review', page.state());
}
{
  const [service, page] = begin();
  await page.start(); page.show({ scope: 'qa', answerIndex: 0 }); await page.press('Whole conversationOne structured multi-turn JSON record');
  t('the whole chat is the same from the top and below an answer', page.state() === 'Update existing review', page.state());
  await page.start();
  t('so it has one review', same(service.told(), [['axes']]), service.told());
}
{
  const [service, page] = begin();
  await page.start(); await page.activity('Forget'); await page.press('Confirm forget'); page.sheet._setWorkspaceTab('contribution');
  t('a forgotten receipt is gone from the button and the card too', page.state() === 'Submit for review' && page.card() === '', [page.state(), page.card()]);
  await page.start(); await page.activity('Forget all'); await page.press('Confirm all'); page.sheet._setWorkspaceTab('contribution');
  t('also with "Forget all"', page.state() === 'Submit for review' && page.card() === '' && service.repository.size === 2, [page.state(), page.card()]);
}
{
  const [service, page] = begin();
  service.will('lost'); await page.start();
  page.go('chat-2', [{ role: 'user', text: 'Q', ts: 9 }, { role: 'assistant', text: 'maps', ts: 9 }]); page.show(); await page.start();
  page.sheet._setWorkspaceTab('activity');
  const [earlier] = page.sheet.querySelectorAll('.ai-assistant-panel-feedback-activity-card').filter((one) => /Not confirmed/.test(one.textContent));
  t('"Activity" lists one with an unknown outcome', !!earlier, page.receipts().length);
  await earlier?.all((el) => el.textContent === 'Manage')[0].click(); await settled();
  t('one of an earlier chat can be managed', /not for what is selected/.test(page.card()) && page.state() === 'Update existing review', [page.state(), page.card()]);
  await page.press('Delete pending / withdraw training use');
  t('and withdrawn, without the one of this chat', same(service.states(), ['closed', 'open']) && page.state() === 'Update existing review' && page.receipts().length === 1, page.state());
}
{
  const [service, page] = begin();
  service.will('lost'); await page.start(); await page.press('↻ Check status');
  t('"Check status" finds one that has arrived', page.state() === 'Update existing review (can be pressed)' && /Submitted for review.*IN REVIEW/.test(page.card()), [page.state(), page.card()]);
}
{
  const [service, page] = begin();
  service.will('offline'); await page.start(); await page.press('↻ Check status');
  t('and says of one that has not that the service does not have it', page.state() === 'Send again (can be pressed)' && /^Not at the serviceThe service did not have it/.test(page.card()), page.card());
  await page.start();
  t('which can still be sent', same(service.told(), [['axes']]), service.told());
}
{
  const [service, page] = begin();
  await page.agree(); const messages = [{ role: 'user', text: 'Q', ts: 9 }, { role: 'assistant', text: 'maps', ts: 9 }];
  page.go('chat-2', messages); page.sheet.setAttribute('data-open', 'true');
  page.sheet.querySelector('.ai-assistant-panel-contribution-submit').click(); await settled();
  t('a chat that was opened behind the sheet is not sent unseen', service.requests.length === 0 && page.state() === 'Submit for review', [service.told(), page.state()]);
  await page.start();
  t('only after the reader has agreed to its content', same(service.told(), [['maps']]), service.told());
}
{
  const [service, page] = begin();
  await page.start(); page.endpoint = 'https://other.example/v1/contribute'; page.show();
  t('another service has no receipt of this one', page.state() === 'Submit for review' && page.card() === '', page.state());
  service.requests.length = 0; await page.activity('Manage');
  t('and is not given one', /different contribution service/.test(page.card()) && !page.button('↻ Check status') && service.requests.length === 0, page.card());
}
{
  const [service, page] = begin();
  page.keeps = false; service.will('lost'); await page.start();
  t('where nothing may be kept, the receipt is in memory only', same(page.stored, {}) && page.state() === 'Send again (can be pressed)', page.stored);
  await page.start();
  t('and does its work there', same(service.told(), [['axes']]), service.told());
}

// -- Only what the reader wants to give becomes public --------------------------
{
  const [service, page] = begin();
  service.down = true; await page.start();
  await page.press('↻ Check status');
  t('a service that cannot look for the review says so', /^Not confirmedThe service has it, but could not look/.test(page.card()), page.card());
  service.down = false; await page.press('↻ Check status');
  t('looking opens no review, and the card says that there is none', service.told().length === 0 && /^Not in review yet/.test(page.card()) && page.state() === 'Send again (can be pressed)', [service.told(), page.card()]);
  t('"Activity" and the line at the button say the same', page.list().every((one) => /Not in review yet · The service has it, but had not opened its review/.test(one)) && /had not opened its review/.test(page.beside()), [page.list(), page.beside()]);
  page.say('legends', 2); page.show(); await page.start();
  t('the text of the first try is never public', same(service.told(), [['axes + legends']]) && /^Submitted for review/.test(page.card()), [service.told(), page.card()]);
}
{
  const [service, page] = begin();
  service.down = true; await page.start(); service.down = false;
  await page.press('Delete pending / withdraw training use');
  t('withdrawing opens no review', service.told().length === 0 && /^Withdrawn/.test(page.card()) && page.receipts().length === 0 && page.state() === 'Submit for review (can be pressed)', [service.told(), page.card()]);
}
{
  const [service, page] = begin();
  service.will('lost'); await page.start(); service.restart(); page.say('legends', 2); page.show(); await page.start();
  t('after a restart of the service the new text is in the review', same(service.told(), [['axes', 'axes + legends']]) && /^Submitted for review/.test(page.card()), [service.told(), page.card()]);
  await page.start();
  t('and "no changes" is true', same(service.told(), [['axes', 'axes + legends']]) && /no changes/.test(page.card()), page.card());
}
{
  const [service, page] = begin();
  service.will('lost'); await page.start(); service.restart();
  await page.press('Delete pending / withdraw training use');
  t('after a restart the text is still public, and nothing says that it is not', same(service.states(), ['open']) && /Nothing was withdrawn.*removal request below to a maintainer/.test(page.card()) && !/nothing to withdraw|Not arrived|not submitted/i.test(page.card()), page.card());
  await page.start(); await page.press('Delete pending / withdraw training use');
  t('sent again it can be withdrawn', same(service.states(), ['closed']) && same(service.told(), [['axes']]) && /^Withdrawn/.test(page.card()), [service.states(), page.card()]);
}
for (const [what, status] of [['declined', 'closed'], ['accepted', 'merged']]) {
  for (const [when, words] of [['the same text', null], ['a new text', 'legends']]) {
    const [service, page] = begin();
    service.will('lost'); await page.start(); service.restart(); [...service.repository.values()][0].status = status;
    if (words) { page.say(words, 2); page.show(); }
    await page.start();
    t(`a review that was ${what} while the service restarted is not told as open (${when})`, /no longer open/.test(page.card()) && !/IN REVIEW/.test(page.card()) && same(service.told(), [['axes']]) && page.state() === 'Submit for review (can be pressed)', [page.state(), page.card()]);
  }
  const [service, page] = begin();
  await page.start(); [...service.repository.values()][0].status = status; await page.start();
  t(`the same text for a review that was ${what} is not told as in review`, /no longer open/.test(page.card()) && page.state() === 'Submit for review (can be pressed)', page.card());
  t(`... and its receipt stays, so that one that was ${what} can be withdrawn`, page.receipts().length === 1 && page.receipts()[0].status === 'ended', page.receipts());
}

// -- A review that has ended can still be withdrawn ------------------------------
const MANAGE = 'Delete pending / withdraw training use', LOOK = '↻ Check status';
for (const [what, status, state, words, gone] of [['accepted', 'merged', 'eligible', /^Accepted.*APPROVED.*still withdraw it/, 'withdrawn'], ['declined', 'closed', 'quarantined', /^No longer in review.*NOT ACCEPTED.*withdraw it now/, 'deleted']]) {
  const ended = async () => { const [service, page] = begin(); await page.start(); const row = [...service.receipts.values()][0]; row.state = state; [...service.repository.values()][0].status = status; await page.press(LOOK); return [service, page, row]; };
  {
    let [service, page, row] = await ended();
    page.button(LOOK).focus(); page.button(LOOK).click();
    t(`${what}: while it asks, the keyboard is not sent on to the button that withdraws`, !page.button(LOOK).disabled && page.button(LOOK).getAttribute('aria-disabled') === 'true'); await settled();
    t(`${what}: a look says so and keeps the receipt`, words.test(page.card()) && page.receipts().length === 1, [page.card(), page.receipts().length]);
    t(`${what}: the button does not offer to change it`, page.state() === 'Submit for review' || page.state() === 'Submit for review (can be pressed)', page.state());
    t(`${what}: "Activity" says how it has ended`, /Accepted|No longer in review/.test(page.list()[0]), page.list());
    page = open(service, page); page.show();
    t(`${what}: also after a reload`, words.test(page.card()) && !/IN REVIEW|Submitted for review/.test(page.card()), page.card());
    service.requests.length = 0; await page.press(MANAGE);
    t(`${what}: the withdrawal is one DELETE, and it works`, same(service.requests, ['DELETE']) && row.state === gone && page.receipts().length === 0 && /^Withdrawn/.test(page.card()), [service.requests, row.state, page.card()]);
  }
  {
    const [service, page, first] = await ended();
    page.say('legends', 2); page.show();
    t(`${what}: the page says that a new text gets a new review`, /gets a new one/.test(page.beside()), page.beside());
    service.requests.length = 0; await page.start();
    t(`${what}: a new text goes into a new review, without a try to change the old one`, same(service.requests, ['POST']) && same(service.told(), [['axes'], ['axes + legends']]) && page.state() === 'Update existing review', [service.requests, service.told()]);
    t(`${what}: both receipts are kept`, page.receipts().length === 2 && page.list().length === 2, page.receipts().length);
    // The newest stands first, so the last "Manage" is that of the earlier one.
    page.sheet._setWorkspaceTab('activity'); page.sheet.all((el) => el.tag === 'button' && el.textContent === 'Manage').at(-1).click(); await settled();
    t(`${what}: "Activity" leads to the earlier one`, /not for what is selected/.test(page.card()) && words.test(page.card()), page.card());
    await page.press(MANAGE);
    t(`${what}: and it can be withdrawn there, alone`, first.state === gone && [...service.receipts.values()][1].state === 'quarantined' && page.receipts().length === 1 && page.state() === 'Update existing review', [first.state, page.receipts().length]);
    page.show(); await page.press(MANAGE);
    t(`${what}: and then the new one`, [...service.receipts.values()][1].state === 'deleted' && page.receipts().length === 0, page.receipts().length);
  }
}
for (const [state, words] of [['deleted', /^No longer in review.*withdrawn before/], ['withdrawn', /^No longer in review.*withdrawn before/], ['expired', /^No longer in review.*cannot be withdrawn here.*removal request/]]) {
  const [service, page] = begin();
  await page.start(); [...service.receipts.values()][0].state = state; page.button(LOOK).focus(); await page.press(LOOK);
  t(`${state}: the receipt is gone, and so is every button that would fail`, page.receipts().length === 0 && !page.button(MANAGE) && !page.button(LOOK) && !page.button('↓ Save private receipt') && words.test(page.card()), page.card());
  t(`${state}: a maintainer can still be asked`, !!page.button('⎘ Copy removal request') && El.focused === page.button('⎘ Copy removal request'));
}
{
  const [service, page] = begin();
  await page.start(); service.restart(); await page.press(LOOK);
  t('a receipt that the service does not know ends the same way', /^No longer available.*removal request/.test(page.card()) && page.receipts().length === 0 && !page.button(MANAGE), page.card());
}
{
  const [service, page] = begin();
  await page.start(); service.restart(); page.say('legends', 2); page.show(); await page.start();
  t('and so it does when a new text was sent to it', page.receipts().length === 0 && page.state() === 'Submit for review (can be pressed)', [page.state(), page.card()]);
}

// -- After a minute -------------------------------------------------------------
{
  const [service, page] = begin();
  service.will('slow'); page.start(); await settled(); await page.minute();
  await page.press('↻ Check status');
  t('what is still on its way is not told as "not arrived"', /^On its way.*does not have it yet/.test(page.card()) && page.list().every((one) => /On its way/.test(one)), [page.card(), page.list()]);
  await service.letGo();
  t('an answer that comes after the minute counts', /^Submitted for review/.test(page.card()) && page.state() === 'Update existing review' && page.receipts()[0]?.status === 'quarantined', [page.state(), page.card()]);
}
{
  const [service, page] = begin();
  service.will('slow'); page.start(); await settled(); await page.minute(); page.shut(); await service.letGo();
  t('also for a reader who has gone on', page.notes.some((note) => /in review/.test(note)), page.notes);
}
{
  const [service, page] = begin();
  service.will('slow'); page.start(); await settled(); await page.minute();
  await page.press('Delete pending / withdraw training use');
  t('withdrawing stops what is still on its way', service.held.length === 0 && /^Not at the serviceIt was still being sent, and that was stopped/.test(page.card()), [service.held.length, page.card()]);
  await service.letGo();
  t('so it does not become public', service.told().length === 0, service.told());
}
{
  const [service, page] = begin();
  service.will('slow'); page.start(); await settled(); await page.minute(); page.say('legends', 2); page.show(); await page.start(); await service.letGo();
  t('a newer text stops the older one', same(service.told(), [['axes + legends']]) && /^Submitted for review/.test(page.card()), [service.told(), page.card()]);
}
{
  const [service, page] = begin();
  await page.start(); page.say('555 0100', 2); page.show(); service.will('slow'); page.start(); await settled(); await page.minute();
  t('a change can be on its way for longer too', page.state() === 'Update existing review (can be pressed)' && /change is still on its way/.test(page.card()), [page.state(), page.card()]);
  page.go('chat-1', [{ role: 'user', text: 'Q', ts: 1 }, { role: 'assistant', text: 'axes', ts: 1 }]); page.say('legends', 3); page.show(); await page.start(); await service.letGo();
  t('an older change does not come after the newer one', same(service.told(), [['axes', 'axes + legends']]), service.told());
}
{
  const [service, page] = begin();
  service.will('slow', 'held'); page.start(); await settled(); await page.minute(); page.start(); await settled();
  page.shut(); page.show();
  t('the button waits again for what is sent again, also when the sheet was closed and opened', page.state() === 'Submitting…', page.state());
  await service.letGo();
  t('and its answer is shown', /in review|IN REVIEW/.test(page.card()) && page.state() === 'Update existing review', [page.state(), page.card()]);
}

{
  const [service, page] = begin();
  service.will('slow', 'slow'); page.start(); await settled(); await page.minute(); await page.press('Delete pending / withdraw training use');
  t('while the service is asked to withdraw, the card does not say that it is still on its way', /^Withdrawing/.test(page.card()), page.card());
  await service.letGo(); service.will('offline'); await page.press('Delete pending / withdraw training use');
  t('a withdrawal that did not arrive is told, and the receipt stays', /^Not confirmed.*not known whether it was withdrawn/.test(page.card()) && page.receipts().length === 1, page.card());
}
{
  const [service, page] = begin();
  await page.start(); service.will(403); await page.press('Delete pending / withdraw training use');
  t('one that was refused is in review as before', /^Submitted for review.*It was not withdrawn: It says why\./.test(page.card()) && page.receipts().length === 1, page.card());
  service.will(503); await page.press('Delete pending / withdraw training use');
  t('one that the service could not finish says why, and the receipt stays', /^Not confirmed.*The withdrawal is not finished: It says why\. “Check status”/.test(page.card()) && page.receipts().length === 1, page.card());
  service.will(503); await page.press('↻ Check status');
  t('a look that is refused says why', /It is not known how it stands: It says why\./.test(page.card()) && page.receipts().length === 1, page.card());
  await page.press('↻ Check status');
  t('and when it is in review still, a look says so', /^Submitted for review.*IN REVIEW/.test(page.card()) && page.receipts().length === 1, page.card());
  service.will('lost'); await page.press('Delete pending / withdraw training use');
  t('one whose answer was lost is not told as in review', /^Not confirmed.*not known whether it was withdrawn/.test(page.card()) && same(service.states(), ['closed']), page.card());
  await page.press('↻ Check status');
  t('and a look says that it is gone', /DELETED/.test(page.card()) && !/NOT ACCEPTED/.test(page.card()) && page.receipts().length === 0, page.card());
}

// -- Every sentence is true -----------------------------------------------------
{
  const [service, page] = begin();
  service.will('offline'); await page.start(); await page.press('↻ Check status'); page.shut(); page.show();
  t('what the service said stays: the card', /^Not at the service/.test(page.card()), page.card());
  t('"Activity"', page.list().every((one) => /Not at the service · The service did not have it/.test(one)), page.list());
  t('the line at the button', /The service did not have it/.test(page.beside()), page.beside());
  const next = open(service, page); next.show();
  t('and after a reload', /^Not at the service/.test(next.card()), next.card());
  await page.press('Delete pending / withdraw training use');
  t('a withdrawal of it says that nothing was withdrawn', /^Not at the serviceNothing was withdrawn\. The service/.test(page.card()), page.card());
}
{
  const [service, page] = begin();
  service.will('offline'); await page.start(); service.will(429); await page.start();
  t('a refusal does not speak of a review that is not there', !/existing review/.test(page.card()) && /did not take it/.test(page.card()), page.card());
  service.will('answer', 429); await page.start(); page.shut(); page.show();
  t('and what the service does not have is known from then on', /^Not at the service/.test(page.card()), page.card());
}
{
  const [service, page] = begin();
  await page.start(); page.say('legends', 2); page.show(); service.will(429); await page.start();
  t('a change that was refused leaves the review as it was, and that is said', same(service.told(), [['axes']]) && /^The change was not accepted: It says why\. The review is as it was\.$/.test(page.card()), page.card());
  service.will(503); await page.start();
  t('a change that is not finished says why, and how to go on', /^The change is not finished: It says why\. “Update existing review” sends it again, to the same review\.$/.test(page.card()), page.card());
  service.will('lost'); await page.start();
  t('a lost answer to a change is not told as "not updated"', same(service.told(), [['axes', 'axes + legends']]) && /not known whether the change has arrived/.test(page.card()), page.card());
}
{
  const [service, page] = begin();
  t('the sheet does not promise one review for the whole chat', /^Each choice has its own review/.test(page.beside()), page.beside());
  page.choose('minimal'); await page.agree(); page.choose('complete');
  t('who has agreed to "Minimal" has not agreed to "Complete"', page.state() === 'Submit for review' && service.requests.length === 0, page.state());
}
{
  const [service, page] = begin();
  page.full = true; await page.start();
  t('a tab without room says that a reload ends the right to withdraw', same(page.stored, {}) && /Only this page remembers.*save the private receipt/.test(page.beside()), page.beside());
  page.full = false; page.say('legends', 2); page.show(); await page.start();
  t('and with room again it keeps the receipt and says that', /This tab remembers revision 2/.test(page.beside()) && Object.keys(page.stored).length === 1, page.beside());
  page.keeps = false; page.say('maps', 3); page.show(); await page.start();
  t('where nothing may be kept, it says the same', /Only this page remembers/.test(page.beside()), page.beside());
  t('all of it went to one review', service.told().length === 1, service.told());
}
{
  const [service, page] = begin();
  service.will('late'); await page.start(); await page.press('⎘ Copy private withdrawal code'); const code = page.copied;
  page.go('chat-2', [{ role: 'user', text: 'Q', ts: 9 }, { role: 'assistant', text: 'maps', ts: 9 }]); page.show();
  await page.load(code); await page.press('↻ Check status');
  t('a saved code does not make the tab forget what it still waits for', page.receipts().length === 1 && /did not have it/.test(page.card()), [page.receipts().length, page.card()]);
  await service.letGo();
  page.go('chat-1', [{ role: 'user', text: 'Q', ts: 1 }, { role: 'assistant', text: 'axes', ts: 1 }]); page.show(); await page.start();
  t('so the first chat goes on with its review', same(service.told(), [['axes']]) && page.state() === 'Update existing review', service.told());
}
{
  const [service, page] = begin();
  let breaks; page.space._fetch = () => new Promise((_go, no) => { breaks = no; });
  page.start(); await settled(); page.shut(); breaks(new TypeError('connection reset')); await settled();
  t('who has gone on is told the way back by names that are there', service.told().length === 0 && /not known whether.*“Contribute” and then “Activity”/.test(page.notes[0]), page.notes);
  page.show();
  t('and the message is gone when the sheet is open: it would lie on that tab', page.notes.length === 0, page.notes);
}
{
  const [service, page] = begin();
  await page.start(); await page.press('Delete pending / withdraw training use');
  t('a card of something withdrawn has that as its title and says no more that it is in review', !/IN REVIEW/.test(page.card()) && /^Withdrawn/.test(page.card()) && same(service.states(), ['closed']), page.card());
}
{
  // It was merged and then withdrawn, and the repository did not remove the text everywhere.
  const [service, page] = begin();
  await page.start(); const [row] = service.receipts.values(); row.state = 'withdrawal_uncertain';
  await page.press('\u21bb Check status');
  t('a withdrawal that is not finished is told, and the receipt stays', /^Not confirmedThe withdrawal is not finished yet/.test(page.card()) && page.receipts().length === 1 && !!page.button('Delete pending / withdraw training use'), page.card());
  row.state = 'withdrawn'; await page.press('\u21bb Check status');
  t('and so is its end', /WITHDRAWN/.test(page.card()) && !/Accepted/.test(page.card()) && page.receipts().length === 0, page.card());
}
{
  // Receipts of a page before 2026-12-25 have other names. They are not looked for (contributions.md).
  const [service, page] = begin();
  await page.start();
  const [key] = Object.keys(page.stored), kept = JSON.parse(page.stored[key]);
  page.stored[key] = JSON.stringify({ 'chat-1|conversation|0': Object.values(kept)[0] });
  const next = open(service, page); next.show();
  t('a receipt with an older name is not found by the button', next.state() === 'Submit for review', next.state());
  await next.activity('Manage'); await next.press('Delete pending / withdraw training use');
  t('but in "Activity", and it can be withdrawn there', same(service.states(), ['closed']), service.states());
}

console.log(`\n${pass} passed, ${fail} failed`);
if (fail) process.exit(1);
