// One contribution is one review, whatever happens on the way, and its receipt
// belongs to what was sent. Until 2026-12 a lost answer led to a second review,
// and an answer that came late, a loaded code or another choice led to a review
// whose content was replaced with something else.
//
// The sheet, the storage and the requests are the shipped ones. The service is
// small and has the rules of `/v1/contribute` in _server.py; its own tests hold
// them in test_lifecycle_privacy_closure.py.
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
  reviews = new Map(); requests = []; next = []; held = [];
  /** What becomes of the requests that come now, one after another; then they are answered. */
  will(...how) { this.next = how; }
  async fetch(url, { method, headers, body }) {
    const how = this.next.shift() || 'answer', run = () => this.answer(method, url.split('/v1/contribute')[1].slice(1), headers, body);
    this.requests.push(method);
    if (how === 'offline') throw new TypeError('no connection');
    if (how === 'late') { this.held.push(run); throw new TypeError('given up'); }
    if (typeof how === 'number') return this.reply(how, { detail: 'refused' });
    const reply = run();
    if (how === 'lost') throw new TypeError('connection reset');
    if (how === 'held') await new Promise((go) => this.held.push(go));
    if (how === 'silent') await new Promise(() => {});
    return reply;
  }
  /** Let the answers go that are held back, or the requests arrive that are still on their way. */
  async letGo() { for (const go of this.held.splice(0)) go(); await settled(); }
  reply(status, value) { return { ok: status < 300, status, statusText: '', body: JSON.stringify(value) }; }
  says(row, more = {}) { return this.reply(200, { status: row.state, receiptId: row.id, reviewMode: 'provider-pr', reviewProvider: 'test', reviewRevision: row.contents.length, ...more }); }
  answer(method, id, headers, body) {
    const hash = (token) => createHash('sha256').update(token || '').digest('hex');
    if (method === 'POST') {
      const identity = headers['X-AI-Resource-Id'], known = this.reviews.get(identity);
      if (Date.now() - Number(headers['X-AI-Operation-Created-At']) > DAY) return this.reply(409, { detail: 'too old' });
      if (known) return known.contents.at(-1) === body && known.owner === headers['X-AI-Management-Token-Hash'] ? this.says(known) : this.reply(409, { detail: 'used' });
      const row = { id: identity, owner: headers['X-AI-Management-Token-Hash'], operation: headers['X-AI-Operation-Id'], state: 'quarantined', contents: [body] };
      this.reviews.set(identity, row);
      return this.says(row);
    }
    const row = this.reviews.get(id);
    if (!row) return this.reply(404, { detail: 'not found' });
    if (hash(headers['X-Contribution-Delete-Token']) !== row.owner) return this.reply(403, { detail: 'not yours' });
    if (method === 'GET') return this.says(row);
    if (method === 'DELETE') { row.state = 'deleted'; return this.says(row); }
    if (row.state !== 'quarantined') return this.reply(409, { detail: 'ended' });
    const same = row.contents.at(-1) === body;
    if (!same) row.contents.push(body);
    return this.says(row, { reviewUpdate: same ? 'unchanged' : 'updated' });
  }
  /** What the maintainers see: for each review the texts of its revisions. */
  told() { return [...this.reviews.values()].map((row) => row.contents.map((one) => JSON.parse(one).text)); }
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
  appendChild(one) { this.childNodes.push(one); return one; }
  append(...some) { this.childNodes.push(...some); }
  addEventListener(name, act) { (this.on[name] ||= []).push(act); }
  dispatch(name) { return Promise.all((this.on[name] || []).map((act) => act({ type: name, target: this, preventDefault() {}, stopPropagation() {} }))); }
  click() { return this.disabled ? Promise.resolve() : this.dispatch('click'); }
  focus() {} scrollIntoView() {}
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
  '_newOperationEnvelope', '_base64UrlBytes', '_hexBytes', '_remotePost', '_reviewTrackingTerminal', '_safeUrlForLog', '_ssGet', '_ssSet']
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
    sessionStorage: { getItem: (key) => (key in stored ? stored[key] : null), setItem: (key, value) => { stored[key] = String(value); } },
    _ACTIVE_CONTRIBUTION_REVIEW_KEY: 'ai-assistant-active-contribution-review-v1', _activeContributionReviewMemory: {},
    _CONTRIBUTION_CONSENT_VERSION: '2.0.0', _CONTRIBUTION_NOTE_MAX_CHARS: 99, _CONTRIBUTION_MAX_CLIENT_BYTES: 1e6, _CONTROL_RESPONSE_MAX_BYTES: 1e6,
    _readActiveFeedbackReviews: () => ({}), _forgetAllActiveFeedbackReviews: () => 0, _feedbackStore: {},
    _transcript: before ? before.space._transcript : [], _getConversationId: () => page.chat, _persistEnabled: () => page.keeps,
    _fetch: (url, how) => service.fetch(url, how), _readResponseTextBounded: async (reply) => reply.body,
    _resolveContributionEndpoint: () => page.endpoint,
    showNotification: (text) => { page.notes.push(text); }, showProblem: (text) => { page.notes.push(text); }, _copyAndSay: (text) => { page.copied = text; },
    // What is sent, in short: the choice and the texts in it. How it is built has its own tests.
    _buildDatasetContributionPayload: (scope, context) => {
      const answers = given._transcript.filter((one) => one.role !== 'user').map((one) => one.text);
      const text = scope === 'qa' ? answers[context.answerIndex] : (scope === 'rated' ? 'rated: ' : '') + answers.join(' + ');
      return text ? { text, records: [{ messages: answers }] } : null;
    },
    _privacyPreflightReview: async (value) => { page.asked += 1; await page.question; return { action: page.answer, value }; },
    _validateDatasetContributionPayload: () => '', _datasetContributionPayloadBytes: () => 1, _contributionHadAttachments: () => false,
    _reviewContentPreset: () => ({ includeNotes: true }), _buildReviewContentPrivacyControl: () => ({ root: new El('div') }), _contributionContents: () => '',
    _contributionSavedJsonStructure: (payload) => [payload], _jsonlPreview: () => '', _formatByteSize: () => '', _utf8ByteLength: () => 1, _createIconBtn: () => new El('button'), _buildSheetHamburgerBtn: () => null,
  };
  const page = { space: null, stored, chat: before ? before.chat : 'chat-1', keeps: true, endpoint: 'https://ai.example/v1/contribute', notes: [], waits: [], asked: 0, answer: 'continue', question: null, copied: '' };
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
    card: () => one('result').textContent, press: async (words) => { await button(words).click(); await settled(); },
    async agree() { const box = one('consent').querySelector('input'); box.checked = true; await box.dispatch('change'); },
    /** Agree and press the button, without waiting for the answer. */
    async start() { await page.agree(); one('submit').click(); await settled(); },
    async load(code) { one('recovery-code').value = code; await page.press('Load private code'); },
    async activity(words) { sheet._setWorkspaceTab('activity'); await page.press(words); },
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
  t('the service never gets the right to withdraw in advance', service.requests.length === 1 && [...service.reviews.values()][0].owner.length === 64);
  await page.start();
  t('the same content makes no revision', same(service.told(), [['axes']]) && /no changes/.test(page.card()), service.told());
  page.say('legends', 2); page.show(); await page.start();
  t('a longer chat changes its review', same(service.told(), [['axes', 'axes + legends']]) && /Review updated/.test(page.card()), service.told());
}
for (const [what, how] of [['a lost answer', 'lost'], ['a service that breaks', 503]]) {
  const [service, page] = begin();
  service.will(how); await page.start();
  t(`${what}: unknown, and it can be sent again`, page.state() === 'Send again (can be pressed)' && /Outcome unknown/.test(page.card()), page.state());
  await page.start();
  t(`${what}: sent again it is still one review`, same(service.told(), [['axes']]) && page.state() === 'Update existing review', service.told());
}
{
  const [service, page] = begin();
  service.will('lost'); await page.start();
  page.shut(); page.show();
  t('the closed and opened sheet still knows it', page.state() === 'Send again' && /Outcome unknown/.test(page.card()) && !!page.button('Delete pending / withdraw training use'), page.state());
  page.say('legends', 2); page.show(); await page.start();
  t('a chat that went on meanwhile changes that one', same(service.told(), [['axes', 'axes + legends']]), service.told());
}
{
  const [service, page] = begin();
  service.will('lost'); await page.start();
  const next = open(service, page); next.show();
  t('after a reload it is still known', next.state() === 'Send again' && /Outcome unknown/.test(next.card()), next.state());
  await next.start();
  t('and sent again it is still one review', same(service.told(), [['axes']]) && /no changes/.test(next.card()), service.told());
}
{
  const [service, page] = begin();
  service.will('held'); page.start(); await settled();
  t('a page that is left before the answer comes has kept the receipt', page.receipts().length === 1 && page.receipts()[0].status === 'outcome_unknown', page.receipts().length);
  const next = open(service, page); next.show(); await next.start();
  t('so the next page goes on with the same review', same(service.told(), [['axes']]), service.told());
}
{
  const [service, page] = begin();
  service.will('offline'); await page.start();
  const first = page.receipts()[0].receiptId;
  service.will('offline'); await page.start(); service.will('answer', 'offline'); await page.start();
  t('without a connection it waits, however often', page.receipts().length === 1 && page.receipts()[0].receiptId === first && page.state() === 'Send again (can be pressed)', page.receipts().length);
  await page.start();
  t('one that never arrived is handed in with the same identity', same(service.told(), [['axes']]) && service.reviews.has(first), service.told());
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
  const old = page.receipts()[0];
  old.envelope.operationCreatedAt -= 2 * DAY;      // the tab stayed open for two days
  await page.start();
  t('an identity that is too old is replaced, not sent for ever', same(service.told(), [['axes']]) && !service.reviews.has(old.receiptId) && page.state() === 'Update existing review', service.told());
}
{
  const [service, page] = begin();
  service.will('silent'); page.start(); await settled();
  t('without an answer the button waits', page.state() === 'Submitting…', page.state());
  page.waits.splice(0).forEach((over) => over()); await settled();
  t('but not longer than a minute', page.state() === 'Send again (can be pressed)' && /Outcome unknown/.test(page.card()), page.state());
  await page.start();
  t('and then it is still one review', same(service.told(), [['axes']]) && page.state() === 'Update existing review', service.told());
}
for (const [what, how, words] of [['a refusal of the second try', ['answer', 429], /failed.*same one/], ['something in between that knows nothing', [404, 404], /failed.*same one/], ['a text that is not accepted', ['answer', 422], /rejected/]]) {
  const [service, page] = begin();
  service.will('late'); await page.start(); const first = page.receipts()[0].receiptId;
  service.will(...how); await page.start();
  t(`${what} is told, and the first one is not forgotten`, page.state() === 'Send again (can be pressed)' && words.test(page.card()) && page.receipts()[0].receiptId === first, [page.state(), page.card()]);
  await service.letGo(); await page.start();
  t(`${what}: when the first one comes after all, it is still one review`, same(service.told(), [['axes']]), service.told());
}
for (const [status, words] of [[422, /rejected/], [429, /failed/], [413, /failed/]]) {
  const [service, page] = begin();
  service.will(status); await page.start();
  t(`refused with ${status}: nothing is kept, and that is said`, page.receipts().length === 0 && words.test(page.card()) && page.state() === 'Submit for review (can be pressed)', [page.state(), page.card()]);
}
{
  const [service, page] = begin();
  await page.start(); service.will('offline'); page.say('legends', 2); page.show(); await page.start();
  t('a change that did not arrive leaves the review as it is', page.state() === 'Update existing review (can be pressed)' && /No new review was opened/.test(page.card()), page.state());
  await page.start();
  t('and goes to the same review with the next press', same(service.told(), [['axes', 'axes + legends']]), service.told());
}
{
  const [service, page] = begin();
  await page.start(); [...service.reviews.values()][0].state = 'eligible'; await page.start();
  t('a review that has ended is not changed any more', /no longer open/.test(page.card()) && page.state() === 'Submit for review (can be pressed)', page.card());
  await page.start();
  t('what comes after it is a new review', service.reviews.size === 2, service.told());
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
  t('withdrawing one leaves the other', same([...service.reviews.values()].map((row) => row.state), ['quarantined', 'deleted']) && page.state() === 'Update existing review' && page.receipts().length === 1, page.state());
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
  t('it can be withdrawn, and nothing else is', same([...service.reviews.values()].map((row) => row.state), ['deleted', 'quarantined']) && page.state() === 'Update existing review', page.state());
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
  t('also with "Forget all"', page.state() === 'Submit for review' && page.card() === '' && service.reviews.size === 2, [page.state(), page.card()]);
}
{
  const [service, page] = begin();
  service.will('lost'); await page.start();
  page.go('chat-2', [{ role: 'user', text: 'Q', ts: 9 }, { role: 'assistant', text: 'maps', ts: 9 }]); page.show(); await page.start();
  page.sheet._setWorkspaceTab('activity');
  const [earlier] = page.sheet.querySelectorAll('.ai-assistant-panel-feedback-activity-card').filter((one) => /Outcome unknown/.test(one.textContent));
  t('"Activity" lists one with an unknown outcome', !!earlier, page.receipts().length);
  await earlier.all((el) => el.textContent === 'Manage')[0].click(); await settled();
  t('one of an earlier chat can be managed', /not for what is selected/.test(page.card()) && page.state() === 'Update existing review', [page.state(), page.card()]);
  await page.press('Delete pending / withdraw training use');
  t('and withdrawn, without the one of this chat', same([...service.reviews.values()].map((row) => row.state), ['deleted', 'quarantined']) && page.state() === 'Update existing review' && page.receipts().length === 1, page.state());
}
{
  const [service, page] = begin();
  service.will('lost'); await page.start(); await page.press('↻ Check status');
  t('"Check status" finds one that has arrived', page.state() === 'Update existing review (can be pressed)' && /Submitted for review.*IN REVIEW/.test(page.card()), [page.state(), page.card()]);
}
{
  const [service, page] = begin();
  service.will('offline'); await page.start(); await page.press('↻ Check status');
  t('and says of one that has not that nothing was submitted', page.state() === 'Send again (can be pressed)' && /nothing was submitted/.test(page.card()), page.card());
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

console.log(`\n${pass} passed, ${fail} failed`);
if (fail) process.exit(1);
