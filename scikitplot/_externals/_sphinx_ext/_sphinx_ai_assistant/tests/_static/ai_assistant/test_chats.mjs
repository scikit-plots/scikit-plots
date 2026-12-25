// Chats: started, put away, opened again, renamed, found and deleted, in the three
// places where a reader can keep them, and with two tabs at once.
import fs from 'node:fs';
import vm from 'node:vm';
import { database } from './_browser_database.mjs';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, got, want = true) {
  if (JSON.stringify(got) === JSON.stringify(want)) { console.log('ok - ' + name); pass++; }
  else { console.error('not ok - ' + name + ': ' + JSON.stringify(got) + ' instead of ' + JSON.stringify(want)); fail++; }
}
function between(a, b) { const from = js.indexOf(a), to = js.indexOf(b, from); if (from < 0 || to < 0) throw new Error('not found: ' + a); return js.slice(from, to); }
function take(name) {
  const from = js.search(new RegExp('^    (?:async )?function ' + name + '\\(', 'm'));
  if (from < 0) throw new Error('not found: ' + name);
  const line = js.slice(from, js.indexOf('\n', from));
  return /\}$/.test(line) ? line + '\n' : js.slice(from, js.indexOf('\n    }\n', from) + 7);
}
const SOURCE = [
  between('    // ── Where chats are kept ──', '    /** Safely read sessionStorage'), between('    // ── Chats ──', '    /**\n     * Build the flat ``records`` array'),
  between('    var _SECRET_PATTERNS = [', '\n    ];') + '\n    ];\n', between("    var _DEVICE_DB = '", '    var _ANSWER_FILE_MAX_BYTES'),
  between('    var _deviceWork = ', '    /** The mark that this browser holds something'), '    var _deviceMarked = false;\n',
  between("    var _CONVERSATION_ID_KEY = '", '    /**'), between('    var _CHATS_TO_SEARCH = ', '\n'), between('    var _KEEP_ASKED_KEY = ', '\n'),
  ...['_safeInt', '_redactSecrets', '_privatePlaces', '_withoutPlaces', '_countPlaces', '_withoutEscapes', '_ssGet', '_ssSet', '_ssDel', '_newConversationId', '_getConversationId', '_rotateConversationId',
    '_messagesToKeep', '_saveTranscript', '_saveTranscriptInTab', '_loadTranscript', '_messagesFrom', '_persistenceRestoredShortfall', '_sayShortfall', '_onDevice', '_deviceMark', '_deviceMayHold', '_filesOfChats',
    '_tidyDevice', '_unkeepAnswerFiles', '_answerFileKeys', '_waitsForFile', '_chatPlaceText', '_bindChats', '_withVersions', '_askWhereToKeep'].map(take),
].join('\n');

const DAY = 24 * 3600 * 1000;
let now = Date.UTC(2026, 11, 24, 12);
class Clock extends Date { constructor(...given) { super(...(given.length ? given : [now])); } static now() { return now; } }

const browser = () => ({ rows: null, last: Promise.resolve(), writes: 0, local: {}, pages: [] });
const storage = (map, room = () => Infinity, changed = () => {}) => ({
  getItem: (key) => (key in map ? map[key] : null), removeItem: (key) => { delete map[key]; },
  setItem: (key, value) => {
    const size = Object.entries({ ...map, [key]: value }).reduce((sum, [k, v]) => sum + k.length + v.length, 0);
    if (size > room()) throw new Error('QuotaExceededError');
    map[key] = String(value); changed(key);
  },
});

/** A page of a site in a tab. Pages of one browser share its `disk`; pages of one tab share its `tab`. */
function page(disk, tab = {}, options = {}) {
  const on = {}, said = [], drawn = [], sent = [];
  const c = vm.createContext({
    console, structuredClone, performance, Array, Date: Clock, navigator: { storage: { persist: () => { disk.asked = true; return Promise.resolve(true); } } },
    window: { indexedDB: database(disk), addEventListener: (name, f) => { on[name] = f; } },
    localStorage: storage(disk.local, () => disk.room ?? Infinity, (key) => disk.pages.forEach((other) => { if (other !== c && other.on.storage) other.on.storage({ key }); })),
    sessionStorage: storage(tab, () => tab.room || Infinity),
    document: { visibilityState: 'visible', getElementById: () => null, addEventListener: (name, f) => { on[name] = f; } },
    _cfg: () => ({ project: 'docs', panelKeepChats: 'tab', ...options }), _storageScope: options.scope || '', _sessionId: 'S' + (++page.count),
    showNotification: (text) => said.push(text), showProblem: (text) => said.push(text), CustomEvent: class { constructor(name, more) { Object.assign(this, { name }, more); } }, _dispatchAssistantEvent: (event) => sent.push(event.detail.conversationId),
    _TRANSCRIPT_KEY: 'transcript', _TRANSCRIPT_COUNT_KEY: 'count', _DRAFT_KEY: 'draft', _FEEDBACK_STATE_KEY: 'ratings', _PINNED_PAGE_CONTEXT_KEY: 'pages', _ACTIVE_FEEDBACK_REVIEW_KEY: 'review',
    _CURRENT_PAGE_CONTEXT_EXCLUSIONS_KEY: 'left-out', _ACTIVE_CONTRIBUTION_REVIEW_KEY: 'given', _TURN_RESOURCE_PERSIST_MAX_ITEMS: 24,
    _transcript: [], _feedbackStore: {}, _feedbackGivenSet: new Set(), _pinnedPageContexts: [], _pageContextConversationGeneration: 0, running: false,
    _loadPinnedPageContexts() {}, _loadCurrentPageContextExclusions() {}, _saveCurrentPageContextExclusions() {}, _renderComposerAttachments() {}, _persistenceReportHealthy() {},
    _persistenceReportUnavailable: (why) => said.push(why), _compactTurnResourceManifest: () => ({ totalCount: 0 }), _sanitizeTurnResourceManifest: () => ({ totalCount: 0 }),
    _activityRestoreSummary: () => null, _answerEndMark: (end) => end, _answerFileMeta: (file) => file, _currentContextPageTitle: () => options.page || 'Calibration', _currentContextPageUrl: () => 'https://docs.example/c.html',
    _setQuestionWaits() {}, _versions: new WeakMap(), _editedTexts: new WeakMap(), _composerAfterAnswer() {}, _releaseAllTurnResourceRuntime() {}, _currentPageContextActive: () => false,
    _answerRuns: () => c.running, _drawn: drawn,
    _chatPart: (tag, cls, text) => { const node = { children: [], text, setAttribute() {}, remove() { node.gone = true; }, append(...more) { node.children.push(...more); } }; return node; },
    _chatButton: (cls, text, press) => ({ text, press }), ask() { c._askWhereToKeep({ appendChild: (node) => c.show(node) }); },
    _endRunningAnswer(reason) { if (c.running && reason !== 'conversation-cleared') c._transcript.push({ role: 'assistant', text: 'What had arr', end: 'stopped', ts: now }); c.running = false; },
  });
  vm.runInContext(SOURCE + `
    function _ratingsToKeep() { return Object.assign({}, _feedbackStore); }
    function _saveRatingsInTab() { if (_persistEnabled()) _ssSet(_FEEDBACK_STATE_KEY, JSON.stringify(_feedbackStore)); }
    function _saveFeedbackState() { _saveRatingsInTab(); _keepOpenChat(); }
    function _loadFeedbackState() { _feedbackStore = JSON.parse(_ssGet(_FEEDBACK_STATE_KEY) || '{}'); }
    function _takeRatings(ratings) { _feedbackStore = ratings; }
    function _pinnedPagesToKeep() { return _pinnedPageContexts.slice(); }
    function _mergePinnedPageContextSets(pages) { return pages.slice(); }
    function _savePinnedPagesInTab() { if (_persistEnabled()) _ssSet(_PINNED_PAGE_CONTEXT_KEY, JSON.stringify(_pinnedPageContexts)); }
    function _savePinnedPageContexts() { _savePinnedPagesInTab(); _keepOpenChat(); }
    function _forgetAnswerFiles(entries) { _unkeepAnswerFiles(_answerFileKeys(entries)); }`, c);
  Object.assign(c, { on, said, sent,
    say(text, answer = 'An answer.', more = {}) { now += 1000; c._transcript.push({ role: 'user', text, ts: now }); c._saveTranscript(); now += 1000; c._transcript.push({ role: 'assistant', text: answer, ts: now, ...more }); c._saveTranscript(); },
    async titles() { return (await c._otherChats()).map((head) => head.title); }, async heads() { return c._otherChats(); }, texts: () => c._transcript.map((one) => one.text),
    async done() { for (let i = 0; i < 4; i++) { await c._deviceWork; await new Promise((r) => setTimeout(r, 4)); } } });
  // Every page listens; the chat of the tab is read when the panel is opened.
  c._bindChats();
  if (!options.closed) { c._loadTranscript(); c._loadFeedbackState(); c._lookAtOpenChat(); }
  // The page before this one in the tab hears nothing any more.
  disk.pages = disk.pages.filter((other) => other.tab !== tab).concat([Object.assign(c, { tab })]);
  return c;
}
page.count = 0;
/** What the next page of a tab would show, without going there. */
function next(disk, tab, options) { const one = page(disk, { ...tab }, options); disk.pages.pop(); return one; }
const stored = (disk) => (disk.rows ? [...disk.rows.heads.values()].filter((head) => !head.gone) : []);

// ── In the tab, as without any choice ────────────────────────────────────
let disk = browser(), tab = {}, a = page(disk, tab);
await a.done();
t('nothing is opened or written for a reader who asked nothing', [disk.rows, Object.keys(tab)], [null, []]);
a.say('How do I plot\n a curve?'); a._feedbackStore = { 0: { ratingValue: 1 } }; a._saveFeedbackState(); a._pinnedPageContexts = [{ sourceUrl: 'p' }]; a._savePinnedPageContexts();
const first = a._getConversationId();
a._startNewChat();
t('a new chat is empty', [a._transcript, a._pinnedPageContexts, a._feedbackStore], [[], [], {}]);
t('the one that was open is in the list, with its question as title', await a.titles(), ['How do I plot a curve?']);
t('with its page, its time and the number of questions', (({ page: p, changed, questions }) => [p.title, changed, questions])((await a.heads())[0]), ['Calibration', now, 1]);
t('a new chat has a new identity', a._conversationId !== first && a.sent[0] === a._conversationId);
a._startNewChat();
t('an empty chat is not listed', (await a.titles()).length, 1);
a.say('Second?');
t('opening one gives true', await a._openKeptChat(first));
t('it is there again, with its ratings and pinned pages', [a.texts()[0], a._feedbackStore, a._pinnedPageContexts], ['How do I plot\n a curve?', { 0: { ratingValue: 1 } }, [{ sourceUrl: 'p' }]]);
t('under its own identity, so its shared link belongs to it', a.sent.at(-1), first);
t('the other one waits now, and no chat is there twice', await a.titles(), ['Second?']);
t('the open one goes along to the next page', next(disk, tab).texts()[0], 'How do I plot\n a curve?');
t('and so does the list', await next(disk, tab).titles(), ['Second?']);
t('another tab has neither', [page(disk).texts(), await page(disk).titles()], [[], []]);
t('nothing of it is on the device', disk.rows, null);
a.running = true; a._startNewChat();
t('an answer that is being written is kept as far as it came', (await a._readChat(first)).body.messages.at(-1).end, 'stopped');

// ── Versions of a question ───────────────────────────────────────────────
{
  const p = page(browser()), id = () => p._getConversationId();
  p.say('Which plot?');
  const asked = p._transcript[0], set = { all: [{ turns: [{ role: 'user', text: 'Which?', ts: 1 }, { role: 'assistant', text: '', ts: 2, file: { key: 'old-video' } }] }, null], at: 1 }, one = id();
  p._versions.set(asked, set); p._editedTexts.set(asked, 'Which plot shows');
  p._startNewChat(); p.say('Else?');
  await p._openKeptChat(one);
  t('a chat that is opened again has its other versions, and a change that was not sent', [p._versions.get(p._transcript[0]) === set, p._editedTexts.get(p._transcript[0])], [true, 'Which plot shows']);
  t('and only at the question they belong to', p._versions.has(p._transcript[1]), false);
  p._startNewChat();
  const gone = []; p._forgetAnswerFiles = (entries) => gone.push(...entries.filter((entry) => entry.file).map((entry) => entry.file.key));
  await p._deleteChats((await p._otherChats()).filter((head) => head.id === one));
  t('a deleted chat takes the files of its other versions along', gone, ['old-video']);
  p.say('Third?'); const third = id(); p._versions.set(p._transcript[0], set);
  await p._deleteChats([p._openChatHead()]);
  t('also when it is the open one', [id() !== third, gone], [true, ['old-video', 'old-video']]);
  p.say('Fourth?'); const fourth = id(); p._versions.set(p._transcript[0], set); p._startNewChat();
  const kept = await p._readChat(fourth); kept.body.messages[0].ts += 1; p._tabShelf.put(kept);
  await p._openKeptChat(fourth);
  t('a question that another tab has changed gets no version of the old one', p._versions.has(p._transcript[0]), false);
}

// ── Asked once where to keep them ────────────────────────────────────────
{
  const asks = (p) => { const shown = []; p.show = (node) => shown.push(node); p.ask(); return shown; };
  const disk = browser(), p = page(disk);
  const [box] = asks(p);
  t('the first answer brings the question', box.children[0].text, 'This chat ends with this tab. Keep it on this device?');
  t('it comes once in a browser', [asks(p).length, asks(page(disk)).length], [0, 0]);
  await box.children[2].press();
  t('No is a choice, too', [box.gone, p._chatPlace(), disk.local['ai-assistant-keep-chats-v1']], [true, 'tab', 'tab']);
  const other = browser(), q = page(other); q.say('Keep me');
  await asks(q)[0].children[1].press(); await q.done();
  t('Keep it brings the open chat to the device', [q._chatPlace(), stored(other).map((head) => head.title)], ['device', ['Keep me']]);
  const chosen = browser(); chosen.local['ai-assistant-keep-chats-v1'] = 'tab';
  t('who has chosen is not asked', asks(page(chosen)).length, 0);
  t('nor is anybody where the site does not offer the device', asks(page(browser(), {}, { panelKeepChatsChoices: ['tab', 'none'] })).length, 0);
}

// ── On the device ────────────────────────────────────────────────────────
const copy = page(disk, { ...tab });     // "Duplicate tab" copies the storage of the tab
await a._chooseChatPlace('device');
t('the browser is asked to spare it', disk.asked);
await copy.done();
t('the chats of the tab move there, from two equal tabs once', [stored(disk).length, Object.keys(tab).filter((key) => /chats/.test(key))], [2, []]);
a.say('Third?'); await a.done();
let b = page(disk);
t('the open one is not among the earlier ones', await a.titles(), ['How do I plot a curve?', 'Second?']);
t('another tab finds them, the open one of the first tab too', await b.titles(), ['Third?', 'How do I plot a curve?', 'Second?']);
t('opened there, it is whole', [await b._openKeptChat(first), b.texts().length], [true, 3]);
b.say('And in colour?'); await b.done();
let e = page(disk); await e._openKeptChat(first);
t('what is asked later is there without closing anything', e.texts().at(-2), 'And in colour?');
t('reading writes nothing', await (async () => { const before = disk.writes; await page(disk)._openKeptChat(first); await e.titles(); await e.done(); return disk.writes - before; })(), 0);

// Two tabs with one chat.
e.document.visibilityState = 'hidden';
b.say('From b'); await b.done();
e.document.visibilityState = 'visible'; e.on.visibilitychange(); await e.done();
t('a tab that comes to the front shows what the other one added', e.texts().at(-2), 'From b');
b.say('Seen at once'); await b.done(); await e.done();
t('and one that is beside it at once', e.texts().at(-2), 'Seen at once');
e.document.visibilityState = 'hidden'; b.say('Only b'); await b.done(); e.say('Only e'); await e.done();
let both = await page(disk).heads();
t('when both went on, there are two chats', both.filter((head) => head.title === 'How do I plot a curve?').length, 2);
t('and each has its own end', await Promise.all([b, e].map(async (p) => (await page(disk)._readChat(p._conversationId)).body.messages.at(-2).text)), ['Only b', 'Only e']);
t('the reader is told', e.said, ['You went on with this chat in another tab. Here it is a chat of its own from now on.']);
e.say('Goes on'); await e.done();
t('once', e.said.length, 1);

// Deleted in one tab, open in the other.
e.document.visibilityState = 'visible';
const gone = b._conversationId, shown = b.texts().length > 0;
await e._deleteChats((await e.heads()).filter((head) => head.id === gone)); await b.done();
t('deleted in one tab, it goes from the other', [shown, b.texts(), b.said.at(-1)], [true, [], 'This chat was deleted in another tab.']);
const back = page(disk, { transcript: JSON.stringify([{ role: 'user', text: 'Old', ts: 1 }]), 'ai-assistant-conversation-id': gone, 'ai-assistant-open-chat-v1': '{"title":"Old","page":{},"rev":1}' });
await back.done();
t('and from a tab that slept', back.texts(), []);
const closed = page(disk, { transcript: JSON.stringify([{ role: 'user', text: 'Old', ts: 1 }]), 'ai-assistant-conversation-id': gone }, { closed: true });
closed.on.visibilitychange(); await closed.done();
t('and from one whose panel is closed', [closed.tab.transcript, closed.said], [undefined, []]);
const unaware = page(disk, { transcript: JSON.stringify([{ role: 'user', text: 'Old', ts: 1 }]), 'ai-assistant-conversation-id': gone }, { closed: true });
unaware.document.visibilityState = 'hidden'; unaware._loadTranscript(); unaware.say('Still here?'); await unaware.done();
t('a tab that has not noticed it goes on for itself', unaware.texts().length, 3);
t('nobody writes it again', stored(disk).some((head) => head.id === gone), false);
t('only its number stays, for these tabs', Object.keys(disk.rows.heads.get(gone)).sort(), ['gone', 'id', 'site', 'until']);

// A name.
await e._renameChat((await e.heads())[0], '  My   curve '); await b.titles();
t('a name of the reader', (await e.heads())[0].title, 'My curve');
await e._renameChat(e._openChatHead(), 'Named here'); e.say('More'); await e.done();
t('the open chat keeps its name with the next question', stored(disk).find((head) => head.id === e._conversationId).title, 'Named here');
b = page(disk); const other = (await b.heads()).find((head) => head.id !== e._conversationId); await b._openKeptChat(other.id); b.document.visibilityState = 'hidden';
await e._renameChat(other, 'Named in e'); b.say('More'); await b.done();
t('a name that another tab gave stays', stored(disk).find((head) => head.id === other.id).title, 'Named in e');

// Search.
b._startNewChat(); b.say('Où est le résumé?', 'İstanbul ve ROC'); b._startNewChat(); await b.done();
const all = await b.heads();
for (const [word, hits] of [['resume', 1], ['ISTANBUL roc', 1], ['istanbul curve', 0], ['calibration', all.length], ['  ', all.length]]) t('search: ' + word, (await b._chatsWith(word, all)).length, hits);
e.say('zebra');
t('the open chat is found, too', (await e._chatsWith('zebra', [e._openChatHead()])).length, 1);

// What is left out.
b.say('My key is sk-' + 'a1'.repeat(12) + ' and no more', 'Here: ghp_' + 'b2'.repeat(15)); await b.done();
const kept = JSON.stringify([...disk.rows.bodies.values(), ...disk.rows.heads.values()]);
t('a key is neither in the text nor in the title', /a1a1|b2b2/.test(kept), false);
t('the open chat still has it, for "Ask again"', /a1a1/.test(b.texts()[0]));

// Somebody else's chats at the same address.
const strange = page(disk, {}, { project: 'another' });
t('another documentation at this address does not list them', await strange.titles(), []);
const theirs = [...disk.rows.heads.values()].find((head) => !head.gone), picture = { role: 'assistant', text: 'x', file: { key: 'theirs' } };
theirs.files = ['theirs']; disk.rows.bodies.get(theirs.id).messages.push(picture); disk.rows.files.set('theirs', { key: 'theirs', blob: {}, ts: now });
strange._forgetAnswerFiles = (entries) => { strange.forgot = entries.length; };
await strange._chooseChatPlace('tab'); await strange.done();
t('nor delete them when it stops keeping chats, or their files', [stored(disk).length > 2, strange.forgot], [true, 0]);
disk.rows.bodies.get(theirs.id).messages.pop(); theirs.files = [];
await b._chooseChatPlace('device'); await b.done();

// ── Back to the tab ──────────────────────────────────────────────────────
const openNow = b._conversationId;
await b._chooseChatPlace('tab');
t('the device holds no chat and no trace of one', [[...disk.rows.heads.values()].filter((head) => head.site === 'docs').length, disk.rows.bodies.size], [0, 0]);
t('the open chat goes on in its tab', [b._conversationId, b.texts().length], [openNow, 2]);
b._startNewChat();
t('and is in the list of the tab', (await b.titles()).length, 1);
await b._chooseChatPlace('none');
t('"nowhere": still there on this page', (await b.titles()).length, 1);
t('nothing of it is in the tab', Object.keys(b.tab).length, 0);

tab = {}; disk = browser(); a = page(disk, tab, { panelKeepChats: 'none' });
a.say('One'); a._startNewChat(); a.say('Two'); await a.done();
t('without a place nothing is written', [Object.keys(tab), disk.rows, disk.local], [[], null, {}]);
t('the list lives as long as the page', [await a.titles(), await next(disk, tab, { panelKeepChats: 'none' }).titles()], [['One'], []]);
await a._chooseChatPlace('tab');
t('chosen later, what is on the page goes to the tab', [await next(disk, tab).titles(), next(disk, tab).texts()[0]], [['One'], 'Two']);

// A page whose panel was never opened does not touch the chat of its tab.
disk = browser(); tab = {}; a = page(disk, tab); a.say('One'); b = page(disk, tab, { closed: true }); a = page(disk);
await a._chooseChatPlace('device'); await b.done(); b.on.pageshow({ persisted: true });
t('a choice in another tab leaves a closed panel its chat', JSON.parse(tab.transcript).length, 2);
t('it goes to the device when the panel is opened', await (async () => { const c = page(disk, tab); await c.done(); return stored(disk).length; })(), 1);
b = page(disk, tab, { closed: true }); await a._chooseChatPlace('none'); await b.done();
t('"nowhere" empties it', Object.keys(tab).filter((name) => /transcript|chat/.test(name)), []);

// ── What a site allows ───────────────────────────────────────────────────
disk = browser(); disk.local['ai-assistant-keep-chats-v1'] = 'device';
t('a place that the site does not offer is not used', page(disk, {}, { panelKeepChatsChoices: ['tab', 'none'] })._chatPlace(), 'tab');
t('a wrong setting keeps nothing', page(browser(), {}, { panelKeepChatsChoices: ['none'], panelKeepChats: 'tab' })._chatPlace(), 'none');
t('a site can begin with the device', page(browser(), {}, { panelKeepChats: 'device' })._chatPlace(), 'device');

// ── When it does not work ────────────────────────────────────────────────
disk = browser(); disk.refuses = true; a = page(disk, tab = {}, { panelKeepChats: 'device' });
a.say('One'); await a.done(); a._startNewChat(); a.say('Two'); a._startNewChat(); await a.done();
t('a browser that refuses: the chats stay in the tab', [a._chatPlace(), await a.titles(), await next(disk, tab, { panelKeepChats: 'tab' }).titles()], ['tab', ['Two', 'One'], ['Two', 'One']]);
t('said once', a.said, ['This browser keeps nothing for this site. This chat stays until you close the tab.']);
t('there is nothing to delete then', await a._chooseChatPlace('none').then(() => 'done', () => 'failed'), 'done');
disk = browser(); a = page(disk, tab = {}, { panelKeepChats: 'device' }); a.say('Private'); await a.done(); disk.full = true;
t('a device that does not delete is reported, and the tab forgets all the same',
  [await a._chooseChatPlace('none').then(() => 'done', () => 'failed'), stored(disk).length, 'transcript' in tab], ['failed', 1, false]);
disk = browser(); a = page(disk, tab = {}, { panelKeepChats: 'device' }); a.say('One'); await a.done();
disk.full = true; a.say('Two'); a._startNewChat(); await a.done();
t('a full device: the newer version is in the list, once', [(await a.heads()).map((head) => head.questions), a.said.length], [[2], 1]);
disk.full = false; await a._openKeptChat((await a.heads())[0].id); a.say('Three'); await a.done();
t('with room again it goes on there', [stored(disk).length, stored(disk)[0].questions], [1, 3]);

tab = Object.defineProperty({}, 'room', { value: 6000, writable: true }); a = page(browser(), tab);
for (const n of [1, 2, 3, 4, 5]) { a.say('Chat ' + n, 'x'.repeat(1200)); a._startNewChat(); }
t('a full tab gives up its oldest chats', (await a.titles())[0] === 'Chat 5' && (await a.titles()).length < 5 && (await a.titles()).length > 0);
const before = await a.titles(); a.say('Long', 'x'.repeat(7000)); a._startNewChat();
t('one that has no room at all stays on the page, and the others where they are', [await a.titles(), a.texts()], [['Long', ...before], []]);
t('whole', [await a._openKeptChat((await a.heads()).at(-1).id), a.texts().length], [true, 2]);

disk = browser(); a = page(disk, {}, { panelKeepChats: 'device' });
for (const name of ['Good', 'Bad']) { a.say(name); await a.done(); a._startNewChat(); }
await a.done();
disk.rows.bodies.get((await a.heads())[0].id).messages = [{ role: 'system', text: 'x' }];
t('a damaged chat is not opened, and says so', [await a._openKeptChat((await a.heads())[0].id), a.said], [false, ['This chat is damaged and cannot be opened.']]);
t('the others are', await a._openKeptChat((await a.heads())[1].id));

// "Back" to a page that was kept alive.
tab = {}; disk = browser(); a = page(disk, tab); a.say('One'); b = page(disk, tab); b.say('Two');
a.on.pageshow({ persisted: true });
t('"Back" shows what was said on the next page', a.texts().length, 4);
b._startNewChat(); a.on.pageshow({ persisted: true });
t('and that a new chat was begun there', [a.texts(), await a.titles()], [[], ['One']]);

// A page that is left before it could write.
disk = browser(); tab = {}; a = page(disk, tab, { panelKeepChats: 'device' }); a.say('One'); await a.done();
disk.last = new Promise(() => {}); a.say('Lost?'); disk.last = Promise.resolve();
b = page(disk, tab, { panelKeepChats: 'device' }); await b.done();
t('the next page writes what is missing', stored(disk).map((head) => head.questions), [2]);

// ── What was kept can be read again, however large ───────────────────────
/** A tab with room for *room* letters. */
const tabFor = (room) => Object.defineProperty({}, 'room', { value: room, writable: true });
const letters = (one) => one._transcript.map((entry) => [entry.role, entry.text.length]);
for (const place of ['tab', 'device']) {
  // One long answer, a chat of megabytes, more messages than usual, a text that JSON writes longer.
  for (const [name, turns] of [['one letter', [['?', '!']]], ['a long answer', [['Short?', 'x'.repeat(100001)]]], ['a very long one', [['Short?', 'x'.repeat(3e6)]]],
    ['a long question', [['x'.repeat(100001), 'Yes.']]], ['many long answers', Array(45).fill(['Again?', 'x'.repeat(5e4)])], ['301 questions', Array(301).fill(['?', '!'])],
    ['quotes, lines and half a letter', [['"\n\\'.repeat(4e4), '\ud83d' + '\u0000\u2028'.repeat(6e4)]]]]) {
    const disk = browser(), tab = {}, options = { panelKeepChats: place }, p = page(disk, tab, options);
    p.say(...turns[0]); turns.slice(1).forEach(([text, answer]) => p._transcript.push({ role: 'user', text, ts: ++now }, { role: 'assistant', text: answer, ts: ++now }));
    p._saveTranscript(); await p.done();
    const whole = p.texts(), id = p._getConversationId(), there = page(disk, tab, options); await there.done();
    t(`${place}, ${name}: the next page has it`, [there.texts().every((text, i) => text === whole[i]), there.texts().length], [true, whole.length]);
    there._startNewChat(); await there.done();
    t(`${place}, ${name}: put away and opened again it is whole`, [await there._openKeptChat(id), there.texts().length, there.said], [true, whole.length, []]);
    t(`${place}, ${name}: also on the page after that`, letters(page(disk, tab, options)).length, whole.length);
  }
}

// More than half of the room of a tab: a chat is never there twice.
tab = tabFor(1e4); disk = browser(); a = page(disk, tab); a.say('Large', 'x'.repeat(7000)); const large = a._getConversationId(); a._startNewChat();
t('a large chat that is put away is in the list of the next page', await page(disk, tab).titles(), ['Large']);
a = page(disk, tab); await a._openKeptChat(large);
t('and opened again it goes along to the page after', [letters(page(disk, tab)), a.said], [[['user', 5], ['assistant', 7000]], []]);

// The tab is full, the device is not.
const onDevice = { panelKeepChats: 'device' };
tab = tabFor(1e4); disk = browser(); a = page(disk, tab, onDevice); a.say('One', 'x'.repeat(7000)); await a.done(); a.say('Two', 'y'.repeat(7000)); await a.done();
t('a full tab is no news while the device keeps the chat', a.said, []);
b = page(disk, tab, onDevice); await b.done();
t('the next page has the messages that only the device holds', [letters(b).map((one) => one[1]), b.said], [[3, 7000, 3, 7000], []]);
b.say('Three', 'z'); await b.done();
t('and the next question adds to them, in the same chat', stored(disk).map((head) => [head.questions, disk.rows.bodies.get(head.id).messages.length]), [[3, 6]]);
b.say('Four'); await b.done(); await b._renameChat(b._openChatHead(), 'Mine'); a = page(disk, tab, onDevice); await a.done();
t('also after more of them and a new name', [a.texts().length, a._openChat.title, stored(disk).length], [8, 'Mine', 1]);
{
  // Two tabs went on with it; the one that is full gets a chat of its own.
  const other = page(disk, {}, onDevice); await other._openKeptChat(a._conversationId);
  a.document.visibilityState = 'hidden'; other.say('Other'); await other.done(); a.say('Mine', 'm'); await a.done();
  const again = page(disk, tab, onDevice); await again.done();
  t('a full tab whose chat became one of its own goes on with that one', [again._conversationId === a._conversationId, again.texts().at(-1), again.texts().length], [true, 'm', 10]);
}
tab = tabFor(1e4); disk = browser(); a = page(disk, tab, onDevice); a.say('One', 'x'.repeat(7000)); await a.done();
b = page(disk, tab, onDevice); await b.done(); b.say('Two', 'y'.repeat(7000)); await b.done();
a.on.pageshow({ persisted: true }); await a.done();
t('"Back" shows them, too', [letters(a).map((one) => one[1]), a.said], [[3, 7000, 3, 7000], []]);
tab = tabFor(1e4); disk = browser(); a = page(disk, tab, onDevice); a.say('One', 'x'.repeat(4000)); await a.done(); disk.full = true;
a.say('Two', 'y'.repeat(3000)); await a.done();
t('a full device: it stays in the tab', a.said, ['There is no more room on this device. This chat stays until you close the tab.']);
a.say('Three', 'z'.repeat(3000)); await a.done();
t('when the tab is full, too, that is said', a.said.slice(1), ['quota']);
b = page(disk, tab, onDevice); await b.done();
t('the newer one of both is read, and what is missing is said', [b.texts().length, b.said[0]], [5, 'The last message of this chat could not be kept: the storage of this browser was full.']);
await b._lookAtOpenChat(); await b.done();
t('once, and that the device is still full', b.said.slice(1), ['There is no more room on this device. This chat stays until you close the tab.']);
tab = tabFor(1e4); disk = browser(); a = page(disk, tab, onDevice); disk.full = true; a.say('One', 'x'.repeat(2e4)); await a.done();
t('no room anywhere: nobody is told that it stays until the tab is closed', a.said, ['quota']);

// The tab is full, and there is no device.
tab = tabFor(1e4); a = page(browser(), tab); a._getConversationId(); a.say('One', 'x'.repeat(7000)); a.say('Two', 'y'.repeat(7000));
t('a full tab is said', a.said, ['quota']);
b = page(browser(), tab);
t('the next page says how many messages are missing', [b.texts().length, b.said], [3, ['The last message of this chat could not be kept: the storage of this browser was full.']]);
a.on.pageshow({ persisted: true });
t('"Back" to the page that still has them keeps them', a.texts().length, 4);

// Damaged.
for (const bad of ['{"half":', '{}', '[{"role":"system","text":"x"}]', '[{"role":"user"}]', '[null]']) {
  tab = { transcript: bad, 'ai-assistant-conversation-id': 'x', 'ai-assistant-open-chat-v1': '{"title":"Old","page":{},"rev":1}' }; a = page(browser(), tab);
  t('a damaged chat of the tab goes, and that is said: ' + bad, [a.texts(), Object.keys(tab).filter((key) => key !== 'ai-assistant-conversation-id').length, a.said], [[], 0, ['The chat of this tab was damaged and could not be opened.']]);
}
t('an empty tab is no damage', page(browser(), {}).said, []);

// A video that is still being made.
disk = browser(); a = page(disk, {}, { panelKeepChats: 'device' }); a.say('A film', 'Video', { file: { key: 'film', job: { id: 'j' } } }); a._startNewChat(); await a.done();
t('a chat says that it waits for a video', (await a.heads())[0].waits);
await a._changeHead((await a.heads())[0].id, { waits: false });
t('and that it does not any more, also in another tab', (await page(disk).heads())[0].waits, false);
t('a chat that is not there any more says so', [await a._openKeptChat('x'), a.said.at(-1)], [false, 'This chat is not here any more.']);
disk = browser(); a = page(disk, {}, { panelKeepChats: 'device' }); a.say('Whole'); a._startNewChat(); a.say('Damaged'); a._startNewChat(); await a.done();
const [hurt] = await a.heads(); disk.rows.bodies.set(hurt.id, { id: hurt.id, messages: 'x' });
t('a damaged chat is found by its name and stops no search', [(await a._chatsWith('damaged', await a.heads())).length, (await a._chatsWith('whole', await a.heads())).length], [1, 1]);

// ── What goes by itself ──────────────────────────────────────────────────
const file = (n) => ({ key: n, type: 'image/png' });
disk = browser(); a = page(disk, {}, { panelKeepChats: 'device', panelKeepChatsDays: 30 });
a.say('With a picture', 'Image', { file: file('pic') }); await a.done();
for (const key of ['pic', 'loose']) disk.rows.files.set(key, { key, blob: {}, ts: now });
now += 2 * DAY; b = page(disk, {}, { panelKeepChats: 'device' }); b._tidyDevice(); await b.done();
t('a file of a kept chat stays, another goes after a day', [...disk.rows.files.keys()], ['pic']);
now += 27 * DAY; b._tidyDevice(); await b.done(); t('a chat stays for the days that the site set', stored(disk).length, 1);
now += 2 * DAY; b._tidyDevice(); await b.done(); b._tidyDevice(); await b.done();
t('then it goes, with its file and the mark', [stored(disk).length, disk.rows.bodies.size, disk.rows.files.size, disk.local['ai-assistant-v1']], [0, 0, 0, undefined]);
a = page(disk); const opened = disk.opened; a._tidyDevice(); await a.done(); t('a device without the mark is not opened', disk.opened, opened);
disk = browser(); a = page(disk, {}, { panelKeepChats: 'device', panelKeepChatsDays: 90 }); a.say('Kept for long'); await a.done();
b = page(disk, {}, { panelKeepChats: 'device', panelKeepChatsDays: 7 }); b._tidyDevice(); await b.done(); now += 6 * DAY; b._tidyDevice(); await b.done();
const stays = stored(disk).length; now += 2 * DAY; b._tidyDevice(); await b.done();
t('a site that keeps chats for a shorter time keeps the older ones for that time, too', [stays, stored(disk).length], [1, 0]);
disk = browser(); a = page(disk, {}, { panelKeepChats: 'device', panelKeepChatsDays: 90 }); a.say('Of another site'); await a.done();
b = page(disk, {}, { panelKeepChats: 'device', panelKeepChatsDays: 7, scope: 'other' }); b._tidyDevice(); await b.done();
t('and leaves those of a site beside it alone', Math.round((stored(disk)[0].until - now) / DAY), 90);

// Half a change.
disk = browser(); a = page(disk, {}, { panelKeepChats: 'device' }); a.say('Before'); await a.done();
t('a change that breaks off leaves everything as it was', [await a._onDevice(['heads', 'bodies'], 'readwrite', (db) => { db.heads.put({ id: 'half' }); throw new Error('broken off'); }).catch((error) => error.message),
  (await a.done(), disk.rows.heads.has('half')), stored(disk).length], ['broken off', false, 1]);

// A full storage takes neither the mark nor the choice.
disk = Object.assign(browser(), { room: 0 }); a = page(disk, {}, { panelKeepChats: 'device' }); a.say('With a full storage'); await a.done();
b = page(disk, {}, { panelKeepChats: 'device' });
const row = (await b.heads())[0]; await b._renameChat(row, 'Another name');
t('chats on the device are found, named, searched and opened without the mark',
  [await b.titles(), (await b._chatsWith('storage', await b.heads())).length, await b._openKeptChat(row.id), b.texts().length], [['Another name'], 1, true, 2]);
b = page(disk, {}, { panelKeepChats: 'device' }); await b._chooseChatPlace('tab');
t('and are deleted when the reader leaves the device', stored(disk).length, 0);
disk = browser(); a = page(disk); a._deviceMark(true); disk.rows = { heads: new Map(), bodies: new Map(), files: new Map() };
for (let i = 0; i < 1010; i++) disk.rows.heads.set('c' + i, { id: 'c' + i, site: 'docs', title: 't', changed: i, until: now + DAY, files: [] });
a._tidyDevice(); await a.done();
t('more than a thousand chats: the oldest go', [stored(disk).length, disk.rows.heads.has('c9'), disk.rows.heads.has('c10')], [1000, false, true]);
disk.local['ai-assistant-images'] = '1'; a._tidyDevice();
t('the database of an earlier version is removed', [disk.dropped, 'ai-assistant-images' in disk.local], ['ai-assistant-images', false]);

// Files of deleted chats, and of two chats that show the same one.
disk = browser(); a = page(disk, {}, { panelKeepChats: 'device' });
a.say('One', 'Image', { file: file('one') }); await a.done(); a._startNewChat(); a.say('Two', 'Image', { file: file('two') }); await a.done(); a._startNewChat(); await a.done();
for (const key of ['one', 'two']) disk.rows.files.set(key, { key, blob: {}, ts: now });
const twin = structuredClone((await a.heads())[0]); disk.rows.heads.set('twin', { ...twin, id: 'twin' }); disk.rows.bodies.set('twin', { ...disk.rows.bodies.get(twin.id), id: 'twin' });
await a._deleteChats(await a.heads().then((heads) => heads.filter((head) => head.id !== 'twin'))); await a.done();
t('a deleted chat takes its file along, unless another one shows it', [...disk.rows.files.keys()], ['two']);
await a._deleteChats(await a.heads()); await a.done();
t('delete all leaves nothing that was said', [stored(disk).length, disk.rows.bodies.size, disk.rows.files.size], [0, 0, 0]);

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
