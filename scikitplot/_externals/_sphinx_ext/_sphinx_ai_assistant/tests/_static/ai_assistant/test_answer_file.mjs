// Answers that are files, images and speech: what is asked, what is kept, and when it goes.
import fs from 'node:fs';
import vm from 'node:vm';
import { database } from './_browser_database.mjs';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, got, want) { if (got === want) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name + ': ' + got); fail++; } }
const TABLE = js.indexOf("    var _ANSWER_KINDS = {"), STORE = js.indexOf('    var _MODEL_STORE = (function () {');
const from = js.indexOf("    /** Characters that take about as long"), to = js.indexOf('    /** Return the canonical runtime model list used by quick switching. */');
const DAY = 24 * 3600 * 1000, HERE = 'https://proxy.example', local = {};
const later = (f) => queueMicrotask(() => queueMicrotask(f));

/** The browser's database; its files are the rows of the plain object `disk`. */
function browserStore(disk, broken) {
  let files = new Map(Object.entries(disk));
  const rows = { heads: new Map(), bodies: new Map(), get files() { return files; },
    set files(now) { files = now; Object.keys(disk).forEach((key) => { delete disk[key]; }); Object.assign(disk, Object.fromEntries(now)); } };
  return database({ rows, last: Promise.resolve(), writes: 0, refuses: broken });
}

function page(disk, options = {}) {
  const said = [], sent = [], shown = [];
  const c = vm.createContext({
    _mic: { wanted: false }, _withVersions: (entries) => entries, _CHATS_MAX: 1000, _DAY_MS: DAY, _chatDays: () => 90, _chatPlace: () => 'tab', _chatSite: () => '', _deviceRefused: false, _otherChats: async () => options.chats || [], _changeHead: async (id, change) => { (c.changed = c.changed || []).push([id, change]); }, _readChat: async (id) => options.bodies[id],
    window: { indexedDB: browserStore(disk, options.broken) }, setTimeout, Date, URL: { createObjectURL: () => 'blob:x', revokeObjectURL() {} },
    localStorage: { getItem: (k) => local[k] ?? null, setItem: (k, v) => { local[k] = v; }, removeItem: (k) => { delete local[k]; } },
    document: { getElementById: () => null }, crypto: globalThis.crypto, _persistEnabled: () => options.remember !== false,
    _safeInt: (v, min, max, other) => (Number.isInteger(v) && v >= min && v <= max ? v : other), showNotification: (m) => said.push(m), showProblem: (m) => said.push(m),
    _panelTurnEnsureActive() {}, _activityAddStep() {}, _capsOrigin: (u) => new URL(u).origin, _responseFailureError: async (r) => Object.assign(new Error('refused'), { code: r.code }),
    FileReader: class { readAsDataURL(b) { this.result = 'data:' + b.name; later(() => this.onload()); } },
    createImageBitmap: async (b) => { if (b.bad) throw new Error('bad'); return { width: 4, height: 3, close() {} }; },
    _appendPanelMessage: (text, role, record, meta) => shown.push([text, role, meta]),
    _fetch: async (url, o) => { sent.push([url, o]); if (options.replies) { const r = options.replies.shift(); if (!r) throw new Error('no network'); return r; } const b = options.blob || { size: 9, name: 'new' }; return { ok: true, headers: { get: () => options.type || 'image/png; charset=x' }, blob: async () => b }; },
    clearTimeout, Blob: class { constructor(parts, o) { Object.assign(this, parts[0], { type: o.type }); } }, _transcript: [], _saveTranscript: () => { c.saved = JSON.stringify(c._transcript); },
    _ownKeyFor: (provider, origin) => (c.key !== '' && origin === HERE ? c.key ?? 'k' : ''), _providerNameOf: (id) => id, _CONTROL_RESPONSE_MAX_BYTES: 9,
    _requestFailureDisplayText: (e) => e.code || 'down', _readResponseJsonBounded: async (r) => r.json(),
    _getActiveModel: () => c.active, _cfg: () => ({}), active: { own_key: 'gemini', answers: 'image' }, _renderComposerAttachments() {},
  });
  vm.runInContext(js.slice(TABLE, js.indexOf('\n    // ', TABLE)) + js.slice(from, to), c);
  return Object.assign(c, { said, sent, shown });
}
const key = (n) => n.repeat(32), settle = () => new Promise((r) => setTimeout(r, 30));
const code = async (p) => { try { await p; return 'nothing'; } catch (e) { return e.code || e.message; } };
const make = (p, text, more) => p._ownKeyFile(text, { model: 'm', own_key: 'gemini', answers: 'image', ...more }, HERE + '/v1/chat/completions', { headers: { 'X-Model-Key': 'k' }, redirect: 'error' }, {}, null, {});

let disk = {}, p = page(disk);
await make(p, 'A fox');
const [url, options] = p.sent[0], [text, role, meta] = p.shown[0];
t('the proxy that has the key is asked', url, HERE + '/v1/own-key/image');
t('only the description is sent', options.body, '{"model":"m","prompt":"A fox"}');
t('no redirect takes the key along', options.redirect, 'error');
t('the answer has words for copies', text + role, 'Image: A foxassistant');
t('its size is known before it loads', [meta.file.width, meta.file.height].join(), '4,3');
t('the image is kept', Object.keys(disk).join(), meta.file.key);
t('its name cannot be guessed', /^[a-f0-9]{32}$/.test(meta.file.key), true);
t('the next page still has it', !!(await page(disk)._answerFile(meta.file.key)), true);

p._setImageToChange({ key: meta.file.key });
await make(p, 'At night');
t('the chosen image goes along', JSON.parse(p.sent[1][1].body).image, 'data:new');
await make(p, 'Another');
t('but only once', JSON.parse(p.sent[2][1].body).image, undefined);
p._setImageToChange({ key: key('0') });
t('a lost image is no reason to pay for a new one', (await code(make(p, 'x'))) + p.sent.length, 'AI_IMAGE_GONE3');
t('a text that is too long is not sent', (await code(make(p, 'x'.repeat(12001)))) + p.sent.length, 'AI_IMAGE_TEXT_TOO_LONG3');
t('a web page is no image', await code(make(page({}, { type: 'text/html' }), 'x')), 'OWN_KEY_MEDIA_UNREADABLE');
t('an SVG is no image', await code(make(page({}, { type: 'image/svg+xml' }), 'x')), 'OWN_KEY_MEDIA_UNREADABLE');
t('broken bytes are no image', await code(make(page({}, { blob: { size: 9, bad: true } }), 'x')), 'OWN_KEY_MEDIA_UNREADABLE');
t('nor is something huge', await code(make(page({}, { blob: { size: 1e9 } }), 'x')), 'OWN_KEY_MEDIA_UNREADABLE');

p = page(disk); p._forgetAnswerFiles([{ file: meta.file }, {}, null]); await settle();
t('a cleared conversation takes its image along', meta.file.key in disk, false);
t('and no other', Object.keys(disk).length, 2);

disk = { [key('a')]: { key: key('a'), ts: Date.now() - DAY - 1 }, [key('b')]: { key: key('b'), ts: Date.now() - DAY + 60000 } };
page(disk)._tidyDevice(); await settle();
t('a day later an image goes, not before', Object.keys(disk).join(), key('b'));
disk[key('b')].ts = 0; page(disk)._tidyDevice(); await settle();
t('with the last one the mark goes', 'ai-assistant-v1' in local, false);
let opened = 0; p = page({}); p.window.indexedDB = { open() { opened++; return {}; } }; p._tidyDevice(); await settle();
t('without images the store is never opened', opened, 0);

disk = {}; p = page(disk, { remember: false }); await make(p, 'A fox');
t('a conversation that is not remembered leaves nothing', Object.keys(disk).length + p.shown.length, 1);
p = page({}, { broken: true }); await make(p, 'A fox');
t('an image that cannot be kept is shown, and said', p.shown.length + ' ' + /Download it/.test(p.said[0]), '1 true');

const good = { key: key('a'), type: 'image/png', size: 5, width: 6, height: 7 };
t('a stored note is read back', JSON.stringify(p._answerFileMeta({ ...good, url: 'javascript:1' })), JSON.stringify(good));
t('a strange key is not', p._answerFileMeta({ ...good, key: '../x' }), undefined);
t('nor a strange type', p._answerFileMeta({ ...good, type: 'image/svg+xml' }), undefined);
t('nor nothing', p._answerFileMeta(null), undefined);
p.active = { own_key: 'gemini', answers: 'constructor' };
t('a strange kind is text', p._answerKind(), '');
p.active = { own_key: 'gemini' };
t('a text model gets the page', p._answerKind(), '');
p.active = { answers: 'image' };
t('so does a model of the site', p._answerKind(), '');

// The store reads the table while the script loads; without it every added model is lost.
t('the table stands before the store of models', TABLE > 0 && TABLE < STORE, true);

// Speech: the same way, with a voice and without an image.
disk = {}; p = page(disk, { type: 'audio/wav' });
const speak = (q, text, more) => make(q, text, { answers: 'speech', ...more });
p._setImageToChange({ key: key('0') });
await speak(p, 'Hello there', { voice: 'Kore' });
t('speech has its own address', p.sent[0][0], HERE + '/v1/own-key/speech');
t('the text and the voice are sent, an image never', p.sent[0][1].body, '{"model":"m","text":"Hello there","voice":"Kore"}');
t('its words for copies', p.shown[0][0], 'Audio: Hello there');
t('the voice stays with it', JSON.stringify(p._answerFileMeta(p.shown[0][2].file)), JSON.stringify({ key: p.shown[0][2].file.key, type: 'audio/wav', size: 9, voice: 'Kore' }));
t('it is kept as an image is', Object.keys(disk).join(), p.shown[0][2].file.key);
await speak(p, 'Hi'); t('without a voice none is named', p.sent[1][1].body, '{"model":"m","text":"Hi"}');
t('a page is no speech', await code(speak(page({}, { type: 'text/html' }), 'x')), 'OWN_KEY_MEDIA_UNREADABLE');
t('nor is an image', await code(speak(page({}), 'x')), 'OWN_KEY_MEDIA_UNREADABLE');
t('nor speech an image', await code(make(page({}, { type: 'audio/wav' }), 'x')), 'OWN_KEY_MEDIA_UNREADABLE');
t('a long text is not sent', (await code(speak(p, 'x'.repeat(4001)))) + p.sent.length, 'AI_SPEECH_TEXT_TOO_LONG2');
t('Chinese takes three times as long', (await code(speak(p, '\u8a9e'.repeat(1334)))) + p.sent.length, 'AI_SPEECH_TEXT_TOO_LONG2');
t('and may fill the time', await code(speak(p, '\u8a9e'.repeat(1333))), 'nothing');
t('a voice that is no name is dropped', p._answerFileMeta({ key: key('a'), type: 'audio/mpeg', size: 5, voice: '<b>' }).voice, undefined);
t('so is a number', p._answerFileMeta({ key: key('a'), type: 'audio/mpeg', size: 5, voice: 7 }).voice, undefined);
for (const kind of ['image', 'speech']) { p.active = { own_key: 'gemini', answers: kind }; t('the field asks for what the model needs: ' + kind, /image/.test(p._questionPlaceholder()), kind === 'image'); }

// Video: started once, then asked for until it is here.
const reply = (status, body, type) => ({ status, ok: status < 300, code: body && body.code, headers: { get: () => type || 'application/json' }, json: async () => body, blob: async () => body });
const film = { size: 7, name: 'film' }, busy = () => reply(202, { state: 'running' }), done = () => reply(200, film, 'video/mp4'), gone = () => reply(200, { removed: true });
const order = (q, more) => make(q, 'A fox runs', { answers: 'video', ...more });
/** A page with a job that began *ago* ms ago and is in its transcript. */
function waiting(replies, ago = 60000, more = {}, store = {}) {
  const q = page(store, { replies, ...more }), file = q._answerFileMeta({ key: key('a'), type: 'video/mp4', job: { id: 'j1', provider: 'gemini', origin: HERE, model: 'm', since: Date.now() - ago } });
  q._transcript = [{ role: 'assistant', file }]; q.store = store;
  q.follow = async () => { const one = q._followJob(q._transcript[0].file); one.views.push((over) => { q.over = over; return true; }); await settle(); return one; };
  return q;
}
const methods = (q) => q.sent.map((row) => row[1].method).join();
p = page({}, { replies: [reply(202, { job: 'v1_abc' })] });
await order(p); const job = p.shown[0][2].file;
t('a video is started at its address', p.sent[0][0] + p.sent[0][1].body, HERE + '/v1/own-key/video{"model":"m","prompt":"A fox runs"}');
t('its message is there at once, with the job', [p.shown[0][0], job.job.id, job.job.provider, job.job.origin, job.type].join(), 'Video: A fox runs,v1_abc,gemini,' + HERE + ',video/mp4');
t('the key is not in it', JSON.stringify(job).includes('"k"'), false);
t('a job survives the store', JSON.stringify(p._answerFileMeta(JSON.parse(JSON.stringify(job)))), JSON.stringify(job));
for (const [what, change] of [['id', '../x'], ['id', '..'], ['origin', 'https://proxy.example/x'], ['origin', 'javascript:1'], ['provider', '<b>']]) t('a strange ' + what + ' is no job: ' + change, p._answerFileMeta({ ...job, job: { ...job.job, [what]: change } }).job, undefined);
t('nor is a strange end one', p._answerFileMeta({ ...job, job: { ...job.job, ended: 'constructor' } }).job.ended, undefined);
t('a start without a name is said', await code(order(page({}, { replies: [reply(202, {})] }))), 'OWN_KEY_MEDIA_UNREADABLE');
p = page({}, { replies: [reply(202, { job: 'v1_abc' }), gone()] });
p._panelTurnEnsureActive = () => { if (p.sent.length) throw new Error('cancelled'); };
t('a turn that ended meanwhile shows nothing', (await code(p._ownKeyFile('x', { model: 'm', own_key: 'gemini', answers: 'video' }, HERE + '/v1/chat/completions', { headers: {} }, {}, null, { cancelled: true }))) + p.shown.length, 'cancelled0');
t('and its job is stopped', methods(p), 'POST,DELETE');

p = waiting([done(), gone()]); await p.follow();
t('the video is fetched, kept, and deleted at the provider', methods(p) + Object.keys(p.store), 'GET,DELETE' + key('a'));
t('the message has the file instead of the job', JSON.stringify(p._transcript[0].file), JSON.stringify({ key: key('a'), type: 'video/mp4', size: 7 }));
t('also after a reload', p.saved.includes('"job"'), false);
t('the reader is told', p.said.join(), 'Your video is ready. Open the AI Assistant to see it.');
p = waiting([busy()]); let one = await p.follow();
t('one that is not done is asked for later', [methods(p), one.state, !!one.timer].join(), 'GET,running,true'); p._dropJob(key('a'));
p = waiting([busy()], 100); p._followJob(p._transcript[0].file, true); await p.follow();
t('one that has just begun is not asked for at once', p.sent.length, 0); p._dropJob(key('a'));
p = waiting([busy()], 100); await p.follow(); await p.follow();
t('on another page it is, and by one view only', p.sent.length, 1); p._dropJob(key('a'));
p = waiting([]); one = await p.follow();
t('without a network it waits', [one.state, !!one.timer, !!p._transcript[0].file.job].join(), 'running,true,true'); p._dropJob(key('a'));
p = waiting([reply(502, { code: 'OWN_KEY_REJECTED' })]); one = await p.follow();
t('a refused key is said, and nothing is lost', [one.state, one.say, !!p._transcript[0].file.job].join(), 'paused,OWN_KEY_REJECTED,true');
p = waiting([reply(200, film, 'text/html')]); one = await p.follow();
t('a page is no video, and is not deleted at the provider', [one.state, one.say, methods(p)].join(), 'paused,OWN_KEY_MEDIA_UNREADABLE,GET');
p = waiting([reply(422, { code: 'OWN_KEY_NO_MEDIA' })]); await p.follow();
t('a declined one is over', p.over.job.ended, 'OWN_KEY_NO_MEDIA');
p = waiting([done(), gone()]); p.key = ''; one = await p.follow();
t('without the key nothing is sent', one.state + p.sent.length, 'key0');
p.key = 'k'; await p._checkJob(one); await settle();
t('with it the video comes', !!p._transcript[0].file.job, false);
p = waiting([], 60000, {}, { [key('a')]: { key: key('a'), blob: { ...film, type: 'video/mp4' }, ts: Date.now() } }); await p.follow();
t('another tab had fetched it: nothing is asked', p.sent.length + ' ' + !!p._transcript[0].file.job, '0 false');
p = waiting([busy()], 2 * 3600 * 1000); one = await p.follow();
t('after an hour the reader decides', one.state, 'paused');
/** The next page, whose panel is closed: the conversation is only in the store. */
const closed = (replies, file) => { const q = page({}, { replies }); q.stored = JSON.stringify([{ role: 'user', text: 'x' }, { role: 'assistant', file }]); q._ssGet = () => q.stored; q._TRANSCRIPT_KEY = 't'; return q; };
const old = { key: key('a'), type: 'video/mp4', job: { id: 'j1', provider: 'gemini', origin: HERE, model: 'm', since: Date.now() - 60000 } };
p = closed([done(), gone()], old); p._followStoredJobs(); await settle();
t('a page with a closed panel fetches it too', methods(p) + p.said, 'GET,DELETEYour video is ready. Open the AI Assistant to see it.');
t('and leaves the stored conversation alone', p.saved, undefined);
p = closed([], { ...old, job: { ...old.job, ended: 'stopped' } }); p._followStoredJobs(); await settle();
t('but not one that is over', p.sent.length, 0);
p = closed([], old); p._persistEnabled = () => false; p._followStoredJobs(); t('nor one of a conversation that is not remembered', p.sent.length, 0);
// A chat that is put away waits for its video, too.
const away = (replies, waits = true) => page({}, { replies, chats: [{ id: 'c1', title: 'Films', files: [key('a')], waits }], bodies: { c1: { body: { messages: [{ role: 'user', text: 'x' }, { role: 'assistant', file: old }] } } } });
p = away([done(), gone()]); p._ssGet = () => null; p._TRANSCRIPT_KEY = 't'; p._followStoredJobs(); await settle(); await settle();
t('the video of a chat that is put away is fetched', methods(p) + Object.keys(p._answerFiles).length, 'GET,DELETE1');
t('and asked for once: its chat waits no more', JSON.stringify(p.changed), '[["c1",{"waits":false}]]');
p = away([], false); p._ssGet = () => null; p._TRANSCRIPT_KEY = 't'; p._followStoredJobs(); await settle();
t('a chat that does not wait is not read', p.sent.length, 0);
p = waiting([done(), gone()]); p._transcript = []; p.document.getElementById = () => ({ getClientRects: () => [1] }); p._followJob(old); await settle();
t('the reader is told where it is', p.said.join(), 'Your video is ready. It is in an earlier chat: see \u201cChats\u201d.');
p = closed([], old); p.stored = '{"job":{'; p._followStoredJobs(); t('a damaged store does no harm', p.sent.length, 0);
p = waiting([busy(), gone()]); await p.follow(); p._forgetAnswerFiles(p._transcript); await settle();
t('a deleted chat stops the job', methods(p) + Object.keys(p._answerJobs).length, 'GET,DELETE0');
p = waiting([done(), gone()]); const late = p.follow(); p._dropJob(key('a')); await late;
t('and an answer that comes later is not kept', Object.keys(p.store).length + p.said.length, 0);
const slow = done(); p = waiting([slow, gone()]); slow.blob = async () => { p._dropJob(key('a')); return film; }; await p.follow();
t('nor one that was still coming in', Object.keys(p.store).length + p.said.length, 0);
for (const [kind, want] of [['image', true], ['video', true], ['speech', false], ['', false]]) { p.active = { own_key: 'gemini', answers: kind }; t('an image goes along: ' + (kind || 'text'), p._imageKindChosen(), want); }

// Where the page would be taken along.
const cut = (name) => { const i = js.indexOf('function ' + name + '('); return js.slice(i, js.indexOf('\n    }\n', i) + 6); };
let images = true;
const c = vm.createContext({ _answerKind: () => (images ? 'image' : ''), _loadPinnedPageContexts() {}, _currentContextPageUrl: () => 'u', _currentPageContextActive: () => true,
  _pageContextConsumed: () => false, _currentPageContextCache: null, _currentPageContextPlaceholder: () => ({ kind: 'page' }), _findPinnedPageContext: () => null,
  _pinnedPageContexts: [{ sourceUrl: 'v', text: 'pin' }], _normalizeContextPageUrl: (u) => u, _composerAttachments: [{ kind: 'file' }], _cfg: () => ({}), _log() {},
  _prepareCurrentPageContextItem: async () => ({ text: 'page' }), _effectivePanelContextLimit: () => 9, _assembleDocumentationContextSources: (rows) => rows.map((r) => r.text).join() });
vm.runInContext(cut('_contextShelfItems') + 'async ' + cut('_privacyPrepareDocumentationContext'), c);
const shelf = () => c._contextShelfItems().map((row) => row.kind).join();
t('no page is shown for an image', shelf(), 'file');
t('and none is taken', JSON.stringify([(await c._privacyPrepareDocumentationContext()).text, (await c._privacyPrepareDocumentationContext()).sources.length]), '["",0]');
images = false;
t('for text they are', shelf() + (await c._privacyPrepareDocumentationContext()).text, 'page,page,filepage,pin');

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
