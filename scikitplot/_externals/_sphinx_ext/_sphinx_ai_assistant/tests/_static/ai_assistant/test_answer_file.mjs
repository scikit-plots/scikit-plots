// Answers that are files, images and speech: what is asked, what is kept, and when it goes.
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, got, want) { if (got === want) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name + ': ' + got); fail++; } }
const TABLE = js.indexOf("    var _ANSWER_KINDS = {"), STORE = js.indexOf('    var _MODEL_STORE = (function () {');
const from = js.indexOf("    /** Characters that take about as long"), to = js.indexOf('    /** Return the canonical runtime model list used by quick switching. */');
const DAY = 24 * 3600 * 1000, HERE = 'https://proxy.example', local = {};
const later = (f) => queueMicrotask(() => queueMicrotask(f));

/** As much of IndexedDB as is used: one store whose rows are in `disk`. */
function browserStore(disk, broken) {
  const request = (result) => { const r = { result }; later(() => r.onsuccess && r.onsuccess()); return r; };
  const store = {
    put: (row) => { disk[row.key] = row; return request(row.key); }, get: (key) => request(disk[key]),
    delete: (key) => { delete disk[key]; return request(); },
    openCursor() {
      const keys = Object.keys(disk), r = {};
      const step = () => { const key = keys.shift(); r.result = key ? { value: disk[key], delete: () => { delete disk[key]; }, continue: () => later(step) } : null; r.onsuccess(); };
      later(step); return r;
    },
  };
  const db = { close() {}, transaction: () => { const tx = { objectStore: () => store }; setTimeout(() => tx.oncomplete(), 5); return tx; } };
  return { open() { const r = { result: db }; later(() => (broken ? r.onerror() : r.onsuccess())); return r; } };
}

function page(disk, options = {}) {
  const said = [], sent = [], shown = [];
  const c = vm.createContext({
    window: { indexedDB: browserStore(disk, options.broken) }, setTimeout, Date, URL: { createObjectURL: () => 'blob:x', revokeObjectURL() {} },
    localStorage: { getItem: (k) => local[k] ?? null, setItem: (k, v) => { local[k] = v; }, removeItem: (k) => { delete local[k]; } },
    document: { getElementById: () => null }, crypto: globalThis.crypto, _persistEnabled: () => options.remember !== false,
    _safeInt: (v, min, max, other) => (Number.isInteger(v) && v >= min && v <= max ? v : other), showNotification: (m) => said.push(m),
    _panelTurnEnsureActive() {}, _activityAddStep() {}, _capsOrigin: (u) => new URL(u).origin, _responseFailureError: async () => new Error('refused'),
    FileReader: class { readAsDataURL(b) { this.result = 'data:' + b.name; later(() => this.onload()); } },
    createImageBitmap: async (b) => { if (b.bad) throw new Error('bad'); return { width: 4, height: 3, close() {} }; },
    _appendPanelMessage: (text, role, record, meta) => shown.push([text, role, meta]),
    _fetch: async (url, o) => { sent.push([url, o]); const b = options.blob || { size: 9, name: 'new' }; return { ok: true, headers: { get: () => options.type || 'image/png; charset=x' }, blob: async () => b }; },
    _getActiveModel: () => c.active, _cfg: () => ({}), active: { own_key: 'gemini', answers: 'image' }, _renderComposerAttachments() {},
  });
  vm.runInContext(js.slice(TABLE, js.indexOf('\n    // ', TABLE)) + js.slice(from, to), c);
  return Object.assign(c, { said, sent, shown });
}
const key = (n) => n.repeat(32), settle = () => new Promise((r) => setTimeout(r, 30));
const code = async (p) => { try { await p; return 'nothing'; } catch (e) { return e.code || e.message; } };
const make = (p, text, more) => p._ownKeyFile(text, { model: 'm', answers: 'image', ...more }, HERE + '/v1/chat/completions', { headers: { 'X-Model-Key': 'k' }, redirect: 'error' }, {}, null, {});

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
page(disk)._sweepAnswerFiles(); await settle();
t('a day later an image goes, not before', Object.keys(disk).join(), key('b'));
disk[key('b')].ts = 0; page(disk)._sweepAnswerFiles(); await settle();
t('with the last one the mark goes', 'ai-assistant-images' in local, false);
let opened = 0; p = page({}); p.window.indexedDB = { open() { opened++; return {}; } }; p._sweepAnswerFiles();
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
