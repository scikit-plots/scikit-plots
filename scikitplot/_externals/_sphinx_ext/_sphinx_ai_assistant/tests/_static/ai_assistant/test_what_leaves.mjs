// The privacy sheet lists what this page can send, and every request of the
// file has its row there. Until 2026-12 the text was fixed: it promised
// "zero network calls" and "ratings stay local" while both were sent.
//
// Usage: node <this file> <path to ai-assistant.js>   (defaults to the runtime)
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2] || new URL('../../../_static/ai-assistant.js', import.meta.url), 'utf8');
const code = ['_whatLeaves', '_canSpeak'].map((name) => {
  const from = js.indexOf(`    function ${name}(`);
  return js.slice(from, js.indexOf('\n    }\n', from) + 7);
}).join('\n');

function rows({ cfg = {}, model = { id: 'm', provider: 'nebius' }, profile = 'https://proxy.example.com', speech = false } = {}) {
  const at = (path) => (profile ? profile + path : '');
  const context = vm.createContext({
    _isAnswerKind: (v) => v === 'image' || v === 'speech' || v === 'video',
    URL, FEATURE_DEFAULTS: { ai_chat: false },
    _getActiveModel: () => model,
    _modelEndpoint: (m, c) => (m && m.endpoint) || at('/v1/chat/completions') || c.panelApiUrl || '',
    _providerNameOf: (id) => ({ nebius: 'Nebius', groq: 'Groq' })[id] || id,
    _isBuiltInStubModel: (m) => m.id === 'stub',
    _EP: { hasProfiles: () => Boolean(profile), resolveEndpoint: (key) => at(`/v1/${key}`) },
    _resolveFeedbackReviewEndpoint: () => at('/v1/feedback/review'),
    _resolveContributionEndpoint: () => at('/v1/contribute'),
    window: speech ? { webkitSpeechRecognition: function () {} } : {},
  });
  vm.runInContext(code, context);
  return Object.fromEntries(context._whatLeaves({ panelApiEnabled: true, ...cfg }).map((row) => [row.id, row]));
}

// A row for what is possible here, and none for what is not.
{
  assert.deepEqual(Object.keys(rows()), ['open', 'question', 'review', 'share', 'contribution']);
  assert.deepEqual(Object.keys(rows({ profile: '', model: null })), [], 'a page without a service sends nothing');
  assert.deepEqual(Object.keys(rows({ cfg: { panelApiEnabled: false } })), ['open', 'review', 'share', 'contribution'],
    'questions are answered here, the other services still exist');
  assert.ok(!rows({ cfg: { panelFeedbackReviewDefault: false } }).review);
  assert.ok(rows({ speech: true }).microphone);
  assert.ok(!rows({ speech: true, cfg: { panelSpeakBanner: false } }).microphone);
  const chats = { providers: { a: { enabled: true, label: 'Ask One' }, b: { enabled: false, label: 'Two' } } };
  assert.ok(!rows({ cfg: chats }).other, 'the menu is off');
  assert.equal(rows({ cfg: { ...chats, features: { ai_chat: true } } }).other.to, 'One');
}

// It names who gets it: the server in use, and the provider behind it.
{
  assert.equal(rows().question.to, 'proxy.example.com, and from there to Nebius');
  assert.equal(rows({ model: { id: 'm', provider: 'custom' } }).question.to, 'proxy.example.com', 'custom is not a name');
  assert.equal(rows({ profile: 'https://mine.example.org' }).question.to, 'mine.example.org, and from there to Nebius');
  assert.equal(rows({ model: { id: 'm', endpoint: 'https://other.example.net/v1/chat/completions' } }).question.to, 'other.example.net');
  assert.equal(rows({ model: { id: 'stub', provider: 'stub' } }).question.to, 'proxy.example.com', 'a test model has no provider');
  const own = rows({ model: { id: 'o', own_key: 'groq', provider: 'custom' } }).question;
  assert.equal(own.to, 'proxy.example.com, and from there to Groq');
  assert.match(own.what, /Your own API key goes with it/);
  assert.doesNotMatch(rows().question.what, /API key/);
  const spoken = rows({ model: { id: 'o', own_key: 'groq', provider: 'custom', answers: 'speech' } }).question;
  assert.match(spoken.what, /^The text\. This page and earlier questions do not go/);
  assert.match(spoken.when, /spoken/);
  const film = rows({ model: { id: 'o', own_key: 'groq', provider: 'custom', answers: 'video' } }).question;
  assert.match(film.after, /Google has to store the request until the video is done/);
  assert.doesNotMatch(film.after, /asks Google to keep nothing/);
  const image = rows({ model: { id: 'o', own_key: 'groq', provider: 'custom', answers: 'image' } }).question;
  assert.match(image.what, /This page and earlier questions do not go/, 'an image is made from its description only');
  assert.doesNotMatch(image.what, /text of this page/);
}

// A model on this computer: the site's service is still asked at the start, the
// question does not go there.
{
  const local = { id: 'l', local: 'http://localhost:11434', provider: 'custom' };
  assert.equal(rows({ model: local }).question.to, 'localhost:11434, a program on this computer');
  assert.match(rows({ model: local }).question.after, /nowhere else/);
  assert.equal(rows({ model: local }).open.to, 'proxy.example.com');
  assert.ok(!rows({ model: { ...local, local: '' } }).question, 'a damaged address sends nothing');
}

// Every request belongs to a row. A new address here needs a row there.
{
  const rowOf = {
    '/v1/chat/completions': 'question', '/v1/own-key/models': 'question', '/v1/own-key/image': 'question', '/v1/own-key/speech': 'question', '/v1/own-key/video': 'question', '/v1/chat': 'question',
    '/v1/models': 'question', '/v1/feedback/review': 'review', '/v1/share': 'share', '/v1/contribute': 'contribution', '/health': 'open',
  };
  const text = js.replace(/\/\*[\s\S]*?\*\//g, '').replace(/(^|\s)\/\/.*$/gm, '');
  const used = new Set([...text.matchAll(/_EP\.resolveEndpoint\('(\w+)'\)/g)].map((m) => m[1]));
  // "publication" is the test button of Endpoint Configuration; it sends no content.
  assert.deepEqual([...used].filter((key) => !['chat', 'share', 'training', 'publication'].includes(key)), [],
    'a service without a row in _whatLeaves');
  const paths = new Set([...text.matchAll(/_fetch\([^;]{0,60}?'(\/(?:v1\/)?[a-z][a-z0-9/-]*)'/g)].map((m) => m[1]));
  assert.ok(paths.size >= 2, 'the search still finds requests');
  assert.deepEqual([...paths].filter((path) => !(path in rowOf) && path !== '/status'), [], 'a request without a row in _whatLeaves');
  for (const id of new Set(Object.values(rowOf))) { assert.ok(code.includes(`row('${id}'`), id); }
  const senders = [...text.matchAll(/[^.\w](fetch|XMLHttpRequest|sendBeacon|WebSocket|EventSource)\(/g)].length;
  assert.equal(senders, 2, 'only _fetch and the reader of the page\'s own Markdown send; a new one needs a row');
}

// The old promises are gone from every text.
for (const promise of ['ratings stay local', 'zero network calls', 'runs no server', 'documentation owner\\u2019s proxy']) {
  assert.ok(!js.includes(promise), promise);
}
console.log('5 passed, 0 failed');  // the five blocks above; a wrong one ends the run
