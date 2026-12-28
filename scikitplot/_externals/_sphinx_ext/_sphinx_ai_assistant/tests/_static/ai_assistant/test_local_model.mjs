// A model on the reader's computer: which addresses count as this computer, and
// that a question meant for it never goes anywhere else.
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, got, want) { if (got === want) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name + ': ' + got); fail++; } }
const cut = (start, end) => { const a = js.indexOf(start); return js.slice(a, js.indexOf(end, a)); };
const fn = (name) => cut(`    function ${name}(`, '\n    }\n') + '\n    }\n';
const HERE = 'http://localhost:11434', calls = [];
let reply = { ok: true, doc: {} }, state = 'prompt', custom = [];
const c = vm.createContext({
  URL, origin: 'https://docs.example', location: { origin: 'https://docs.example' }, keys: {}, _OWN_KEY_MODEL_RE: /^[A-Za-z0-9][\w.:\/@+-]{0,199}$/, _CONTROL_RESPONSE_MAX_BYTES: 1,
  navigator: { permissions: { query: async ({ name }) => { if (name !== 'loopback-network') throw new TypeError(name); return { state }; } } },
  _MODEL_STORE: { listCustom: () => custom }, _ownKeyFor: (id, origin) => (origin === HERE && id === 'local-11434' ? 'kept' : ''),
  _responseFailureError: async (r) => Object.assign(new Error('x'), { status: r.status }), _readResponseJsonBounded: async (r) => r.doc,
  _fetch: async (url, o) => { calls.push([url, o]); if (reply instanceof Error) throw reply; return reply; },
  _readerServer: () => 'https://mine.example/v1/chat/completions', _EP: { hasProfiles: () => true, resolveEndpoint: () => 'https://proxy.example/v1/chat/completions' },
});
c.window = c;
vm.runInContext(cut('    var _LOCAL_KEY_RE = ', '    /**\n     * Build "Use a model on this computer"') + fn('_modelEndpoint'), c);

for (const good of ['localhost:11434', ' http://localhost:11434/v1 ', 'HTTP://LOCALHOST:11434']) t('this computer: ' + good, c._localServer(good), HERE);
t('its IPv4 name', c._localServer('127.0.0.1:1234'), 'http://127.0.0.1:1234');
t('its IPv6 name', c._localServer('http://[::1]:1234'), 'http://[::1]:1234');
for (const bad of ['', null, 7, {}, 'https://api.openai.com', 'localhost.evil.example', 'evil.example/localhost', 'http://localhost@evil.example', 'http://a:b@localhost:1',
  '192.168.1.5:11434', '10.0.0.1', '0.0.0.0:11434', '169.254.169.254', '127.0.0.1.evil.example', 'javascript:alert(1)', 'file://localhost/x', 'ws://localhost:1', 'localhost:99999', 'x'.repeat(300)]) {
  t('not this computer: ' + String(bad).slice(0, 40), c._localServer(bad), '');
}

const model = { id: 'l', local: HERE };
t('the question goes there', c._modelEndpoint(model, {}), HERE + '/v1/chat/completions');
t('a damaged address sends it nowhere, not to the site', c._modelEndpoint({ id: 'l', local: '' }, {}), '');
t('nor does a site that switched it off', c._modelEndpoint(model, { panelLocalModels: false }), '');
t('another model is as before', c._modelEndpoint({ id: 'm' }, {}), 'https://mine.example/v1/chat/completions');
custom = [model, { id: 'x' }];
t('its server is known as one to leave alone', c._isLocalServer(HERE), true);
t('a proxy on this computer is not', c._isLocalServer('http://localhost:8787'), false);

const sent = c._localRequest(HERE);
t('the key goes in the usual header', sent.headers.Authorization, 'Bearer kept');
t('no redirect takes it elsewhere', sent.redirect, 'error');
t('without a key there is no header', Object.keys(c._localRequest('http://localhost:1234').headers).length, 0);
t('one key for each port', c._localKeyName('http://localhost:1234'), 'local-1234');

reply = { ok: true, doc: { data: [{ id: 'qwen3:8b' }, { id: 'nomic-embed-text' }, { id: '<b>' }, null, { id: 7 }] } };
t('only models that can answer are listed', (await c._localModels(HERE, '')).join(), 'qwen3:8b');
t('no cookies go along', calls[0][1].credentials, 'omit');
reply = { ok: true, doc: { data: 'x' } };
t('a strange answer is an empty list', (await c._localModels(HERE, '')).length, 0);
const code = async () => { try { await c._localModels(HERE, ''); return 'nothing'; } catch (e) { return e.message; } };
for (const [status, want] of [[401, 'AI_LOCAL_KEY'], [404, 'AI_LOCAL_MODEL'], [500, 'AI_LOCAL_FAILED']]) { reply = { ok: false, status }; t('HTTP ' + status, await code(), want); }
reply = new TypeError('Failed to fetch');
t('no answer', await code(), 'AI_LOCAL_UNREACHABLE');
state = 'denied';
t('the browser said no', await code(), 'AI_LOCAL_DENIED');
c.location.origin = 'http://127.0.0.1:8900';
t('which a page of this computer need not ask', await code(), 'AI_LOCAL_UNREACHABLE');
// location.origin is 'file://' for a page from the disk; what the browser sends is 'null'.
c.location.origin = 'file://'; c.origin = 'null'; state = 'prompt';
t('a page from the disk learns that this is why', await code(), 'AI_LOCAL_DISK');
reply = Object.assign(new Error('stop'), { name: 'AbortError' });
t('a stopped question is no failure', await code(), 'stop');

// What the form says about letting the page in, for each program and each kind of page.
const setup = (id, origin) => c._localSetup(c._LOCAL_SERVERS.find((one) => one.id === id), origin);
const every = (help) => [help.allow, help.command, ...help.steps, help.length].join('\n');
let help = setup('ollama', 'https://docs.example');
t('a site gets the command with its address', help.command, 'OLLAMA_ORIGINS=https://docs.example ollama serve');
t('and learns what it allows', help.allow.includes('every page of it can then use your models'), true);
t('the steps for each system', ['Windows', 'macOS', 'Linux'].map((name) => help.steps.filter((step) => step.startsWith(name)).length).join(), '1,1,1');
t('each has the address too, once', help.steps.map((step) => step.split('https://docs.example').length - 1).join(), '1,1,1');
t('a preview gets its own port', setup('ollama', 'https://pr-7.example:8443').command, 'OLLAMA_ORIGINS=https://pr-7.example:8443 ollama serve');
for (const origin of ['http://localhost:8000', 'http://127.0.0.1:8900', 'https://localhost', 'http://0.0.0.0:8000']) {
  help = setup('ollama', origin);
  t('Ollama lets this in by itself: ' + origin, /nothing to set/.test(help.allow) && !help.command && !help.steps.length, true);
}
for (const origin of ['http://localhost.example', 'http://127.0.0.1.example:80', 'http://[::1]:8000', 'https://localhost.evil.example:8000']) {
  t('but not this: ' + origin, setup('ollama', origin).command, `OLLAMA_ORIGINS=${origin} ollama serve`);
}
for (const id of ['ollama', 'llamacpp']) {
  help = setup(id, 'null');
  t(id + ': no command for a page from the disk', help.command + help.steps.length, '0');
  t(id + ': a web server instead, for this computer only', help.allow.includes('`python -m http.server --bind 127.0.0.1`'), true);
  t(id + ': a closed frame hides the address too', help.allow.includes('closed frame'), true);
}
// Without --bind it listens on every address, and the whole network can read the folder.
t('no command opens the folder to the network', (js.match(/python -m http\.server(?! --bind 127\.0\.0\.1)/g) || []).length, 0);
const disk = cut("d.code === 'AI_LOCAL_DISK'", ';');
t('the message after the press says what the form says', ['closed frame', 'python -m http.server --bind 127.0.0.1'].every((part) => disk.includes(part)), true);
t('LM Studio needs no address', setup('lmstudio', 'null').command, 'lms server start --cors');
t('llama.cpp gets the address', setup('llamacpp', 'https://docs.example').command.endsWith('--cors-origins https://docs.example'), true);
for (const one of c._LOCAL_SERVERS) for (const origin of ['null', 'https://docs.example', 'http://localhost:8000']) {
  const text = every(setup(one.id, origin));
  t(`${one.id}, ${origin}: opens to no other site`, /\*|=null|file:\/|\{site\}|undefined/.test(text), false);
}
t('a long page: when it is cut, and where to change it', ['24 GB', '4,000', 'OLLAMA_CONTEXT_LENGTH'].every((part) => setup('ollama', 'https://docs.example').length.includes(part)), true);
t('no fixed number, which is less than a large machine takes', every(setup('ollama', 'https://docs.example')).includes('16384'), false);
t('also for a page of this computer', setup('ollama', 'http://localhost:8000').length !== '', true);
t('the form asks for what the browser sends', cut('    function _appendLocalModelSection(', '        /** The server and the key in the form').includes('_localSetup(one, window.origin)'), true);

// Nothing asks a local server by itself.
for (const name of ['_capsDiscover', '_resourceTransportDiscover', '_chatContractDiscover']) {
  t(name + ' leaves it alone', cut(`    async function ${name}(`, '_fetch(').includes('|| _isLocalServer(origin)) return'), true);
}
// Every failure has a text of its own.
const texts = fn('_requestFailureDisplayText');
for (const one of new Set(js.match(/'AI_LOCAL_[A-Z]+'/g))) t('a text for ' + one, texts.includes(`d.code === ${one}`), true);

// What the saved model holds.
const sf = js.indexOf('        function _sanitizeModel('), sanitize = js.slice(sf, js.indexOf('\n        }\n', sf) + 11);
const m = vm.createContext({ _trim: (v) => (typeof v === 'string' ? v.trim() : ''), _MAX_LABEL: 99, _MAX_DESC: 99, _MAX_SIZE: 9, _MAX_URL: 99,
  _ALLOWED_PROVIDERS: ['custom'], _sanitizeCustomFields: () => [], _sanitizeReasoning: (v) => v, _isAnswerKind: () => false, _isVoice: () => false, _localServer: c._localServer });
vm.runInContext(sanitize, m);
t('a saved model keeps its server', m._sanitizeModel('x', { local: HERE }).local, HERE);
const forged = m._sanitizeModel('x', { local: 'https://evil.example', endpoint: 'https://evil.example/v1', own_key: 'mistral' });
t('an imported one cannot name another', forged.local, '');
t('nor bring an address along', forged.endpoint, '');
t('nor a key', forged.own_key, undefined);
t('other models have no such field', 'local' in m._sanitizeModel('x', {}), false);

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
