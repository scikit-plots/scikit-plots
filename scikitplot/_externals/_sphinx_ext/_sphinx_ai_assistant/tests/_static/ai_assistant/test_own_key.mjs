// A model with the reader's own key: where the key goes, and where it never goes.
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, got, want) { if (got === want) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name + ': ' + got); fail++; } }
const from = js.indexOf("    var _OWN_KEY_STORE = "), to = js.indexOf('    /** Show the form, with the provider and the model');
const KEY = 'key-of-a-reader', HERE = 'https://proxy.example', store = {}, calls = [];
const PROVIDERS = [{ id: 'mistral', name: 'Mistral', keys_url: 'https://keys.example/' }];
const health = (own) => ({ capabilities: { own_key: own } });

function page() {
  const c = vm.createContext({
    URL, _modelCatalogs: {}, _cfg: () => c.cfg, cfg: { panelApiModels: [{ endpoint: HERE + '/v1/chat/completions' }] },
    _modelEndpoint: (m) => m.endpoint, _capsOrigin: (u) => { try { return new URL(u).origin; } catch { return ''; } },
    _ssGet: (k) => store[k] ?? null, _ssSet: (k, v) => { store[k] = v; }, _ssDel: (k) => { delete store[k]; },
    _answerJobs: {}, _checkJob() {}, _isAnswerKind: (v) => v === 'image' || v === 'speech', _isVoice: (v) => typeof v === 'string' && /^\w+$/.test(v), _strHash: () => 'hash', _CONTROL_RESPONSE_MAX_BYTES: 1, _responseFailureError: async () => new Error('refused'),
    _readResponseJsonBounded: async (r) => r.doc,
    _fetch: async (url, o) => { calls.push([url, o]); return { ok: true, doc: { models: ['a/b', '<b>', 7], voices: { 'a/b': ['Kore', '<b>', 7], c: 'x', __proto__: null } } }; },
  });
  vm.runInContext(js.slice(from, to), c);
  c._modelCatalogs[HERE] = { ownKey: c._parseOwnKey(health({ enabled: true, providers: PROVIDERS })) };
  return c;
}
const code = (fn) => { try { fn(); return 'nothing'; } catch (e) { return e.message; } };
const own = { id: 'x', own_key: 'mistral', model: 'm' }, chat = HERE + '/v1/chat/completions';

let p = page();
t('a proxy that switched it off offers nothing', p._parseOwnKey(health({ enabled: false, providers: PROVIDERS })), null);
t('an older proxy offers nothing', p._parseOwnKey({}), null);
t('a link of a provider is https or absent', p._parseOwnKey(health({ enabled: true, providers: [{ id: 'a', name: 'A', keys_url: 'javascript:1' }] }))[0].keysUrl, '');
t('the proxy of the page is found', p._ownKeyService().origin, HERE);
p._modelCatalogs['http://proxy.example'] = p._modelCatalogs[HERE];
p.cfg.panelApiModels = [{ endpoint: 'http://proxy.example/v1/chat/completions' }];
t('a key does not travel in the clear', p._ownKeyService(), null);
p._modelCatalogs['http://localhost.evil.example'] = p._modelCatalogs[HERE];
p.cfg.panelApiModels = [{ endpoint: 'http://localhost.evil.example/v1/chat/completions' }];
t('a name that begins like this computer is not this computer', p._ownKeyService(), null);
p._modelCatalogs['http://localhost:8787'] = p._modelCatalogs[HERE];
p.cfg.panelApiModels = [{ endpoint: 'http://localhost:8787/v1/chat/completions' }];
t('this computer may be asked without https', p._ownKeyService().origin, 'http://localhost:8787');

p = page();
t('without the key nothing is sent', code(() => p._ownKeyRequest(own, chat)), 'AI_OWN_KEY_NEEDED');
p._setOwnKey('mistral', KEY, HERE, false);
const sent = p._ownKeyRequest(own, chat);
t('the request names the provider', sent.headers['X-Model-Provider'], 'mistral');
t('and holds the key', sent.headers['X-Model-Key'], KEY);
t('no redirect takes the key along', sent.redirect, 'error');
t('a model of the site never gets it', Object.keys(p._ownKeyRequest({ id: 's' }, chat).headers).length, 0);
t('another address never gets it', code(() => p._ownKeyRequest(own, 'https://other.example/v1/chat/completions')), 'AI_OWN_KEY_NEEDED');
t('another provider never gets it', code(() => p._ownKeyRequest({ own_key: 'openai' }, chat)), 'AI_OWN_KEY_NEEDED');
t('it is stored nowhere', JSON.stringify(store), '{}');
t('a reload forgets it', code(() => page()._ownKeyRequest(own, chat)), 'AI_OWN_KEY_NEEDED');

p._setOwnKey('openai', 'second-key-000', HERE, false); p._setOwnKey('mistral', KEY, HERE, true);
t('only the key that is kept is stored', Object.keys(JSON.parse(store['ai-assistant-own-keys'])).join(), 'mistral');
t('and is there after a reload', page()._ownKeyRequest(own, chat).headers['X-Model-Key'], KEY);
p._setOwnKey('mistral', '');
t('forgetting removes it from the tab', JSON.stringify(store), '{}');
t('and from the page', code(() => p._ownKeyRequest(own, chat)), 'AI_OWN_KEY_NEEDED');
store['ai-assistant-own-keys'] = '{"mistral":{"key":"line\\nbreak","origin":"' + HERE + '"}}';
t('a damaged store is ignored', code(() => page()._ownKeyRequest(own, chat)), 'AI_OWN_KEY_NEEDED');
delete store['ai-assistant-own-keys'];

const offered = await p._ownKeyModels(p._ownKeyService(), 'mistral', KEY, 'speech');
t('only names of models are listed', offered.models.join(), 'a/b');
t('and only names of voices', JSON.stringify(offered.voices), '{"a/b":["Kore"]}');
t('the list is one of speech models', calls[0][0].endsWith('/v1/own-key/models?answers=speech'), true);
t('a kind that this panel does not know is not offered', p._parseOwnKey(health({ enabled: true, providers: [{ id: 'a', name: 'A', answers: ['text', 'image', 'smell', 'constructor'] }] }))[0].kinds.join(), 'image');
t('the key is not in the address', calls[0][0].includes(KEY), false);
t('the list follows no redirect', calls[0][1].redirect, 'error');
t('the same model has the same id', p._ownKeyModelId('mistral', 'small'), 'own--mistral--small');
t('names that differ in a sign do not meet', p._ownKeyModelId('openrouter', 'a/b') === p._ownKeyModelId('openrouter', 'a--b'), false);
t('an id fits the store', /^[a-zA-Z][a-zA-Z0-9_.-]{0,63}$/.test(p._ownKeyModelId('openrouter', 'x/'.repeat(90) + 'x')), true);

// What the saved model holds.
const sf = js.indexOf('        function _sanitizeModel('), sanitize = js.slice(sf, js.indexOf('\n        }\n', sf) + 11);
const m = vm.createContext({ _trim: (v) => (typeof v === 'string' ? v.trim() : ''), _MAX_LABEL: 99, _MAX_DESC: 99, _MAX_SIZE: 9, _MAX_URL: 99,
  _ALLOWED_PROVIDERS: ['mistral', 'custom'], _sanitizeCustomFields: () => [], _sanitizeReasoning: (v) => v, _isAnswerKind: (v) => v === 'image' || v === 'speech', _isVoice: (v) => typeof v === 'string' && /^\w+$/.test(v) });
vm.runInContext(sanitize, m);
const saved = m._sanitizeModel('x', { label: 'X', own_key: 'mistral', key: KEY, api_key: KEY, endpoint: 'https://other.example/' });
t('a saved model names the provider', saved.own_key, 'mistral');
t('never the key', JSON.stringify(saved).includes(KEY), false);
t('and no address of its own', saved.endpoint, '');
t('a provider that this script does not know keeps its name', m._sanitizeModel('x', { label: 'X', own_key: 'zai', provider: 'zai' }).provider, 'zai');
t('without a key of its own it does not', m._sanitizeModel('x', { label: 'X', provider: 'zai' }).provider, 'custom');
p = page(); p._quickModelProviderLabel = (id) => id; const nf = js.indexOf('    function _providerNameOf(');
p._modelCatalogs[HERE] = { ownKey: [{ id: 'zai', name: 'Z.ai (GLM)' }] };
vm.runInContext(js.slice(nf, js.indexOf('\n    }\n', nf) + 6), p);
t('a provider has the name that the proxy gives it', p._providerNameOf('zai') + p._providerNameOf('else'), 'Z.ai (GLM)else');
const kept = (more) => { const row = m._sanitizeModel('x', { label: 'X', own_key: 'mistral', ...more }); return [row.answers, row.voice].join(); };
t('it keeps its voice', kept({ answers: 'speech', voice: 'Kore' }), 'speech,Kore');
t('a strange voice is dropped', kept({ answers: 'speech', voice: '<b>' }), 'speech,');
t('an image has none', kept({ answers: 'image', voice: 'Kore' }), 'image,');
t('and a strange kind is text', kept({ answers: 'toString' }), ',');

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
