// Which models can answer now: the page's list combined with the proxy's catalog.
import fs from 'node:fs';
const src = fs.readFileSync(process.argv[2], 'utf8');
let failed = 0, passed = 0;
const t = (name, got, want) => {
  if (JSON.stringify(got) === JSON.stringify(want)) { passed++; return; }
  failed++; console.error('FAIL ' + name + '\n  got  ' + JSON.stringify(got) + '\n  want ' + JSON.stringify(want));
};
const cut = (from, to) => { const i = src.indexOf(from), j = src.indexOf(to, i + 1);
  if (i < 0 || j < 0) throw new Error('not found: ' + from); return src.slice(i, j); };
const store = new Map();
const sessionStorage = { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, v) };
const window = { location: { href: 'https://docs.example/' } };
const fn = (name) => cut('    function ' + name + '(', '\n    }\n') + '\n    }\n';
const make = (config = {}) => new Function('sessionStorage', 'window', '_cfg',
  "var _activeModelIdMemory = null, _refusedModelChosen = '', _PANEL_MODEL_KEY = 'm';"
  + "function _isBuiltInStubModel(m) { return /^stub-/.test(m.id); }"
  + cut('    function _capsOrigin(endpoint) {', '\n    }\n') + '\n    }\n'
  + cut('    function _getActiveModelId(models) {', '\n    }\n') + '\n    }\n'
  + cut('    var _MODEL_CATALOG_CONTRACT', '    /**\n     * The chat address of an endpoint profile the reader added')
  + ['_parseOwnKey', '_offeredModelId', '_mergeModelCatalogs', '_providersOf', '_isOfferedBy', '_providerNameOf', '_strHash',
    '_quickModelProviderLabel', '_quickModelMenu', '_modelProviders', '_modelHint', '_findModel', '_setActiveModelId'].map(fn).join('')
  + 'function _quickModelCandidates(cfg) { return cfg.panelApiModels; }'
  + 'return { parse: _parseModelCatalog, serves: _catalogServes, merge: _mergeModelCatalogs, active: _getActiveModelId,'
  + ' choose: _setActiveModelId, menu: _quickModelMenu, hint: _modelHint, name: _providerNameOf, providers: _providersOf,'
  + ' know: (o, c) => { _modelCatalogs[o] = c; } };')(sessionStorage, window, () => config);
const api = make();

const doc = (backends, more = {}) => ({ capabilities: { generation_catalog: { contract: 'scikitplot-generation-catalog-v1',
  modalities: [{ modality: 'image', backends: [] }, { modality: 'text', state: 'live', reason: 'routed-models', backends, ...more }] } } });
const live = (id, provider = 'nebius') => ({ id, provider, model: id, execution: 'live' });
const stub = { id: 'stub/error', provider: 'stub', execution: 'test' };
const P = 'https://proxy.example/v1/chat/completions', O = 'https://proxy.example';
const at = (m) => m.endpoint || P;
const conf = [
  { id: 'gone', model: 'org/gone', label: 'Gone', default: true, description: 'Fast.' },
  { id: 'kept', model: 'org/kept', label: 'Kept' },
  { id: 'elsewhere', model: 'x/y', endpoint: 'https://other.example/v1/chat/completions' },
  { id: 'stub-error', model: 'stub/error:503' },
];
const frozen = JSON.stringify(conf);
const cat = api.parse(doc([live('org/kept'), live('a/new'), live('b/best'), live('wild/*'), stub], { preferred: 'b/best' }));

// Reading the catalog.
t('an old proxy has no catalog', [api.parse({}), api.parse(null), api.parse({ capabilities: { generation_catalog: { contract: 'v9', modalities: [{ modality: 'text', backends: [live('a/b')] }] } } })], [null, null, null]);
t('hostile ids are dropped', api.parse(doc([live('<img src=x>'), live('a"b'), live('ok/m'), null, { id: 5 }])).backends.map((b) => b.id), ['ok/m']);
t('an argument after the id is not part of it', [api.serves(cat, 'stub/error:503'), api.serves(cat, 'org/kept:fast'), api.serves(cat, 'org/gone')], [true, true, false]);
t('a namespace serves what is in it', [api.serves(cat, 'wild/anything'), api.serves(cat, 'wilder/x')], [true, false]);

// Combining.
const merged = api.merge(conf, { [O]: cat }, at);
t('the order is kept and new models follow, the preferred one first', merged.map((m) => m.model), ['org/gone', 'org/kept', 'x/y', 'stub/error:503', 'b/best', 'a/new']);
t('what cannot answer is marked', merged.map((m) => !!m.disabled), [true, false, false, false, false, false]);
t('and says so before its own text', merged[0].description, 'Not available now. Fast.');
t('the configured list is not changed', JSON.stringify(conf), frozen);
t('a new model goes to the same proxy', [merged[4].endpoint, merged[4].label, merged[4].description], [P, 'best', 'Offered by this site\u2019s AI service (Nebius).']);
t('without an answer nothing changes', api.merge(conf, {}, at), conf);
t('a proxy without a catalog changes nothing', api.merge(conf, { [O]: false }, at), conf);
const none = api.parse(doc([stub], { state: 'unavailable', reason: 'provider-out-of-credit' }));
t('the reason is told', api.merge(conf, { [O]: none }, at)[0].description, 'The provider account of this site has no credit left. Fast.');
const many = api.parse(doc(Array.from({ length: 300 }, (_, i) => live('m/' + i))));
t('hundreds of models do not flood the list', api.merge([conf[1]], { [O]: many }, at).length, 65);
t('a model marked for the future stays as it is', api.merge([{ id: 'f', model: 'f/f', disabled: true, description: 'Soon.' }], { [O]: cat }, at)[0].description, 'Soon.');
t('merging again gives the same', api.merge(conf, { [O]: cat }, at), merged);

// Two providers with a key: the reader sees both and chooses (reported 2026-12-22).
const S = 'openai/gpt-oss-20b', HF = 'Qwen/Coder-7B', NEB = 'deepseek-ai/DeepSeek-V3';
const provider = (id, name, models, more = {}) => ({ id, name, state: 'ready', reason: null, models: models.map((m) => ({ id: m })), ...more });
const EMPTY = { state: 'refused', reason: 'provider-out-of-credit' };
const both = (hf = {}, neb = {}, choice = {}, backends = [live(S), live(NEB), stub]) => {
  const d = doc(backends);
  d.capabilities.generation_catalog.text_choice = { default: S, fallback: true, ...choice, providers: [
    provider('huggingface', 'Hugging Face', [S, HF], hf), provider('nebius', 'Nebius', [S, NEB, 'own/*'], neb),
    provider('model-space', 'Our Space', ['z/z'], { state: 'not-configured' })] };
  return api.parse(d);
};
const site = [{ id: 'oss', model: S, label: 'GPT-OSS', default: true }, { id: 'qwen', model: HF, label: 'Qwen', description: 'Code.' }, conf[3]];
const all = api.merge(site, { [O]: both() }, at);
t('the site\u2019s own first, then every model of every provider, named', all.map((m) => [m.model, m.label || '']), [
  [S, 'GPT-OSS'], [HF, 'Qwen'], ['stub/error:503', ''],
  [S + '@huggingface', 'gpt-oss-20b \u00b7 Hugging Face'], [S + '@nebius', 'gpt-oss-20b \u00b7 Nebius'], [NEB + '@nebius', 'DeepSeek-V3 \u00b7 Nebius']]);
t('a model with one provider is listed once', all.filter((m) => m.model.startsWith(HF)).length, 1);
t('who may answer', all.slice(0, 3).map((m) => (m._offeredBy || []).map((o) => o.name)), [['Hugging Face', 'Nebius'], ['Hugging Face'], []]);
const broke = api.merge(site, { [O]: both(EMPTY) }, at);
t('without credit the models stay, with the reason, and can be tried', broke.filter((m) => m._refused).map((m) => [m.model, !!m.disabled, m._refused]), [
  [HF, false, 'provider-out-of-credit'], [S + '@huggingface', false, 'provider-out-of-credit']]);
t('the reason is before the site\u2019s own text', broke[1].description, 'The provider account of this site has no credit left. Code.');
t('a model the other provider has is not refused', broke[0]._refused, undefined);
t('what can answer comes before what cannot', broke.slice(3).map((m) => m.model), [S + '@nebius', NEB + '@nebius', S + '@huggingface']);
t('menus say who and why', [api.hint(broke[0]), api.hint(broke[1]), api.hint(all[0])], ['Nebius', 'Hugging Face \u2014 no credit left', 'Hugging Face, then Nebius']);
const one = both(); one.providers.pop();
t('with one provider nothing is named', api.merge([site[0]], { [O]: one }, at).map((m) => [m.model, m.label]), [[S, 'GPT-OSS'], [HF, 'Coder-7B']]);
const retired = both(); retired.providers[1].models[1].reason = 'model-not-served';
t('one retired model is marked alone', api.merge(site, { [O]: retired }, at).filter((m) => m._refused).map((m) => m.model), [NEB + '@nebius']);
t('a route in conf.py is one provider', api.merge([{ id: 'r', model: S + '@nebius' }], { [O]: both({}, EMPTY) }, at)[0]._refused, 'provider-out-of-credit');
t('long names keep different ids', new Set(['a', 'b'].map((x) => api.merge([site[0]], { [O]: api.parse(doc([live('m/' + 'x'.repeat(90) + x)])) }, at)[1].id)).size, 2);
t('and fit the model store', api.merge([site[0]], { [O]: api.parse(doc([live('m/' + 'x'.repeat(90))])) }, at)[1].id.length <= 64, true);
t('the site may forbid a second try', [both().fallback, both({}, {}, { fallback: false }).fallback, cat.fallback], [true, false, true]);
t('hostile provider rows are dropped', api.parse((() => { const d = doc([]); d.capabilities.generation_catalog.text_choice = { default: 5, providers: [
  { id: '<b>', models: [] }, null, { id: 'ok', name: 7, state: 'refused', reason: {}, models: [{ id: 'a b' }, { id: 'a/b' }] }] }; return d; })()).providers,
  [{ id: 'ok', name: 'ok', reason: 'refused', models: [{ id: 'a/b', reason: 'refused' }] }]);
{
  const page = make({ panelApiModels: broke }); page.know(O, both(EMPTY));
  store.clear();
  t('a refused model is never used by itself', page.active([broke[1], broke[0]]), 'oss');
  page.choose('qwen'); t('but the reader may insist', page.active(broke), 'qwen');
  store.set('m', 'qwen'); t('not on the next page', make({ panelApiModels: broke }).active(broke), 'oss');
  t('refused is better than a test answer', make().active([broke[1], broke[2]]), 'qwen');
  t('the providers to choose from', page.providers(broke).map((p) => [p.name, p.reason]), [['Hugging Face', 'provider-out-of-credit'], ['Nebius', '']]);
  t('the name behind an answer', [page.name('nebius'), page.name('huggingface'), page.name('groq'), page.name('x')], ['Nebius', 'Hugging Face', 'Groq', 'x']);
  store.clear();
  const big = both(); big.providers[1].models = Array.from({ length: 40 }, (_, i) => ({ id: 'n/' + i, reason: '' }));
  const list = api.merge(site, { [O]: big }, at), menu = make().menu({ panelApiModels: list });
  t('short menus stay short and say how many there are', [menu.models.length, menu.total], [3 + 5, 3 + 40]);
  const last = list[list.length - 1].id, other = make({ panelApiModels: list }); other.choose(last);
  t('and always hold the active one', other.menu({ panelApiModels: list }).models.some((m) => m.id === last), true);
}

// Choosing.
t('a dead default is replaced by the first configured model that works', api.active([merged[0], merged[1], merged[3]]), 'kept');
t('the proxy\u2019s preferred model before others', make().active([merged[0], merged[3], merged[5], merged[4]]), 'proxy--b--best');
t('a test model never answers for a real one', make().active([merged[0], merged[3]]), 'gone');
store.set('m', 'stub-error'); t('unless the reader chose it', make().active([merged[0], merged[3]]), 'stub-error');
store.set('m', 'gone'); t('a saved choice that died is not used', make().active(merged), 'kept');
t('but it is remembered', store.get('m'), 'gone');
store.set('m', 'kept'); t('a saved choice that works is kept', make().active([{ ...conf[0] }, conf[1]]), 'kept');
store.clear(); t('the default is used while it works', make().active(conf), 'gone');
t('an empty list has no active model', make().active([]), null);

// A refusal that cost nothing: which model gets the same question.
{
  const START = [{ id: 'oss', model: S }, { id: 'plain', model: HF }, { id: 'named', model: S + '@huggingface' },
    { id: 'ready', model: NEB + '@nebius' }, { id: 'away', model: 'x/y', endpoint: 'https://other.example/v1/chat/completions' }, conf[3]];
  const ask = async (code, from, after, { fallback = true, tried = {}, several = true } = {}) => {
    const run = new Function('S', 'window', `var _refusedModelChosen = 'x', _modelCatalogs = {}, now = null, read = 0;
      function _safeErrorDiagnostic(e) { return e; } function _cfg() { return {}; }
      function _isBuiltInStubModel(m) { return /^stub-/.test(m.id); }
      function _modelEndpoint(m) { return m.endpoint || '${P}'; }
      async function _refreshModelCatalog(again) { read += again ? 1 : 0; now = S.after;
        _modelCatalogs['${O}'] = { fallback: S.fallback, providers: S.several ? [1, 2] : [1] }; }
      var shown = 0; function _showActiveModel() { shown += 1; }
      function _getActiveModel() { return now; }`
      + cut('    function _capsOrigin(endpoint) {', '\n    }\n') + '\n    }\n'
      + cut('    var _FREE_REFUSAL_RE', '\n') + '\n' + cut('    async function _nextModelAfterRefusal(', '\n    }\n') + '\n    }\n'
      + 'return _nextModelAfterRefusal(S.error, S.from, S.tried).then((m) => [m && m.id, read, _refusedModelChosen + shown, Object.keys(S.tried)]);');
    return run({ error: { code }, from, after, fallback, tried, several }, window);
  };
  const by = Object.fromEntries(START.map((m) => [m.id, m])), NO = 'UPSTREAM_OUT_OF_CREDIT';
  for (const code of [NO, 'UPSTREAM_MODEL_NOT_AVAILABLE', 'UPSTREAM_AUTH_OR_ACCESS_REJECTED', 'PROXY_MODEL_NOT_ALLOWED'])
    t(code + ' goes to the next model', await ask(code, by.plain, by.ready), ['ready', 1, '1', ['plain']]);
  for (const code of ['UPSTREAM_RATE_LIMITED', 'UPSTREAM_SERVICE_ERROR', 'AI_NETWORK_ERROR', 'PROXY_CONTEXT_INVALID'])
    t(code + ' may have cost something', await ask(code, by.plain, by.ready), [null, 0, 'x0', []]);
  t('the reader named the provider: nobody else gets the text', (await ask(NO, by.named, by.ready))[0], null);
  t('with one provider there was nothing to name', (await ask(NO, { id: 'odd', model: '@cf/x@y' }, by.plain, { several: false }))[0], 'plain');
  t('the site forbids a second try', (await ask(NO, by.plain, by.ready, { fallback: false }))[0], null);
  t('no model is asked twice', (await ask(NO, by.plain, by.oss, { tried: { oss: true } }))[0], null);
  t('nor the same one again', (await ask(NO, by.plain, by.plain))[0], null);
  t('nor one that is refused too', (await ask(NO, by.plain, { ...by.oss, _refused: 'provider-out-of-credit' }))[0], null);
  t('nor a test model', (await ask(NO, by.plain, by['stub-error']))[0], null);
  t('nor another service', (await ask(NO, by.plain, by.away))[0], null);
  t('without a model list there is no next one', (await ask(NO, null, by.ready))[0], null);
}

console.log(passed + ' passed, ' + failed + ' failed');
process.exit(failed ? 1 : 0);
