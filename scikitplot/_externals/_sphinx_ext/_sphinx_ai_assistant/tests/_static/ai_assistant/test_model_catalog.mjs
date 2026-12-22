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
const make = () => new Function('sessionStorage', 'window',
  "var _activeModelIdMemory = null, _PANEL_MODEL_KEY = 'm';"
  + "function _isBuiltInStubModel(m) { return /^stub-/.test(m.id); }"
  + cut('    function _capsOrigin(endpoint) {', '\n    }\n') + '\n    }\n'
  + cut('    function _getActiveModelId(models) {', '\n    }\n') + '\n    }\n'
  + cut('    var _MODEL_CATALOG_CONTRACT', '    /** The address a model')
  + cut('    function _mergeModelCatalogs(', '\n    }\n') + '\n    }\n'
  + 'return { parse: _parseModelCatalog, serves: _catalogServes, merge: _mergeModelCatalogs, active: _getActiveModelId };')(sessionStorage, window);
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
t('a new model goes to the same proxy', [merged[4].endpoint, merged[4].label, merged[4].description], [P, 'best', 'Offered by this site\u2019s AI service (nebius).']);
t('without an answer nothing changes', api.merge(conf, {}, at), conf);
t('a proxy without a catalog changes nothing', api.merge(conf, { [O]: false }, at), conf);
const none = api.parse(doc([stub], { state: 'unavailable', reason: 'provider-out-of-credit' }));
t('the reason is told', api.merge(conf, { [O]: none }, at)[0].description, 'The provider account of this site has no credit left. Fast.');
const many = api.parse(doc(Array.from({ length: 300 }, (_, i) => live('m/' + i))));
t('hundreds of models do not flood the list', api.merge([conf[1]], { [O]: many }, at).length, 21);
t('a model marked for the future stays as it is', api.merge([{ id: 'f', model: 'f/f', disabled: true, description: 'Soon.' }], { [O]: cat }, at)[0].description, 'Soon.');
t('merging again gives the same', api.merge(conf, { [O]: cat }, at), merged);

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

console.log(passed + ' passed, ' + failed + ' failed');
process.exit(failed ? 1 : 0);
