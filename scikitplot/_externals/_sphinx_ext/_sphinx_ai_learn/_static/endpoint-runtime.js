/* AI Learn endpoint runtime: one proxy as the model authority, no assistant panel.
 *
 * Reads window.AI_LEARN_ENDPOINT_CONFIG (contract ai-learn-endpoint-v1, written
 * by the extension) and publishes the two read-only bridges the Learn studios
 * already use with the AI Assistant:
 *
 *   window.AI_ASSISTANT_MODEL_API     listModels, getState, selectModel, onChange
 *   window.AI_ASSISTANT_ENDPOINT_API  resolveEndpoint, getActiveProfile, getProfile,
 *                                     listProfiles, onProfileChange
 *
 * Models: the site's own list when it has one, else the live text backends the
 * proxy advertises in its generation catalog; the proxy's test (stub) backends
 * are added when stub_models is on. The page holds no key: requests carry no
 * credentials, and the proxy decides which provider serves a model.
 */
(function () {
  'use strict';

  var CATALOG_CONTRACT = 'scikitplot-generation-catalog-v1';
  var ROUTES = {
    chat: '/v1/chat/completions',
    image: '/v1/image',
    video: '/v1/video',
    audio: '/v1/audio',
    document: '/v1/document',
    publication: '/v1/learn'
  };
  var MAX_MODELS = 64;
  var DISCOVERY_TIMEOUT_MS = 8000;
  var MODEL_RE = /^[A-Za-z0-9][A-Za-z0-9._:\/-]{0,199}$/;
  var SOURCE = 'ai-learn-endpoint';

  var cfg = window.AI_LEARN_ENDPOINT_CONFIG;
  if (!cfg || cfg.contract !== 'ai-learn-endpoint-v1' || typeof cfg.base !== 'string' || !cfg.base) return;
  // The AI Assistant is the authority when it is on the page.
  if (window.AI_ASSISTANT_MODEL_API || window.AI_ASSISTANT_ENDPOINT_API) return;

  var base = cfg.base.replace(/\/+$/, '');
  var storageKey = 'ai-learn-endpoint-model:' + base;
  var listeners = [];

  function row(model, provider, execution) {
    return Object.freeze({
      id: model,
      label: execution === 'test' ? 'Stub · ' + model.replace(/^stub\//, '') : model,
      provider: String(provider || 'custom').slice(0, 80),
      model: model,
      description: execution === 'test' ? 'Proxy test backend: no provider call.' : '',
      info_url: '',
      is_custom: false
    });
  }

  var configured = (Array.isArray(cfg.models) ? cfg.models : [])
    .filter(function (m) { return typeof m === 'string' && MODEL_RE.test(m); })
    .map(function (m) { return row(m, 'custom', 'live'); });
  var discovered = { live: [], test: [] };

  function models() {
    var rows = configured.length ? configured.slice() : discovered.live.slice();
    if (cfg.stub_models === true) {
      discovered.test.forEach(function (r) {
        if (!rows.some(function (x) { return x.id === r.id; })) rows.push(r);
      });
    }
    return rows.slice(0, MAX_MODELS);
  }

  function readStored() {
    try { return String(window.localStorage.getItem(storageKey) || ''); } catch (_) { return ''; }
  }
  function writeStored(id) {
    try { window.localStorage.setItem(storageKey, id); } catch (_) {}
  }

  var selected = readStored();

  function active() {
    var rows = models();
    for (var i = 0; i < rows.length; i += 1) if (rows[i].id === selected) return rows[i];
    return rows.length ? rows[0] : null;
  }

  function state() {
    return Object.freeze({
      source: SOURCE,
      active: active(),
      effort: Object.freeze({ id: 'default', label: 'Default', supported: false })
    });
  }

  function notify() {
    var snapshot = state();
    listeners.slice().forEach(function (callback) { try { callback(snapshot); } catch (_) {} });
  }

  /** Keep the proxy's text backends: real model ids only (no namespace wildcards).
   * The proxy publishes the catalog under ``capabilities`` in its status document
   * (``GET /`` and ``/health``), the same place generation-ui.js reads it. */
  function readCatalog(packet) {
    var caps = packet && packet.capabilities;
    var catalog = caps && caps.generation_catalog;
    if (!catalog || catalog.contract !== CATALOG_CONTRACT || !Array.isArray(catalog.modalities)) return null;
    var text = catalog.modalities.filter(function (m) { return m && m.modality === 'text'; })[0];
    var out = { live: [], test: [] };
    var seen = {};
    (text && Array.isArray(text.backends) ? text.backends : []).forEach(function (b) {
      if (!b || typeof b.id !== 'string' || !MODEL_RE.test(b.id) || seen[b.id]) return;
      if (b.execution !== 'live' && b.execution !== 'test') return;
      seen[b.id] = true;
      out[b.execution].push(row(b.id, b.provider, b.execution));
    });
    out.live = out.live.slice(0, MAX_MODELS);
    out.test = out.test.slice(0, MAX_MODELS);
    return out;
  }

  var discovery = null;
  function discover() {
    if (discovery) return discovery;
    var controller = typeof AbortController === 'function' ? new AbortController() : null;
    var timer = controller ? window.setTimeout(function () { controller.abort(); }, DISCOVERY_TIMEOUT_MS) : null;
    discovery = Promise.resolve()
      .then(function () {
        return window.fetch(base + '/', {
          headers: { Accept: 'application/json' },
          credentials: 'omit',
          mode: 'cors',
          signal: controller ? controller.signal : undefined
        });
      })
      .then(function (response) { return response && response.ok ? response.json() : null; })
      .then(function (packet) {
        var found = readCatalog(packet);
        if (found) { discovered = found; notify(); }
        return found !== null;
      })
      .catch(function () { return false; })
      .then(function (ok) { if (timer !== null) window.clearTimeout(timer); return ok; });
    return discovery;
  }

  var modelApi = Object.freeze({
    authorityName: 'the site AI endpoint',
    listModels: function () { return models(); },
    getState: function () { return state(); },
    selectModel: function (id) {
      id = String(id || '');
      if (!models().some(function (r) { return r.id === id; })) return false;
      selected = id;
      writeStored(id);
      notify();
      return true;
    },
    onChange: function (callback) {
      if (typeof callback !== 'function') return function () {};
      listeners.push(callback);
      return function () {
        var index = listeners.indexOf(callback);
        if (index >= 0) listeners.splice(index, 1);
      };
    },
    refresh: function () { discovery = null; return discover(); }
  });

  var profile = Object.freeze({
    label: 'Site AI endpoint',
    base: base,
    chat: base + ROUTES.chat,
    share: '',
    training: '',
    image: base + ROUTES.image,
    video: base + ROUTES.video,
    audio: base + ROUTES.audio,
    document: base + ROUTES.document,
    publication: base + ROUTES.publication,
    datasetRepo: '',
    ttlDays: 30,
    source: 'site'
  });

  var endpointApi = Object.freeze({
    resolveEndpoint: function (feature) {
      feature = String(feature || '');
      return Object.prototype.hasOwnProperty.call(ROUTES, feature) ? base + ROUTES[feature] : '';
    },
    getActiveProfile: function () { return 'site'; },
    getProfile: function (key) { return String(key || '') === 'site' ? profile : null; },
    listProfiles: function () { return ['site']; },
    onProfileChange: function () { return function () {}; }
  });

  try {
    Object.defineProperty(window, 'AI_ASSISTANT_MODEL_API', { value: modelApi, configurable: false, enumerable: false, writable: false });
    Object.defineProperty(window, 'AI_ASSISTANT_ENDPOINT_API', { value: endpointApi, configurable: false, enumerable: false, writable: false });
  } catch (_) { return; }
  discover();
  try { window.dispatchEvent(new CustomEvent('ai-assistant-model-api-ready')); } catch (_) {}
}());
