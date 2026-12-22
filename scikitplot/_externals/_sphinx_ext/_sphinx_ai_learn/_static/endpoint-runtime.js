/* AI Learn endpoint runtime: one proxy as the model authority, no assistant panel.
 *
 * Reads window.AI_LEARN_ENDPOINT_CONFIG (contract ai-learn-endpoint-v1, written
 * by the extension) and publishes the two read-only bridges the Learn studios
 * already use with the AI Assistant:
 *
 *   window.AI_ASSISTANT_MODEL_API     listModels, getState, selectModel, nextModel, onChange
 *   window.AI_ASSISTANT_ENDPOINT_API  resolveEndpoint, getActiveProfile, getProfile,
 *                                     listProfiles, onProfileChange
 *
 * Models: the site's own list when it has one, else the live text backends the
 * proxy advertises in its generation catalog, by provider when there are
 * several; the proxy's test (stub) backends are added when stub_models is on.
 * A model whose provider refuses (no credit) is listed with the reason and is
 * used only when the reader insists. The page holds no key: requests carry no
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
  var MAX_MODELS = 128;
  var DISCOVERY_TIMEOUT_MS = 8000;
  var MODEL_RE = /^[A-Za-z0-9@][A-Za-z0-9._:\/@-]{0,255}$/;
  var SOURCE = 'ai-learn-endpoint';

  var cfg = window.AI_LEARN_ENDPOINT_CONFIG;
  if (!cfg || cfg.contract !== 'ai-learn-endpoint-v1' || typeof cfg.base !== 'string' || !cfg.base) return;
  // The AI Assistant is the authority when it is on the page.
  if (window.AI_ASSISTANT_MODEL_API || window.AI_ASSISTANT_ENDPOINT_API) return;

  var base = cfg.base.replace(/\/+$/, '');
  var storageKey = 'ai-learn-endpoint-model:' + base;
  var listeners = [];

  var REASONS = {
    'provider-out-of-credit': 'no credit left',
    'provider-key-rejected': 'key not accepted',
    'provider-key-missing': 'not set up',
    'model-not-served': 'no longer served'
  };

  /** ``more``: ``label``, and ``refused``, the reason why the provider does not answer. */
  function row(model, provider, execution, more) {
    more = more || {};
    var who = String(provider || 'custom').slice(0, 80);
    var why = more.refused ? (Object.prototype.hasOwnProperty.call(REASONS, more.refused) ? REASONS[more.refused] : 'not available now') : '';
    return Object.freeze({
      id: model,
      label: more.label || (execution === 'test' ? 'Stub · ' + model.replace(/^stub\//, '') : model),
      provider: who,
      model: model,
      hint: who + (why ? ' — ' + why : ''),
      refused: !!why,
      description: execution === 'test' ? 'Proxy test backend: no provider call.' : '',
      info_url: '',
      is_custom: false
    });
  }

  var configured = (Array.isArray(cfg.models) ? cfg.models : [])
    .filter(function (m) { return typeof m === 'string' && MODEL_RE.test(m); });
  var discovered = { live: [], test: [], offers: [], preferred: '', fallback: true, several: false };

  /** The site's own list. Which providers have a model is known after discovery. */
  function configuredRows() {
    var rows = [];
    configured.forEach(function (model) {
      var from = discovered.offers.filter(function (o) { return o.model === model || o.route === model; });
      rows.push(together(model, from));
      if (from.length > 1) from.forEach(function (o) { rows.push(offered(o)); });
    });
    return rows;
  }

  /** A model that any of its providers may answer, in the site's order. */
  function together(model, from) {
    var ready = from.filter(function (o) { return !o.reason; });
    var names = (ready.length ? ready : from).map(function (o) { return o.name; }).join(', then ');
    return row(model, names, 'live', { refused: from.length && !ready.length ? from[0].reason : '' });
  }

  function offered(o) {
    return row(o.route, o.name, 'live', { refused: o.reason, label: discovered.several ? o.model.split('/').pop() + ' · ' + o.name : o.model });
  }

  function models() {
    var rows = configured.length ? configuredRows() : discovered.live.slice();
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
  /** A refused model the reader chose all the same. */
  var insisted = '';

  function active() {
    var rows = models();
    function first(test) { return rows.filter(test)[0]; }
    return first(function (r) { return r.id === selected && (!r.refused || r.id === insisted); }) ||
      // The site's own list has an order; otherwise the proxy says what to offer first.
      (configured.length ? null : first(function (r) { return r.id === discovered.preferred && !r.refused; })) ||
      first(function (r) { return !r.refused && r.id.indexOf('stub/') !== 0; }) ||
      rows[0] || null;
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
    var choice = catalog.text_choice && typeof catalog.text_choice === 'object' ? catalog.text_choice : {};
    var providers = (Array.isArray(choice.providers) ? choice.providers : []).filter(function (p) {
      return p && typeof p.id === 'string' && /^[a-z0-9-]{1,64}$/.test(p.id) && p.state !== 'not-configured' && Array.isArray(p.models);
    });
    var out = {
      live: [], test: [], offers: [], several: providers.length > 1, fallback: choice.fallback !== false,
      preferred: String(choice.default || (text && text.preferred) || '')
    };
    providers.forEach(function (p) {
      p.models.forEach(function (m) {
        if (!m || typeof m.id !== 'string' || !MODEL_RE.test(m.id)) return;
        out.offers.push({
          model: m.id, route: out.several ? m.id + '@' + p.id : m.id, name: String(p.name || p.id).slice(0, 40),
          reason: p.state === 'refused' ? String(p.reason || 'refused') : typeof m.reason === 'string' ? m.reason : ''
        });
      });
    });
    var seen = {};
    (text && Array.isArray(text.backends) ? text.backends : []).forEach(function (b) {
      if (!b || typeof b.id !== 'string' || !MODEL_RE.test(b.id) || seen[b.id]) return;
      if (b.execution !== 'live' && b.execution !== 'test') return;
      seen[b.id] = true;
      out[b.execution].push(row(b.id, b.provider, b.execution));
    });
    if (out.offers.length) {
      discovered = out;  // offered() reads whether there is a choice
      var shared = out.offers.filter(function (o) { return o.model === out.preferred; });
      out.live = (shared.length > 1 ? [together(out.preferred, shared)] : [])
        .concat(out.offers.filter(function (o) { return !o.reason; }).map(offered),
          out.offers.filter(function (o) { return o.reason; }).map(offered));
      if (shared.length === 1) out.preferred = shared[0].route;
    }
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
      insisted = id;
      writeStored(id);
      notify();
      return true;
    },
    /**
     * Another model for a request that model ``id`` refused without a charge.
     * Null when the reader chose that provider, or the site allows no second try.
     */
    nextModel: function (id) {
      return modelApi.refresh().then(function () {
        insisted = '';
        notify();
        var next = active();
        var chosen = discovered.offers.some(function (o) { return o.route === id && o.route !== o.model; });
        if (!next || next.id === id || next.refused || next.id.indexOf('stub/') === 0 || chosen || !discovered.fallback) return null;
        return next;
      });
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
