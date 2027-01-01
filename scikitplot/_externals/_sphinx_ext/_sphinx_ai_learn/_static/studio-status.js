/* Live studio status: what this page can do now, and where a draft would go.
 *
 * Every form holds one [data-studio-status] list, in its line "Model", and a sentence
 * in plain words below its buttons. The form of an entry (data-studio-publishes="true":
 * Topic, Source, Open Problem, Skill, Topic Prompt) also says where a draft is
 * published. A medium (document, audio, whiteboard, video) stays in the browser.
 *
 * Facts come from the proxy only: its capability document (shared request,
 * see discoverCapabilities) and GET /v1/learn, which answers for the calling
 * site. What cannot be read is shown as unknown, never as ready.
 *
 *   window.AI_LEARN_STUDIO_STATUS
 *     describeMode, describeGeneration, describeMedia, describePublication   pure functions
 *     generation(root)    what the studio can make now, with `endpoint`, `renderer` and
 *                         `can` (false: a request cannot give a result), `paused` by the owner
 *     publication(root)   the last publication description of a studio
 *     askPublication()    ask where this site publishes; a promise of a description
 *     refresh(root)       ask again; a promise of generation(root)
 *   event 'ai-learn-studio-status' on the list, bubbling, after each update
 *
 * A description is {state, label, detail}: state is pending | ready | test |
 * off (the chip colour), label the chip text, detail one sentence.
 */
(function () {
  'use strict';

  var CAPABILITY_CONTRACT = 'learn.publication-capability.v2';
  var REPOSITORY_RE = /^[A-Za-z0-9](?:[A-Za-z0-9_.-]{0,98}[A-Za-z0-9])?\/[A-Za-z0-9](?:[A-Za-z0-9_.-]{0,98}[A-Za-z0-9])?$/;
  // The assistant panel publishes its API after this script on some pages.
  var AUTHORITY_WAIT_MS = 8000;

  function describe(state, label, detail, extra) {
    return Object.assign({state: state, label: label, detail: detail}, extra || {});
  }

  function hostOf(url) {
    try { return new URL(String(url || '')).hostname.toLowerCase(); } catch (_) { return ''; }
  }

  function isLoopback(host) {
    return host === 'localhost' || host === '127.0.0.1' || host === '::1' || host === '[::1]';
  }

  /** Where generation runs. reachable: true, false, or null while unknown. */
  function describeMode(endpoint, reachable) {
    if (!endpoint) {
      return describe('off', 'Offline', 'This site has no AI service.');
    }
    var host = hostOf(endpoint);
    var place = isLoopback(host) ? 'Local' : 'Online';
    var where = isLoopback(host) ? 'the AI service on this computer (' + host + ')' : host;
    if (reachable === false && place === 'Online' && navigator.onLine === false) return describe('off', 'Unreachable', 'You are offline, so there is no way to ' + where + '.');
    if (reachable === false) return describe('off', 'Unreachable', 'No answer from ' + where + '. It may be starting, offline, or not open to this site.');
    if (reachable !== true) return describe('pending', 'Checking', 'Contacting ' + where + '.');
    return describe('ready', place, 'Connected to ' + where + '.');
  }

  function rowFor(rows, model) { return ui().rowFor(rows, model); }

  /** The owner has paused what costs money. A request would be refused, so `can` is false. */
  function paused() { return describe('off', 'Paused', ui().PAUSED, {paused: true}); }

  /**
   * The provider and the model of "model@provider", the form a site with several
   * providers uses; null for any other name or when the service does not list it.
   */
  function routeFor(providers, model) {
    var at = model.lastIndexOf('@');
    var provider = at > 0 && providers.find(function (p) { return p && p.id === model.slice(at + 1) && Array.isArray(p.models); });
    var row = provider && rowFor(provider.models.filter(function (m) { return m && typeof m.id === 'string'; }), model.slice(0, at));
    return row ? {model: model.slice(0, at), name: String(provider.name || provider.id).slice(0, 40),
      reason: provider.state === 'refused' ? String(provider.reason || 'refused') : String(row.reason || '')} : null;
  }

  /** Why a provider cannot answer now, from the catalog's reason. */
  var HELD_BACK = {
    'provider-out-of-credit': 'The AI provider\'s account has no credit left. This usually clears when the site\'s owner tops it up.',
    'provider-key-rejected': 'The AI provider did not accept this site\'s key. Only the site\'s owner can fix this.',
    'provider-key-missing': 'The AI provider for this site is not set up yet. Only the site\'s owner can fix this.',
    'model-not-served': 'The AI provider no longer serves this site\'s models.'
  };

  /** Text generation for the selected model, from the proxy's catalog row and its list of providers. `isPaused`: by the owner. */
  function describeGeneration(entry, model, providers, isPaused) {
    model = String(model || '');
    if (!entry) return describe('pending', 'Unknown', 'This AI service does not say which models it serves.');
    var why = Object.prototype.hasOwnProperty.call(HELD_BACK, entry.reason) ? HELD_BACK[entry.reason] : '';
    if (entry.state === 'unavailable') return describe('off', 'Unavailable', why || 'This AI service has no text model available now.');
    if (!model) return describe('pending', 'Choose a model', 'Choose a model to generate a draft.');
    var route = routeFor(providers || [], model);
    if (route) {
      if (isPaused) return paused();
      var held = Object.prototype.hasOwnProperty.call(HELD_BACK, route.reason) ? ' ' + HELD_BACK[route.reason] : '';
      return route.reason
        ? describe('off', 'Unavailable', route.name + ' does not answer now for ' + route.model + '.' + held + ' Choose another model.')
        : describe('ready', 'Ready', 'Drafts are written by ' + route.model + ' from ' + route.name + '.');
    }
    var backend = rowFor(entry.backends, model);
    if (!backend) return describe('pending', 'Model not listed', 'This AI service does not list ' + model + ', so it may refuse it.');
    if (backend.execution === 'test') return describe('test', 'Test model', model + ' is a test model: it returns sample text, not a real draft.' + (why ? ' ' + why : ''));
    return isPaused ? paused() : describe('ready', 'Ready', 'Drafts are written by ' + model + '.');
  }

  /** What a reader gets from the services that make pictures, speech and videos. */
  var MEDIA = {
    document: {ready: 'Documents are written by '},
    audio: {ready: 'Audio is spoken by ', test: 'This site has no voice service yet: you get a short test tone, not speech.', off: 'This site has no voice service yet.'},
    image: {ready: 'Whiteboards are drawn by ', test: 'This site has no picture service yet: you get a sample picture, not a whiteboard.', off: 'This site has no picture service yet.'},
    video: {ready: 'Videos are made by ', test: 'Video is in test mode: every step runs, but no video is made.', off: 'This site does not make videos yet.'}
  };

  /**
   * What a media studio can make now.
   *
   * A document is written by the chosen text model. The other media have a service
   * of their own (`renderer`), or an address that the site's owner set (`own`), which no pause reaches.
   */
  function describeMedia(feature, entry, renderer, own, isPaused) {
    var words = MEDIA[feature];
    if (own) return describe('ready', 'Ready', words.ready + 'a service that this site\'s owner chose.');
    if (!renderer) return describe('off', 'Not available', words.off);
    if (entry.state === 'test') return describe('test', 'Test only', words.test);
    return isPaused ? paused() : describe('ready', 'Ready', words.ready + (renderer.model || renderer.id) + '.');
  }

  /**
   * Where a reviewed draft goes. canPublish is true, false, or null when
   * unknown (the server still decides when the reader tries). maxBytes is the
   * largest request that the service takes, and waiting says that no answer came yet.
   */
  function describePublication(status, doc) {
    function result(state, label, detail, canPublish, repository) {
      return describe(state, label, detail, {canPublish: canPublish, repository: repository || ''});
    }
    if (status === 'offline') return result('off', 'Offline', 'Without an AI service nothing can be published from here.', false);
    if (status === 'pending') return Object.assign(result('pending', 'Checking', 'Checking where this site publishes.', null), {waiting: true});
    if (status === 'unreachable' || !doc || doc.contract !== CAPABILITY_CONTRACT || typeof doc.enabled !== 'boolean') {
      return result('pending', 'Unknown', 'The AI service did not say where this site publishes.', null);
    }
    if (!doc.enabled) {
      return doc.reason === 'site-not-configured'
        ? result('off', 'Site not registered', 'This AI service does not know this site, so drafts cannot be published from here.', false)
        : result('off', 'Off for this site', 'Publishing is turned off for this site. Your drafts stay in this browser.', false);
    }
    var repository = String(doc.repository || '');
    if (!REPOSITORY_RE.test(repository)) {
      return result('pending', 'Unknown', 'The AI service did not name a valid repository.', null);
    }
    var request = doc.draft_pull_requests === true ? 'draft pull request' : 'pull request';
    if (doc.mode === 'stub') return result('test', 'Test only', 'Publishing is in test mode: nothing is sent to ' + repository + '.', true, repository);
    if (doc.reason === 'destination-refused') {
      return result('off', 'Refused', 'GitHub refused this site\'s publishing key for ' + repository + ' a moment ago. Only the site\'s owner can fix this.', false, repository);
    }
    if (doc.ready !== true) return result('off', 'Not ready', 'Publishing to ' + repository + ' is not set up on the AI service yet.', false, repository);
    var most = Number(doc.max_request_bytes);
    return Object.assign(result('ready', repository, 'A reviewed draft opens a ' + request + ' in ' + repository + '.', true, repository),
      most > 0 ? {maxBytes: most} : {});
  }

  function ui() { return window.AI_LEARN_GENERATION_UI || null; }

  /** Ask the AI service where this site publishes. The answer is a description; asking never fails. */
  function askPublication() {
    var target = ui() ? ui().publicationEndpoint() : '';
    if (!target) return Promise.resolve(describePublication('offline'));
    return ui().fetchJson(target, {headers: {'Accept': 'application/json'}}, {
      label: 'Publication status', timeoutMs: 12000, maxBytes: 64 * 1024, explain: false
    }).then(function (packet) {
      return packet.response.ok ? describePublication('answered', packet.body) : describePublication('unreachable');
    }).catch(function () { return describePublication('unreachable'); });
  }

  function paint(list, name, row) {
    var node = list.querySelector('[data-studio-' + name + ']');
    if (!node) return;
    node.dataset.state = row.state;
    node.toggleAttribute('data-paused', row.paused === true);
    node.title = row.detail;
    var strong = node.querySelector('strong');
    if (strong) strong.textContent = row.label;
  }

  function endpointApi() {
    var api = window.AI_ASSISTANT_ENDPOINT_API;
    return api && typeof api.resolveEndpoint === 'function' ? api : null;
  }

  /**
   * True when the site's owner gave a feature an address apart from the service.
   * It says nothing about itself, so it is used as it is. A picture needs the name
   * of its renderer, which only the service tells.
   */
  function ownRoute(feature) {
    if (['audio', 'video', 'document'].indexOf(feature) === -1) return false;
    try {
      var api = endpointApi(), profile = api.getProfile(api.getActiveProfile()) || {};
      var route = String(profile[feature] || '').trim().replace(/\/+$/, '');
      return !!route && route !== String(profile.base || '').replace(/\/+$/, '') + '/v1/' + feature;
    } catch (_) { return false; }
  }

  function resolve(feature) {
    try { return String((endpointApi() ? endpointApi().resolveEndpoint(feature) : '') || '').trim(); } catch (_) { return ''; }
  }

  function selectedModel() {
    var state = ui() && ui().assistantModelState ? ui().assistantModelState() : null;
    var active = state && state.active;
    return String((active && (active.model || active.id)) || '');
  }

  function bind(list) {
    var publishes = list.dataset.studioPublishes === 'true';
    var feature = list.dataset.studioFeature || 'chat';
    var page = list.closest('.learn-generation-shell') || list.parentElement;
    var line = page ? page.querySelector('[data-studio-status-line]') : null;
    var serial = 0, started = Date.now(), unsubscribe = [], waitTimer = 0;
    var facts = {endpoint: '', waiting: true, reachable: null, entry: null, paused: false, renderer: null, own: false, publication: describePublication('pending')};
    var media = feature !== 'document' && Object.prototype.hasOwnProperty.call(MEDIA, feature);

    function render() {
      var waiting = facts.waiting && !facts.endpoint;
      var mode = waiting ? describe('pending', 'Checking', 'Looking for this site\'s AI endpoint.') : describeMode(facts.endpoint, facts.reachable);
      paint(list, 'mode', mode);
      var generation = mode.state !== 'ready'
        ? describe(mode.state, mode.state === 'pending' ? 'Checking' : 'Unavailable', mode.detail)
        : media || facts.own ? describeMedia(feature, facts.entry, facts.renderer, facts.own, facts.paused)
          : describeGeneration(facts.entry, selectedModel(), facts.providers, facts.paused);
      var publication = !publishes ? null : waiting ? describePublication('pending') : facts.publication;
      paint(list, 'generation', generation);
      if (publication) paint(list, 'publication', publication);
      // One plain sentence per fact; the mode alone when nothing else works.
      var text = mode.state === 'ready'
        ? generation.detail + (publication ? ' ' + publication.detail : '') : mode.detail;
      if (line && line.textContent !== text) line.textContent = text;
      list._aiLearnGeneration = Object.assign({}, generation, {
        endpoint: facts.endpoint, renderer: facts.renderer,
        // A text model that refuses is replaced by the next one; a missing renderer is not, and a pause holds every model back.
        can: mode.state === 'ready' && !generation.paused && (!media || generation.state === 'ready' || generation.state === 'test')
      });
      list._aiLearnPublication = publication;
      list.dispatchEvent(new CustomEvent('ai-learn-studio-status', {bubbles: true}));
    }

    list._aiLearnRefresh = refresh;
    /** The connection is back. What was asked without it may still wait for an answer that cannot come. */
    function back() { refresh(true); }
    function refresh(fresh) {
      var current = ++serial;
      facts.endpoint = resolve(feature);
      facts.waiting = !endpointApi() && list.dataset.studioRuntime !== 'none' && Date.now() - started < AUTHORITY_WAIT_MS;
      facts.reachable = null; facts.entry = null; facts.paused = false; facts.renderer = null;
      facts.own = ownRoute(feature);
      facts.publication = describePublication(facts.endpoint ? 'pending' : 'offline');
      render();
      if (!facts.endpoint || !ui()) return Promise.resolve(list._aiLearnGeneration);
      if (facts.own) { facts.reachable = true; render(); return Promise.resolve(list._aiLearnGeneration); }
      var known = ui().discoverCapabilities(facts.endpoint, {label: 'Studio status', fresh: fresh === true || navigator.onLine === false}).then(function (packet) {
        if (current !== serial) return;
        facts.reachable = true;
        facts.entry = ui().catalogEntry(packet.body, media ? feature : 'text');
        facts.paused = ui().isPaused(packet.body);
        var choice = facts.entry && packet.body.capabilities.generation_catalog.text_choice;
        facts.providers = choice && Array.isArray(choice.providers) ? choice.providers : [];
        facts.renderer = (media && facts.entry && facts.entry.backends.filter(function (b) { return b.id === facts.entry.preferred; })[0]) || null;
        render();
      }).catch(function (error) {
        if (current !== serial) return;
        // An HTTP error is an answer: the service is there but publishes no
        // capability document (a plain chat endpoint, for example).
        facts.reachable = /^HTTP \d/.test(String((error && error.message) || ''));
        render();
      }).then(function () { return list._aiLearnGeneration; });
      if (!publishes) return known;
      askPublication().then(function (publication) {
        if (current !== serial) return;
        facts.publication = publication;
        render();
      });
      return known;
    }

    function connect() {
      unsubscribe.splice(0).forEach(function (stop) { try { stop(); } catch (_) {} });
      var endpoints = endpointApi(), models = window.AI_ASSISTANT_MODEL_API;
      if (endpoints && typeof endpoints.onProfileChange === 'function') unsubscribe.push(endpoints.onProfileChange(refresh));
      if (models && typeof models.onChange === 'function') unsubscribe.push(models.onChange(render));
      unsubscribe = unsubscribe.filter(function (stop) { return typeof stop === 'function'; });
      refresh();
    }

    connect();
    if (facts.waiting) waitTimer = window.setTimeout(function () { if (!endpointApi()) refresh(); }, AUTHORITY_WAIT_MS);
    window.addEventListener('ai-assistant-model-api-ready', connect);
    // 'ai-learn-no-answer': a request of this page got none; 'ai-learn-service-changed': a pause began or ended (generation-ui.js).
    window.addEventListener('online', back);
    var news = ['offline', 'ai-learn-no-answer', 'ai-learn-service-changed'];
    news.forEach(function (name) { window.addEventListener(name, refresh); });
    if (ui() && typeof ui().onPageDispose === 'function') {
      ui().onPageDispose(function () {
        serial += 1;
        window.clearTimeout(waitTimer);
        window.removeEventListener('ai-assistant-model-api-ready', connect);
        window.removeEventListener('online', back);
        news.forEach(function (name) { window.removeEventListener(name, refresh); });
        unsubscribe.splice(0).forEach(function (stop) { try { stop(); } catch (_) {} });
      });
    }
  }

  window.AI_LEARN_STUDIO_STATUS = Object.freeze({
    describeMode: describeMode,
    describeGeneration: describeGeneration,
    describeMedia: describeMedia,
    describePublication: describePublication,
    askPublication: askPublication,
    generation: function (root) {
      var list = root && root.querySelector ? root.querySelector('[data-studio-status]') : null;
      return (list && list._aiLearnGeneration) || null;
    },
    publication: function (root) {
      var list = root && root.querySelector ? root.querySelector('[data-studio-status]') : null;
      return (list && list._aiLearnPublication) || null;
    },
    /** Ask the AI service again, for example after it refused something. */
    refresh: function (root) {
      var list = root && root.querySelector ? root.querySelector('[data-studio-status]') : null;
      return list && typeof list._aiLearnRefresh === 'function' ? list._aiLearnRefresh(true) : Promise.resolve(null);
    }
  });

  Array.prototype.forEach.call(document.querySelectorAll('[data-studio-status]'), bind);
}());
