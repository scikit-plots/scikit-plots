/* Live studio status: what this page can do now, and where a draft would go.
 *
 * Every creation studio's header holds one [data-studio-status] list. This
 * script owns its Mode chip on all nine studios; on the text studios
 * (data-studio-publishes="true": Topic, Source, Open Problem, Skill, Topic
 * Prompt) it also owns Generation, Publication and the status line. The media
 * studios' own scripts keep their Endpoint, Generation and Publishing chips.
 *
 * Facts come from the proxy only: its capability document (shared request,
 * see discoverCapabilities) and GET /v1/learn, which answers for the calling
 * site. What cannot be read is shown as unknown, never as ready.
 *
 *   window.AI_LEARN_STUDIO_STATUS
 *     describeMode, describeGeneration, describePublication   pure functions
 *     publication(root)   the last publication description of a studio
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
      return describe('off', 'Offline', 'No AI endpoint is configured on this page, so it cannot generate or publish.');
    }
    var host = hostOf(endpoint);
    var place = isLoopback(host) ? 'Local' : 'Online';
    var where = isLoopback(host) ? 'the AI service on this computer (' + host + ')' : host;
    if (reachable === false) return describe('off', 'Unreachable', 'No answer from ' + where + '. It may be starting, offline, or not open to this site.');
    if (reachable !== true) return describe('pending', 'Checking', 'Contacting ' + where + '.');
    return describe('ready', place, 'Connected to ' + where + '.');
  }

  function rowFor(rows, model) {
    return rows.find(function (b) { return b.id === model; }) ||
      rows.find(function (b) { return b.id.slice(-2) === '/*' && model.indexOf(b.id.slice(0, -1)) === 0; }) || null;
  }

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

  /** Text generation for the selected model, from the proxy's catalog row and its list of providers. */
  function describeGeneration(entry, model, providers) {
    model = String(model || '');
    if (!entry) return describe('pending', 'Unknown', 'This AI service does not say which models it serves.');
    var why = Object.prototype.hasOwnProperty.call(HELD_BACK, entry.reason) ? HELD_BACK[entry.reason] : '';
    if (entry.state === 'unavailable') return describe('off', 'Unavailable', why || 'This AI service has no text model available now.');
    if (!model) return describe('pending', 'Choose a model', 'Choose a model to generate a draft.');
    var route = routeFor(providers || [], model);
    if (route) {
      var held = Object.prototype.hasOwnProperty.call(HELD_BACK, route.reason) ? ' ' + HELD_BACK[route.reason] : '';
      return route.reason
        ? describe('off', 'Unavailable', route.name + ' does not answer now for ' + route.model + '.' + held + ' Choose another model.')
        : describe('ready', 'Ready', 'Drafts are written by ' + route.model + ' from ' + route.name + '.');
    }
    var backend = rowFor(entry.backends, model);
    if (!backend) return describe('pending', 'Model not listed', 'This AI service does not list ' + model + ', so it may refuse it.');
    if (backend.execution === 'test') return describe('test', 'Test model', model + ' is a test model: it returns sample text, not a real draft.' + (why ? ' ' + why : ''));
    return describe('ready', 'Ready', 'Drafts are written by ' + model + '.');
  }

  /**
   * Where a reviewed draft goes. canPublish is true, false, or null when
   * unknown (the server still decides when the reader tries).
   */
  function describePublication(status, doc) {
    function result(state, label, detail, canPublish, repository) {
      return describe(state, label, detail, {canPublish: canPublish, repository: repository || ''});
    }
    if (status === 'offline') return result('off', 'Offline', 'Publishing needs an AI endpoint.', false);
    if (status === 'pending') return result('pending', 'Checking', 'Checking where this site publishes.', null);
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
    return result('ready', repository, 'A reviewed draft opens a ' + request + ' in ' + repository + '.', true, repository);
  }

  function ui() { return window.AI_LEARN_GENERATION_UI || null; }

  function paint(list, name, row) {
    var node = list.querySelector('[data-studio-' + name + ']');
    if (!node) return;
    node.dataset.state = row.state;
    node.title = row.detail;
    var strong = node.querySelector('strong');
    if (strong) strong.textContent = row.label;
  }

  function endpointApi() {
    var api = window.AI_ASSISTANT_ENDPOINT_API;
    return api && typeof api.resolveEndpoint === 'function' ? api : null;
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
    var line = list.parentElement ? list.parentElement.querySelector('[data-studio-status-line]') : null;
    var serial = 0, started = Date.now(), unsubscribe = [], waitTimer = 0;
    var facts = {endpoint: '', waiting: true, reachable: null, entry: null, publication: 'pending', doc: null};

    function render() {
      var waiting = facts.waiting && !facts.endpoint;
      var mode = waiting ? describe('pending', 'Checking', 'Looking for this site\'s AI endpoint.') : describeMode(facts.endpoint, facts.reachable);
      paint(list, 'mode', mode);
      var publication = null;
      if (publishes) {
        var generation = mode.state !== 'ready'
          ? describe(mode.state, mode.state === 'pending' ? 'Checking' : 'Unavailable', mode.detail)
          : describeGeneration(facts.entry, selectedModel(), facts.providers);
        publication = describePublication(waiting ? 'pending' : facts.publication, facts.doc);
        paint(list, 'generation', generation);
        paint(list, 'publication', publication);
        // One plain sentence per fact; the mode alone when nothing else works.
        var text = mode.state === 'ready' ? generation.detail + ' ' + publication.detail : mode.detail;
        if (line && line.textContent !== text) line.textContent = text;
      }
      list._aiLearnPublication = publication;
      list.dispatchEvent(new CustomEvent('ai-learn-studio-status', {bubbles: true}));
    }

    list._aiLearnRefresh = refresh;
    function refresh() {
      var current = ++serial;
      facts.endpoint = resolve(feature);
      facts.waiting = !endpointApi() && list.dataset.studioRuntime !== 'none' && Date.now() - started < AUTHORITY_WAIT_MS;
      facts.reachable = null; facts.entry = null; facts.doc = null;
      facts.publication = facts.endpoint ? 'pending' : 'offline';
      render();
      if (!facts.endpoint || !ui()) return;
      ui().discoverCapabilities(facts.endpoint, {label: 'Studio status'}).then(function (packet) {
        if (current !== serial) return;
        facts.reachable = true;
        facts.entry = ui().catalogEntry(packet.body, 'text');
        var choice = facts.entry && packet.body.capabilities.generation_catalog.text_choice;
        facts.providers = choice && Array.isArray(choice.providers) ? choice.providers : [];
        render();
      }).catch(function (error) {
        if (current !== serial) return;
        // An HTTP error is an answer: the service is there but publishes no
        // capability document (a plain chat endpoint, for example).
        facts.reachable = /^HTTP \d/.test(String((error && error.message) || ''));
        render();
      });
      if (!publishes) return;
      var target = ui().publicationEndpoint();
      if (!target) { facts.publication = 'offline'; render(); return; }
      ui().fetchJson(target, {headers: {'Accept': 'application/json'}}, {
        label: 'Publication status', timeoutMs: 12000, maxBytes: 64 * 1024
      }).then(function (packet) {
        if (current !== serial) return;
        facts.publication = packet.response.ok ? 'answered' : 'unreachable';
        facts.doc = packet.response.ok ? packet.body : null;
        render();
      }).catch(function () {
        if (current !== serial) return;
        facts.publication = 'unreachable';
        render();
      });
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
    window.addEventListener('online', refresh);
    if (ui() && typeof ui().onPageDispose === 'function') {
      ui().onPageDispose(function () {
        serial += 1;
        window.clearTimeout(waitTimer);
        window.removeEventListener('ai-assistant-model-api-ready', connect);
        window.removeEventListener('online', refresh);
        unsubscribe.splice(0).forEach(function (stop) { try { stop(); } catch (_) {} });
      });
    }
  }

  window.AI_LEARN_STUDIO_STATUS = Object.freeze({
    describeMode: describeMode,
    describeGeneration: describeGeneration,
    describePublication: describePublication,
    publication: function (root) {
      var list = root && root.querySelector ? root.querySelector('[data-studio-status]') : null;
      return (list && list._aiLearnPublication) || null;
    },
    /** Ask the AI service again, for example after it refused something. */
    refresh: function (root) {
      var list = root && root.querySelector ? root.querySelector('[data-studio-status]') : null;
      if (list && typeof list._aiLearnRefresh === 'function') list._aiLearnRefresh();
    }
  });

  Array.prototype.forEach.call(document.querySelectorAll('[data-studio-status]'), bind);
}());
