/* AI Learn models page: the proxy's live generation catalog, as a table.
 *
 * Fills every [data-learn-models-live] element (written by the ai-learn-models
 * directive) with one row per modality: state, backends (live or test) and the
 * reason it is or is not available. The proxy comes from the page's endpoint
 * bridge (the endpoint runtime or the AI Assistant), so the page follows the
 * reader's active profile. Text only: nothing from the proxy becomes markup.
 */
(function () {
  'use strict';

  var CONTRACT = 'scikitplot-generation-catalog-v1';
  var TIMEOUT_MS = 8000;
  var MAX_BACKENDS = 64;

  /** Turn a capabilities packet into display rows; null when it has no catalog. */
  function catalogRows(packet) {
    var catalog = packet && packet.generation_catalog;
    if (!catalog || catalog.contract !== CONTRACT || !Array.isArray(catalog.modalities)) return null;
    return catalog.modalities.filter(function (m) { return m && typeof m.modality === 'string'; }).map(function (m) {
      var backends = (Array.isArray(m.backends) ? m.backends : []).slice(0, MAX_BACKENDS)
        .filter(function (b) { return b && typeof b.id === 'string' && b.id; })
        .map(function (b) { return b.execution === 'test' ? b.id + ' (test)' : b.id; });
      return {
        modality: String(m.modality).slice(0, 40),
        state: String(m.state || 'unavailable').slice(0, 40),
        backends: backends.join(', ') || '—',
        reason: String(m.reason || '').slice(0, 80)
      };
    });
  }

  function activeBase() {
    try {
      var api = window.AI_ASSISTANT_ENDPOINT_API;
      var profile = api && api.getProfile && api.getActiveProfile && api.getProfile(api.getActiveProfile());
      return profile && typeof profile.base === 'string' ? profile.base.replace(/\/+$/, '') : '';
    } catch (_) { return ''; }
  }

  function message(slot, text) {
    var p = document.createElement('p');
    p.textContent = text;
    slot.replaceChildren(p);
  }

  function render(slot, base, rows) {
    var caption = document.createElement('p');
    caption.textContent = 'Live catalog of ' + base + ':';
    var table = document.createElement('table');
    table.className = 'learn-models-catalog';
    var head = table.createTHead().insertRow();
    ['Modality', 'State', 'Backends', 'Reason'].forEach(function (title) {
      var th = document.createElement('th');
      th.textContent = title;
      head.append(th);
    });
    var body = table.createTBody();
    rows.forEach(function (row) {
      var tr = body.insertRow();
      [row.modality, row.state, row.backends, row.reason].forEach(function (value) {
        tr.insertCell().textContent = value;
      });
    });
    slot.replaceChildren(caption, table);
  }

  function load(slot) {
    var base = activeBase();
    if (!base) { message(slot, 'No AI proxy is configured on this page.'); return; }
    var controller = typeof AbortController === 'function' ? new AbortController() : null;
    var timer = controller ? window.setTimeout(function () { controller.abort(); }, TIMEOUT_MS) : null;
    message(slot, 'Asking ' + base + ' for its generation catalog…');
    window.fetch(base + '/', {
      headers: { Accept: 'application/json' }, credentials: 'omit', mode: 'cors',
      signal: controller ? controller.signal : undefined
    })
      .then(function (response) { return response.ok ? response.json() : null; })
      .then(function (packet) {
        var rows = catalogRows(packet);
        if (rows) render(slot, base, rows);
        else message(slot, base + ' answered without a generation catalog (an older proxy).');
      })
      .catch(function () { message(slot, base + ' could not be reached from this page.'); })
      .then(function () { if (timer !== null) window.clearTimeout(timer); });
  }

  window.AI_LEARN_MODELS_PAGE = Object.freeze({ catalogRows: catalogRows });

  function start() {
    var slots = document.querySelectorAll('[data-learn-models-live]');
    if (!slots.length) return;
    slots.forEach(load);
    try {
      var api = window.AI_ASSISTANT_ENDPOINT_API;
      if (api && typeof api.onProfileChange === 'function') {
        api.onProfileChange(function () { slots.forEach(load); });
      }
    } catch (_) {}
  }

  if (typeof document === 'undefined') return;
  if (window.AI_ASSISTANT_ENDPOINT_API) start();
  else window.addEventListener('ai-assistant-model-api-ready', start, { once: true });
}());
