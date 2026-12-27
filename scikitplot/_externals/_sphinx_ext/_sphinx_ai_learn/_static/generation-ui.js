(function () {
  'use strict';

  var roots = document.querySelectorAll('.learn-generation-shell');

  function appendInstruction(field, phrase) {
    var text = String(field.value || '').trim();
    var addition = String(phrase || '').trim();
    if (!addition || text.indexOf(addition) !== -1) return;
    field.value = text ? text.replace(/[.\s]+$/, '') + '. ' + addition + '.' : addition + '.';
    field.dispatchEvent(new Event('input', {bubbles:true}));
    field.focus();
  }

  function updateCounter(field) {
    var card = field.closest('.learn-generation-card');
    var counter = card && card.querySelector('[data-generation-counter]');
    if (!counter) return;
    var max = Number(field.getAttribute('maxlength') || 0);
    var used = String(field.value || '').length;
    counter.textContent = max ? used.toLocaleString() + ' / ' + max.toLocaleString() : used.toLocaleString() + ' characters';
  }


  function cleanPublicReferenceUrl(value) {
    var raw = String(value || '').trim();
    if (!raw) return '';
    try {
      var url = new URL(raw);
      if (url.protocol !== 'https:' || !url.hostname || url.username || url.password || url.hash || (url.port && url.port !== '443')) return '';
      var host = String(url.hostname || '').replace(/^\[|\]$/g, '').replace(/\.$/, '').toLowerCase();
      if (host === 'localhost' || host.endsWith('.localhost') || host.endsWith('.local')) return '';
      if (/^(?:127\.|10\.|0\.|169\.254\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.)/.test(host)) return '';
      if (host.indexOf(':') !== -1 && (host === '::1' || host.startsWith('fe80:') || /^f[cd][0-9a-f]*:/i.test(host))) return '';
      return url.href;
    } catch (_) { return ''; }
  }

  function runtimeBase(value) {
    return String(value || '').trim().replace(/\/+$/, '').replace(/\/v1\/(?:chat\/completions|share|feedback|contribute|image(?:-generations)?|video(?:-generations)?|audio(?:-generations)?|document(?:-generations)?|artifacts\/provider-output)\/?$/i, '');
  }

  function assistantModelState() {
    try {
      var api = window.AI_ASSISTANT_MODEL_API;
      var state = api && typeof api.getState === 'function' ? api.getState() : null;
      if (state && state.active) return state;
    } catch (_) {}
    try {
      var cfg = window.AI_ASSISTANT_CONFIG || {};
      var rows = Array.isArray(cfg.panelApiModels) ? cfg.panelApiModels : [];
      if (rows.length) return {active:rows[0], effort:null};
    } catch (_) {}
    return null;
  }

  function assistantModelSnapshot() {
    var state = assistantModelState();
    var active = state && state.active;
    if (!active || !(active.id || active.model)) return null;
    var id = String(active.id || active.model);
    var effort = state.effort || {};
    return {
      // The authority names itself (the endpoint runtime says 'ai-learn-endpoint').
      source:String(state.source || 'ai-assistant'),
      id:id,
      label:String(active.label || active.model || id),
      provider:String(active.provider || 'custom'),
      model:String(active.model || active.id || id),
      effort:{
        id:String(effort.id || 'default'),
        label:String(effort.label || 'Default'),
        supported:!!effort.supported
      }
    };
  }

  function lensAttribute(scope, group) {
    var suffix = group === 'audiences' ? 'audience' : group === 'purposes' ? 'purpose' : group === 'skills' ? 'skill' : 'role';
    return 'data-' + String(scope || '').trim() + '-' + suffix;
  }

  function readLensProfile(root, scope) {
    var profile = {audiences:[], purposes:[], skills:[], roles:[]};
    if (!root || !scope) return profile;
    Object.keys(profile).forEach(function (group) {
      var attr = lensAttribute(scope, group);
      profile[group] = Array.prototype.slice.call(root.querySelectorAll('input[' + attr + ']:checked')).map(function (node) {
        return String(node.getAttribute(attr) || '').trim();
      }).filter(Boolean);
    });
    return profile;
  }

  function restoreLensProfile(root, scope, profile) {
    if (!root || !scope || !profile || typeof profile !== 'object') return;
    ['audiences','purposes','skills','roles'].forEach(function (group) {
      if (!Array.isArray(profile[group])) return;
      var attr = lensAttribute(scope, group);
      var selected = new Set(profile[group].map(String));
      root.querySelectorAll('input[' + attr + ']').forEach(function (node) {
        node.checked = selected.has(String(node.getAttribute(attr) || ''));
      });
    });
    // lens-selection.js counts the choices again.
    root.querySelectorAll('[data-ai-lens-profile]').forEach(function (node) { node.dispatchEvent(new Event('change', {bubbles:true})); });
  }

  function validateLensProfile(profile) {
    profile = profile || {};
    if (!Array.isArray(profile.audiences) || !profile.audiences.length) return 'Select at least one Audience lens.';
    if (!Array.isArray(profile.purposes) || !profile.purposes.length) return 'Select at least one Purpose lens.';
    return '';
  }

  function lensGuidance(profile) {
    profile = profile || {};
    function values(key, fallback) {
      var rows = Array.isArray(profile[key]) ? profile[key].map(String).filter(Boolean) : [];
      return rows.length ? rows.join(', ') : fallback;
    }
    return [
      'AI lenses (combined in this one generation request; not separate autonomous agents):',
      'Audience: ' + values('audiences', 'general') + '.',
      'Purpose: ' + values('purposes', 'understand') + '.',
      'Supporting skills: ' + values('skills', 'none') + '.',
      'Role lenses: ' + values('roles', 'none') + '.'
    ].join('\n');
  }

  function withLensGuidance(text, profile) {
    return [String(text || '').trim(), lensGuidance(profile)].filter(Boolean).join('\n\n');
  }

  function setFlowStage(root, scope, order, active) {
    if (!root || !scope || !Array.isArray(order) || !order.length) return;
    var index = order.indexOf(active);
    if (index < 0) index = 0;
    var attr = 'data-' + String(scope).trim() + '-stage';
    root.querySelectorAll('[' + attr + ']').forEach(function (node) {
      var at = order.indexOf(String(node.getAttribute(attr) || ''));
      node.dataset.state = at < index ? 'complete' : at === index ? 'current' : 'pending';
    });
  }

  function bindGenerationStatus(root, options) {
    options = options || {};
    if (!root) return null;
    var node = root.querySelector('[data-generation-status]');
    if (!node) return null;
    if (node._learnGenerationStatus) return node._learnGenerationStatus;
    var label = node.querySelector('[data-generation-status-label]');
    var message = node.querySelector('[data-generation-status-message]');
    var labels = Object.assign({
      idle:'Ready', working:'Working', success:'Complete', warning:'Attention', error:'Error'
    }, options.labels || {});
    var allowed = new Set(['idle','working','success','warning','error']);

    function set(state, text, title) {
      state = allowed.has(String(state || '')) ? String(state) : 'idle';
      node.dataset.state = state;
      if (label) label.textContent = String(title || labels[state] || labels.idle);
      if (message) message.textContent = String(text || '');
      return api;
    }
    function announce(text, state, title) { return set(state || 'idle', text, title); }
    var api = {
      node:node,
      set:set,
      announce:announce,
      idle:function (text, title) { return set('idle', text, title); },
      working:function (text, title) { return set('working', text, title); },
      success:function (text, title) { return set('success', text, title); },
      warning:function (text, title) { return set('warning', text, title); },
      error:function (text, title) { return set('error', text, title); }
    };
    node._learnGenerationStatus = api;
    return api;
  }

  function pulseAction(button) {
    if (!button) return;
    if (button._learnActionTimer) window.clearTimeout(button._learnActionTimer);
    button.dataset.actionState = 'success';
    button._learnActionTimer = window.setTimeout(function () {
      if (button.dataset.actionState === 'success') delete button.dataset.actionState;
      button._learnActionTimer = 0;
    }, 1200);
  }

  function clipboardWrite(text) {
    if (!navigator.clipboard || typeof navigator.clipboard.writeText !== 'function') {
      return Promise.reject(new Error('Clipboard is unavailable.'));
    }
    return navigator.clipboard.writeText(String(text || ''));
  }

  // The longest text of a studio has 48,000 characters, and each may need several as JSON.
  var MAX_FORM = 384 * 1024;

  /** "Save form" and "Copy request" of a studio. What a studio made is not in the form (draft-store.js). */
  function bindRequestActions(root, options) {
    options = options || {};
    if (!root || root.dataset.generationActionsBound === 'true') return null;
    var save = root.querySelector('[data-generation-save-draft]');
    var copy = root.querySelector('[data-generation-copy-request]');
    if (!save || !copy) return null;
    root.dataset.generationActionsBound = 'true';
    var storageKey = String(options.storageKey || '').trim();
    var announce = typeof options.announce === 'function' ? options.announce : function () {};
    var snapshot = typeof options.snapshot === 'function' ? options.snapshot : function () { return {}; };
    var restore = typeof options.restore === 'function' ? options.restore : function () {};
    var buildRequest = typeof options.buildRequest === 'function' ? options.buildRequest : function () { return null; };
    var validateRequest = typeof options.validateRequest === 'function' ? options.validateRequest : function () { return ''; };

    function saveDraft(silent) {
      try {
        var payload = JSON.stringify({version:1,saved_at:new Date().toISOString(),state:snapshot()});
        if (payload.length > MAX_FORM) throw new Error('large');
        localStorage.setItem(storageKey, payload);
        pulseAction(save);
        if (!silent) announce('The form is saved in this browser only.', 'success');
        return true;
      } catch (_) {
        if (!silent) announce('This browser did not save the form.', 'warning');
        return false;
      }
    }

    function loadDraft() {
      try {
        var raw = localStorage.getItem(storageKey);
        if (!raw || raw.length > MAX_FORM) return false;
        var parsed = JSON.parse(raw);
        if (!parsed || parsed.version !== 1 || !parsed.state || typeof parsed.state !== 'object') return false;
        restore(parsed.state);
        root.querySelectorAll('[data-generation-countable]').forEach(updateCounter);
        return true;
      } catch (_) { return false; }
    }

    async function copyRequest() {
      try {
        var request = buildRequest();
        var error = String(validateRequest(request) || '').trim();
        if (error) { announce(error, 'warning'); return false; }
        await clipboardWrite(JSON.stringify(request, null, 2));
        pulseAction(copy);
        announce('The request is copied. Nothing was sent.', 'success');
        return true;
      } catch (_) {
        announce('This browser does not let the page copy.', 'warning');
        return false;
      }
    }

    save.addEventListener('click', function () { saveDraft(false); });
    copy.addEventListener('click', function () { copyRequest(); });
    return {saveDraft:saveDraft, loadDraft:loadDraft, copyRequest:copyRequest};
  }


  function onPageDispose(callback) {
    if (typeof callback !== 'function') return function () {};
    var active = true;
    function handler(event) {
      // BFCache pagehide is a freeze, not a disposal. Keep listeners, object
      // URLs, and subscriptions alive so Back/Forward restores a live page.
      if (event && event.persisted === true) return;
      if (!active) return;
      active = false;
      window.removeEventListener('pagehide', handler);
      callback(event || null);
    }
    window.addEventListener('pagehide', handler);
    return function () {
      if (!active) return;
      active = false;
      window.removeEventListener('pagehide', handler);
    };
  }

  /**
   * The list of what the reader made in one studio: a card for each entry.
   *
   * ``options.entries`` holds the entries and what the buttons do: ``rows()`` gives
   * them, newest first, as {id, title, status, state_label, preview_label, meta, note,
   * created_at, picture (a Blob), progress (0 to 1)}; ``open(id)``; ``archive(id, on)``,
   * a promise of true when the change is kept; ``remove(id)``. ``singular`` and
   * ``plural`` name an entry.
   */
  function bindPrivateLibrary(root, options) {
    var section = root && root.querySelector('[data-generation-library]');
    if (!section) return null;
    var filter = section.querySelector('[data-generation-library-filter]');
    var grid = section.querySelector('[data-generation-library-grid]');
    var empty = section.querySelector('[data-generation-library-empty]');
    var status = section.querySelector('[data-generation-library-status]');
    if (!filter || !grid || !empty || !status) return null;
    var entries = options.entries, singular = options.singular, plural = options.plural, cards = new Map();

    function announce(message) { status.textContent = message; }
    function make(tag, className, text) {
      var node = document.createElement(tag);
      if (className) node.className = className;
      if (text) node.textContent = text;
      return node;
    }
    function button(label, handler, className) {
      var node = make('button', className, label);
      node.type = 'button';
      node.addEventListener('click', handler);
      return node;
    }
    function dateLabel(value) {
      try { return new Date(value).toLocaleString([], {dateStyle:'medium', timeStyle:'short'}); } catch (_) { return ''; }
    }
    function visibleRows() {
      var mode = String(filter.value || 'active');
      return entries.rows().filter(function (row) {
        return mode === 'all' || (mode === 'archived' ? row.status === 'archived' : row.status !== 'archived');
      });
    }
    function archive(id, archived) {
      return Promise.resolve(entries.archive(id, archived)).then(function (ok) {
        render();
        announce(ok ? (archived ? 'Archived ' : 'Restored ') + singular + '.' : 'This browser did not store the change.');
      });
    }
    /** What decides which buttons and which picture a card has; words and progress change in place. */
    function shapeOf(row) { return JSON.stringify([row.title, row.status, !!row.picture]); }
    function newCard(row) {
      var card = make('article', 'learn-generation-library-card'), preview = make('div', 'learn-generation-library-preview');
      var body = make('div', 'learn-generation-library-body'), address = '';
      card.dataset.status = row.status;
      card.dataset.generationLibraryId = row.id;
      if (row.picture) {
        var picture = make('img');
        address = URL.createObjectURL(row.picture);
        picture.src = address;
        picture.alt = '';
        preview.append(picture);
      } else {
        var mark = make('span', 'learn-generation-library-preview-mark', String(row.preview_label || 'AI').slice(0, 14).toUpperCase());
        mark.setAttribute('aria-hidden', 'true');
        preview.append(mark);
      }
      var state = make('p', 'learn-generation-library-state learn-meta'), bar = make('progress'), meta = make('p', 'learn-meta');
      var note = make('p', 'learn-generation-library-note'), time = make('p', 'learn-generation-library-time learn-meta', dateLabel(row.created_at));
      bar.max = 1;
      bar.hidden = row.status !== 'running';
      bar.setAttribute('aria-label', 'Progress of ' + row.title);
      var open = button('Open', function () { entries.open(row.id); }, 'learn-generation-secondary');
      open.setAttribute('aria-label', 'Open ' + row.title);
      body.append(make('h3', '', row.title), state, bar, meta, note, time, open);

      var menu = make('details', 'learn-generation-library-menu'), summary = make('summary', '', '⋯');
      var menuBody = make('div', 'learn-generation-library-menu-body');
      summary.setAttribute('aria-label', 'More options for ' + row.title);
      summary.title = 'More options';
      menu.append(summary, menuBody);
      card.append(preview, body, menu);
      if (row.status === 'archived') {
        menuBody.append(button('Restore', function () { archive(row.id, false); }));
      } else if (row.status !== 'running') {
        var confirm = make('div', 'learn-generation-library-archive-confirmation'), actions = make('div', 'learn-actions');
        confirm.hidden = true;
        confirm.setAttribute('role', 'group');
        confirm.setAttribute('aria-label', 'Archive this ' + singular + '?');
        actions.append(
          button('Archive', function () { archive(row.id, true); }, 'learn-destructive'),
          button('Cancel', function () { confirm.hidden = true; menu.open = true; summary.focus(); })
        );
        confirm.append(make('p', '', 'Archive this ' + singular + '?'), actions);
        menuBody.append(button('Archive', function () { menu.open = false; confirm.hidden = false; }));
        card.append(confirm);
      }
      menuBody.append(button('Delete…', function () { menu.open = false; entries.remove(row.id); }, 'learn-destructive'));
      return {
        node:card, shape:shapeOf(row),
        fill:function (now) {
          state.textContent = String(now.state_label || 'Ready');
          meta.textContent = String(now.meta || '');
          note.textContent = String(now.note || '');
          meta.hidden = !now.meta;
          note.hidden = !now.note;
          if (now.progress > 0) bar.value = Math.min(1, now.progress); else bar.removeAttribute('value');
        },
        forget:function () { if (address) URL.revokeObjectURL(address); }
      };
    }
    /** A card stays the same element while its entry changes: an open menu, the keyboard and a picture stay too. */
    function render() {
      var rows = visibleRows(), kept = new Map();
      rows.forEach(function (row) {
        var card = cards.get(row.id);
        if (!card || card.shape !== shapeOf(row)) card = newCard(row);
        card.fill(row);
        kept.set(row.id, card);
      });
      cards.forEach(function (card, id) { if (kept.get(id) !== card) { card.node.remove(); card.forget(); } });
      cards = kept;
      var at = grid.firstElementChild;
      kept.forEach(function (card) {
        if (card.node === at) at = at.nextElementSibling; else grid.insertBefore(card.node, at);
      });
      empty.hidden = rows.length > 0;
      announce(rows.length + ' ' + (rows.length === 1 ? singular : plural) + ' shown from this browser.');
    }
    onPageDispose(function () { cards.forEach(function (card) { card.forget(); }); });
    filter.addEventListener('change', render);
    render();
    return {render:render, announce:announce};
  }


  function normalizePublicationCredit(value) {
    // A name copied from a table or a letter brings a tab or a line break along.
    value = String(value || '').replace(/[\t\r\n]+/g, ' ');
    if (/[\u0000-\u001f\u007f]/.test(value)) throw new Error('Contributor credit must not contain control characters.');
    value = value.replace(/\s+/g, ' ').trim();
    if (value.length > 80) throw new Error('Contributor credit must be plain text of at most 80 characters.');
    return value;
  }

  function publicationCreditValue(root) {
    var input = root && root.querySelector ? root.querySelector('[data-publication-credit]') : null;
    return normalizePublicationCredit(input && input.value || '');
  }

  function restorePublicationCredit(root, value) {
    var input = root && root.querySelector ? root.querySelector('[data-publication-credit]') : null;
    if (!input) return false;
    try {
      input.value = normalizePublicationCredit(value || '');
      input.setCustomValidity('');
      return true;
    } catch (_) { return false; }
  }

  function bindPublicationCredit(root, options) {
    options = options || {};
    var input = root && root.querySelector ? root.querySelector('[data-publication-credit]') : null;
    if (!input) return null;
    if (input._learnPublicationCredit) return input._learnPublicationCredit;
    var storageKey = String(options.storageKey || '').trim();

    function persist() {
      try {
        var value = normalizePublicationCredit(input.value || '');
        input.setCustomValidity('');
        if (storageKey) {
          if (value) localStorage.setItem(storageKey, value);
          else localStorage.removeItem(storageKey);
        }
        return value;
      } catch (error) {
        input.setCustomValidity(String(error && error.message || 'Invalid contributor credit.'));
        return null;
      }
    }
    if (storageKey) {
      try {
        var saved = localStorage.getItem(storageKey);
        if (saved && saved.length <= 80) restorePublicationCredit(root, saved);
      } catch (_) {}
    }
    input.addEventListener('input', persist);
    input.addEventListener('change', persist);
    var binding = {input:input, persist:persist, value:function () { return publicationCreditValue(root); }};
    input._learnPublicationCredit = binding;
    return binding;
  }

  function publicationContributor(root) {
    var value = publicationCreditValue(root);
    return {display_name:value || 'Anonymous'};
  }

  function publicationEndpoint() {
    try {
      var api = window.AI_ASSISTANT_ENDPOINT_API;
      if (api && typeof api.resolveEndpoint === 'function') {
        return String(api.resolveEndpoint('publication') || '').trim().replace(/\/+$/, '');
      }
    } catch (_) {}
    return '';
  }

  function boundedInteger(value, fallback, minimum, maximum) {
    var number = Number(value);
    if (!Number.isFinite(number) || !Number.isInteger(number)) number = fallback;
    return Math.max(minimum, Math.min(maximum, number));
  }

  async function readBoundedResponse(response, maxBytes, label) {
    maxBytes = boundedInteger(maxBytes, 256 * 1024, 1, 128 * 1024 * 1024);
    label = String(label || 'Runtime response');
    var declared = Number(response && response.headers && response.headers.get ? response.headers.get('Content-Length') : 0);
    if (Number.isFinite(declared) && declared > maxBytes) throw new Error(label + ' exceeded the ' + maxBytes.toLocaleString() + '-byte response limit.');
    var body = response && response.body;
    if (!body || typeof body.getReader !== 'function') {
      var fallback = new Uint8Array(await response.arrayBuffer());
      if (fallback.byteLength > maxBytes) throw new Error(label + ' exceeded the ' + maxBytes.toLocaleString() + '-byte response limit.');
      return [fallback];
    }
    var reader = body.getReader(), chunks = [], total = 0;
    try {
      while (true) {
        var part = await reader.read();
        if (part.done) break;
        var chunk = part.value instanceof Uint8Array ? part.value : new Uint8Array(part.value || []);
        total += chunk.byteLength;
        if (total > maxBytes) {
          try { await reader.cancel(); } catch (_) {}
          throw new Error(label + ' exceeded the ' + maxBytes.toLocaleString() + '-byte response limit.');
        }
        chunks.push(chunk);
      }
    } finally {
      try { reader.releaseLock(); } catch (_) {}
    }
    return chunks;
  }

  function decodeChunks(chunks) {
    var decoder = new TextDecoder('utf-8'), text = '';
    chunks.forEach(function (chunk) { text += decoder.decode(chunk, {stream:true}); });
    return text + decoder.decode();
  }

  // Why no answer came. The words of the AI Assistant (_requestFailureDisplayText), which speaks of a question;
  // a test compares them, because a page can have the studios without it.
  var NO_ANSWER = {
    AI_NETWORK_ERROR: 'The connection broke before an answer came. Your request may have arrived.',
    AI_OFFLINE: 'You are offline. The connection broke before an answer came.',
    AI_SERVICE_OFF: 'The AI service does not answer. It may still be starting.',
    AI_SITE_REFUSED: 'The AI service does not answer this site. It may still be starting, or its owner has to add {site}.',
    AI_PAGE_ON_DISK: 'This page is opened from disk. The AI service answers web sites only.'
  };

  /** A service on this computer: it needs no connection, and no HTTPS. */
  function isLoopback(host) {
    return host === 'localhost' || host === '127.0.0.1' || host === '::1' || host === '[::1]';
  }

  /** Whether a service answers a small request. 'cors': it answers this site. 'no-cors': it is there. */
  async function serviceAnswers(address, mode, ended) {
    var stop = new AbortController(), end = function () { stop.abort(); }, timer = window.setTimeout(end, 4000);
    if (ended) { if (ended.aborted) end(); ended.addEventListener('abort', end); }
    try {
      await fetch(address, {mode:mode, credentials:'omit', cache:'no-store', referrerPolicy:'no-referrer', signal:stop.signal});
      return true;
    } catch (_) { return false; } finally {
      window.clearTimeout(timer);
      if (ended) ended.removeEventListener('abort', end);
    }
  }

  /**
   * The error of a request that got no answer, with its reason in `code` and in words.
   *
   * A browser has the same bare error for no connection, for a service that is off
   * and for one that does not allow this site. So the service is asked, without what
   * the reader sent. The status line of a studio hears of it.
   */
  async function noAnswer(error, url, ended) {
    var address = url.href, base = address.replace(/\/v1\/.*$/, ''), look = base === address ? address : base + '/', code;
    // What was known of the service is not sure any more.
    capabilityCache.delete(base);
    if (await serviceAnswers(look, 'cors', ended)) code = 'AI_NETWORK_ERROR';
    else if (navigator.onLine === false && !isLoopback(url.hostname)) code = 'AI_OFFLINE';
    else if (!await serviceAnswers(look, 'no-cors', ended)) code = 'AI_SERVICE_OFF';
    else code = window.location.protocol === 'file:' ? 'AI_PAGE_ON_DISK' : 'AI_SITE_REFUSED';
    if (ended && ended.aborted) return new DOMException('Stopped', 'AbortError');
    window.dispatchEvent(new CustomEvent('ai-learn-no-answer'));
    // It stays a TypeError: whoever may try again looks for one.
    return Object.assign(new TypeError(NO_ANSWER[code].replace('{site}', window.location.host)), {code:code, cause:error});
  }

  /** `options.explain: false` is for a question whose error nobody reads. */
  async function runtimeFetch(url, init, options, reader) {
    var requestUrl;
    try {
      requestUrl = new URL(String(url || '').trim(), window.location.href);
      if (!/^https?:$/.test(requestUrl.protocol) || requestUrl.username || requestUrl.password || requestUrl.hash) throw new Error();
      var loopback = isLoopback(requestUrl.hostname);
      if (requestUrl.protocol === 'http:' && !loopback) throw new Error();
    } catch (_) { throw new Error('Runtime request URL must use HTTPS (or loopback HTTP for local development) without credentials or fragments.'); }
    init = init && typeof init === 'object' ? init : {};
    options = options && typeof options === 'object' ? options : {};
    var label = String(options.label || 'Runtime request');
    var timeoutMs = boundedInteger(options.timeoutMs, 30000, 1000, 180000);
    var externalSignal = init.signal || null;
    if (typeof AbortController !== 'function') throw new Error('This browser does not support bounded runtime requests.');
    var controller = new AbortController();
    var timedOut = false, abortListener = null;
    if (controller && externalSignal) {
      if (externalSignal.aborted) controller.abort();
      else { abortListener = function () { controller.abort(); }; externalSignal.addEventListener('abort', abortListener, {once:true}); }
    }
    var timer = controller ? window.setTimeout(function () { timedOut = true; controller.abort(); }, timeoutMs) : 0;
    var requestInit = Object.assign({}, init, {credentials:'omit', cache:'no-store', redirect:'error', referrerPolicy:'no-referrer'});
    if (controller) requestInit.signal = controller.signal;
    try {
      var response = await fetch(requestUrl.href, requestInit);
      var body = await reader(response, options);
      return {response:response, body:body};
    } catch (error) {
      if (timedOut) throw new Error(label + ' timed out after ' + Math.round(timeoutMs / 1000) + ' seconds.');
      // The browser's word for a request without an answer, also when it broke in the middle of one.
      if (error && error.name === 'TypeError' && options.explain !== false) throw await noAnswer(error, requestUrl, externalSignal);
      throw error;
    } finally {
      if (timer) window.clearTimeout(timer);
      if (externalSignal && abortListener) { try { externalSignal.removeEventListener('abort', abortListener); } catch (_) {} }
    }
  }

  async function fetchJson(url, init, options) {
    return runtimeFetch(url, init, options, async function (response, settings) {
      var chunks = await readBoundedResponse(response, settings.maxBytes || 256 * 1024, settings.label || 'Runtime JSON response');
      var raw = decodeChunks(chunks).trim();
      if (!raw) return {};
      try {
        var value = JSON.parse(raw);
        if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error();
        return value;
      } catch (_) {
        if (!response.ok) return {};
        throw new Error(String(settings.label || 'Runtime') + ' returned invalid JSON.');
      }
    });
  }

  // Refusals that cost nothing: the request reached no model.
  var FREE_REFUSAL_RE = /^(?:PROXY_MODEL_NOT_ALLOWED|UPSTREAM_(?:OUT_OF_CREDIT|MODEL_NOT_AVAILABLE|AUTH_OR_ACCESS_REJECTED))$/;

  /** An error that keeps what the proxy said: ``code``, ``status`` and words for the reader. */
  function runtimeError(packet) {
    var body = packet.body || {}, detail = body.error && typeof body.error === 'object' ? body.error : {};
    var said = [detail.message, body.detail, body.error].filter(function (text) { return typeof text === 'string' && text; })[0];
    var error = new Error(said || 'The AI service answered with an error (HTTP ' + packet.response.status + ').');
    error.code = String(detail.code || body.code || '');
    error.status = packet.response.status;
    return error;
  }

  /**
   * Send one request, and after a refusal that cost nothing send it to the next model.
   *
   * Which model is next, and whether there may be one, is decided by the model
   * authority of the page (the AI Assistant or the endpoint runtime).
   *
   * @param {string} model Model to ask first.
   * @param {function(string): Promise<{response, body}>} send Sends the request to one model.
   * @param {function(string, string): void} [onSwitch] Hears the refusal in words and the next model's name.
   * @returns {Promise<{response, body, model: string, note: string}>} ``note`` says why another model answered.
   */
  async function askModel(model, send, onSwitch) {
    var tried = {}, note = '';
    for (;;) {
      var packet = await send(model);
      if (packet.response.ok) return {response:packet.response, body:packet.body || {}, model:model, note:note};
      var error = runtimeError(packet), api = window.AI_ASSISTANT_MODEL_API, next = null;
      tried[model] = true;
      if (FREE_REFUSAL_RE.test(error.code) && api && typeof api.nextModel === 'function') {
        var asked = (typeof api.listModels === 'function' ? api.listModels() : []).filter(function (row) { return (row.model || row.id) === model; })[0];
        next = await api.nextModel(asked ? asked.id : model, error.code);
      }
      var name = next && String(next.model || next.id || '');
      if (!name || tried[name]) {
        // Nothing was sent elsewhere, but the refused model is not selected any more.
        var now = assistantModelSnapshot();
        if (FREE_REFUSAL_RE.test(error.code) && now && !tried[now.model]) error.message += ' ' + now.label + ' is selected now.';
        throw error;
      }
      note = (asked ? asked.label : model) + ' could not answer. ' + String(next.label || name) + ' was used instead.';
      if (typeof onSwitch === 'function') onSwitch(error.message, String(next.label || name));
      model = name;
    }
  }

  /**
   * A button that is switched off while it works loses the keyboard, and *Cancel* takes it along when it goes.
   * Give it back, unless the reader is elsewhere by now.
   */
  function keepKeyboard(button) {
    var here = document.activeElement;
    if (button && here && (here === document.body || (here.closest && here.closest('[hidden]')))) button.focus({preventScroll:true});
  }

  function normalizedMime(value) {
    return String(value || '').split(';', 1)[0].trim().toLowerCase();
  }

  function mimeMatches(expected, actual) {
    expected = normalizedMime(expected);
    actual = normalizedMime(actual);
    if (!expected) return true;
    if (!actual) return false;
    if (expected.endsWith('/*')) return actual.startsWith(expected.slice(0, -1));
    return actual === expected;
  }

  async function fetchBlob(url, init, options) {
    return runtimeFetch(url, init, options, async function (response, settings) {
      var label = String(settings.label || 'Runtime artifact');
      var expectedMime = normalizedMime(settings.mimeType);
      var actualMime = normalizedMime(response.headers.get('Content-Type'));
      if (response.ok && expectedMime && !mimeMatches(expectedMime, actualMime)) {
        throw new Error(label + ' returned an unexpected content type' + (actualMime ? ': ' + actualMime : '.'));
      }
      var chunks = await readBoundedResponse(response, settings.maxBytes || 64 * 1024 * 1024, label);
      return new Blob(chunks, {type:actualMime || expectedMime || 'application/octet-stream'});
    });
  }

  // ── Shared capability discovery ───────────────────────────────────────
  // One request per runtime base for every studio on the page: the studios
  // used to fetch the same capability document four times and choose their
  // renderer with four rules. Successes are reused for CAPABILITY_TTL_MS (a
  // re-check after a configuration change still reaches the server); failures
  // are never cached; at most CAPABILITY_CACHE_MAX bases are kept.
  var CATALOG_CONTRACT = 'scikitplot-generation-catalog-v1';
  var CATALOG_STATES = {live:true, test:true, unavailable:true};
  var CAPABILITY_TTL_MS = 30000;
  var CAPABILITY_CACHE_MAX = 8;
  var capabilityCache = new Map();

  function discoverCapabilities(value, options) {
    var base = runtimeBase(value);
    if (!base) return Promise.reject(new Error('No runtime base to discover.'));
    options = options || {};
    var now = Date.now();
    var hit = capabilityCache.get(base);
    if (hit && options.fresh !== true && now - hit.at < CAPABILITY_TTL_MS) return hit.promise;
    var promise = fetchJson(base + '/', {headers:{'Accept':'application/json'}}, {
      label:String(options.label || 'Capability discovery'), timeoutMs:12000, maxBytes:512 * 1024, explain:false
    }).then(function (packet) {
      if (!packet || !packet.response || !packet.response.ok) {
        throw new Error('HTTP ' + (packet && packet.response ? packet.response.status : 'error'));
      }
      return packet;
    });
    capabilityCache.delete(base);
    capabilityCache.set(base, {at:now, promise:promise});
    while (capabilityCache.size > CAPABILITY_CACHE_MAX) capabilityCache.delete(capabilityCache.keys().next().value);
    promise.catch(function () {
      var current = capabilityCache.get(base);
      if (current && current.promise === promise) capabilityCache.delete(base);
    });
    return promise;
  }

  /** The proxy's catalog row for one modality, validated; null on an older proxy. */
  function catalogEntry(body, modality) {
    var catalog = body && body.capabilities && body.capabilities.generation_catalog;
    if (!catalog || catalog.contract !== CATALOG_CONTRACT || !Array.isArray(catalog.modalities)) return null;
    var row = catalog.modalities.find(function (m) { return m && m.modality === modality; });
    if (!row || !CATALOG_STATES[row.state]) return null;
    var backends = (Array.isArray(row.backends) ? row.backends : []).filter(function (b) {
      return b && typeof b.id === 'string' && b.id && (b.execution === 'live' || b.execution === 'test');
    });
    var preferred = typeof row.preferred === 'string' && backends.some(function (b) { return b.id === row.preferred; }) ? row.preferred : null;
    return {
      modality:modality,
      state:row.state,
      preferred:row.state === 'unavailable' ? null : preferred,
      backends:backends,
      reason:String(row.reason || '').slice(0, 80)
    };
  }

  function safeWorkflowUrl(value) {
    try {
      var url = new URL(String(value || '').trim());
      if (url.protocol !== 'https:' || url.username || url.password || url.hash || (url.port && url.port !== '443')) return '';
      if (url.hostname !== 'github.com') return '';
      if (!/^\/[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+\/actions\/runs\/[0-9]+(?:\/.*)?$/.test(url.pathname)) return '';
      return url.href;
    } catch (_) { return ''; }
  }

  function appendPublicationReceiptLink(container, receipt) {
    if (!container) return false;
    container.hidden = true;
    container.replaceChildren();
    var href = safeWorkflowUrl(receipt && receipt.workflow_url);
    if (!href) return false;
    var link = document.createElement('a');
    link.href = href;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    link.textContent = 'Review GitHub Actions run';
    container.appendChild(link);
    container.hidden = false;
    return true;
  }

  async function submitPublication(request, options) {
    options = options || {};
    var endpoint = publicationEndpoint();
    if (!endpoint) throw new Error('AI Learn publication transport is not configured for the active endpoint profile.');
    var raw;
    try { raw = JSON.stringify(request); }
    catch (_) { throw new Error('Publication request could not be encoded.'); }
    if (!raw || raw.length > 60000) throw new Error('Publication request is too large for the reviewed handoff.');
    var result = await fetchJson(endpoint, {
      method:'POST',
      headers:{'Content-Type':'application/json','Accept':'application/json'},
      body:raw
    }, {
      label:'Publication service',
      timeoutMs:Number(options.timeoutMs || 30000),
      maxBytes:65536
    });
    var response = result.response, doc = result.body || {};
    if (!response.ok) throw runtimeError(result);
    if (!doc || doc.contract !== 'learn.publication-receipt.v1') throw new Error('Publication service returned an unexpected receipt.');
    if (doc.workflow_url) {
      var workflowUrl = safeWorkflowUrl(doc.workflow_url);
      if (workflowUrl) doc.workflow_url = workflowUrl;
      else delete doc.workflow_url;
    }
    return doc;
  }

  function publicationReceiptMessage(receipt) {
    if (!receipt || typeof receipt !== 'object') return 'Publication request completed.';
    if (receipt.mode === 'stub' || receipt.state === 'simulated') return 'Publication validated in stub mode. No GitHub pull request was created.';
    if (receipt.workflow_url) return 'Publication queued for repository validation. Review the GitHub Actions run before the pull request is merged.';
    return String(receipt.message || 'Publication queued for repository validation.');
  }

  window.AI_LEARN_GENERATION_UI = Object.assign({}, window.AI_LEARN_GENERATION_UI || {}, {
    cleanPublicReferenceUrl: cleanPublicReferenceUrl,
    runtimeBase: runtimeBase,
    setFlowStage: setFlowStage,
    bindGenerationStatus: bindGenerationStatus,
    bindRequestActions: bindRequestActions,
    bindPrivateLibrary: bindPrivateLibrary,
    readLensProfile: readLensProfile,
    restoreLensProfile: restoreLensProfile,
    validateLensProfile: validateLensProfile,
    lensGuidance: lensGuidance,
    withLensGuidance: withLensGuidance,
    assistantModelState: assistantModelState,
    assistantModelSnapshot: assistantModelSnapshot,
    publicationEndpoint: publicationEndpoint,
    fetchJson: fetchJson,
    runtimeError: runtimeError,
    askModel: askModel,
    keepKeyboard: keepKeyboard,
    discoverCapabilities: discoverCapabilities,
    catalogEntry: catalogEntry,
    fetchBlob: fetchBlob,
    onPageDispose: onPageDispose,
    safeWorkflowUrl: safeWorkflowUrl,
    appendPublicationReceiptLink: appendPublicationReceiptLink,
    normalizePublicationCredit: normalizePublicationCredit,
    publicationCreditValue: publicationCreditValue,
    restorePublicationCredit: restorePublicationCredit,
    bindPublicationCredit: bindPublicationCredit,
    publicationContributor: publicationContributor,
    submitPublication: submitPublication,
    publicationReceiptMessage: publicationReceiptMessage
  });

  var assistantAuthorityBindings = [];
  var assistantAuthorityState = null;
  var assistantAuthorityUnsubscribe = null;

  function assistantAuthorityApi() { return window.AI_ASSISTANT_MODEL_API || null; }
  function assistantAuthorityModels() {
    var current = assistantAuthorityApi();
    if (current && typeof current.listModels === 'function') return current.listModels() || [];
    var cfg = window.AI_ASSISTANT_CONFIG || {};
    return Array.isArray(cfg.panelApiModels) ? cfg.panelApiModels : [];
  }

  function connectAssistantAuthorityPicker(picker) {
    if (!picker || picker.dataset.generationAuthorityBound === 'true') return;
    if (picker.getAttribute('data-generation-authority-kind') !== 'assistant' || picker.getAttribute('data-generation-authority-managed') !== 'shared') return;
    var open = picker.querySelector('[data-generation-authority-open]');
    var more = picker.querySelector('[data-generation-authority-more]');
    var menu = picker.querySelector('[data-generation-authority-menu]');
    var label = picker.querySelector('[data-generation-authority-label]');
    var badge = picker.querySelector('[data-generation-authority-badge]');
    var container = picker.closest('.learn-generation-authority') || picker.parentElement;
    var status = container && container.querySelector('[data-generation-authority-status]');
    if (!open || !more || !menu || !label || !badge) return;
    picker.dataset.generationAuthorityBound = 'true';
    var state = assistantAuthorityState;

    var authorityContext = status ? String(status.getAttribute('data-generation-authority-context') || '').trim() : '';
    function announce(message) {
      if (!status) return;
      status.textContent = [String(message || '').trim(), authorityContext].filter(Boolean).join(' ');
    }
    function api() { return assistantAuthorityApi(); }
    function models() { return assistantAuthorityModels(); }
    function authority() {
      var current = api();
      var name = current && typeof current.authorityName === 'string' ? current.authorityName.trim() : '';
      return name || 'AI Assistant';
    }
    function activeRow() {
      if (state && state.active) return state.active;
      var rows = models();
      return rows.length ? rows[0] : null;
    }
    function closeMenu(focus) {
      menu.hidden = true;
      more.setAttribute('aria-expanded', 'false');
      picker.classList.remove('is-open');
      if (focus) more.focus();
    }
    function renderMenu() {
      var rows = models();
      var active = activeRow();
      menu.replaceChildren();
      if (!rows.length) {
        var empty = document.createElement('p');
        empty.className = 'learn-meta';
        empty.textContent = 'No selectable Assistant models are available.';
        menu.append(empty);
        return;
      }
      rows.forEach(function (row) {
        var id = String(row && (row.id || row.model) || '');
        if (!id) return;
        var button = document.createElement('button');
        button.type = 'button';
        button.className = 'learn-generation-authority-menu-item';
        button.setAttribute('role', 'menuitem');
        button.dataset.modelId = id;
        var marker = document.createElement('span');
        marker.className = 'learn-generation-authority-menu-check';
        marker.setAttribute('aria-hidden', 'true');
        marker.textContent = active && String(active.id || active.model || '') === id ? '✓' : '';
        var body = document.createElement('span');
        body.className = 'learn-generation-authority-menu-text';
        var title = document.createElement('span');
        title.className = 'learn-generation-authority-menu-label';
        title.textContent = String(row.label || row.model || row.id || id);
        var hint = document.createElement('span');
        hint.className = 'learn-generation-authority-menu-hint';
        hint.textContent = (marker.textContent ? 'Current model · ' : '') + String(row.hint || row.provider || 'custom');
        body.append(title, hint);
        button.append(marker, body);
        button.addEventListener('click', function () {
          var current = api();
          if (current && typeof current.selectModel === 'function' && current.selectModel(id)) {
            closeMenu(true);
            syncAssistantAuthorities(typeof current.getState === 'function' ? current.getState() : null);
            announce('Model changed to ' + title.textContent + '. This selection is shared with ' + authority() + '.');
          } else {
            announce('That model is no longer selectable. Refresh the model list or open Model Configuration.');
          }
        });
        menu.append(button);
      });
    }
    function render() {
      var active = activeRow();
      var effort = state && state.effort;
      var name = active ? String(active.label || active.model || active.id || 'Runtime default') : 'Runtime default';
      var effortLabel = effort ? String(effort.label || effort.id || 'Default') : 'Default';
      label.textContent = name;
      badge.textContent = effortLabel;
      badge.dataset.effort = effort && effort.id ? String(effort.id) : 'default';
      open.dataset.modelText = name;
      open.setAttribute('aria-label', 'Model Configuration — current: ' + name + ', effort: ' + effortLabel);
      open.title = name;
      renderMenu();
    }
    // Which controls the authority supports *now*. Recomputed on every sync:
    // a runtime such as the endpoint runtime lists its models only after its
    // discovery answers, so availability decided once at connect time would
    // leave both buttons disabled for good.
    var availability = '';
    function refreshControls() {
      var current = api();
      var hasDialog = !!(current && typeof current.openPicker === 'function');
      var hasMenu = !!(current && typeof current.selectModel === 'function' && models().length);
      more.disabled = !hasMenu;
      // Without its own dialog, the main button opens the quick menu.
      open.disabled = !(hasDialog || hasMenu);
      open.setAttribute('aria-haspopup', hasDialog ? 'dialog' : 'menu');
      if (!hasDialog) open.setAttribute('aria-controls', menu.id || '');
      if (!hasDialog && !hasMenu) closeMenu(false);
      var next = !current ? (models().length ? 'static' : 'none')
        : hasDialog ? 'dialog' : hasMenu ? 'menu' : 'empty';
      if (next === availability) return;
      availability = next;
      if (next === 'static') announce('Using the first configured AI Assistant model; Model Configuration is unavailable on this page.');
      else if (next === 'none') announce('AI Assistant model discovery is unavailable on this page; runtime model provenance cannot be changed here.');
      else if (next === 'dialog') announce('Model selection is synchronized with ' + authority() + '. Open Model Configuration or use the quick model menu to change it.');
      else if (next === 'menu') announce('Model selection is synchronized with ' + authority() + '. Choose a model from the menu to change it.');
      else announce('No models are listed by ' + authority() + ' yet; they appear here once it answers.');
    }
    function sync(nextState) { state = nextState || null; render(); refreshControls(); }
    function connect() {
      state = assistantAuthorityState;
      render();
      refreshControls();
    }

    open.addEventListener('click', function () {
      var current = api();
      if (current && typeof current.openPicker === 'function' && current.openPicker(open)) {
        closeMenu(false);
        announce('AI Assistant Model Configuration opened. Changes remain synchronized with this generation request.');
      } else if (!more.disabled) {
        renderMenu();
        menu.hidden = false;
        more.setAttribute('aria-expanded', 'true');
        picker.classList.add('is-open');
        var first = menu.querySelector('button');
        if (first) first.focus();
      }
    });
    more.addEventListener('click', function (event) {
      event.stopPropagation();
      if (menu.hidden === false) { closeMenu(true); return; }
      renderMenu();
      menu.hidden = false;
      more.setAttribute('aria-expanded', 'true');
      picker.classList.add('is-open');
      var first = menu.querySelector('button');
      if (first) first.focus();
    });
    menu.addEventListener('keydown', function (event) {
      var items = Array.prototype.slice.call(menu.querySelectorAll('button:not([disabled])'));
      if (!items.length) return;
      var index = items.indexOf(document.activeElement);
      if (event.key === 'Escape') { event.preventDefault(); closeMenu(true); return; }
      if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp' && event.key !== 'Home' && event.key !== 'End') return;
      event.preventDefault();
      if (event.key === 'Home') index = 0;
      else if (event.key === 'End') index = items.length - 1;
      else if (event.key === 'ArrowDown') index = (index + 1 + items.length) % items.length;
      else index = (index - 1 + items.length) % items.length;
      items[index].focus();
    });
    document.addEventListener('click', function (event) {
      if (!picker.contains(event.target)) closeMenu(false);
    });
    var binding = {picker:picker, sync:sync, connect:connect};
    assistantAuthorityBindings.push(binding);
    connect();
  }

  function syncAssistantAuthorities(nextState) {
    assistantAuthorityState = nextState || assistantModelState();
    assistantAuthorityBindings.forEach(function (binding) { binding.sync(assistantAuthorityState); });
  }

  function connectAssistantAuthorityApi() {
    if (typeof assistantAuthorityUnsubscribe === 'function') assistantAuthorityUnsubscribe();
    assistantAuthorityUnsubscribe = null;
    var current = assistantAuthorityApi();
    assistantAuthorityState = current && typeof current.getState === 'function' ? current.getState() : assistantModelState();
    assistantAuthorityBindings.forEach(function (binding) { binding.connect(); binding.sync(assistantAuthorityState); });
    if (current && typeof current.onChange === 'function') assistantAuthorityUnsubscribe = current.onChange(syncAssistantAuthorities);
  }

  function bindAssistantAuthorities(root) {
    if (!root || !root.querySelectorAll) return;
    root.querySelectorAll('[data-generation-authority-picker][data-generation-authority-kind="assistant"][data-generation-authority-managed="shared"]').forEach(connectAssistantAuthorityPicker);
    connectAssistantAuthorityApi();
  }

  window.AI_LEARN_GENERATION_UI.bindAssistantAuthorities = bindAssistantAuthorities;

  roots.forEach(function (root) {
    root.querySelectorAll('[data-generation-chip]').forEach(function (button) {
      button.addEventListener('click', function () {
        var selector = String(button.getAttribute('data-generation-target') || '').trim();
        var field = selector ? root.querySelector(selector) : null;
        if (!field || !('value' in field)) return;
        appendInstruction(field, button.getAttribute('data-generation-chip'));
      });
    });

    root.querySelectorAll('[data-generation-countable]').forEach(function (field) {
      updateCounter(field);
      field.addEventListener('input', function () { updateCounter(field); });
    });

  });

  bindAssistantAuthorities(document);
  window.addEventListener('ai-assistant-model-api-ready', connectAssistantAuthorityApi);
  onPageDispose(function () {
    if (typeof assistantAuthorityUnsubscribe === 'function') assistantAuthorityUnsubscribe();
    assistantAuthorityUnsubscribe = null;
    window.removeEventListener('ai-assistant-model-api-ready', connectAssistantAuthorityApi);
  });
}());
