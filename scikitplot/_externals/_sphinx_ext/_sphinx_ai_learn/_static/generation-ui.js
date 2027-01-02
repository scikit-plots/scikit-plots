(function () {
  'use strict';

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

  /** The button that copies a request: what the form would send, for any other AI. Nothing is sent. */
  function bindCopyRequest(root, options) {
    var copy = root && root.querySelector('[data-generation-copy-request]');
    if (!copy || copy.dataset.bound === 'true') return;
    copy.dataset.bound = 'true';
    copy.addEventListener('click', async function () {
      var error = String(options.validateRequest() || '').trim();
      if (error) { options.announce(error, 'warning'); return; }
      try {
        await clipboardWrite(JSON.stringify(options.buildRequest(), null, 2));
        pulseAction(copy);
        options.announce('The request is copied. Nothing was sent. Paste it into any AI.', 'success');
      } catch (_) {
        options.announce('This browser does not let the page copy.', 'warning');
      }
    });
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
   *
   * *Archive* and *Restore* lose nothing, so they ask nothing: the entry goes at once, and in its place stands what
   * happened, with *Undo*, until the reader does the next thing. Only what cannot be brought back is asked about.
   */
  function bindPrivateLibrary(root, options) {
    var section = root && root.querySelector('[data-generation-library]');
    if (!section) return null;
    var filter = section.querySelector('[data-generation-library-filter]');
    var grid = section.querySelector('[data-generation-library-grid]');
    var empty = section.querySelector('[data-generation-library-empty]');
    var status = section.querySelector('[data-generation-library-status]');
    if (!filter || !grid || !empty || !status) return null;
    var emptyText = empty.querySelector('p'), showArchive = empty.querySelector('[data-generation-library-archive]'), nothingYet = emptyText ? emptyText.textContent : '';
    var entries = options.entries, singular = options.singular, plural = options.plural, cards = new Map();
    // The entry that has just left the list: {id, archived}.
    var gone = null;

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
    function isVisible(row) {
      var mode = String(filter.value || 'active');
      return mode === 'all' || (mode === 'archived') === (row.status === 'archived');
    }
    /** Put an entry into the archive or take it out. The keyboard goes on where the reader can undo it, or at the entry. */
    function archive(id, archived) {
      return Promise.resolve(entries.archive(id, archived)).then(function (ok) {
        // Only what was stored: after a refused Undo the notice stays true, and its button means the same.
        // An entry that is still in the list needs no notice: render() forgets it.
        if (ok) gone = {id:id, archived:archived};
        render();
        if (!ok) announce('This browser did not store the change.');
        var card = cards.get(id);
        if (card) card.first.focus();
      });
    }
    function undo() { var last = gone; archive(last.id, !last.archived); }
    function newNotice(row) {
      var node = make('article', 'learn-generation-library-card learn-generation-library-gone'), said = make('p'), back = button('Undo', undo);
      said.id = 'learn-library-gone-' + row.id;
      said.textContent = '“' + row.title + '” ' + (gone.archived ? 'is in the archive.' : 'is active again.');
      back.setAttribute('aria-describedby', said.id);
      node.append(said, back);
      return {node:node, shape:shapeOf(row), first:back, fill:function () {}, forget:function () {}};
    }
    /** What decides which buttons and which picture a card has; words and progress change in place. */
    function shapeOf(row) { return JSON.stringify([row.title, row.status, !!row.picture, isVisible(row)]); }
    function newCard(row) {
      var card = make('article', 'learn-generation-library-card'), preview = make('div', row.picture ? 'learn-generation-library-preview' : 'learn-generation-library-top');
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
      var open = button('Open', function () { entries.open(row.id); });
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
        menuBody.append(button('Archive', function () { archive(row.id, true); }));
      }
      menuBody.append(button('Delete…', function () { menu.open = false; entries.remove(row.id); }, 'learn-destructive'));
      return {
        node:card, shape:shapeOf(row), first:summary,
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
      var all = entries.rows(), kept = new Map(), count = 0;
      all.forEach(function (row) {
        var here = isVisible(row), card = cards.get(row.id);
        if (!here && !(gone && gone.id === row.id)) return;
        if (here && gone && gone.id === row.id) gone = null;
        count += here ? 1 : 0;
        if (!card || card.shape !== shapeOf(row)) card = here ? newCard(row) : newNotice(row);
        card.fill(row);
        kept.set(row.id, card);
      });
      cards.forEach(function (card, id) { if (kept.get(id) !== card) { card.node.remove(); card.forget(); } });
      cards = kept;
      var at = grid.firstElementChild;
      kept.forEach(function (card) {
        if (card.node === at) at = at.nextElementSibling; else grid.insertBefore(card.node, at);
      });
      empty.hidden = kept.size > 0;
      // The other side of the archive has all of them, and "nothing yet" would be wrong.
      var isArchive = filter.value === 'archived', others = all.length;
      if (emptyText) emptyText.textContent = !others ? nothingYet : isArchive ? 'The archive is empty.' : 'No active ' + plural + '. ' + others + (others === 1 ? ' is' : ' are') + ' in the archive.';
      if (showArchive) showArchive.hidden = !others || isArchive;
      announce(count + ' ' + (count === 1 ? singular : plural) + ' shown from this browser.');
    }
    function choose(mode) { filter.value = mode; gone = null; render(); }
    /** A menu closes like every other one: with Escape, and with a press anywhere else. */
    function closeMenus(but) {
      grid.querySelectorAll('.learn-generation-library-menu').forEach(function (menu) { if (menu.open && menu !== but) menu.open = false; });
    }
    function outside(event) { closeMenus(event.target.closest && event.target.closest('.learn-generation-library-menu')); }
    grid.addEventListener('keydown', function (event) {
      var menu = event.key === 'Escape' && event.target.closest('.learn-generation-library-menu');
      if (!menu || !menu.open) return;
      event.preventDefault();
      menu.open = false;
      menu.querySelector('summary').focus();
    });
    document.addEventListener('click', outside);
    if (showArchive) showArchive.addEventListener('click', function () { choose('archived'); filter.focus(); });
    onPageDispose(function () { document.removeEventListener('click', outside); cards.forEach(function (card) { card.forget(); }); });
    filter.addEventListener('change', function () { choose(filter.value); });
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
    var row = {at:now, promise:null, body:null};
    var promise = row.promise = fetchJson(base + '/', {headers:{'Accept':'application/json'}}, {
      label:String(options.label || 'Capability discovery'), timeoutMs:12000, maxBytes:512 * 1024, explain:false
    }).then(function (packet) {
      if (!packet || !packet.response || !packet.response.ok) {
        throw new Error('HTTP ' + (packet && packet.response ? packet.response.status : 'error'));
      }
      row.body = packet.body;
      return packet;
    });
    capabilityCache.delete(base);
    capabilityCache.set(base, row);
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

  /** The row of a model, by its name or by a name space such as `lab/*`. */
  function rowFor(rows, model) {
    return rows.find(function (b) { return b.id === model; }) ||
      rows.find(function (b) { return b.id.slice(-2) === '/*' && model.indexOf(b.id.slice(0, -1)) === 0; }) || null;
  }

  // The owner of a service can pause everything that costs money. The service says so in public, in `spend_guard.access.state`.
  var PAUSED = 'The owner of this site has paused the AI models for now.';
  function isPaused(body) {
    var guard = body && body.capabilities && body.capabilities.spend_guard;
    return Boolean(guard && guard.access && guard.access.state === 'standby');
  }
  /** Whether the pause holds this model back. A test model costs nothing, and of a model that is not listed nothing is known. */
  function pauses(body, model) {
    var entry = isPaused(body) ? catalogEntry(body, 'text') : null, name = String(model || ''), at = name.lastIndexOf('@');
    if (!entry) return false;
    var row = rowFor(entry.backends, name), choice = body.capabilities.generation_catalog.text_choice;
    // "model@provider" of a site with several providers.
    return row ? row.execution === 'live' : at > 0 && Boolean(choice) && Array.isArray(choice.providers)
      && choice.providers.some(function (p) { return p && p.id === name.slice(at + 1); });
  }
  /** The pause that the page has heard of, in words, or nothing. It asks nobody. */
  function knownPause(value, model) {
    var hit = capabilityCache.get(runtimeBase(value));
    return hit && hit.body && pauses(hit.body, model) ? PAUSED : '';
  }
  /**
   * Why the service refuses this model now, or nothing. What the page has not heard costs no request: only a pause that
   * it knows of is asked about once more, because it may be over. With `refused`, the service has just refused something.
   * `signal`: whoever presses Cancel does not wait for the answer.
   */
  function heldBack(value, model, refused, signal) {
    var known = Boolean(knownPause(value, model)), end;
    if (!known && !refused) return Promise.resolve('');
    var stopped = new Promise(function (_, no) {
      end = function () { no(new DOMException('The request was stopped.', 'AbortError')); };
      if (signal && signal.aborted) end(); else if (signal) signal.addEventListener('abort', end);
    });
    var told = discoverCapabilities(value, {label:'Pause of the AI service', fresh:true}).then(function (packet) {
      var now = pauses(packet.body, model);
      // What the page says about the service follows (studio-status.js).
      if (known !== now) window.dispatchEvent(new Event('ai-learn-service-changed'));
      return now ? PAUSED : '';
    }, function () { return ''; });  // No answer is no pause: the request itself tells what is wrong.
    return Promise.race([told, stopped]).finally(function () { if (signal) signal.removeEventListener('abort', end); });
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
    try { raw = JSON.stringify(window.AI_LEARN_READABLE.json(request)); }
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
    bindCopyRequest: bindCopyRequest,
    bindPrivateLibrary: bindPrivateLibrary,
    lensGuidance: lensGuidance,
    withLensGuidance: withLensGuidance,
    assistantModelState: assistantModelState,
    assistantModelSnapshot: assistantModelSnapshot,
    rowFor: rowFor,
    isPaused: isPaused,
    pauses: pauses,
    heldBack: heldBack,
    knownPause: knownPause,
    PAUSED: PAUSED,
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

    function announce(message) { if (status) status.textContent = String(message || ''); }
    function api() { return assistantAuthorityApi(); }
    function models() { return assistantAuthorityModels(); }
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
        empty.textContent = 'There is no model to choose from.';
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
            announce(title.textContent + ' answers from now on, on every page of this site.');
          } else {
            announce('This model is gone. Choose another one.');
          }
        });
        menu.append(button);
      });
    }
    function render() {
      var active = activeRow();
      var effort = state && state.effort;
      var name = active ? String(active.label || active.model || active.id || 'No model yet') : 'No model yet';
      var effortLabel = effort ? String(effort.label || effort.id || 'Default') : 'Default';
      label.textContent = name;
      badge.textContent = effortLabel;
      badge.dataset.effort = effort && effort.id ? String(effort.id) : 'default';
      open.dataset.modelText = name;
      // It begins with the words that are seen, so that who speaks to the computer can say them.
      open.setAttribute('aria-label', name + ' ' + effortLabel + ', choose a model');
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
      if (next === 'static') announce('This page cannot change the model.');
      else if (next === 'none') announce('This page cannot list the models of this site.');
      else if (next === 'dialog') announce('The chat of this site uses the same model.');
      else if (next === 'menu') announce('Every form of this site uses the same model.');
      else announce('No model is listed yet. They come when the AI service answers.');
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
        announce('Choose a model in the window that opened.');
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

  bindAssistantAuthorities(document);
  window.addEventListener('ai-assistant-model-api-ready', connectAssistantAuthorityApi);
  onPageDispose(function () {
    if (typeof assistantAuthorityUnsubscribe === 'function') assistantAuthorityUnsubscribe();
    assistantAuthorityUnsubscribe = null;
    window.removeEventListener('ai-assistant-model-api-ready', connectAssistantAuthorityApi);
  });
}());
