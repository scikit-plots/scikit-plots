/* What documents, audio, whiteboards and videos need besides their form (create-form.js).
 *
 * One script for all four: the request, the result and the list of all earlier
 * results. A kind (KINDS) only says what its request holds and what comes back.
 *
 * A result costs the site money and the reader time, so each one is an entry of
 * the reader's drafts (draft-store.js): the file, the settings and who made it.
 * Audio and videos are made by a job that takes minutes. Its entry exists from the
 * moment the service took the job, so a reload or a closed tab loses nothing. The
 * key of a job is stored until the job is finished, and goes only to the address
 * that gave it.
 */
(() => {
  'use strict';
  const ui = window.AI_LEARN_GENERATION_UI, store = window.AI_LEARN_DRAFTS, service = window.AI_LEARN_STUDIO_STATUS, forms = window.AI_LEARN_FORM;
  const roots = document.querySelectorAll('[data-media-generation]');
  if (!roots.length || !ui || !store || !service || !forms) return;

  const MIB = 1024 * 1024, SERVICE = 'The AI service', MAKING = 'making';
  const TYPES = {
    'text/markdown': ['Markdown', 'md'], 'text/x-rst': ['reStructuredText', 'rst'], 'text/plain': ['Plain text', 'txt'],
    'image/png': ['PNG', 'png'], 'audio/wav': ['WAV', 'wav'], 'audio/x-wav': ['WAV', 'wav'], 'audio/mpeg': ['MP3', 'mp3'],
  };
  const STAGES = {
    submitted: 'Sent', queued: 'Waiting to start', running: 'Working', synthesizing: 'Speaking', preparing: 'Preparing the sources',
    grounding: 'Reading the sources', outline: 'Building the outline', script: 'Writing the script', visuals: 'Making the pictures',
    rendering: 'Rendering', verifying: 'Checking', publishing: 'Uploading',
  };
  const EMPTY = 'Write what you want, or choose what it is about.';
  const ADDRESS = 'This address does not work here. Use a public one that begins with https, without a password and without a part after #.';
  const ONLY_ADDRESS = 'The AI does not open the address. Write what you want, or choose something else.';
  const when = (...pairs) => pairs.filter(([condition]) => condition).map(([, line]) => line);
  const post = (body, {accept = 'application/json', headers = {}, signal = null} = {}) => ({
    method: 'POST', headers: {'Content-Type': 'application/json', Accept: accept, ...headers}, body: JSON.stringify(body), signal,
  });
  const hex = length => Array.from(crypto.getRandomValues(new Uint8Array(length)), byte => byte.toString(16).padStart(2, '0')).join('');
  const source = row => ({id: row.id, title: row.title, summary: row.summary || '', publisher: row.publisher || '', format: row.format || '', url: row.url || ''});

  /* What each studio asks for and gets.
   *
   * limit     how many characters the service takes as `text`
   * opens     the service may open a web address by itself
   * request   the request in the words of the service
   * fresh     what each new request needs besides: names that nothing else has
   * make      sends it and returns {file, by, note, cut}, for what is made at once
   * stop      tells the service that nobody waits for it any more
   * job       for what takes minutes: `read` gives the state of the job from an
   *           answer of the service, `headers` what the service asks to see
   * sample    what a test service gives in place of the real thing
   */
  const KINDS = {
    document: {
      feature: 'document', name: 'document', names: 'documents', limit: 48000, asks: 'Document instructions', writes: true,
      sample: 'This is sample text from a test model.',
      advice: set => when(
        [set.document_title, `Title of the document: ${set.document_title}`],
        [set.structure === 'outline', 'Structure: begin with a compact outline, then expand each section.'],
        [set.structure === 'study-guide', 'Structure: organize the document as a study guide with key takeaways and review cues.'],
        [set.structure === 'reference', 'Structure: organize the document as a concise reference note for later lookup.'],
        [set.include_glossary, 'Include a short glossary for terms that materially help comprehension.'],
        [set.include_applications, 'Include practical applications where the supplied context supports them.']),
      request: ({text, title, model, set}) => ({
        contract: 'assistant.document-generation-request.v1', prompt: text, selected_model: model, format: set.format, title,
      }),
      async make({address, request, signal, say}) {
        const {body, model, note} = await ui.askModel(request.selected_model,
          name => ui.fetchJson(address, post({...request, selected_model: name}, {signal}), {label: SERVICE, timeoutMs: 180000, maxBytes: 8 * MIB}),
          (why, next) => say(`${why} Asking ${next}…`, 'working'));
        if (typeof body.content !== 'string' || !body.content.trim()) throw new Error('The AI service answered without a document.');
        return {file: new Blob([window.AI_LEARN_READABLE.text(body.content)], {type: TYPES[body.mime_type] ? body.mime_type : 'text/plain'}), by: body.selected_model || model, note, cut: body.finish_reason === 'length'};
      },
    },
    whiteboard: {
      feature: 'image', name: 'whiteboard', names: 'whiteboards', limit: 12000, asks: 'Visual instructions',
      sample: 'This is a sample picture, not a whiteboard.',
      advice: set => when(
        [true, 'Draw one educational whiteboard.'],
        [set.include_legend, 'Add a compact legend only when symbols, colors or line styles need explanation.'],
        [set.number_flow, 'When the visual represents a process, number the major steps in reading order.']),
      request: ({text, now, set}) => ({
        contract: 'scikitplot-provider-artifact-output-v1', generator_id: now?.renderer?.id || '', kind: 'image',
        prompt: text, mime_type: 'image/png', options: {size: set.size, quality: set.quality},
      }),
      // The service takes the same request twice only under another name, so that a double click is not paid twice.
      fresh: () => ({dedupe_key: hex(16), cancel_token: hex(32)}),
      async make({address, request, signal, now}) {
        const packet = await ui.fetchBlob(address, post(request, {signal, accept: 'image/png'}), {label: SERVICE, timeoutMs: 180000, maxBytes: 64 * MIB, mimeType: 'image/png'});
        if (!packet.response.ok) throw await refusal(packet);
        return {file: packet.body, by: madeBy(now)};
      },
      stop: ({address, request}) => ui.fetchJson(`${ui.runtimeBase(address)}/v1/artifacts/provider-output/cancel`,
        post({contract: 'scikitplot-provider-artifact-cancel-v1', cancel_token: request.cancel_token}), {label: SERVICE, timeoutMs: 15000}),
    },
    audio: {
      feature: 'audio', name: 'audio', names: 'audio files', limit: 12000, asks: 'Narration instructions', writes: true,
      sample: 'This is a test tone, not speech.', stays: 'You can leave this page and come back within an hour.',
      advice: set => when(
        [set.pacing === 'deliberate', 'Delivery: speak deliberately and explain the sequence step by step.'],
        [set.pacing === 'concise', 'Delivery: stay concise and minimize repetition.'],
        [set.expand_acronyms, 'Pronunciation: expand acronyms on first mention when the context gives the expansion.'],
        [set.verbalize_uncertainty, 'Evidence: state important uncertainty and limitations explicitly in the narration.']),
      request: ({text, model}) => ({contract: 'assistant.audio-generation-request.v1', text, selected_model: model, mode: 'narration'}),
      job: {
        headers: job => ({'X-Generation-Capability': job.key}),
        read: body => ({
          id: body.generation_id, key: body.generation_capability, state: body.execution?.state, stage: body.execution?.stage,
          progress: body.execution?.progress, message: body.error?.message, artifact: body.artifacts?.[0],
        }),
        async take({artifact}, job) {
          // The service remembers the job longer than its file.
          if (!artifact?.artifact_id) throw Object.assign(new Error('The file is gone.'), {status: 410});
          const packet = await ui.fetchBlob(`${ui.runtimeBase(job.address)}/v1/generated-artifacts/${encodeURIComponent(artifact.artifact_id)}`,
            {headers: {Accept: 'audio/*', 'X-Artifact-Capability': String(artifact.artifact_capability)}}, {label: SERVICE, timeoutMs: 60000, maxBytes: 64 * MIB, mimeType: 'audio/*'});
          if (!packet.response.ok) throw await refusal(packet);
          return {file: packet.body};
        },
      },
    },
    video: {
      feature: 'video', name: 'video', names: 'videos', limit: 4000, promptLimit: 6000, opens: true,
      sample: 'This was a test: no video was made.', stays: 'You can leave this page and come back later.',
      request: ({text, title, set, subject, data, derived}) => ({
        contract: 'learn.video-generation-request.v1',
        input: {mode: subject.type, ...(subject.type === 'topic' ? {topic: {
          id: subject.row.id, title, summary: subject.row.summary || '', domains: subject.row.domains || [],
          sources: data.sources.filter(row => (subject.row.related || []).includes(row.id)).map(source),
        }} : subject.type === 'source' ? {source: source(subject.row)} : {[subject.type]: subject.value})},
        instructions: text,
        presentation: {style: set.style, length: set.length, language: 'en', voice: 'default', aspect_ratio: set.aspect_ratio, captions: set.captions, branding: set.branding},
        model_selection: ui.assistantModelSnapshot(),
        provenance: {site_id: data.site_id, catalog_revision: data.revision, source_page: location.origin + location.pathname},
        ...(derived ? {derived_from_video_id: derived} : {}),
      }),
      fresh: () => ({client_request_id: hex(16)}),
      job: {
        headers: () => ({}),
        read: body => ({
          id: body.generation_id, key: '', state: body.status, stage: body.stage, progress: body.progress,
          message: body.error?.message, video: body.result, by: body.execution?.renderer,
        }),
        take: async ({video, by}) => ({link: String(video?.url || ''), by, sample: video?.test_mode === true}),
      },
    },
  };

  const one = (root, selector) => root.querySelector(selector);
  const madeBy = now => String(now?.renderer?.model || now?.renderer?.id || '');
  const oneLine = text => String(text).replace(/\s+/g, ' ').trim();
  /** The first characters of a text, never half an emoji. */
  const start = (text, length) => Array.from(text.slice(0, length * 2)).slice(0, length).join('');
  // Text copied from a PDF often holds characters that no service takes.
  const clean = text => String(text).replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g, ' ').trim();
  const size = bytes => bytes < 1024 ? `${bytes} bytes` : bytes < MIB ? `${Math.round(bytes / 1024)} KB` : `${(bytes / MIB).toFixed(1)} MB`;
  const sentence = text => /[.!?…]$/.test(text) ? text : `${text}.`;
  /** Worth another try: no answer, or one that says "not now". */
  const passing = error => error instanceof TypeError || /timed out/.test(error.message) || error.status === 429 || error.status >= 500;
  const isLocal = url => url.protocol === 'http:' && ['localhost', '127.0.0.1', '[::1]'].includes(url.hostname);
  /** An address of the service or of a finished video; anything else becomes ''. */
  function safeLink(value) {
    try { const url = new URL(String(value)); return (url.protocol === 'https:' || isLocal(url)) && !url.username && !url.password ? url.href : ''; } catch { return ''; }
  }
  /** The error in an answer that should have been a file. */
  async function refusal({response, body}) {
    let said = {};
    try { if (/json/.test(body.type) && body.size < 65536) said = JSON.parse(await body.text()); } catch { /* Not JSON: the number says it. */ }
    return ui.runtimeError({response, body: said});
  }
  function fileName(row) {
    const stem = row.title.normalize('NFC').toLowerCase().replace(/[^\p{L}\p{N}]+/gu, '-').replace(/^-+|-+$/g, '');
    return `${start(stem, 80) || row.id}.${TYPES[row.file.type]?.[1] || 'bin'}`;
  }

  function studio(root) {
    const kind = KINDS[root.dataset.mediaGeneration];
    let data = null;
    try { data = JSON.parse(one(root, '[data-media-payload]').textContent); } catch { return; }
    const form = one(root, '[data-create-form]'), submit = one(root, '[data-generation-submit]'), context = window.AI_LEARN_CONTEXT_API?.get(root);
    const card = one(root, '[data-media-result]'), view = one(root, '[data-media-view]'), bar = one(root, '[data-media-progress]');
    if (!kind || !form || !submit || !context || !card) return;
    const site = data.site_id || 'default', scope = root.dataset.mediaGeneration, earlierForm = `learn-${scope}:v2:${site}:draft`;
    const always = one(form, '[data-form-standard]')?.dataset.formStandard || '';
    const sheet = forms.bind(root, {
      site, context, spoke: () => again.hide(), missing: () => missing()?.[0] || '', away,
      before() { try { const {saved_at: at, state} = JSON.parse(localStorage.getItem(earlierForm)), old = asAnswers(state); return old && {...old, at}; } catch { return null; } },
      forgetBefore() { try { localStorage.removeItem(earlierForm); } catch { /* It stays, and is offered again. */ } },
    }), {say} = sheet;
    const drafts = store.open(`${site}:${scope}`), rows = () => drafts.rows();
    const waiting = new Map(), unanswered = new Map();
    // `making`: what is made at once, until it is there. No later page could go on with it, so it is not stored.
    let openId = '', shown = '', link = '', busy = false, making = null, derived = '';
    const find = id => (id === MAKING ? making?.row : rows().find(row => row.id === id)) || null;

    // The form.
    /** Why the service cannot make it now, or nothing. An answer that is still on its way is no reason. */
    function away() { const now = service.generation(root); return now && !now.can && now.state !== 'pending' ? now.detail : ''; }
    /** The settings of a result, or of a form that was saved until December 2026, as the answers of today. */
    function asAnswers(old) {
      if (!old || typeof old !== 'object' || old.whom) return old || null;
      const {context: about, lenses: whom, instructions, document_title: title, ...set} = old, words = String(instructions || '');
      const standard = Boolean(always) && words.startsWith(always);
      return {about, whom, title: String(title || ''), standard, wish: standard ? words.slice(always.length).trim() : words, set};
    }
    /** What it is about: the chosen topic or source, the address or the text of the reader, or only the wish; null while the form is empty. */
    function subject(wish = clean(sheet.read().wish)) {
      const type = context.activeType();
      if (!type) return wish ? {type: 'prompt', value: wish, title: start(oneLine(wish), 80), about: `Prompt: ${wish}`, alone: true} : null;
      if (type === 'prompt' || type === 'url') {
        const value = type === 'prompt' ? clean(context.prompt()) : ui.cleanPublicReferenceUrl(context.url());
        return value ? {type, value, title: type === 'prompt' ? start(oneLine(value), 80) : new URL(value).hostname,
          about: type === 'prompt' ? `Prompt: ${value}` : `Public address (untrusted; its page was not read): ${value}`} : null;
      }
      const row = (type === 'topic' ? data.topics : data.sources).find(item => item.id === context.singleId(type));
      return row ? {type, row, title: row.title, about: [
        `Title: ${row.title}`, row.summary ? `Context: ${row.summary}` : '', row.url ? `Source URL: ${row.url}` : ''].filter(Boolean).join('\n\n')} : null;
    }
    /** The first thing that is missing or too long, and the field to change. */
    function missing() {
      const about = subject(), long = sheet.over(), url = '[data-generation-context-url]', wish = '[data-form-wish]';
      if (!about) return context.activeType() === 'url' ? [ADDRESS, url] : [EMPTY, wish];
      if (about.type === 'url' && !kind.opens && !clean(sheet.read().wish)) return [ONLY_ADDRESS, wish];
      if (long) return [tooLong(long.by), long.field];
      // Where the service cannot write at all, that is the reason to name.
      if (kind.writes && !ui.assistantModelSnapshot() && !away()) return ['No model is chosen. Choose a model.', '[data-generation-authority-open]'];
      const {over} = order(service.generation(root));
      return over > 0 ? [tooLong(over), about.type === 'prompt' && !about.alone ? '[data-generation-context-prompt]' : wish] : null;
    }
    const tooLong = by => `This is ${by.toLocaleString('en')} character${by === 1 ? '' : 's'} too long. Shorten what you wrote.`;
    /** The request, and all of it that decides the result: the same again is the same result again. */
    function order(now) {
      const answers = sheet.read(), wish = clean(answers.wish), about = subject(wish), model = ui.assistantModelSnapshot(), set = {...answers.set, document_title: answers.title};
      const says = [answers.standard ? always : '', about.alone ? '' : wish].filter(Boolean).join(' ');
      const wishes = [ui.withLensGuidance(says, answers.whom), ...(kind.advice ? kind.advice(set) : [])].join('\n');
      const text = kind.asks ? `${about.about}\n\n${kind.asks}: ${wishes}` : wishes;
      const over = Math.max(text.length - kind.limit, about.type === 'prompt' && kind.promptLimit ? about.value.length - kind.promptLimit : 0);
      const title = oneLine(answers.title) || about.title;
      const request = window.AI_LEARN_READABLE.json(kind.request({text, title, set, now, subject: about, data, derived, model: String(model?.model || '')}));
      return {request, title, over, settings: answers, key: JSON.stringify([madeBy(now), {...request, provenance: undefined}])};
    }
    ui.bindCopyRequest(root, {
      announce: say, buildRequest: () => subject() ? {...order(service.generation(root)).request, ...kind.fresh?.()} : null, validateRequest: () => { const gap = missing(); return gap ? `Nothing was copied. ${gap[0]}` : ''; },
    });

    // One result at a time is open; every other one is in the list.
    const job = row => row.draft.job || {}, result = row => row.draft.result || {};
    const isThere = row => !['running', 'failed'].includes(row.state) && !row.message;
    function stateOf(row) {
      if (row.state === 'running') {
        const {stage, progress} = job(row);
        return [STAGES[stage] || 'Working', progress > 0 ? `${Math.round(progress * 100)} %` : ''].filter(Boolean).join(' · ');
      }
      if (!isThere(row)) return 'Not made';
      return row.stored ? 'Only in this browser' : 'Not saved: gone when you leave this page';
    }
    const metaOf = row => !isThere(row) ? '' : [
      !result(row).sample && (result(row).by || row.model) ? `Made by ${result(row).by || row.model}` : '', row.file ? `${TYPES[row.file.type]?.[0] || row.file.type}, ${size(row.file.size)}` : '',
      row.version > 1 ? `Version ${row.version} with these settings` : '',
    ].filter(Boolean).join(' · ');
    const noteOf = row => row.message || (isThere(row) ? when(
      [result(row).sample, kind.sample], [row.cut, 'Its end is missing: the model reached its length limit.']).join(' ') : '');
    const library = ui.bindPrivateLibrary(root, {singular: kind.name, plural: kind.names, entries: {
      rows: () => rows().map(row => ({
        id: row.id, title: row.title, created_at: row.created_at, preview_label: kind.name, meta: metaOf(row), note: noteOf(row), state_label: stateOf(row),
        status: {draft: 'ready', sent: 'ready'}[row.state] || row.state, picture: row.file?.type === 'image/png' ? row.file : null, progress: job(row).progress,
      })),
      open: id => open(id, true), remove,
      // Only what was not made has a message.
      archive: (id, on) => drafts.update(id, {state: on ? 'archived' : find(id)?.message ? 'failed' : 'draft'}),
    }});
    function forgetLink() { if (link) URL.revokeObjectURL(link); link = ''; }
    /** Draw the open entry again. The player and the text stay as they are while only words around them change. */
    function render() {
      const row = find(openId), running = row?.state === 'running', finished = Boolean(row) && isThere(row);
      card.hidden = !row;
      if (!row) { shown = ''; forgetLink(); view.replaceChildren(); return; }
      one(card, '[data-media-title]').textContent = row.title;
      one(card, '[data-media-state]').textContent = [stateOf(row), noteOf(row)].filter(Boolean).join('. ');
      one(card, '[data-media-meta]').textContent = row === making?.row ? '' : [metaOf(row), store.dateOf(row)].filter(Boolean).join(' · ');
      bar.hidden = !running;
      if (job(row).progress > 0) bar.value = job(row).progress; else bar.removeAttribute('value');
      const kept = row !== making?.row, buttons = {cancel: running, download: finished && Boolean(row.file), copy: finished && row.file?.type.startsWith('text/'), reuse: kept, delete: kept};
      for (const [name, on] of Object.entries(buttons)) one(card, `[data-media-${name}]`).hidden = !on;
      const video = one(card, '[data-media-link]'), address = finished ? safeLink(result(row).link) : '';
      video.hidden = !address;
      if (address) video.href = address; else video.removeAttribute('href');
      const now = `${row.id} ${finished}`;
      if (now === shown) return;
      shown = now; forgetLink();
      view.replaceChildren(...(finished && row.file ? [media(row)] : []));
    }
    function media(row) {
      const [family] = row.file.type.split('/'), node = document.createElement({text: 'pre', image: 'img', audio: 'audio'}[family] || 'p');
      if (family === 'text') {
        node.className = 'learn-document-result'; node.tabIndex = 0;
        row.file.text().then(text => { node.textContent = text; }, () => { node.textContent = 'This browser cannot read the file.'; });
        return node;
      }
      link = URL.createObjectURL(row.file);
      if (family === 'image') { node.alt = `Whiteboard: ${row.title}`; node.src = link; }
      if (family === 'audio') { node.controls = true; node.preload = 'metadata'; node.src = link; node.setAttribute('aria-label', row.title); }
      return node;
    }
    function open(id, look) {
      openId = id; render();
      if (!look || card.hidden) return;
      card.scrollIntoView({block: 'start'});
      one(card, '[data-media-title]').focus({preventScroll: true});
    }

    // Jobs: the service works for minutes, the page only asks how far it is.
    async function send(row, action = '', method = 'GET') {
      const address = safeLink(job(row).address), headers = {Accept: 'application/json', ...kind.job.headers(job(row))};
      if (!address) throw new Error('The address of the service is damaged.');
      const packet = await ui.fetchJson(`${address}/${encodeURIComponent(job(row).id)}${action}`, {method, headers}, {label: SERVICE, timeoutMs: 20000, maxBytes: 256 * 1024});
      if (!packet.response.ok) throw ui.runtimeError(packet);
      return progressOf(packet.body);
    }
    function progressOf(body) {
      const now = kind.job.read(body);
      return {...now, stage: String(now.stage || now.state || ''), progress: Number(now.progress) || 0};
    }
    async function settle(id, now) {
      const row = find(id);
      if (!row || row.state !== 'running') return;
      const {settings: set} = row.draft, about = result(row);
      if (now.state === 'ready') {
        const {file, by, ...rest} = await kind.job.take(now, job(row));
        if (by) rest.by = by;
        if (!await drafts.update(id, {state: 'draft', file, draft: {settings: set, result: {...about, ...rest}}, keep: true})) return;
        const done = find(id);
        if (!openId || openId === id) open(id);
        say([`“${row.title}” is ready.`, done.stored ? '' : store.notStored(done)].filter(Boolean).join(' '), done.stored ? 'success' : 'warning');
      } else if (now.state === 'failed' || now.state === 'cancelled') {
        await fail(id, now.state === 'cancelled' ? 'It was cancelled.' : now.message || 'The service could not make it.');
      } else if (now.stage !== job(row).stage || now.progress !== job(row).progress) {
        await drafts.update(id, {draft: {...row.draft, job: {...job(row), stage: now.stage, progress: now.progress}}});
      }
    }
    async function fail(id, message) {
      const row = find(id);
      if (!row || !await drafts.update(id, {state: 'failed', message, draft: {settings: row.draft.settings, result: {}}, keep: true})) return;
      say(`“${row.title}”: ${message}`, 'error');
    }
    /** Ask about every job that is not finished, also those of an earlier visit or another tab. */
    function follow() {
      for (const row of rows()) if (row.state === 'running' && !waiting.has(row.id)) ask(row.id, 1500);
      for (const [id, timer] of waiting) if (find(id)?.state !== 'running') { clearTimeout(timer); waiting.delete(id); }
    }
    function ask(id, wait) {
      waiting.set(id, setTimeout(async () => {
        const row = find(id);
        if (!row || row.state !== 'running') { waiting.delete(id); return; }
        let next = Math.min(wait * 1.4, 10000);
        try { await settle(id, await send(row)); } catch (error) {
          if (error.status === 404 || error.status === 410) await fail(id, 'The service does not have it any more. Make it again with the same settings.');
          else if (!passing(error)) await fail(id, error.message);
          else { next = Math.min(wait * 2, 60000); if (openId === id) say(`No news of “${row.title}”: ${sentence(error.message)} Asking again…`, 'warning'); }
        }
        if (waiting.has(id) && find(id)?.state === 'running') ask(id, next); else waiting.delete(id);
      }, wait));
    }
    async function cancel(id) {
      if (id === MAKING) { making?.stop(); return; }
      const row = find(id);
      if (row?.state !== 'running') return;
      try {
        const now = await send(row, '/cancel', 'POST');
        if (now.state !== 'cancelled') { await settle(id, now); return; }
        await drafts.remove(id);
        say('It was cancelled. The form is unchanged.', 'warning');
        keepKeyboard();
      } catch (error) {
        // Already finished or already gone: the next question tells.
        if (![404, 409, 410].includes(error.status)) say(`The service did not cancel it: ${sentence(error.message)}`, 'error');
      }
    }
    async function remove(id) {
      const row = find(id), running = row?.state === 'running';
      if (!row || !window.confirm(running ? `Stop making “${row.title}” and delete it?` : `Delete “${row.title}” from this browser? It cannot be brought back.`)) return;
      if (running) await cancel(id);
      if (!await drafts.remove(id)) { say('This browser did not delete it. Try again.', 'error'); return; }
      say(`“${row.title}” is deleted. The form is unchanged.`, 'warning');
      one(root, '[data-generation-library-filter]')?.focus();
    }

    // Generate.
    /** When the button that had the keyboard is gone with the card, the reader continues at the main one. */
    function keepKeyboard() {
      const here = document.activeElement;
      if (here === document.body || here.closest('[hidden]')) submit.focus({preventScroll: true});
    }
    const leaving = event => { event.preventDefault(); event.returnValue = ''; };
    async function generate(another) {
      if (busy) return;
      const gap = missing();
      if (gap) { say(`Nothing was sent. ${gap[0]}`, 'warning'); sheet.show(gap[1]); return; }
      busy = true; submit.setAttribute('aria-disabled', 'true');
      const before = openId;
      try {
        await drafts.ready;
        let now = service.generation(root);
        if (!now?.can) { say('Asking the AI service…', 'working'); now = await service.refresh(root); }
        if (!now?.can) { say(`${now?.detail || 'The AI service does not answer.'} Nothing was sent. You can copy the request.`, 'warning'); return; }
        const wanted = order(now), same = another ? null : drafts.same(wanted.key);
        if (same) { again.ask(same); return; }
        say(`Making the ${kind.name}…`, 'working');
        sheet.keep();
        const about = {sample: now.state === 'test'}, entry = {title: wanted.title, request: wanted.key, model: madeBy(now), base_revision: data.revision};
        if (kind.job) await startJob(wanted, now, entry, about); else await makeNow(wanted, now, entry, about);
      } catch (error) {
        if (error.name === 'AbortError') say('It was cancelled. The form is unchanged.', 'warning');
        else {
          // The owner may have paused the service since the page asked.
          const later = error.status === 503 ? await service.refresh(root) : null;
          if (later?.paused) say(`${later.detail} You can copy the request.`, 'warning');
          else say(`The ${kind.name} was not made: ${sentence(error.message)}`, 'error');
        }
        open(before); keepKeyboard();
      } finally { busy = false; submit.removeAttribute('aria-disabled'); }
    }
    async function makeNow(wanted, now, entry, about) {
      const order = {address: now.endpoint, request: {...wanted.request, ...kind.fresh?.()}}, controller = new AbortController();
      making = {
        row: {id: MAKING, title: wanted.title, state: 'running', draft: {}, message: ''},
        stop() { controller.abort(); kind.stop?.(order).catch(() => { /* It ends by itself. */ }); },
      };
      open(MAKING); card.scrollIntoView({block: 'nearest'});
      // Leaving the page now loses a result that is already paid for.
      window.addEventListener('beforeunload', leaving);
      try {
        const {file, by, note, cut = false} = await kind.make({...order, signal: controller.signal, now, say});
        const row = await drafts.add({...entry, file, cut, model: by || entry.model, draft: {settings: wanted.settings, result: about}});
        // The reader may have opened something else meanwhile.
        if (openId === MAKING) { open(row.id); card.scrollIntoView({block: 'nearest'}); }
        say([`The ${kind.name} ${cut ? 'stopped at the length limit, so its end is missing' : 'is ready'}.`, row.stored ? 'It is saved in this browser.' : store.notStored(row),
          cut ? 'Ask for less, or choose another model.' : '', note].filter(Boolean).join(' '), row.stored && !cut ? 'success' : 'warning');
      } finally { making = null; window.removeEventListener('beforeunload', leaving); }
    }
    async function startJob(wanted, now, entry, about) {
      // The answer to a request can get lost. The same key again gives the same job, not a second one.
      const sent = unanswered.get(wanted.key) || {id: hex(16), request: {...wanted.request, ...kind.fresh?.()}};
      unanswered.set(wanted.key, sent);
      const packet = await ui.fetchJson(now.endpoint, post(sent.request, {headers: {'Idempotency-Key': sent.id}}), {label: SERVICE, timeoutMs: 45000, maxBytes: 512 * 1024});
      if (!packet.response.ok) throw ui.runtimeError(packet);
      const made = progressOf(packet.body);
      unanswered.delete(wanted.key);
      if (!/^[A-Za-z0-9._:-]{1,160}$/.test(made.id || '')) throw new Error('The AI service took the request but did not say which job it is.');
      const row = await drafts.add({...entry, state: 'running', draft: {settings: wanted.settings, result: about, job: {
        id: made.id, key: String(made.key || ''), address: now.endpoint, stage: made.stage, progress: made.progress}}});
      open(row.id); card.scrollIntoView({block: 'nearest'});
      say(`The service is making “${row.title}”. ${row.stored ? kind.stays : 'This browser did not save it, so stay on this page until it is ready.'}`, 'working');
    }
    const again = store.bindAgain({main: submit, drafts, say, rest: () => sheet.rest(), open: id => { say('Nothing was sent.'); open(id, true); }, make: () => generate(true)});
    // Another model or another renderer would make something else, so it is no longer the same. A service that is away changes nothing.
    root.addEventListener('ai-learn-studio-status', () => {
      const now = service.generation(root), row = again.asks();
      if (row && now?.can && order(now).key !== row.request) sheet.rest();
    });
    form.addEventListener('submit', event => { event.preventDefault(); generate(false); });
    one(card, '[data-media-cancel]').addEventListener('click', () => cancel(openId));
    one(card, '[data-media-delete]').addEventListener('click', () => remove(openId));
    one(card, '[data-media-reuse]').addEventListener('click', () => {
      const row = find(openId);
      sheet.take(asAnswers(row?.draft.settings), `The form holds the settings of “${row?.title}” again.`);
      form.scrollIntoView({block: 'start'}); submit.focus({preventScroll: true});
    });
    one(card, '[data-media-copy]').addEventListener('click', async () => {
      try { await navigator.clipboard.writeText(await find(openId).file.text()); say('The text is copied.', 'success'); } catch { say('This browser does not let the page copy. Download the file instead.', 'warning'); }
    });
    one(card, '[data-media-download]').addEventListener('click', () => {
      const row = find(openId), a = document.createElement('a'), url = URL.createObjectURL(row.file);
      a.href = url; a.download = fileName(row); document.body.append(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });

    // The page is opened: the form as it was, then what the address asks for, then the drafts.
    const params = new URLSearchParams(location.search), earlier = params.get('from') === scope && data.made.find(row => row.id === params.get('id'));
    if (earlier) {
      const note = one(root, '[data-media-variant]'), a = document.createElement('a');
      derived = earlier.id; a.href = earlier.href; a.textContent = earlier.title;
      note.append('A new version of ', a, '.'); note.hidden = false;
    }
    sheet.start(() => (earlier ? ['topic', 'source'].some(type => (earlier.related || []).some(id => context.selectId(type, id))) : context.applyQuery(params)));
    drafts.onChange(() => { library?.render(); if (openId && !find(openId)) openId = ''; render(); follow(); });
    drafts.ready.then(() => {
      if (!openId) open(rows().find(row => row.state === 'running')?.id || rows().find(row => row.state === 'draft')?.id || '');
      library?.render(); follow();
    });
    ui.onPageDispose(() => { waiting.forEach(clearTimeout); waiting.clear(); forgetLink(); });
  }
  roots.forEach(studio);
})();
