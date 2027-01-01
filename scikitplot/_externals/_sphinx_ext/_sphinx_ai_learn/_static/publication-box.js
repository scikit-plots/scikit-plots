/* What is published with a draft, and the only two ways out of the browser: a pull
 * request, or a file. Both carry the same request, so a site without a service, on an
 * intranet or offline gets the same result (`tools/learn_content.py apply` of the
 * template, or `python -m ..._publication_request_cli`).
 *
 * The box shows the draft as it leaves the browser (`sent`), so nothing goes along that
 * is not in it. `_recipe.py` keeps the same facts beside the published text, and the
 * page shows them under "How this was made" with the same words.
 */
(() => {
  'use strict';
  // What the workflow and the offline tool accept. A service may accept less, and says so.
  const MOST_BYTES = 60000;
  const one = (root, selector) => root?.querySelector?.(selector) || null;
  const list = value => (Array.isArray(value) ? value.map(String) : []);
  const plain = value => value.replaceAll('-', ' ');
  const listed = words => [words.slice(0, -1).join(', '), ...words.slice(-1)].filter(Boolean).join(' and ');
  const bytes = text => new TextEncoder().encode(text).length;
  /** Where a draft says how it was made: its provenance, or the draft itself (the overview of a page). */
  const noted = draft => (draft.provenance && typeof draft.provenance === 'object' ? draft.provenance : draft);

  // How much detail a text has, in the words of the forms: DEPTH of _form.py.
  const DETAIL = {concise: 'little detail', balanced: 'some detail', deep: 'much detail'};
  /** For whom a text was written: `written_for` of _recipe.py. */
  function writtenFor({audiences, purposes, depth}) {
    const readers = list(audiences).map(name => (name === 'general' ? 'general readers' : `${plain(name)}s`)), aims = list(purposes).map(plain);
    const who = [listed(readers), aims.length ? `to ${listed(aims)}` : ''].filter(Boolean).join(', ');
    return [who.charAt(0).toUpperCase() + who.slice(1), Object.hasOwn(DETAIL, depth) ? DETAIL[depth] : depth].filter(Boolean).join(' · ');
  }
  /** Who wrote a draft, or a part of one, and for whom: the line below its text. */
  function byline({model, authorship, profile}, changed = '') {
    const whom = writtenFor(profile || {}), words = whom.charAt(0).toLowerCase() + whom.slice(1);
    return [`Written by ${model || 'a model'}`, authorship === 'ai-assisted' ? changed : '', words && list(profile.audiences).length ? `for ${words}` : words].filter(Boolean).join(' · ');
  }
  /** The advanced settings of a new record, except the usual strategy: `_drafting` of _recipe.py. */
  const drafting = ({strategy = 'balanced', surface_evidence_gaps: gaps, include_review_questions: asks} = {}) =>
    [strategy === 'balanced' ? '' : strategy, gaps === true ? 'evidence-gaps' : '', asks === true ? 'review-questions' : ''].filter(Boolean);
  /** What the author wrote for the model. */
  const instructionOf = draft => String(draft.instructions ?? draft.guidance ?? draft.provenance?.instructions ?? '').trim();
  /** The name of a model. On a computer of one's own it is often a path, and only its end is a name. */
  const modelName = name => (/^(?:~|\.{0,2}[\\/]|[a-z]:[\\/]|file:)|\\/i.test(name) ? name.split(/[\\/]/).filter(Boolean).pop() || name : name);

  /** The parts of a new entry that were written alone. Each names its own writer. */
  const others = draft => (Array.isArray(draft.sections) ? draft.sections.filter(row => row?.provenance) : []);
  /** The rows of the box: a name and its values. */
  function rowsOf(draft, titles) {
    const facts = noted(draft), profile = facts.profile || facts;
    return [
      ['Model', [[facts.model, String(facts.generated_at || '').slice(0, 10)].filter(Boolean).join(', ') + (facts.edited_at ? ', edited by you' : '')]],
      ['Made from', [...list(facts.context_ids).map(id => titles.get(id) || id), ...(facts.own_notes === true ? ['your own notes, which are not published'] : [])]],
      ['Other parts', others(draft).map(({title, provenance: made}) => `${title} (${[made.model, made.edited_at ? 'edited by you' : ''].filter(Boolean).join(', ')})`)],
      ['Written for', [writtenFor({...profile, depth: profile.depth || facts.depth})]],
      ['Skills and roles', [[profile.skills, profile.roles, drafting(facts.advanced)].map(names => listed(list(names).map(plain))).filter(Boolean).join(' · ')]],
    ].filter(([, values]) => values.some(Boolean));
  }
  /** A name for the file that every system can store: the first words that have Latin letters. */
  function fileName(...words) {
    const slug = value => String(value).toLowerCase().replaceAll('ı', 'i').normalize('NFKD').replace(/\p{M}/gu, '').replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 60);
    return `${words.map(choices => [choices].flat().map(slug).find(Boolean)).filter(Boolean).join('-') || 'learn-draft'}.json`;
  }

  /* Keys and tokens: the rules of _credentials.py, letter by letter (test__credentials.py
   * compares them). The service and the workflow check again; a file would first be in
   * somebody else's hands. */
  const KEYS = [
    ['an AWS access key', String.raw`\b(?:AKIA|ASIA)[0-9A-Z]{16}\b`],
    ['an OpenAI key', String.raw`\bsk-(?:(?:proj|svcacct|admin|or-v1)-[A-Za-z0-9_\-]{20,}|[A-Za-z0-9]{20,}\b)`],
    ['an Anthropic key', String.raw`\bsk-ant-[A-Za-z0-9\-_]{20,}\b`],
    ['a GitHub token', String.raw`\b(?:gh[pousr]_[A-Za-z0-9][A-Za-z0-9_.\-]{19,}|github_pat_[A-Za-z0-9_]{20,})`],
    ['a GitLab token', String.raw`\bgl(?:pat|dt|rt|ptt|cbt|soat|oas|ft|imt|agent)-[A-Za-z0-9_\-.]{20,}`],
    ['a Hugging Face token', String.raw`\bhf_[A-Za-z0-9]{20,}\b`],
    ['a Slack token', String.raw`\b(?:xox[a-z]-[A-Za-z0-9\-]{10,}|xapp-[A-Za-z0-9\-]{10,})`],
    ['a Google API key', String.raw`\bAIza[0-9A-Za-z\-_]{35}\b`],
    ['a Google client secret', String.raw`\bGOCSPX-[A-Za-z0-9_\-]{20,}`],
    ['a Stripe key', String.raw`\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b`],
    ['an npm token', String.raw`\bnpm_[A-Za-z0-9]{36}\b`],
    ['a PyPI token', String.raw`\bpypi-AgE[A-Za-z0-9_\-]{40,}`],
    ['a signed login token (JWT)', String.raw`\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b`],
    ['a private key', String.raw`-----BEGIN (?:[A-Z0-9 ]{1,40} )?PRIVATE KEY(?: BLOCK)?-----(?:(?:(?!-----BEGIN)[\s\S]){0,16384}?-----END (?:[A-Z0-9 ]{1,40} )?PRIVATE KEY(?: BLOCK)?-----|(?:(?:\\[rn]|\s)*[A-Za-z0-9+/=]{16,})*)`],
  ];
  const isReal = (label, text) => (label === 'a private key' ? /[A-Za-z0-9+/=]{40}/.test(text) : !(label === 'an AWS access key' && text.endsWith('EXAMPLE')));
  /** What a request looks like that holds a key, in words, or ''. */
  function keyIn(value) {
    if (value && typeof value === 'object') {
      for (const inner of Object.entries(value).flat()) { const found = keyIn(inner); if (found) return found; }
      return '';
    }
    if (typeof value !== 'string') return '';
    // Markdown writes `ghp\_abc` for `ghp_abc`; the published page shows the token.
    for (const text of new Set([value, value.replace(/\\(?=[!-/:-@[-`{-~])/g, '')])) {
      for (const [label, rule] of KEYS) if ((text.match(new RegExp(rule, 'g')) || []).some(hit => isReal(label, hit))) return label;
    }
    return '';
  }

  let boxes = 0;
  /**
   * Bind the box of one studio (publication-box.html).
   *
   * records: the rows (id, title) that a draft can name.
   * request(draft, contributor): the publication request for a draft that may leave the browser.
   * refusal(): why the draft cannot go out as it is, or ''.
   * name(draft): words for the name of the file; of a list the first that has Latin letters.
   * wasSent(): whether this draft was sent before.
   * ask: whether the box itself asks where this site publishes. A studio with a status line knows it already.
   */
  function bind(root, {records, request, refusal = () => '', name, wasSent = () => false, ask = false}) {
    const box = one(root, '[data-publication-box]'), rows = one(box, '[data-publication-recipe]'), target = one(box, '[data-publication-target]'), send = one(box, '[data-publication-send]'), save = one(box, '[data-publication-save]');
    const choice = one(box, '[data-publication-instruction]'), tick = one(choice, 'input'), quote = one(choice, '[data-publication-instruction-text]'), late = one(choice, '[data-publication-instruction-late]'), changedWish = one(choice, '[data-publication-instruction-edited]');
    const status = one(box, '[role=status]');
    const titles = new Map(records.filter(row => row?.id).map(row => [row.id, String(row.title || row.id)]));
    let agreed = '', current = null, info = null, asked = false, changed = () => {};
    if (quote && tick) tick.setAttribute('aria-describedby', quote.id = `learn-publication-wish-${boxes += 1}`);

    /** Say where a draft goes from this site. Without a way to publish, or an answer, the file is the way. */
    function place(next) {
      info = next || null;
      if (!target) return;
      const file = Boolean(info) && !info.waiting && info.canPublish !== true;
      target.textContent = info ? [info.detail, file ? 'Save the file: the owner of the site can check and add it.' : ''].filter(Boolean).join(' ') : '';
      save?.classList.toggle('learn-primary', file);
      send?.classList.toggle('learn-primary', !file);
      const here = Boolean(send) && document.activeElement === send;
      changed();
      // The way that is closed now had the keyboard: it goes to the one that is open.
      if (here && blocked()) save?.focus({preventScroll: true});
    }
    const blocked = () => info?.canPublish === false;
    /** Answer at once where the reader pressed. On a phone that line can stand below the window. */
    const tell = text => { if (status) { status.textContent = text; status.scrollIntoView?.({block: 'nearest'}); } };

    function show(draft, id = '') {
      current = draft;
      // A site can have its own template, without the box.
      if (!box) return;
      box.hidden = !draft;
      if (!draft) return;
      const instruction = instructionOf(draft), words = JSON.stringify([id, instruction]);
      // A yes is for one instruction of one draft.
      if (words !== agreed) tick.checked = false;
      agreed = words;
      quote.textContent = instruction;
      choice.hidden = !instruction;
      if (late) late.hidden = !wasSent();
      if (changedWish) changedWish.hidden = noted(draft).instruction_edited !== true;
      rows.replaceChildren(...rowsOf(sent(draft), titles).flatMap(([title, values]) => {
        const term = document.createElement('dt'), told = document.createElement('dd');
        term.textContent = title;
        values.forEach((value, number) => {
          // Each in its own direction: a title can be in any language.
          const part = document.createElement('bdi');
          part.textContent = value;
          told.append(...(number ? [' · ', part] : [part]));
        });
        return [term, told];
      }));
      if (ask && !asked && !box.closest('[hidden]')) askAgain();
    }
    /** Ask the service where this site publishes, also after it refused something. */
    function askAgain() {
      const service = window.AI_LEARN_STUDIO_STATUS;
      if (!ask || !service) return;
      asked = true;
      if (!info) place(service.describePublication('pending'));
      service.askPublication().then(place);
    }
    /** The draft as it leaves the browser. The instruction stays, unless its author said otherwise. */
    function sent(draft) {
      // `local` is what only the page needs (draft-parts.js), such as the notes that the model was given.
      const {instructions, guidance, local, ...rest} = draft;
      // The number of the call belongs to the account that paid. What a model wrote beside its answer is no part of the draft.
      const {instructions: brief, request_id: call, instruction_edited: edited, aside, ...facts} = noted(rest), instruction = instructionOf(draft);
      if (typeof facts.model === 'string') facts.model = modelName(facts.model);
      if (tick?.checked && instruction) Object.assign(facts, {public_instruction: instruction}, edited === true ? {instruction_edited: true} : {});
      if (!rest.provenance) return facts;
      const whole = {...rest, provenance: facts};
      if (others(rest).length) whole.sections = rest.sections.map(row => (row?.provenance ? {...row, provenance: cleaned(row.provenance)} : row));
      return whole;
    }
    /** What a part may say about itself: not what its author told the model, and not what the model wrote beside its answer. */
    function cleaned({instructions, request_id, instruction_edited, aside, ...facts}) {
      if (typeof facts.model === 'string') facts.model = modelName(facts.model);
      return facts;
    }
    /** How many bytes the shown draft needs, and how many there are. */
    function room() {
      const most = Math.min(MOST_BYTES, info?.maxBytes || MOST_BYTES);
      if (!current) return {size: 0, most};
      try { return {size: bytes(JSON.stringify(request(sent(current), {display_name: 'Anonymous'}))), most}; } catch { return {size: 0, most}; }
    }
    /** The request for the draft that is shown, or `why` it cannot go out: as a pull request, or as a file. */
    function ready(asFile = false) {
      const why = current ? refusal() : 'There is no draft here.';
      if (why) return {why};
      let whole;
      try { whole = window.AI_LEARN_READABLE.json(request(sent(current), window.AI_LEARN_GENERATION_UI?.publicationContributor?.(root) || {display_name: 'Anonymous'})); } catch (error) { return {why: String(error?.message || error)}; }
      // The build that the draft was made from, not the one of the page: the planner compares them.
      const made = noted(current).base_revision;
      if (made) whole.base_revision = made;
      const key = keyIn(whole) || keyIn(window.AI_LEARN_READABLE.bare(whole)), size = bytes(JSON.stringify(whole)), most = Math.min(MOST_BYTES, info?.maxBytes || MOST_BYTES);
      if (key) return {why: `This text looks like it holds ${key}. Remove it first. If it is a real one, replace it where you got it.`};
      if (size > MOST_BYTES) return {why: 'This draft is too large to be published. Shorten it first.'};
      if (size > most && !asFile) return {why: `This draft is too large for the service of this site (${size} of ${most} bytes). Save it as a file.`};
      return {request: whole};
    }
    const question = () => [info?.canPublish ? info.detail : 'Send this reviewed draft to the AI service, which decides where it is published.',
      tick?.checked && !choice.hidden ? 'Your instruction goes along.' : '', 'Your draft stays in this browser. Send it now?'].filter(Boolean).join(' ');

    save?.addEventListener('click', () => {
      const {why, request: whole} = ready(true);
      if (why) { tell(why); return; }
      const spaced = JSON.stringify(whole, null, 1), text = bytes(spaced) > MOST_BYTES ? JSON.stringify(whole) : spaced;
      const link = document.createElement('a'), address = URL.createObjectURL(new Blob([text], {type: 'application/json'}));
      link.href = address;
      link.download = fileName(...name(current));
      link.click();
      setTimeout(() => URL.revokeObjectURL(address), 1000);
      tell(`Saved as ${link.download}. It holds what a pull request would hold.`);
    });
    return {show, sent, room, place, askAgain, blocked, ready, tell, question, tick, onPlace(next) { changed = next; }};
  }

  window.AI_LEARN_PUBLICATION_BOX = {bind, writtenFor, byline, drafting, fileName, modelName, keyIn, KEYS};
})();
