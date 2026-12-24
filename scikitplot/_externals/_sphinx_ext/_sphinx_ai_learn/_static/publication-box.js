/* What is published with a draft, and the only two ways out of the browser: a pull
 * request, or a file. Both carry the same request, so a site without a service, on an
 * intranet or offline gets the same result (`tools/learn_content.py apply` of the
 * template, or `python -m ..._publication_request_cli`).
 *
 * `_recipe.py` keeps the same facts beside the published text, and the page shows them
 * under "How this was made" with the same words.
 */
(() => {
  'use strict';
  // What the service, the workflow and the offline tool accept.
  const MOST_BYTES = 60000;
  const one = (root, selector) => root?.querySelector?.(selector) || null;
  const list = value => (Array.isArray(value) ? value.map(String) : []);
  const plain = value => value.replaceAll('-', ' ');
  const listed = words => [words.slice(0, -1).join(', '), ...words.slice(-1)].filter(Boolean).join(' and ');
  /** Where a draft says how it was made: its provenance, or the draft itself (the overview of a page). */
  const noted = draft => (draft.provenance && typeof draft.provenance === 'object' ? draft.provenance : draft);

  /** For whom a text was written: `written_for` of _recipe.py. */
  function writtenFor({audiences, purposes, depth}) {
    const readers = list(audiences).map(name => (name === 'general' ? 'general readers' : `${plain(name)}s`)), aims = list(purposes).map(plain);
    const who = [listed(readers), aims.length ? `to ${listed(aims)}` : ''].filter(Boolean).join(', ');
    return [who.charAt(0).toUpperCase() + who.slice(1), depth].filter(Boolean).join(' · ');
  }
  /** What the author wrote for the model. */
  const instructionOf = draft => String(draft.instructions ?? draft.guidance ?? draft.provenance?.instructions ?? '').trim();

  function rowsOf(draft, titles) {
    const facts = noted(draft), profile = facts.profile || facts;
    return [
      ['Model', [String(facts.model || '').split('/').pop(), String(facts.generated_at || '').slice(0, 10)].filter(Boolean).join(', ') + (facts.edited_at ? ', edited by you' : '')],
      ['Made from', list(facts.context_ids).map(id => titles.get(id) || id).join(' · ')],
      ['Written for', writtenFor({...profile, depth: profile.depth || facts.depth})],
      ['Skills and roles', [profile.skills, profile.roles].map(names => listed(list(names).map(plain))).filter(Boolean).join(' · ')],
    ].filter(([, value]) => value);
  }
  /** A name for the file that every system can store. */
  const fileName = words => `${String(words).toLowerCase().normalize('NFKD').replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 80) || 'learn-draft'}.json`;

  /**
   * Bind the box of one studio (publication-box.html).
   *
   * records: the rows (id, title) that a draft can name.
   * request(draft, contributor): the publication request for a draft that may leave the browser.
   * refusal(): why the draft cannot go out as it is, or ''.
   * name(draft): words for the name of the file.
   * say(text, state): tells the reader what happened.
   * ask: whether the box itself asks where this site publishes. A studio with a status line knows it already.
   */
  function bind(root, {records, request, refusal = () => '', name, say, ask = false}) {
    const box = one(root, '[data-publication-box]'), rows = one(box, '[data-publication-recipe]'), target = one(box, '[data-publication-target]'), save = one(box, '[data-publication-save]');
    const choice = one(box, '[data-publication-instruction]'), tick = one(choice, 'input'), quote = one(choice, '[data-publication-instruction-text]');
    const titles = new Map(records.filter(row => row?.id).map(row => [row.id, String(row.title || row.id)]));
    let agreed = '', current = null, info = null, asked = false, changed = () => {};

    /** Say where a draft goes from this site. Without a way to publish, the file is the way. */
    function place(next) {
      info = next || null;
      if (!target) return;
      target.textContent = info ? [info.detail, info.canPublish === false ? 'Save the file: the owner of the site can check and add it.' : ''].filter(Boolean).join(' ') : '';
      save?.classList.toggle('learn-primary', blocked());
      changed();
    }
    const blocked = () => info?.canPublish === false;

    function show(draft, id = '') {
      current = draft;
      // A site can have its own template, without the box.
      if (!box) return;
      box.hidden = !draft;
      if (!draft) return;
      rows.replaceChildren(...rowsOf(draft, titles).flatMap(([title, value]) => {
        const term = document.createElement('dt'), told = document.createElement('dd');
        term.textContent = title;
        told.textContent = value;
        return [term, told];
      }));
      const instruction = instructionOf(draft), words = JSON.stringify([id, instruction]);
      // A yes is for one instruction of one draft.
      if (words !== agreed) tick.checked = false;
      agreed = words;
      quote.textContent = instruction;
      choice.hidden = !instruction;
      if (ask && !asked && !box.closest('[hidden]')) askAgain();
    }
    /** Ask the service where this site publishes, also after it refused something. */
    function askAgain() {
      const status = window.AI_LEARN_STUDIO_STATUS;
      if (!ask || !status) return;
      asked = true;
      if (!info) place(status.describePublication('pending'));
      status.askPublication().then(place);
    }
    /** The draft as it leaves the browser. The instruction stays, unless its author said otherwise. */
    function sent(draft) {
      const {instructions, guidance, ...rest} = draft, {instructions: brief, ...facts} = noted(rest), instruction = instructionOf(draft);
      if (tick?.checked && instruction) facts.public_instruction = instruction;
      return rest.provenance ? {...rest, provenance: facts} : facts;
    }
    const requestFor = draft => request(sent(draft), window.AI_LEARN_GENERATION_UI?.publicationContributor?.(root) || {display_name: 'Anonymous'});
    const question = () => `${info?.canPublish ? info.detail : 'Send this reviewed draft to the AI service, which decides where it is published.'} Your draft stays in this browser. Send it now?`;

    save?.addEventListener('click', () => {
      const why = current ? refusal() : 'There is no draft to save.';
      if (why) { say(why, 'warning'); return; }
      const whole = requestFor(current), size = text => new TextEncoder().encode(text).length;
      let text = JSON.stringify(whole, null, 1);
      if (size(text) > MOST_BYTES) text = JSON.stringify(whole);
      if (size(text) > MOST_BYTES) { say('This draft is too large to be published. Shorten it first.', 'warning'); return; }
      const link = document.createElement('a'), address = URL.createObjectURL(new Blob([text], {type: 'application/json'}));
      link.href = address;
      link.download = fileName(name(current));
      link.click();
      setTimeout(() => URL.revokeObjectURL(address), 1000);
      say(`Saved as ${link.download}. It holds what a pull request would hold.`, 'success');
    });
    return {show, sent, place, askAgain, blocked, refusal, question, request: requestFor, onPlace(next) { changed = next; }};
  }

  window.AI_LEARN_PUBLICATION_BOX = {bind, writtenFor};
})();
