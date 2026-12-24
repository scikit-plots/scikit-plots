/* What becomes public with a draft. Its author sees it before anything is sent, and only
 * that is sent.
 *
 * `_recipe.py` keeps the same facts beside the published text, and the page shows them
 * under "How this was made" with the same words.
 */
(() => {
  'use strict';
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

  /**
   * Bind the box of one studio (publication-box.html).
   *
   * records: the rows (id, title) that a draft can name.
   * show(draft, id): shows what becomes public with this draft, or nothing without one.
   * sent(draft): the draft as it leaves this browser. The instruction stays here, unless its author said otherwise.
   */
  function bind(root, records) {
    const box = one(root, '[data-publication-box]'), rows = one(box, '[data-publication-recipe]');
    const choice = one(box, '[data-publication-instruction]'), tick = one(choice, 'input'), quote = one(choice, '[data-publication-instruction-text]');
    const titles = new Map(records.filter(row => row?.id).map(row => [row.id, String(row.title || row.id)]));
    let agreed = '';
    function show(draft, id = '') {
      // A site can have its own template, without the box.
      if (!box) return;
      box.hidden = !draft;
      if (!draft) return;
      rows.replaceChildren(...rowsOf(draft, titles).flatMap(([name, value]) => {
        const term = document.createElement('dt'), told = document.createElement('dd');
        term.textContent = name;
        told.textContent = value;
        return [term, told];
      }));
      const instruction = instructionOf(draft), asked = JSON.stringify([id, instruction]);
      // A yes is for one instruction of one draft.
      if (asked !== agreed) tick.checked = false;
      agreed = asked;
      quote.textContent = instruction;
      choice.hidden = !instruction;
    }
    function sent(draft) {
      const {instructions, guidance, ...rest} = draft, {instructions: brief, ...facts} = noted(rest), instruction = instructionOf(draft);
      if (tick?.checked && instruction) facts.public_instruction = instruction;
      return rest.provenance ? {...rest, provenance: facts} : facts;
    }
    return {show, sent};
  }

  window.AI_LEARN_PUBLICATION_BOX = {bind, writtenFor};
})();
