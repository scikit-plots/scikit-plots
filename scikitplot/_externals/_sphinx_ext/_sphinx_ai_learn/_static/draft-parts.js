/* The other parts of a new entry, below the draft of its overview: written one by one, read, changed, taken out.
 *
 * window.AI_LEARN_DRAFT_PARTS = {
 *   written(draft)   the parts that were written alone; each names its own writer in `provenance`
 *   why(part)        why a part does not go along: 'out', 'cut', 'long', 'empty', or '' when it does
 *   sendable(draft)  the draft as it may leave the browser: with the parts that go along, and without the notes of this page
 *   said(draft)      line and button: the line above the button and the name of the button. look: the words of that line about open notes, or ''
 *   notes(doubts, press)  the boxes above a text that ask its reader to look, one for each doubt; press(doubt) is "It is right"
 *   amend(store, id, change)  change one draft as it is now: change(draft) -> draft. Returns false when it is gone
 *   bind(root, options)  the list of a form. options: specs (the parts that the page of this kind can have), store (draft-store.js),
 *                    revision (the state of the site that this page shows: a part can be written long after its overview),
 *                    shown() -> {id, draft}, mayLeave(), mayEdit(), refusal(), given(draft) -> rows for contextOf(), announce(text, state),
 *                    changed(), closed() -> whether the draft is still there, after an edit that kept other changes away from the page
 *                    -> {show, editing, typed}
 * }
 * A part is a row of `draft.sections` with a `provenance`. What only this page needs to know stands in its `local`, which never leaves
 * the browser: `cut` (its end is missing), `out` (its reader took it out), `overview` (the text that it was written from) and
 * `doubts` (what only its reader can decide) and
 * `earlier` (the texts before this one: the last one, and each that a person has changed). An answer can also hold a part together with
 * its overview. Such a part has no writer of its own, and a new version takes its place. An answer goes into the draft that it was asked for, also when another one is shown.
 */
(() => {
  'use strict';
  const MOST = 50000, FIRST = 6;
  /** What no program can decide about the text of a model. */
  const DOUBTS = {
    code: 'It is not sure where the blocks of code begin and end. Do text and code stand in the right place?',
    notes: 'There is a mark such as </think>, which models set around their notes. Do the words beside it belong to the text?',
    words: 'The first or last words can be a greeting of the model. Do they belong to the text?',
  };
  const text = value => (typeof value === 'string' ? value.trim() : '');
  const isAlone = row => Boolean(row && typeof row === 'object' && row.provenance && typeof row.provenance === 'object');
  const written = draft => (Array.isArray(draft?.sections) ? draft.sections.filter(isAlone) : []);
  const together = draft => (Array.isArray(draft?.sections) ? draft.sections.filter(row => !isAlone(row)) : []);
  const textOf = rows => rows.map(row => text(row?.body)).join('\n\n');
  /** The names of the overview, and the part that each list of a draft becomes: SUMMARY_SECTION in _registry.py, LIST_SECTIONS in _publication.py. */
  const OVERVIEW = {topic: 'summary', source: 'overview', problem: 'statement'};
  const LISTS = {'knowledge-gaps': 'evidence_gaps', 'continue-learning': 'related_questions', 'metadata-review': 'metadata_questions', 'evidence-needed': 'evidence_needed'};
  /** The text of the overview alone, or all that came with it when nothing has its name. */
  function overviewOf(draft) {
    const rows = together(draft), first = rows.filter(row => row?.id === OVERVIEW[draft?.kind]);
    return textOf(first.length ? first : rows);
  }
  /** Whether a row is this part. A model can leave its name out, or write another one: then the title says it. */
  const isSame = (draft, {id, title}) => row => row?.id !== OVERVIEW[draft.kind] && (row?.id === id || (Boolean(text(title)) && text(row?.title).toLowerCase() === text(title).toLowerCase()));
  /** A part that came in one answer with the overview, as if it had been written alone, or null. */
  function included(draft, {id, title}) {
    const rows = together(draft).filter(isSame(draft, {id, title})), list = Array.isArray(draft[LISTS[id]]) ? draft[LISTS[id]] : [];
    // A model can send one part twice, as a section and as a list. Both are its text.
    const body = [textOf(rows), list.map(item => `- ${item}`).join('\n')].filter(Boolean).join('\n\n');
    return body ? {id, title: rows[0]?.title || title, body, provenance: draft.provenance || {}, local: {doubts: doubtsOf(draft)}} : null;
  }
  /** What a reader has to look at in a draft or in a part, in the order of DOUBTS. */
  const doubtsOf = row => Object.keys(DOUBTS).filter(doubt => Array.isArray(row?.local?.doubts) && row.local.doubts.includes(doubt));
  const isMine = row => row?.provenance?.authorship === 'ai-assisted';
  const earlierOf = row => (Array.isArray(row?.local?.earlier) ? row.local.earlier : []);
  const plain = ({body, provenance, local}) => ({body, provenance, cut: local?.cut === true, doubts: local?.doubts || []});
  /** The texts to keep when another one takes the place of `row`: this one, and all that a person has changed, but not `gone`. */
  const kept = (row, gone = '') => (row && text(row.body) ? [plain(row), ...earlierOf(row).filter(old => isMine(old) && old.body !== row.body && old.body !== gone)] : []);
  const nameOf = draft => (draft?.kind === 'problem' ? 'statement' : 'overview');
  function why({body, local = {}}) {
    if (local.out) return 'out';
    if (!text(body)) return 'empty';
    if (local.cut) return 'cut';
    return text(body).length > MOST ? 'long' : '';
  }
  function sendable(draft) {
    if (!draft) return draft;
    const {local, ...rest} = draft;
    if (!Array.isArray(draft.sections)) return rest;
    return {...rest, sections: draft.sections.filter(row => !isAlone(row) || !why(row)).map(row => (isAlone(row) ? {id: row.id, title: row.title, body: text(row.body), provenance: row.provenance} : row))};
  }
  const count = number => `${number} ${number === 1 ? 'part' : 'parts'}`;
  function said(draft) {
    const rows = written(draft).filter(row => why(row) !== 'out'), going = rows.filter(row => !why(row)), stays = rows.filter(why), name = nameOf(draft), notes = [draft, ...going].reduce((sum, row) => sum + doubtsOf(row).length, 0);
    const look = notes ? `${notes === 1 ? '1 note asks' : `${notes} notes ask`} you to look first.` : '';
    return {
      look,
      button: `Send for review: ${going.length ? `${name} and ${count(going.length)}` : `the ${name}`}`,
      line: [going.length ? `The ${name} and ${going.length === 1 ? '1 written part go' : `${going.length} written parts go`} along.` : `You can send the ${name} alone.`, look,
        stays.length ? `${stays.map(row => `“${row.title}”`).join(', ')} ${stays.length === 1 ? 'does' : 'do'} not go along.` : '',
        'What is missing can be written later, on the page itself.'].filter(Boolean).join(' '),
    };
  }

  const make = (tag, props = {}, ...inside) => {
    const node = Object.assign(document.createElement(tag), props);
    node.append(...inside.filter(Boolean));
    return node;
  };

  function notes(doubts, press) {
    return Object.keys(DOUBTS).filter(doubt => doubts.includes(doubt)).map(doubt => {
      const yes = make('button', {type: 'button', textContent: 'It is right'}), said = make('p', {textContent: DOUBTS[doubt]}), box = make('div', {className: 'learn-draft-note'}, said, make('div', {className: 'learn-actions'}, yes));
      box.dataset.doubt = doubt; yes.dataset.act = 'right'; yes.setAttribute('aria-label', `It is right: ${DOUBTS[doubt]}`); yes.addEventListener('click', () => press(doubt));
      return box;
    });
  }
  const without = (row, doubt) => ({...row, local: {...row.local, doubts: doubtsOf(row).filter(other => other !== doubt)}});
  /** Change one draft. Another tab, or another answer, can change it at the same time: then the change is made on what it is now. */
  async function amend(store, id, change) {
    for (let tries = 0; tries < 8; tries += 1) {
      const row = store.rows().find(item => item.id === id);
      if (!row) return false;
      if (await store.update(id, {draft: change(row.draft), was: row.draft, cut: row.cut, keep: true})) return true;
    }
    return false;
  }

  function bind(root, {specs = [], store, revision = '', shown, mayLeave, mayEdit, refusal, given, announce, changed, closed}) {
    const box = root.querySelector('[data-draft-parts]'), list = box?.querySelector('[data-draft-parts-list]'), more = box?.querySelector('[data-draft-parts-more]');
    // A site can have its own template, without the list, and a kind can have no other parts.
    if (!list) return {show() {}, editing: () => false, typed: () => false};
    const running = new Map(), failed = new Map(), open = new Set(), lines = new Map(), key = (draft, part) => `${draft} ${part}`;
    let edit = null, all = false, last = '';
    const rowOf = id => store.rows().find(row => row.id === id);
    const typed = () => Boolean(edit) && edit.field.value !== edit.field.defaultValue;

    const change = (id, how) => amend(store, id, how);
    /** The draft with another part, at the place that it has on its page. What came with the overview under the same name goes: a page has each part once. */
    function put(draft, id, change) {
      const place = new Map(specs.map((spec, at) => [spec.id, at])), rows = written(draft), at = rows.findIndex(row => row.id === id);
      const spec = specs.find(item => item.id === id) || {id};
      if (at < 0) rows.push(change(included(draft, spec))); else rows[at] = change(rows[at]);
      const order = row => place.get(row.id) ?? specs.length;
      return {...draft, ...(LISTS[id] in draft ? {[LISTS[id]]: []} : {}), sections: [...together(draft).filter(row => !isSame(draft, spec)(row)), ...rows.sort((a, b) => order(a) - order(b))]};
    }
    const setLocal = (id, part, local) => change(id, draft => put(draft, part, row => ({...row, local: {...row.local, ...local}})));

    async function write(spec) {
      const {id, draft} = shown(), mark = key(id, spec.id);
      if (running.has(mark)) return;
      failed.delete(mark);
      const no = refusal();
      if (no) { failed.set(mark, `Nothing was sent. ${no}`); draw(spec.id); announce(`Nothing was sent. ${no}`, 'warning'); return; }
      const request = window.AI_LEARN_SECTION_REQUEST, runtime = window.AI_LEARN_TEXT_GENERATION_API, facts = draft.provenance || {}, profile = facts.profile || {};
      const overview = overviewOf(draft), name = nameOf(draft), noNotes = facts.own_notes === true && !draft.local?.notes;
      const context = runtime.contextOf([
        {line: `Record kind: ${draft.kind}`}, {line: `Record title: ${draft.title}`}, {line: `Target section: ${spec.title}`}, {line: `Section goal: ${spec.description || ''}`},
        {line: `The ${name} of this page (a draft that no person has reviewed; context only):\n${textOf(together(draft)).slice(0, 9000)}`}, ...given(draft),
      ]);
      const controller = new AbortController();
      running.set(mark, controller); draw(spec.id);
      announce(`“${spec.title}” is being written…`, 'working');
      try {
        const answer = await runtime.run({
          userMessage: request.userMessage(spec, profile, facts.instructions || ''), pageText: context.text, pageDescriptor: `AI Learn ${draft.kind} section draft · ${draft.title} · ${spec.title}`,
          maxTokens: request.maxTokens(profile.depth), signal: controller.signal, onSwitch: (reason, next) => announce(`${reason} Asking ${next}…`, 'working'),
        });
        const {value, aside, doubts} = window.AI_LEARN_ENTRY_DRAFT.body(answer.reply, spec.title);
        if (!value) throw new Error('The answer has no text.');
        const {workflow_id, skill, agent} = spec.generation || {};
        const made = {
          id: spec.id, title: spec.title, body: value,
          provenance: {authorship: 'ai-generated', ...(workflow_id ? {workflow_id} : {}), ...(skill ? {skill} : {}), ...(agent ? {agent} : {}), model: answer.model.model, generated_at: new Date().toISOString(),
            base_revision: String(revision), profile, context_ids: context.ids, context_marks: context.marks, ...(facts.instructions ? {instructions: facts.instructions} : {}), ...(draft.local?.notes ? {own_notes: true} : {}), ...(aside ? {aside} : {})},
        };
        // Who took the part out while it was being written wants it out: the new text waits behind "Undo".
        let isOut = false;
        const there = await change(id, now => put(now, spec.id, row => { isOut = row?.local?.out === true; return {...made, local: {overview, ...(answer.cut ? {cut: true} : {}), ...(isOut ? {out: true} : {}), doubts, earlier: kept(row)}}; }));
        if (!there) throw new Error('Its draft was deleted meanwhile.');
        if (!isOut) open.add(mark);
        const stored = rowOf(id)?.stored === false ? window.AI_LEARN_DRAFTS.notStored(rowOf(id)) : '';
        announce([isOut ? `“${spec.title}” is written, but it does not go along, because you took it out. Undo brings it back.` : answer.cut ? `“${spec.title}” is here, but its end is missing. Complete it with Edit.` : `“${spec.title}” is written. Read it before you send it.`, doubts.length && !isOut ? 'It has a note that asks you to look.' : '', context.cut ? 'The AI did not get all of your notes, because they are too long.' : '', noNotes ? 'The overview was made from your own notes. This browser does not have them, so this part was written without them.' : '', stored, answer.note].filter(Boolean).join(' '), answer.cut || stored || noNotes || doubts.length ? 'warning' : 'success');
      } catch (error) {
        const stopped = error?.name === 'AbortError';
        if (!stopped) failed.set(mark, String(error?.message || error));
        announce(stopped ? `“${spec.title}” was stopped. Nothing else changed.` : `“${spec.title}” was not written. ${error?.message || error}`, stopped || error?.calm ? 'warning' : 'error');
      } finally { running.delete(mark); if (shown().id === id) { draw(spec.id); changed(); } }
    }

    /** What the line below the name of a part says, and whether the reader has to look. */
    function state(spec, row, mark, draft) {
      if (running.has(mark)) return ['Is being written…', false];
      const no = failed.get(mark), wrong = row && why(row);
      if (no && !row) return [no, true];
      if (!row) return [included(draft, spec) ? `Written together with the ${nameOf(draft)}: it stands above` : 'Not written yet', false];
      if (wrong === 'out') return ['Taken out', false];
      if (wrong === 'cut') return ['Its end is missing. It does not go along until you complete it.', true];
      if (wrong === 'long') return [`It is ${(text(row.body).length - MOST).toLocaleString('en')} characters too long. It does not go along until you shorten it.`, true];
      if (wrong) return ['It is empty. It does not go along.', true];
      return [`Written${row.provenance.authorship === 'ai-assisted' ? ', and changed by you' : ''}${doubtsOf(row).length ? '. Look at the note in it' : ''}${no ? `. A new version was not written: ${no}` : ''}`, Boolean(no || doubtsOf(row).length)];
    }
    const isOlder = (row, draft) => typeof row.local?.overview === 'string' && row.local.overview !== overviewOf(draft);

    function inside(spec, row, {id, draft}) {
      const mark = key(id, spec.id), facts = row.provenance, body = make('div', {className: 'learn-prose', dir: 'auto'});
      const act = (label, name, press) => button(label, name, spec, press);
      if (edit?.mark === mark) return edit.form;
      window.AI_LEARN_TEXT.render(body, row.body, {heading: 'h5'});
      const by = window.AI_LEARN_PUBLICATION_BOX.byline(facts, 'changed by you');
      const older = isOlder(row, draft) && make('div', {className: 'learn-draft-note'}, make('p', {textContent: `You changed the ${nameOf(draft)} after this part was written. Does this part still fit?`}),
        make('div', {className: 'learn-actions'}, act('Yes, it still fits', 'fits', async () => { await setLocal(id, spec.id, {overview: overviewOf(shown().draft)}); after(spec.id, 'read'); })));
      const known = specs.some(item => item.id === spec.id);
      return make('div', {className: 'learn-draft-part-text'}, ...notes(doubtsOf(row), async doubt => { await change(id, now => put(now, spec.id, old => without(old, doubt))); announce('The note is gone.'); after(spec.id, 'edit'); }), body, make('p', {className: 'learn-form-hint', textContent: by}), older || null, make('div', {className: 'learn-actions'},
        act('Edit', 'edit', () => startEdit(spec, row, mark)),
        known && !running.has(mark) ? act('Make another version', 'another', () => { if (mayLeave()) write(spec); }) : null,
        act('Copy text', 'copy', async () => { try { await navigator.clipboard.writeText(`## ${row.title}\n\n${text(row.body)}\n`); announce('The text is copied.', 'success'); } catch { announce('Clipboard is unavailable.', 'warning'); } }),
        earlierOf(row).length ? act('Use the earlier text', 'earlier', async () => {
          let others = 0;
          await change(id, now => put(now, spec.id, old => {
            const [back, ...rest] = earlierOf(old);
            others = rest.length;
            return back ? {...old, body: back.body, provenance: back.provenance, local: {...old.local, cut: back.cut === true, doubts: back.doubts || [], earlier: [...rest, plain(old)]}} : old;
          }));
          announce(others ? 'An earlier text is back. The others are kept: press again for the next one.' : 'The earlier text is back. The other one is kept: press again to change them.'); after(spec.id, 'earlier');
        }) : null,
        act('Take out', 'out', async () => { await setLocal(id, spec.id, {out: true}); open.delete(mark); announce(`“${spec.title}” does not go along. Undo brings it back.`); after(spec.id, 'undo'); })));
    }
    /** The list and the button follow a change, and the keyboard goes on where the reader is. */
    function after(part, act) { draw(part); changed(); lines.get(part)?.querySelector(`[data-act="${act}"]`)?.focus(); }

    function startEdit(spec, row, mark) {
      if (!mayEdit()) return;
      const field = make('textarea', {rows: Math.min(18, Math.max(6, 1 + row.body.split('\n').reduce((sum, line) => sum + Math.max(1, Math.ceil(line.length / 80)), 0))), dir: 'auto', defaultValue: row.body, value: row.body});
      const form = make('form', {className: 'learn-edit'}, make('label', {}, spec.title, field), make('div', {className: 'learn-actions'}, make('button', {type: 'submit', textContent: 'Save changes'}), button('Cancel', 'cancel', spec, () => stopEdit(spec.id))));
      const {id} = shown();
      edit = {mark, field, form, part: spec.id, was: row};
      form.addEventListener('submit', async event => {
        event.preventDefault();
        const value = text(field.value.replace(/\r\n?/g, '\n')), {was} = edit;
        if (!value) { announce(`“${spec.title}” is empty. Write it, or take it out.`, 'warning'); return; }
        if (value.length > MOST) { announce(`This is ${(value.length - MOST).toLocaleString('en')} characters too long.`, 'warning'); return; }
        if (value === text(was.body) && !was.local?.cut) { if (stopEdit(spec.id)) announce('Nothing was changed.'); return; }
        // Whoever saves a text without its end says that it is complete. A text that came meanwhile is kept as the earlier one.
        const saved = await change(id, now => put(now, spec.id, row => ({...was, body: value, provenance: {...was.provenance, authorship: 'ai-assisted', edited_at: new Date().toISOString()},
          local: {...was.local, cut: false, out: false, doubts: value === text(was.body) ? doubtsOf(was) : [], earlier: row && row.body !== was.body ? kept(row, was.body) : earlierOf(was)}})));
        if (!saved) { announce('This draft was deleted in another tab. Copy your text before you leave the page.', 'error'); return; }
        if (stopEdit(spec.id)) announce('Your changes are saved in this browser.', 'success');
      });
      draw(spec.id); field.focus();
    }
    /** The edit is over, and what it kept away from the page comes now. Returns whether the draft is still there. */
    function stopEdit(part) { edit = null; if (!closed()) return false; after(part, 'edit'); return true; }

    function button(label, act, spec, press) {
      const node = make('button', {type: 'button', textContent: label});
      node.dataset.act = act; node.setAttribute('aria-label', `${label}: ${spec.title}`); node.addEventListener('click', press);
      return node;
    }
    function row(spec, now) {
      const mark = key(now.id, spec.id), part = written(now.draft).find(item => item.id === spec.id) || null, [line, look] = state(spec, part, mark, now.draft), isIncluded = !part && Boolean(included(now.draft, spec)), isOut = part && why(part) === 'out', isOpen = Boolean(part) && !isOut && open.has(mark);
      const act = running.has(mark) ? button('Stop', 'stop', spec, () => running.get(mark)?.abort())
        : isOut ? button('Undo', 'undo', spec, async () => { await setLocal(now.id, spec.id, {out: false}); announce(`“${spec.title}” is back.`); after(spec.id, 'read'); })
          : part ? button(isOpen ? 'Close' : 'Read', 'read', spec, () => { if (!mayLeave()) return; if (isOpen) open.delete(mark); else open.add(mark); after(spec.id, 'read'); })
            : button(failed.has(mark) ? 'Try again' : isIncluded ? 'Make another version' : 'Generate Now', 'write', spec, () => { if (mayLeave()) write(spec); });
      if (part && !isOut) act.setAttribute('aria-expanded', String(isOpen));
      const older = part && !isOut && !why(part) && isOlder(part, now.draft) ? ` The ${nameOf(now.draft)} changed since.` : '';
      const node = make('li', {}, make('div', {className: 'learn-draft-part-line'}, make('div', {}, make('strong', {textContent: spec.title, dir: 'auto'}), make('span', {className: 'learn-draft-part-state', textContent: `${line}${older ? `.${older}` : ''}`})), make('div', {className: 'learn-actions'}, act)), isOpen ? inside(spec, part, now) : null);
      node.dataset.draftPart = spec.id;
      if (look || older) node.dataset.look = '';
      return node;
    }
    /** All parts: those of the page in their order, and written ones that the site has no longer. */
    function parts(draft) { return [...specs, ...written(draft).filter(row => !specs.some(spec => spec.id === row.id)).map(({id, title}) => ({id, title, generation: null}))]; }
    function draw(part) {
      const now = shown(), spec = now.draft && parts(now.draft).find(item => item.id === part), old = lines.get(part);
      if (!spec) return;
      const act = old?.contains(document.activeElement) ? document.activeElement.dataset.act : '', next = row(spec, now);
      if (old) { next.hidden = old.hidden; old.replaceWith(next); } else list.append(next);
      lines.set(part, next);
      // "Generate Now" becomes "Stop", and "Stop" becomes "Read": the keyboard stays at the button of this part.
      if (act) (next.querySelector(`[data-act="${act}"]`) || next.querySelector('.learn-draft-part-line button')).focus();
    }
    function show() {
      const now = shown();
      box.hidden = !now.draft || !parts(now.draft).length;
      if (now.id !== last) { last = now.id; all = false; edit = null; }
      if (box.hidden) { list.replaceChildren(); lines.clear(); return; }
      const rows = parts(now.draft), busy = spec => written(now.draft).some(row => row.id === spec.id) || Boolean(included(now.draft, spec)) || running.has(key(now.id, spec.id)) || failed.has(key(now.id, spec.id));
      for (const [part, node] of lines) if (!rows.some(spec => spec.id === part)) { node.remove(); lines.delete(part); }
      // An open edit holds words that are saved nowhere, so its row stays as it is.
      for (const spec of rows) if (!edit || edit.part !== spec.id) draw(spec.id);
      // The order can differ after a part that the site has no longer; a node that stays in its place keeps the keyboard.
      rows.forEach((spec, at) => { const node = lines.get(spec.id); if (list.children[at] !== node) list.insertBefore(node, list.children[at] || null); });
      let hidden = 0;
      rows.forEach((spec, at) => { const node = lines.get(spec.id); node.hidden = !all && at >= FIRST && !busy(spec); if (node.hidden) hidden += 1; });
      more.hidden = !hidden; more.textContent = `Show ${hidden} more`;
    }
    more.addEventListener('click', () => {
      const first = parts(shown().draft).find(spec => lines.get(spec.id).hidden);
      all = true; show();
      lines.get(first?.id)?.querySelector('button')?.focus();
    });
    return {show, typed, editing: () => Boolean(edit), focus() { edit?.form.scrollIntoView?.({block: 'nearest'}); edit?.field.focus(); }};
  }
  window.AI_LEARN_DRAFT_PARTS = {bind, written, why, sendable, said, notes, doubtsOf, without, amend};
})();
