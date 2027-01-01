/* Private drafts on the reader's device: every generated result is an entry of its own.
 *
 * A draft costs the site money and the reader time, so nothing here replaces or
 * drops one: a second result is a second entry, a rebuilt site finds the entries
 * of the older build, and another tab adds to them instead of overwriting them.
 * Only the reader removes an entry. Nothing is sent anywhere.
 *
 * An entry is a text or a file (`file`, a Blob) with what belongs to it (`draft`).
 * A job that takes minutes is an entry from its start (`state: 'running'`).
 */
(() => {
  'use strict';
  const DB = 'ai-learn-drafts', STORE = 'drafts', CONTRACT = 'learn.local-draft.v1';
  // The largest file that the AI service sends has 64 MiB.
  const MAX_ROWS = 200, MAX_BYTES = 72 * 1024 * 1024;
  /** Milliseconds: the longest time between the two clicks of a double click that the usual systems offer. */
  const DOUBLE_CLICK = 900;
  const STATES = ['draft', 'sent', 'archived', 'running', 'failed'];
  const channel = typeof BroadcastChannel === 'function' ? new BroadcastChannel(DB) : null;

  const asked = request => new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error || new Error('storage'));
  });
  let opening = null;
  /** The database, or a rejected promise where the browser has none (private windows, blocked storage). */
  function database() {
    if (!opening) {
      opening = new Promise((resolve, reject) => {
        const request = globalThis.indexedDB.open(DB, 1);
        request.onupgradeneeded = () => {
          request.result.createObjectStore(STORE, {keyPath: 'id'}).createIndex('scope', 'scope');
        };
        request.onsuccess = () => {
          const db = request.result;
          // Another tab wants a newer version: let it, and open again when needed.
          db.onversionchange = () => { db.close(); opening = null; };
          resolve(db);
        };
        request.onerror = () => reject(request.error);
        request.onblocked = () => reject(new Error('blocked'));
      });
      opening.catch(() => { opening = null; });
    }
    return opening;
  }
  async function change(work) {
    const transaction = (await database()).transaction(STORE, 'readwrite');
    const done = new Promise((resolve, reject) => {
      transaction.oncomplete = resolve;
      transaction.onerror = transaction.onabort = () => reject(transaction.error || new Error('storage'));
    });
    done.catch(() => { /* `work` may fail first, and then its reason counts. */ });
    const result = await work(transaction.objectStore(STORE));
    await done;
    return result;
  }
  const readable = row => Boolean(row) && row.contract === CONTRACT && typeof row.id === 'string' &&
    Number.isFinite(row.order) && STATES.includes(row.state) && Boolean(row.draft) && typeof row.draft === 'object';
  const isFile = value => typeof Blob === 'function' && value instanceof Blob;
  const bytesOf = ({file, ...rest}) => new Blob([JSON.stringify(rest)]).size + (file ? file.size : 0);
  /** An archived or a failed entry is no answer to the same settings. */
  const counts = row => !['archived', 'failed'].includes(row.state);
  /** Why an entry is only on the page. */
  const lossOf = error => ['full', 'large'].includes(error?.message) ? error.message
    : error?.name === 'QuotaExceededError' ? 'no-room' : 'blocked';
  const newestFirst = rows => rows.filter(readable).sort((a, b) => b.order - a.order);

  /**
   * The drafts of one studio on one site.
   *
   * `rows()` is what this tab knows now, newest first; `ready` is settled once the
   * stored ones are read. What the browser does not store lives as long as the
   * page and carries `stored: false` and the reason (`lost`).
   */
  function open(scope) {
    scope = String(scope);
    let known = [];
    const listeners = new Set();
    const tell = () => listeners.forEach(listener => listener());
    async function read() {
      try {
        const db = await database();
        const stored = newestFirst(await asked(db.transaction(STORE).objectStore(STORE).index('scope').getAll(scope)));
        const here = known.filter(row => !row.stored);
        known = newestFirst([...here, ...stored.filter(row => !here.some(mine => mine.id === row.id)).map(row => ({...row, stored: true}))]);
      } catch { /* The page keeps what it has. */ }
      tell();
    }
    const changed = () => { channel?.postMessage(scope); tell(); };
    channel?.addEventListener('message', event => { if (event.data === scope) read(); });

    async function add({title, draft, file = null, state = 'draft', request = '', model = '', base_revision = '', created_at = '', cut = false}) {
      const row = {
        contract: CONTRACT, scope, state: STATES.includes(state) ? state : 'draft', title: String(title).slice(0, 200), draft,
        ...(isFile(file) ? {file} : {}),
        request: String(request), model: String(model).slice(0, 200), base_revision: String(base_revision).slice(0, 200),
        id: globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(36).slice(2)}`,
        created_at: Number.isNaN(Date.parse(created_at)) ? new Date().toISOString() : created_at, message: '',
        cut: cut === true,  // The end of the text is missing.
      };
      // The place in the list and the number of the version come from what is there,
      // not from the clock, which can go back.
      const place = others => ({...row, order: Math.max(0, ...others.map(other => other.order)) + 1,
        version: others.filter(other => other.request === row.request).length + 1});
      try {
        if (bytesOf(row) > MAX_BYTES) throw new Error('large');
        const saved = await change(async store => {
          const others = newestFirst(await asked(store.index('scope').getAll(scope)));
          if (others.length >= MAX_ROWS) throw new Error('full');
          const next = place([...others, ...known.filter(row => !row.stored)]);
          await asked(store.put(next));
          return next;
        });
        known = newestFirst([{...saved, stored: true}, ...known]);
        changed();
        return known.find(item => item.id === row.id);
      } catch (error) {
        const kept = {...place(known), stored: false, lost: lossOf(error)};
        known = newestFirst([kept, ...known]);
        tell();
        return kept;
      }
    }
    /**
     * Change the state, the message, the text or the file of an entry; the answer is
     * false when nothing was changed. With `was`, the text changes only if it is still
     * that one: an edit in another tab is not overwritten. With `keep`, a change that
     * the browser cannot store stays on the page: the result of a finished job.
     */
    async function update(id, fields) {
      const row = known.find(item => item.id === id);
      if (!row) return false;
      const changes = {};
      if (STATES.includes(fields.state)) changes.state = fields.state;
      if (typeof fields.message === 'string') changes.message = fields.message.slice(0, 1200);
      if (isFile(fields.file)) changes.file = fields.file;
      if (fields.draft && typeof fields.draft === 'object') {
        changes.draft = fields.draft;
        changes.cut = fields.cut === true;  // Without a word about it, the reader has worked on the text.
        if (typeof fields.draft.title === 'string') changes.title = fields.draft.title.slice(0, 200);
      }
      let next = {...row, ...changes};
      if (row.stored) {
        try {
          if (bytesOf(next) > MAX_BYTES) throw new Error('large');
          next = await change(async store => {
            const there = await asked(store.get(id));
            // Deleted in another tab meanwhile: it stays deleted.
            if (!there || (fields.was && JSON.stringify(there.draft) !== JSON.stringify(fields.was))) return null;
            const merged = {...there, ...changes};
            await asked(store.put(merged));
            return {...merged, stored: true};
          });
        } catch (error) { next = fields.keep ? {...next, stored: false, lost: lossOf(error)} : null; }
      }
      if (!next) { await read(); return false; }
      known = known.map(item => item.id === id ? next : item);
      changed();
      return true;
    }
    async function remove(id) {
      const row = known.find(item => item.id === id);
      // An older version of an entry that is only on the page may still be stored.
      try { await change(store => asked(store.delete(id))); } catch { if (row?.stored) return false; }
      known = known.filter(item => item.id !== id);
      changed();
      return true;
    }
    /** Take over, once, what versions without a store kept in localStorage. `read` gives the entry or null. */
    async function takeOver(begins, ends, read) {
      let keys = [];
      try { keys = Object.keys(localStorage).filter(key => key.startsWith(begins) && key.endsWith(ends)); } catch { /* No storage. */ }
      for (const key of keys) {
        let entry = null;
        try { entry = read(JSON.parse(localStorage.getItem(key))); } catch { /* Damaged: nothing to keep. */ }
        const made = entry?.draft.generated_at || entry?.draft.provenance?.generated_at;
        const row = entry && await add({created_at: made, base_revision: key.slice(begins.length, ends ? -ends.length : undefined), ...entry});
        if (!row || row.stored) try { localStorage.removeItem(key); } catch { /* It is taken over again next time. */ }
      }
      return keys.length;
    }
    return {
      add, update, remove, takeOver, ready: read(), rows: () => known.slice(),
      /** The newest entry made with exactly these settings. */
      same: request => known.find(row => row.request === request && counts(row)) || null,
      onChange: listener => { listeners.add(listener); return () => listeners.delete(listener); },
    };
  }
  /**
   * What the reader keeps of one sort on all pages of a site, newest first: a scope is
   * `site:record:sort`, and `about` is the record. Rejected where the browser stores nothing.
   */
  async function across(site, sort) {
    const begins = `${site}:`, ends = `:${sort}`, db = await database();
    const rows = await asked(db.transaction(STORE).objectStore(STORE).getAll());
    return rows.filter(row => readable(row) && row.scope.startsWith(begins) && row.scope.endsWith(ends))
      .map(row => ({...row, stored: true, about: row.scope.slice(begins.length, -ends.length)}))
      .sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at));
  }
  const dateOf = row => {
    try { return new Date(row.created_at).toLocaleString([], {dateStyle: 'medium', timeStyle: 'short'}); } catch { return ''; }
  };
  /** Why a result is only on the page, in the reader's words. */
  const notStored = row => row.lost === 'full'
    ? `It is not saved: this place holds ${MAX_ROWS} drafts. Copy or download it, or delete another draft and generate again.`
    : `${{large: 'It is too large to be saved in the browser.', 'no-room': 'It is not saved: this browser has no more room for this site.'}[row.lost]
      || 'This browser did not save it.'} Copy or download it before you leave the page.`;
  const button = (label, press) => {
    const node = document.createElement('button');
    node.type = 'button'; node.textContent = label; node.addEventListener('click', press);
    return node;
  };
  /**
   * The same settings again cost the same money again, so the reader decides: two buttons below the line that says it.
   *
   * `main` is the button that was pressed. The two stand in its place as long as they ask. Without it they stand behind `line`.
   * `say(words, state)` writes the line. Whoever writes something else there calls `hide()`: then nobody asks any more. So a
   * change of the form, a refusal and a new answer all bring the main button back, without a rule for each of them.
   *
   * `drafts` is the list of `open(scope)`: when the draft in question goes away, in another tab too, `rest()` writes what a press does now.
   *
   * The second click of a double click lands on what the first one brought. It must not pay, so "Make another version" is pale for a
   * moment and takes no press of a mouse or a finger. `detail` counts those clicks and is 0 for the keyboard, which is at the other button then.
   */
  function bindAgain({main = null, line = null, say, rest, drafts, open: openIt, make}) {
    const box = document.createElement('div'), first = button('Show it', () => openIt(about.id));
    const second = button('Make another version', event => {
      if (!event.detail || !second.hasAttribute('aria-disabled')) make();
      else first.focus();  // The click took the keyboard along, and Enter would pay now.
    });
    let about = null, soon = 0;
    first.className = 'learn-form-main';
    box.className = 'learn-form-buttons learn-drafts-again'; box.hidden = true; box.setAttribute('role', 'group'); box.setAttribute('aria-label', 'The same settings again');
    box.append(first, second);
    if (main) main.before(box); else line?.after(box);
    drafts.onChange(() => { if (!box.hidden && !drafts.rows().some(row => row.id === about.id && counts(row))) rest(); });
    return {
      ask(row) {
        about = row;
        second.setAttribute('aria-disabled', 'true');
        clearTimeout(soon); soon = setTimeout(() => second.removeAttribute('aria-disabled'), DOUBLE_CLICK);
        say(`${row.state === 'running' ? 'This is being made with the same settings, since' : 'You already made this with the same settings, on'} ${dateOf(row)}. Nothing was sent.`, 'warning');
        box.hidden = false; if (main) main.hidden = true;
        first.focus();
      },
      /** The draft that the question is about, or null while nobody asks. */
      asks: () => box.hidden ? null : about,
      hide() {
        if (box.hidden) return;
        const isHere = box.contains(document.activeElement);
        box.hidden = true; if (main) main.hidden = false;
        if (isHere) main?.focus({preventScroll: true});
      },
    };
  }
  /** Which text is shown: the published one or one of the reader's drafts. Hidden while there is no draft. */
  function bindShown(before, {store, published, revision, show}) {
    const label = document.createElement('label'), select = document.createElement('select');
    label.className = 'learn-drafts-shown'; label.hidden = true;
    label.append(document.createTextNode('Text shown '), select);
    select.addEventListener('change', () => show(select.value));
    before?.before?.(label);
    return id => {
      const rows = store.rows(), option = (value, text) => {
        const node = document.createElement('option'); node.value = value; node.textContent = text; return node;
      };
      select.replaceChildren(option('', published), ...rows.map(row => option(row.id, [
        `Draft ${row.order}`, dateOf(row), row.model, row.state === 'sent' ? 'sent for review' : '',
        row.stored ? '' : 'not saved', row.cut ? 'the end is missing' : '', row.base_revision !== revision ? 'made for an earlier build' : '',
      ].filter(Boolean).join(' · '))));
      select.value = id; label.hidden = !rows.length;
    };
  }
  window.AI_LEARN_DRAFTS = {open, across, dateOf, notStored, bindAgain, bindShown, MAX_ROWS};
})();
