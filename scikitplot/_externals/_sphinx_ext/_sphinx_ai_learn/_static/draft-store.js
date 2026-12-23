/* Private drafts on the reader's device: every generated result is an entry of its own.
 *
 * A draft costs the site money and the reader time, so nothing here replaces or
 * drops one: a second result is a second entry, a rebuilt site finds the entries
 * of the older build, and another tab adds to them instead of overwriting them.
 * Only the reader removes an entry. Nothing is sent anywhere.
 */
(() => {
  'use strict';
  const DB = 'ai-learn-drafts', STORE = 'drafts', CONTRACT = 'learn.local-draft.v1';
  const MAX_ROWS = 200, MAX_CHARS = 1024 * 1024;
  const STATES = ['draft', 'sent', 'archived'];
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
    const result = await work(transaction.objectStore(STORE));
    await done;
    return result;
  }
  const readable = row => Boolean(row) && row.contract === CONTRACT && typeof row.id === 'string' &&
    Number.isFinite(row.order) && STATES.includes(row.state) && Boolean(row.draft) && typeof row.draft === 'object';
  const newestFirst = rows => rows.filter(readable).sort((a, b) => b.order - a.order);

  /**
   * The drafts of one studio on one site.
   *
   * `rows()` is what this tab knows now, newest first; `ready` is settled once the
   * stored ones are read. Where the browser stores nothing, the entries live as
   * long as the page and carry `stored: false`.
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
        known = newestFirst([...known.filter(row => !row.stored), ...stored.map(row => ({...row, stored: true}))]);
      } catch { /* The page keeps what it has. */ }
      tell();
    }
    const changed = () => { channel?.postMessage(scope); tell(); };
    channel?.addEventListener('message', event => { if (event.data === scope) read(); });

    async function add({title, draft, request = '', model = '', base_revision = '', created_at = '', cut = false}) {
      const row = {
        contract: CONTRACT, scope, state: 'draft', title: String(title).slice(0, 200), draft,
        request: String(request), model: String(model).slice(0, 200), base_revision: String(base_revision).slice(0, 200),
        id: globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(36).slice(2)}`,
        created_at: Number.isNaN(Date.parse(created_at)) ? new Date().toISOString() : created_at, message: '',
        cut: cut === true,  // The end of the text is missing.
      };
      // The place in the list and the number of the version come from what is there,
      // not from the clock, which can go back.
      const place = others => ({...row, order: Math.max(0, ...others.map(other => other.order)) + 1,
        version: others.filter(other => other.request === row.request).length + 1});
      let full = false;
      try {
        if (JSON.stringify(row).length > MAX_CHARS) throw new Error('too large');
        const saved = await change(async store => {
          const others = newestFirst(await asked(store.index('scope').getAll(scope)));
          full = others.length >= MAX_ROWS;
          if (full) throw new Error('full');
          const next = place(others);
          await asked(store.put(next));
          return next;
        });
        known = newestFirst([{...saved, stored: true}, ...known]);
        changed();
        return known.find(item => item.id === row.id);
      } catch {
        const kept = {...place(known), stored: false, full};
        known = newestFirst([kept, ...known]);
        tell();
        return kept;
      }
    }
    /**
     * Change the state, the message or the text of an entry; the answer is false when
     * nothing was changed. With `was`, the text changes only if it is still that one:
     * an edit in another tab is not overwritten.
     */
    async function update(id, fields) {
      const row = known.find(item => item.id === id);
      if (!row) return false;
      const changes = {};
      if (STATES.includes(fields.state)) changes.state = fields.state;
      if (typeof fields.message === 'string') changes.message = fields.message.slice(0, 1200);
      if (fields.draft && typeof fields.draft === 'object') {
        changes.draft = fields.draft;
        changes.cut = false;  // The reader has worked on the text.
        if (typeof fields.draft.title === 'string') changes.title = fields.draft.title.slice(0, 200);
      }
      let next = {...row, ...changes};
      if (row.stored) {
        try {
          next = await change(async store => {
            const there = await asked(store.get(id));
            // Deleted in another tab meanwhile: it stays deleted.
            if (!there || (fields.was && JSON.stringify(there.draft) !== JSON.stringify(fields.was))) return null;
            const merged = {...there, ...changes};
            await asked(store.put(merged));
            return {...merged, stored: true};
          });
        } catch { next = null; }
      }
      if (!next) { await read(); return false; }
      known = known.map(item => item.id === id ? next : item);
      changed();
      return true;
    }
    async function remove(id) {
      const row = known.find(item => item.id === id);
      if (row?.stored) {
        try { await change(store => asked(store.delete(id))); } catch { return false; }
      }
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
      /** The newest entry made with exactly these settings, archived ones left out. */
      same: request => known.find(row => row.request === request && row.state !== 'archived') || null,
      onChange: listener => { listeners.add(listener); return () => listeners.delete(listener); },
    };
  }
  const dateOf = row => {
    try { return new Date(row.created_at).toLocaleString([], {dateStyle: 'medium', timeStyle: 'short'}); } catch { return ''; }
  };
  /** Why a result is only on the page, in the reader's words. */
  const notStored = row => row.full
    ? `It is not saved: this place holds ${MAX_ROWS} drafts. Copy or download it, or delete another draft and generate again.`
    : 'This browser did not save it. Copy or download it before you leave the page.';
  const button = (label, press) => {
    const node = document.createElement('button');
    node.type = 'button'; node.textContent = label; node.addEventListener('click', press);
    return node;
  };
  /** The same settings again cost the same money again, so the reader decides. `before` is the element it stands before. */
  function bindAgain(before, {open: openIt, make}) {
    const box = document.createElement('div'), text = document.createElement('p');
    let id = '';
    const first = button('Open it', () => { box.hidden = true; openIt(id); });
    box.className = 'learn-drafts-again'; box.hidden = true; box.setAttribute('role', 'group');
    box.append(text, first, button('Make another version', () => { box.hidden = true; make(); }));
    before?.before?.(box);
    return {
      ask(row) { id = row.id; text.textContent = `You already made this on ${dateOf(row)}. Nothing was sent.`; box.hidden = false; first.focus(); },
      hide() { box.hidden = true; },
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
  window.AI_LEARN_DRAFTS = {open, dateOf, notStored, bindAgain, bindShown, MAX_ROWS};
})();
