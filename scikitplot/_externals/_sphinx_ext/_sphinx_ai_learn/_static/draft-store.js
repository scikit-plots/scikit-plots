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

    async function add({title, draft, request = '', model = '', base_revision = ''}) {
      const row = {
        contract: CONTRACT, scope, state: 'draft', title: String(title).slice(0, 200), draft,
        request: String(request), model: String(model).slice(0, 200), base_revision: String(base_revision).slice(0, 200),
        id: globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(36).slice(2)}`,
        created_at: new Date().toISOString(), message: '',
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
    async function update(id, fields) {
      const row = known.find(item => item.id === id);
      if (!row) return false;
      const next = {...row};
      if (STATES.includes(fields.state)) next.state = fields.state;
      if (typeof fields.message === 'string') next.message = fields.message.slice(0, 1200);
      let ok = !row.stored;
      if (row.stored) {
        const {stored, ...plain} = next;
        try {
          ok = await change(async store => {
            // Deleted in another tab meanwhile: it stays deleted.
            if (!await asked(store.get(id))) return false;
            await asked(store.put(plain));
            return true;
          });
        } catch { ok = false; }
      }
      if (!ok) { await read(); return false; }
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
    return {
      add, update, remove, ready: read(), rows: () => known.slice(),
      /** The newest entry made with exactly these settings, archived ones left out. */
      same: request => known.find(row => row.request === request && row.state !== 'archived') || null,
      onChange: listener => { listeners.add(listener); return () => listeners.delete(listener); },
    };
  }
  window.AI_LEARN_DRAFTS = {open, MAX_ROWS};
})();
