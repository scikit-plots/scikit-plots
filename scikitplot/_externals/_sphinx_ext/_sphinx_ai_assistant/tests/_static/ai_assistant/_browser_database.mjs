// As much of IndexedDB as the panel uses, for the tests of chats and kept files.

/**
 * Transactions run one after the other and on copies, as in a browser.
 *
 * `disk` is what several pages share: `rows` ({store: Map}, or null before the
 * first use), `last` (a promise), `writes` and `opened` (numbers), and as switches `full` (a
 * write fails) and `refuses` (the browser does not open its database).
 */
export function database(disk) {
  const KEYS = { heads: 'id', bodies: 'id', files: 'key' };
  function transaction(names, mode) {
    const tx = {}, before = disk.last; let open = 0, rows, finish;
    disk.last = new Promise((done) => { finish = done; });
    const begun = before.then(() => { rows = Object.fromEntries(names.map((name) => [name, new Map(disk.rows[name])])); });
    const settle = () => setImmediate(() => {
      if (open || tx.done) return;
      tx.done = true;
      if (mode === 'readwrite' && disk.full) { tx.error = new Error('full'); tx.onabort(); }
      else { if (mode === 'readwrite') { names.forEach((name) => { disk.rows[name] = rows[name]; }); disk.writes += 1; } tx.oncomplete(); }
      finish();
    });
    const ask = (work, request = {}) => { open += 1; begun.then(() => setImmediate(() => { request.result = work(); if (request.onsuccess) request.onsuccess(); open -= 1; settle(); })); return request; };
    begun.then(settle);
    tx.abort = () => { tx.done = true; begun.then(finish); };
    tx.objectStore = (name) => ({
      get: (key) => ask(() => structuredClone(rows[name].get(key))), getAll: () => ask(() => structuredClone([...rows[name].values()])),
      put: (row) => { const copy = structuredClone(row); return ask(() => { rows[name].set(copy[KEYS[name]], copy); }); }, delete: (key) => ask(() => { rows[name].delete(key); }),
      openCursor() {
        let keys = null; const request = {};
        const step = () => ask(() => { keys = keys || [...rows[name].keys()]; const key = keys.shift();
          return key === undefined ? null : { key, value: structuredClone(rows[name].get(key)), delete: () => rows[name].delete(key), continue: step }; }, request);
        return step();
      },
    });
    return tx;
  }
  return { deleteDatabase: (name) => { disk.dropped = name; }, open() {
    const request = {};
    disk.opened = (disk.opened || 0) + 1;
    setImmediate(() => {
      if (disk.refuses) { request.error = new Error('refused'); request.onerror(); return; }
      request.result = { close() {}, transaction, createObjectStore: (name) => { disk.rows[name] = new Map(); } };
      if (!disk.rows) { disk.rows = {}; request.onupgradeneeded(); }
      request.onsuccess();
    });
    return request;
  } };
}
