/* The lists of AI Learn: search, filters, order, and how a long list goes on.
 *
 * The build writes the twelve newest records into a list; without scripts its
 * links lead to the others. Here every answer comes from learn-catalog.js, which
 * describes all records of the site. It is loaded once, when a reader touches a
 * control, wants more rows or opens an address that asks for something. Nothing is
 * loaded for a reader who only reads. How more rows come is not decided here but in
 * sk-show-more.js, which the galleries use too.
 *
 * A row is made from the empty one in the page: data-text, data-href, data-src,
 * data-sources, data-copies, data-alt and data-title name the field of the record
 * that belongs there, and an element with data-need goes when the record does not
 * have that field. So the templates alone decide what a row looks like.
 *
 *   window.AI_LEARN_LISTS   pure functions
 *     find(records, wanted, now)           the records that were asked for, in order
 *     sentence(one, many, wanted, found)   how many there are, for people
 *
 * `wanted` holds text, category, days, sort and descending; for a sentence also
 * categoryName and timeName, the words of the two menus.
 */
(() => {
  'use strict';
  const DAY = 86400000, PATIENCE = 10000, USUAL = 'created:desc';
  const SEARCHED = ['title', 'summary', 'categories', 'publisher', 'format', 'status'];

  /* -- What was asked for ------------------------------------------------- */

  // Capital letters and accents make no difference.
  const fold = value => String(value).normalize('NFKD').replace(/\p{M}+/gu, '').toLowerCase();
  const folded = new WeakMap();
  function textOf(record) {
    if (!folded.has(record)) folded.set(record, fold(SEARCHED.map(field => record[field] || '').join('\n')));
    return folded.get(record);
  }
  const {compare} = new Intl.Collator(undefined, {numeric: true, sensitivity: 'base'});

  function find(records, {text = '', category = '', days = 0, sort = 'created', descending = true} = {}, now = Date.now()) {
    const words = fold(text).split(/\s+/).filter(Boolean), known = record => record[sort] !== undefined;
    return records
      .filter(record => words.every(word => textOf(record).includes(word))
        && (!category || (record.categories || []).includes(category))
        && (!days || now - Date.parse(record.created) <= days * DAY))
      .sort((a, b) => known(b) - known(a) || (known(a) ? compare(a[sort], b[sort]) * (descending ? -1 : 1) : 0));
  }

  function sentence(one, many, {text = '', categoryName = '', timeName = ''} = {}, found = 0) {
    const letters = [...text.trim().replace(/\s+/g, ' ')];
    const quoted = letters.length ? `“${letters.slice(0, 60).join('')}${letters.length > 60 ? '…' : ''}”` : '';
    const where = (categoryName && ` in ${categoryName}`)
      + (timeName && `${quoted || categoryName ? ',' : ''} added ${timeName.toLowerCase()}`);
    if (!found) return `No ${one}${quoted && ` matches ${quoted}`}${where}.`;
    return `${found} ${found === 1 ? one : many}${quoted && ` ${found === 1 ? 'matches' : 'match'} ${quoted}`}${where}`;
  }

  /* -- The catalog -------------------------------------------------------- */

  let arriving = null;
  function catalog(address) {
    arriving = arriving || new Promise((resolve, reject) => {
      const script = document.createElement('script');
      const done = () => {
        clearTimeout(late);
        if (Array.isArray(window.AI_LEARN_CATALOG)) { resolve(window.AI_LEARN_CATALOG); return; }
        arriving = null;
        script.remove();
        reject(new Error('The catalog did not arrive.'));
      };
      const late = setTimeout(done, PATIENCE);
      script.onload = script.onerror = done;
      script.src = address;
      document.head.append(script);
    });
    return arriving;
  }

  /* -- One list ----------------------------------------------------------- */

  // The web, or the disk when this page is on it. Never javascript: or data:.
  const safeHref = (value, base = document.baseURI) => {
    if (typeof value !== 'string' || !value) return '';
    try {
      const url = new URL(value, base);
      return ['http:', 'https:', location.protocol].includes(url.protocol) ? url.href : '';
    } catch { return ''; }
  };

  function start(list) {
    const part = name => list.querySelector(`[data-${name}]`);
    const form = part('explorer-controls');
    if (!form) return;  // A list without a record.
    const {find: field, category, timeframe, order} = form.elements, {one, many, kind} = list.dataset;
    const host = part('explorer-items'), blank = part('explorer-blank').content.firstElementChild;
    const status = part('explorer-status'), clear = part('explorer-clear'), problem = part('explorer-problem');
    const button = part('display-load-more'), pages = part('explorer-pages');
    const options = part('explorer-filter-options'), toggle = part('explorer-filter-toggle');
    const nodes = new Map([...host.children].map(node => [node.dataset.id, node])), written = [...nodes.keys()];
    const total = Number(list.dataset.total), size = Number(list.dataset.size), opening = status.textContent;
    // A page that a link led to holds older records. It keeps them, and its links, until something is asked.
    const inside = Number(list.dataset.offset) > 0;
    const root = new URL('..', new URL(list.dataset.catalog, document.baseURI));
    let turn = 0;
    const more = window.SK_SHOW_MORE({
      button, count: part('display-summary'), row: '[data-explorer-items] > *', way: list.dataset.showMore, size,
      draw: () => update(true),
    });

    const orders = [...order.options].map(option => option.value);
    const names = new Map([...category.options].map(option => [option.value, option.text]));
    const asked = () => Boolean(field.value.trim() || category.value || timeframe.value !== 'all');
    const untouched = () => !asked() && order.value === USUAL && more.limit === size;
    function wanted() {
      const [sort, way] = order.value.split(':');
      return {
        text: field.value, category: category.value, days: parseInt(timeframe.value, 10) || 0, sort, descending: way === 'desc',
        categoryName: category.value && category.selectedOptions[0].text,
        timeName: timeframe.value === 'all' ? '' : timeframe.selectedOptions[0].text,
      };
    }

    function make(record) {
      const node = blank.cloneNode(true);
      const each = (name, act) => node.querySelectorAll(`[data-${name}]`).forEach(element => act(element, record[element.dataset[name]]));
      node.dataset.id = record.id;
      each('need', (element, value) => { if (!value) element.remove(); });
      each('each', (element, values = []) => element.replaceWith(...values.map(name => {
        const copy = element.cloneNode();
        copy.removeAttribute('data-each');
        copy.textContent = names.get(name) || name;
        return copy;
      })));
      each('text', (element, value) => { element.textContent = element.dataset.text === 'created' ? value.slice(0, 10) : value; });
      each('href', (element, value) => { const link = safeHref(value, root); if (link) element.href = link; });
      each('src', (element, value) => { const link = safeHref(value, root); if (link) element.src = link; });
      each('sources', (element, values = []) => element.append(...values.map(value => {
        const source = document.createElement('source');
        source.src = safeHref(value, root);
        return source;
      })));
      each('copies', (element, values = []) => { element.dataset.copies = values.map(value => safeHref(value, root)).join(' '); });
      each('alt', (element, value) => { element.alt = value || ''; });
      each('title', (element, value) => { element.title = value; });
      each('embed', (element, value) => element.replaceWith(window.SK_PLAYER.link({
        player: value, href: safeHref(record.href, root) || value, title: record.title, source: 'YouTube', told: true, style: 'width: 100%; height: 100%',
      })));
      nodes.set(record.id, node);
      return node;
    }

    // Rows that stay are not moved. A video runs on in a row that the browser can move as it is; otherwise it ends.
    function move(node, before) {
      if (node.parentNode === host && host.moveBefore) { host.moveBefore(node, before); return; }
      if (window.SK_PLAYER) window.SK_PLAYER.stop(node);
      host.insertBefore(node, before);
    }
    function place(ids, records) {
      const wantedIds = new Set(ids);
      nodes.forEach((node, id) => { node.hidden = !wantedIds.has(id); });
      let at = host.firstElementChild;
      ids.forEach((id, index) => {
        const node = nodes.get(id) || make(records[index]);
        while (at && at !== node && at.hidden) at = at.nextElementSibling;
        if (at === node) at = at.nextElementSibling; else move(node, at);
      });
    }

    function remember() {
      const url = new URL(location.href), [sort, way] = order.value.split(':'), usual = order.value === USUAL;
      const values = {
        find: field.value.trim(), category: category.value, timeframe: timeframe.value === 'all' ? '' : timeframe.value,
        sort: usual ? '' : sort, dir: usual ? '' : way, q: '', limit: '',  // The last two are of older addresses.
      };
      for (const [name, value] of Object.entries(values)) if (value) url.searchParams.set(name, value); else url.searchParams.delete(name);
      // Refused for a page on a disk, and by a browser that counts how often it is done.
      try { if (url.href !== location.href) history.replaceState(history.state, '', url); } catch { /* The list works all the same. */ }
    }

    function report(found, count, shown) {
      const linked = !found && inside;
      list.removeAttribute('aria-busy');
      problem.hidden = true;
      status.textContent = found ? sentence(one, many, wanted(), count) : opening;
      clear.hidden = !asked();
      pages.hidden = !linked;
      if (linked) more.drawn(0, 0); else more.drawn(shown, count);
      list.querySelectorAll('[data-sort-key]').forEach(button => {
        const [sort, way] = order.value.split(':'), head = button.closest('th');
        if (button.dataset.sortKey === sort) head.setAttribute('aria-sort', way === 'desc' ? 'descending' : 'ascending');
        else head.removeAttribute('aria-sort');
      });
    }

    // Returns the first row that is new, or false when the catalog did not come. `further` is true for more
    // rows of the same answer.
    async function update(further) {
      const mine = ++turn, address = list.dataset.catalog;
      let found = null;
      remember();
      if (!untouched()) {
        if (!window.AI_LEARN_CATALOG) {
          list.setAttribute('aria-busy', 'true');
          (further ? button : status).textContent = 'Loading…';
          problem.firstElementChild.textContent = '';  // The same words are announced again only after a change.
        }
        try {
          found = find((await catalog(address)).filter(record => record.kind === kind), wanted());
        } catch {
          if (mine !== turn) return null;
          report(null, total, written.length);
          problem.firstElementChild.textContent = `The list of all ${total} ${many} could not be loaded, so nothing was changed. Check your connection.`;
          // Where the reader is: at the search, or at the end of the list, beside the button that they pressed.
          part('explorer-retry').hidden = Boolean(further);
          if (further) { button.textContent = 'Try again'; button.parentElement.before(problem); } else status.parentElement.after(problem);
          problem.hidden = pages.hidden = false;
          return false;
        }
        if (mine !== turn) return null;  // Something else was asked for meanwhile.
      }
      const ids = found ? found.slice(0, more.of(found.length)).map(record => record.id) : written;
      const fresh = ids.find(id => !nodes.has(id) || nodes.get(id).hidden);
      place(ids, found);
      report(found, found ? found.length : total, ids.length);
      list.dispatchEvent(new CustomEvent('ai-learn-list-shown', {bubbles: true}));
      return fresh === undefined ? null : nodes.get(fresh);
    }
    const ask = () => { more.first(); update(); };

    /* What the address asks for. The search of Sphinx takes the name `q` for its own, so it is not used any more. */
    const given = new URLSearchParams(location.search), sort = given.get('sort'), way = `${sort}:${given.get('dir')}`;
    field.value = given.get('find') || given.get('q') || '';
    if (given.get('category')) {
      // A category that is gone is named all the same: "No topic in …" is the answer.
      const name = given.get('category').slice(0, 100);
      if (!names.has(name)) category.append(new Option(name, name));
      category.value = name;
    }
    if ([...timeframe.options].some(option => option.value === given.get('timeframe'))) timeframe.value = given.get('timeframe');
    order.value = orders.includes(way) ? way : orders.find(value => value.startsWith(`${sort}:`)) || USUAL;

    function open(expanded) {
      options.hidden = !expanded;
      toggle.setAttribute('aria-expanded', String(expanded));
      toggle.setAttribute('aria-label', expanded ? 'Hide search options' : 'More search options');
      toggle.title = expanded ? 'Fewer options' : 'More options';
    }
    open(Boolean(category.value || timeframe.value !== 'all' || order.value !== USUAL));
    toggle.addEventListener('click', () => open(options.hidden));

    form.addEventListener('focusin', () => { catalog(list.dataset.catalog).catch(() => {}); }, {once: true});
    form.addEventListener('submit', event => { event.preventDefault(); ask(); });
    form.addEventListener('input', event => { if (!event.isComposing) ask(); });
    field.addEventListener('compositionend', ask);
    clear.addEventListener('click', () => {
      field.value = category.value = '';
      timeframe.value = 'all';
      field.focus();
      ask();
    });
    part('explorer-retry').addEventListener('click', () => { field.focus(); update(); });
    list.querySelectorAll('[data-sort-key]').forEach(button => button.addEventListener('click', () => {
      const ways = orders.filter(value => value.startsWith(`${button.dataset.sortKey}:`));
      order.value = ways[(ways.indexOf(order.value) + 1) % ways.length];
      ask();
    }));
    update();
  }

  /* Prompts and skills: all their cards are in the page, and all are shown without scripts. */
  function startCards(list) {
    const cards = [...list.querySelector('[data-cards]').children], size = Number(list.dataset.size);
    const more = window.SK_SHOW_MORE({
      button: list.querySelector('[data-display-load-more]'), count: list.querySelector('[data-display-summary]'),
      row: '[data-cards] > *', way: list.dataset.showMore, size, draw,
    });
    function draw() {
      const shown = more.of(cards.length), fresh = cards.slice(0, shown).find(card => card.hidden);
      cards.forEach((card, index) => { card.hidden = index >= shown; });
      more.drawn(shown, cards.length);
      return fresh || null;
    }
    draw();
  }

  window.AI_LEARN_LISTS = Object.freeze({find, sentence});
  document.querySelectorAll('[data-learn-explorer]').forEach(start);
  document.querySelectorAll('[data-card-list]').forEach(startCards);
})();
