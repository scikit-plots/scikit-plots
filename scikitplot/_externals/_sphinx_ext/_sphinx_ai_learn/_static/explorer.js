/* The lists of AI Learn: search, filters, order, and how a long list goes on.
 *
 * The build writes the twelve newest records into a list; without scripts its
 * links lead to the others. Here every answer comes from learn-catalog.js, which
 * describes all records of the site. It is loaded once, when a reader touches a
 * control, wants more rows or opens an address that asks for something. Nothing is
 * loaded for a reader who only reads. How more rows come is not decided here but in
 * sk-show-more.js, which the galleries use too.
 *
 * The box above the list is the one that stands above every record (search.html). What
 * is typed there finds first what has these letters, also as a part of a word, and then
 * what is about it: explore.js knows that from the texts of all records. Below the list
 * stand the other lists that have something, and what can be done next.
 *
 * A row is made from the empty one in the page: data-text, data-href, data-src,
 * data-sources, data-copies, data-alt and data-title name the field of the record
 * that belongs there, and an element with data-need goes when the record does not
 * have that field. So the templates alone decide what a row looks like.
 *
 *   window.AI_LEARN_LISTS   pure functions
 *     find(records, wanted, now)                  the records with the letters that were asked for, in order
 *     answer(records, wanted, about, now)         {records, close, letters}: with those about it, too
 *     sentence(one, many, wanted, found, close)   how many there are, for people
 *
 * `wanted` holds text, category, days, sort and descending; for a sentence also
 * categoryName and timeName, the words of the two menus, and `address`: "known" or "new"
 * when the text is the address of a source. `about` is what explore.js found for the
 * kind of the list. `close` means that nothing fits, and these records come closest.
 * `letters` says how many have the letters that were typed.
 */
(() => {
  'use strict';
  const DAY = 86400000, PATIENCE = 10000, NEWEST = 'created:desc', MATCH = 'match';
  const SEARCHED = ['title', 'summary', 'categories', 'publisher', 'format', 'status', 'original'];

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

  function answer(records, wanted, about = {matches: []}, now = Date.now()) {
    const letters = find(records, wanted, now), {matches} = about;
    if (!wanted.text?.trim()) return {records: letters, close: false, letters: letters.length};
    const close = !letters.length && matches.length > 0 && !matches[0].strong;
    const rank = new Map((matches[0]?.strong || close ? matches : []).map((match, at) => [match.record.id, at]));
    const has = new Set(letters), rest = find(records, {...wanted, text: ''}, now).filter(record => rank.has(record.id) && !has.has(record));
    const all = [...letters, ...rest], found = {close: close && all.length > 0, letters: letters.length};
    if (wanted.sort !== MATCH) return {...found, records: find(all, {...wanted, text: ''}, now)};
    // Best first: the letters and the subject, the letters alone, the subject alone. Among equals the newest.
    const group = record => (has.has(record) ? (rank.has(record.id) ? 0 : 1) : 2), place = record => rank.get(record.id) ?? 0;
    return {...found, records: all.sort((a, b) => group(a) - group(b) || place(a) - place(b))};
  }

  function sentence(one, many, {text = '', categoryName = '', timeName = '', address = ''} = {}, found = 0, close = false) {
    const letters = [...text.trim().replace(/\s+/g, ' ')];
    const quoted = letters.length ? `“${letters.slice(0, 60).join('')}${letters.length > 60 ? '…' : ''}”` : '';
    const where = (categoryName && ` in ${categoryName}`)
      + (timeName && `${quoted || categoryName ? ',' : ''} added ${timeName.toLowerCase()}`);
    if (close && address) return `This address is new. ${found === 1 ? `One ${one} is` : `${found} ${many} are`} nearly the same${where}:`;
    if (close) return `No ${one} is about all of ${quoted}${where}. ${found === 1 ? 'This one comes' : 'These come'} closest:`;
    if (found) return `${found} ${found === 1 ? one : many}${quoted && ` for ${quoted}`}${where}`;
    if (address === 'new') return 'This address is not one of the sources yet.';
    return `No ${one}${quoted && ` is about ${quoted}`}${where || (quoted && ' yet')}.`;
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
    const form = part('topic-search'), explore = window.AI_LEARN_EXPLORE, box = explore.box(form);
    const {find: field, category, timeframe, order} = form.elements, {one, many, kind} = list.dataset;
    const host = part('explorer-items'), blank = part('explorer-blank').content.firstElementChild, frame = part('explorer-frame');
    const status = part('explorer-status'), clear = part('explorer-clear'), problem = part('explorer-problem');
    const button = part('display-load-more'), pages = part('explorer-pages'), below = part('explorer-next');
    const options = part('explorer-filter-options'), toggle = part('explorer-filter-toggle');
    const nodes = new Map([...host.children].map(node => [node.dataset.id, node])), written = [...nodes.keys()];
    const total = Number(list.dataset.total), size = Number(list.dataset.size), opening = status.textContent;
    // A page that a link led to holds older records. It keeps them, and its links, until something is asked.
    const inside = Number(list.dataset.offset) > 0, others = JSON.parse(list.dataset.lists);
    const root = new URL('..', new URL(list.dataset.catalog, document.baseURI));
    let turn = 0, chosen = '';  // The order that the reader chose. Without one it is the best match, or the newest.
    const more = window.SK_SHOW_MORE({
      button, count: part('display-summary'), row: '[data-explorer-items] > *', way: list.dataset.showMore, size,
      draw: () => update(true),
    });

    const orders = [...order.options].map(option => option.value).filter(value => value !== MATCH);
    const best = [...order.options].find(option => option.value === MATCH);
    const names = new Map([...category.options].map(option => [option.value, option.text]));
    const text = () => field.value.trim(), filtered = () => Boolean(category.value || timeframe.value !== 'all');
    const untouched = () => !text() && !filtered() && !chosen && more.limit === size;
    function settle() {
      const usual = text() ? MATCH : NEWEST;
      best.hidden = best.disabled = !text();
      if (chosen === usual || chosen === MATCH) chosen = '';
      order.value = chosen || usual;
    }
    function wanted() {
      const [sort, way] = order.value.split(':');
      return {
        text: text(), category: category.value, days: parseInt(timeframe.value, 10) || 0, sort, descending: way === 'desc',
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
      nodes.set(record.id, node);
      return node;
    }

    // Rows that stay are not moved: a player that is moved loads again. A browser with `moveBefore` moves it as it is.
    const put = (node, before) => (host.moveBefore && node.parentNode === host ? host.moveBefore(node, before) : host.insertBefore(node, before));
    function place(ids, records) {
      const wantedIds = new Set(ids);
      nodes.forEach((node, id) => { node.hidden = !wantedIds.has(id); });
      let at = host.firstElementChild;
      ids.forEach((id, index) => {
        const node = nodes.get(id) || make(records[index]);
        while (at && at !== node && at.hidden) at = at.nextElementSibling;
        if (at === node) at = at.nextElementSibling; else put(node, at);
      });
    }

    function remember() {
      const url = new URL(location.href), [sort = '', way = ''] = chosen.split(':');
      const values = {
        find: text(), category: category.value, timeframe: timeframe.value === 'all' ? '' : timeframe.value,
        sort, dir: way, q: '', limit: '',  // The last two are of older addresses.
      };
      for (const [name, value] of Object.entries(values)) if (value) url.searchParams.set(name, value); else url.searchParams.delete(name);
      // Refused for a page on a disk, and by a browser that counts how often it is done.
      try { if (url.href !== location.href) history.replaceState(history.state, '', url); } catch { /* The list works all the same. */ }
    }

    // Without `words` nothing was asked for, and the list is as the build wrote it.
    function report(words, count, shown) {
      const linked = !words && inside;
      list.removeAttribute('aria-busy');
      problem.hidden = true;
      status.textContent = words || opening;
      clear.hidden = !text() && !filtered();
      pages.hidden = !linked;
      if (frame) frame.hidden = !shown;
      if (linked) more.drawn(0, 0); else more.drawn(shown, count);
      list.querySelectorAll('[data-sort-key]').forEach(button => {
        const [sort, way] = order.value.split(':'), head = button.closest('th');
        if (button.dataset.sortKey === sort) head.setAttribute('aria-sort', way === 'desc' ? 'descending' : 'ascending');
        else head.removeAttribute('aria-sort');
      });
    }
    // Where the reader is: at the search, or at the end of the list, beside the button that they pressed.
    function trouble(words, further) {
      problem.firstElementChild.textContent = words;
      part('explorer-retry').hidden = Boolean(further);
      if (further) { button.textContent = 'Try again'; button.parentElement.before(problem); } else options.after(problem);
      problem.hidden = false;
    }

    /** Below the list: the other lists that have something, and what can be done next. */
    function follow(question, all, known, found) {
      // An address that is nearly the one of a source is worth a look; a text that is only close is not.
      const near = explore.isAddress(question);
      const nodes = [], has = found.records.length > 0 && !found.close, about = sort => explore.find(known.rows, question, known.small, sort);
      const number = sort => {
        const {records, close} = answer(all.filter(record => record.kind === sort), {text: question, sort: MATCH}, about(sort));
        return close && !near ? 0 : records.length;
      };
      const line = text => { const node = document.createElement('p'); node.className = 'learn-list-also'; node.append(text); nodes.push(node); return node; };
      if (found.records.length && !found.letters && explore.lacks(about(''))) line(explore.lacks(about('')));
      const also = others.map(other => [other, number(other.kind)]).filter(([, count]) => count);
      if (also.length) {
        line(near && !about('').matches[0]?.strong ? 'Nearly the same address: ' : 'Also about this: ').append(...also.flatMap(([other, count], at) => {
          const link = document.createElement('a'), url = new URL(other.href, document.baseURI);
          url.searchParams.set('find', question);
          link.href = safeHref(url.href);
          link.textContent = `${count} ${count === 1 ? other.one : other.many}`;
          return at ? [', ', link] : [link];
        }));
      }
      const hidden = !found.records.length && filtered() ? number(kind) : 0;
      if (hidden) {
        const all = document.createElement('button');
        all.type = 'button';
        all.textContent = 'Clear the filters';
        all.addEventListener('click', () => { box.focus(); unfiltered(); });
        nodes.push(explore.offer(`${hidden} ${hidden === 1 ? one : many} without the filters`, 'The category or the time leaves nothing over.', all));
      } else nodes.push(...box.next(question, about(''), kind, has));
      below.replaceChildren(...nodes);
    }

    // Returns the first row that is new, or false when the catalog did not come. `further` is true for more
    // rows of the same answer.
    async function update(further) {
      const mine = ++turn, address = list.dataset.catalog, question = text();
      let all = null, known = null, lost = false;
      settle();
      remember();
      if (!untouched()) {
        if (!window.AI_LEARN_CATALOG || (question && !window.AI_LEARN_RECORDS)) {
          list.setAttribute('aria-busy', 'true');
          (further ? button : status).textContent = question ? 'Searching…' : 'Loading…';
          problem.firstElementChild.textContent = '';  // The same words are announced again only after a change.
        }
        try {
          all = await catalog(address);
        } catch {
          if (mine !== turn) return null;
          report('', total, written.length);
          trouble(`The list of all ${total} ${many} could not be loaded, so nothing was changed. Check your connection.`, further);
          pages.hidden = false;
          return false;
        }
        if (mine !== turn) return null;  // Something else was asked for meanwhile.
        if (question) {
          // What has the letters is known without the texts, so it is there at once.
          const {records} = window.AI_LEARN_RECORDS ? {records: []} : answer(all.filter(record => record.kind === kind), wanted());
          if (records.length) place(records.slice(0, more.of(records.length)).map(record => record.id), records);
          try { known = await explore.load(); } catch { lost = true; }
          if (mine !== turn) return null;
        }
      }
      const about = sort => (known ? explore.find(known.rows, question, known.small, sort) : undefined);
      const found = all && answer(all.filter(record => record.kind === kind), wanted(), about(kind)), records = found?.records;
      const ids = found ? records.slice(0, more.of(records.length)).map(record => record.id) : written;
      const fresh = ids.find(id => !nodes.has(id) || nodes.get(id).hidden);
      const state = explore.isAddress(question) && known ? (about('').matches[0]?.strong ? 'known' : 'new') : '';
      place(ids, records);
      report(!found ? '' : lost && !ids.length ? 'No title and no summary has these words.' : sentence(one, many, {...wanted(), address: state}, records.length, found.close),
        found ? records.length : total, ids.length);
      if (lost) trouble('Only titles and summaries were searched: the texts could not be loaded. Check your connection.', false);
      if (!known) below.replaceChildren(); else if (!further) follow(question, all, known, found);
      list.dispatchEvent(new CustomEvent('ai-learn-list-shown', {bubbles: true}));
      return fresh === undefined ? null : nodes.get(fresh);
    }
    const ask = () => { more.first(); update(); };
    const unfiltered = () => { category.value = ''; timeframe.value = 'all'; ask(); };
    /** The answer of a model instead of the list, if the reader chose that. */
    async function research() {
      const question = text();
      if (!question) return;
      try {
        const {rows, small} = await explore.load();
        if (text() === question) box.goes(question, explore.find(rows, question, small));
      } catch { /* The list says that the texts did not come. */ }
    }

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
    chosen = orders.includes(way) ? way : orders.find(value => value.startsWith(`${sort}:`)) || '';

    function open(expanded) {
      options.hidden = !expanded;
      toggle.setAttribute('aria-expanded', String(expanded));
    }
    settle();
    open(filtered() || Boolean(chosen));
    toggle.addEventListener('click', () => open(options.hidden));

    [form, options].forEach(controls => controls.addEventListener('focusin', () => { catalog(list.dataset.catalog).catch(() => {}); }, {once: true}));
    field.addEventListener('focus', () => { explore.load().catch(() => {}); }, {once: true});
    form.addEventListener('submit', event => { event.preventDefault(); box.close(); ask(); research(); });
    list.addEventListener('input', event => {
      if (event.isComposing || ![field, category, timeframe, order].includes(event.target)) return;
      if (event.target === order) chosen = order.value;
      ask();
    });
    field.addEventListener('compositionend', ask);
    clear.addEventListener('click', () => {
      field.value = '';
      box.focus();
      unfiltered();
    });
    part('explorer-retry').addEventListener('click', () => { box.focus(); update(); });
    list.querySelectorAll('[data-sort-key]').forEach(button => button.addEventListener('click', () => {
      const ways = orders.filter(value => value.startsWith(`${button.dataset.sortKey}:`));
      chosen = ways[(ways.indexOf(order.value) + 1) % ways.length];
      ask();
    }));
    box.whenReady(() => { if (text()) update(); });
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

  window.AI_LEARN_LISTS = Object.freeze({find, answer, sentence});
  document.querySelectorAll('[data-learn-explorer]').forEach(start);
  document.querySelectorAll('[data-card-list]').forEach(startCards);
})();
