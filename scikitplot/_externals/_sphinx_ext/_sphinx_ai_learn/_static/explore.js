/* Explore a topic: find records of AI Learn, and have a question answered from them.
 *
 * A question in ordinary words finds the records that are about it, the best one first, and then
 * what the best one is linked to. The search runs in the page and asks no model. It knows no
 * subject: what counts is how rare a word is among the records of this site. A word that most
 * records have says little, and one that no record has is named to the reader. The small words of a
 * question (how, which) come with the records, for the language of the site.
 *
 * Research goes to the best record and has the answer written there (answer.js), so an answer always
 * belongs to a page with sources. Without a record there is no answer, but a way to start the topic.
 *
 * Recent shows the questions that the reader had answered. They are the entries of answer.js, on this
 * device. A search leaves nothing behind.
 *
 *   window.AI_LEARN_EXPLORE
 *     find(rows, question, small)   what the records have for a question
 *     load()                        {rows, small}: all records of the site, read once
 *     handedOver(question)          whether the page before this one sent the reader here to ask it
 */
(() => {
  'use strict';
  const PATIENCE = 10000, MATCHES = 8, LINKED = 6, STRONG = 0.5, NEAR = 0.1, SEEN = 20, HANDED = 'learn-ask:v1';

  // The words of a text ----------------------------------------------------------------------

  // Capital letters, accents and the Turkish dotless i make no difference.
  const fold = value => /^[\x00-\x7f]*$/.test(value ?? '') ? String(value ?? '').toLowerCase() : unaccented(value);
  const unaccented = value => String(value).normalize('NFKD').replace(/\p{M}+/gu, '').toLowerCase().normalize('NFKD').replace(/\p{M}+/gu, '').replace(/ı/g, 'i');
  const RUN = /[\p{L}\p{N}]+/gu;
  // These scripts put no space between words; the browser knows where one ends.
  const SPACELESS = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Thai}\p{Script=Lao}\p{Script=Khmer}\p{Script=Myanmar}]/u;
  function words(text) {
    const folded = fold(text);
    if (SPACELESS.test(folded) && typeof Intl.Segmenter === 'function') {
      return [...new Intl.Segmenter(undefined, {granularity: 'word'}).segment(folded)].filter(part => part.isWordLike).map(part => part.segment);
    }
    return folded.match(RUN) || [];
  }
  /** 1 for the same word, less for one with a longer end (tree, trees) and for one with the same stem
   *  (calibrated, calibration), 0 for another word. */
  function alike(one, other) {
    if (one === other) return 1;
    let same = 0;
    while (same < one.length && one[same] === other[same]) same += 1;
    const longer = Math.max(one.length, other.length);
    if (same < 3 || same < 0.7 * longer) return 0;
    return same === Math.min(one.length, other.length) && longer - same <= 2 ? 0.9 : 0.7;
  }

  // Finding ------------------------------------------------------------------------------------

  const indexed = new WeakMap();
  /**
   * Where each word stands, made once for a list of records: `words` leads from a word to pairs of a
   * record and how often it is there, one after the other. A title counts more than a text. `names`
   * are the words of titles, summaries and categories, and `lengths` how much each record holds.
   */
  function indexOf(records) {
    let index = indexed.get(records);
    if (index) return index;
    index = {words: new Map(), names: new Set(), lengths: []};
    records.forEach((record, at) => {
      const count = new Map();
      let length = 0;
      const add = (text, weight, name) => {
        for (const word of words(text)) { count.set(word, (count.get(word) || 0) + weight); length += weight; if (name) index.names.add(word); }
      };
      add(record.title, 4, true); add(record.summary, 2, true); add((record.categories || []).join(' '), 1, true);
      for (const [title, body] of record.parts || []) { add(title, 1); add(body, 1); }
      for (const [word, often] of count) {
        if (!index.words.has(word)) index.words.set(word, []);
        index.words.get(word).push(at, often);
      }
      index.lengths.push(length);
    });
    indexed.set(records, index);
    return index;
  }
  const place = address => fold(address).trim().replace(/^https?:\/\/(www\.)?/, '').replace(/#.*$/, '').replace(/\/$/, '');
  const isAddress = text => /^https?:\/\/\S+$/i.test(String(text).trim());

  /**
   * What the records of the site have for a question.
   *
   * `matches`: the records, best first, each {record, share, strong}. `share` says how much of the
   * question a record has, from 0 to 1, and a rare word is more of it than a common one; a record
   * with half of it is `strong`, and one with less than a tenth is left out. `linked`: records that belong to a strong best match. `missing`:
   * the words that no record has. `small`: words that name nothing.
   */
  function find(records, question, small = []) {
    const none = {matches: [], linked: [], missing: []};
    if (isAddress(question)) {
      const wanted = place(question), record = records.find(row => row.url && place(row.url) === wanted);
      return record ? {matches: [{record, share: 1, strong: true}], linked: linkedTo(records, record, []), missing: []} : none;
    }
    const written = new Map();
    for (const part of String(question).match(RUN) || []) for (const word of words(part)) if (!written.has(word)) written.set(word, words(part).length > 1 ? word : part);
    if (!written.size || !records.length) return none;
    const skip = new Set(small.flatMap(words)), naming = [...written.keys()].filter(word => !skip.has(word));
    const {words: index, names, lengths} = indexOf(records), usual = lengths.reduce((sum, length) => sum + length, 0) / records.length || 1;
    const terms = (naming.length ? naming : [...written.keys()]).map(word => {
      const found = new Map();
      let named = false;
      const take = (other, like) => {
        named = named || names.has(other);
        const places = index.get(other);
        for (let at = 0; at < places.length; at += 2) {
          const now = found.get(places[at]) || {often: 0, like: 0};
          found.set(places[at], {often: now.often + like * places[at + 1], like: Math.max(now.like, like)});
        }
      };
      for (const other of index.keys()) { const like = alike(word, other); if (like) take(other, like); }
      // A word of a title or a summary names a subject. One that stands only inside texts can be a small
      // word of a language that has no list, so it counts for half. A site is part of a larger world: with
      // SEEN more records than there are, one record is enough to tell a rare word from a common one.
      const rare = (named || !found.size ? 1 : 0.5) * Math.log(1 + (records.length + SEEN - found.size + 0.5) / (found.size + 0.5));
      return {word, found, rare};
    });
    const missing = terms.filter(term => !term.found.size).map(term => written.get(term.word));
    const all = terms.reduce((sum, term) => sum + term.rare, 0), marks = new Map();
    for (const {found, rare} of terms) {
      found.forEach(({often, like}, at) => {
        const mark = marks.get(at) || {share: 0, score: 0, hits: 0, sure: false};
        mark.share += rare * like / all; mark.hits += 1; mark.sure = mark.sure || like > 0.7;
        mark.score += rare * often * 2.2 / (often + 1.2 * (0.25 + 0.75 * lengths[at] / usual));
        marks.set(at, mark);
      });
    }
    // One word that is only similar does not make a record the right one.
    const matches = [...marks].filter(([, {share}]) => share >= NEAR).map(([at, {share, score, hits, sure}]) => ({record: records[at], share, at, score: score * share, strong: share >= STRONG && (hits > 1 || sure)}))
      .sort((a, b) => b.strong - a.strong || b.score - a.score || a.at - b.at);
    const near = matches.filter(match => match.strong === matches[0].strong && match.score >= 0.35 * matches[0].score).slice(0, MATCHES);
    return {matches: near, linked: near[0]?.strong ? linkedTo(records, near[0].record, near.map(match => match.record.id)) : [], missing};
  }
  function linkedTo(records, record, except) {
    const wanted = new Set(record.related || []), order = ['source', 'topic', 'problem'], rank = row => (order.indexOf(row.kind) + 1) || order.length + 1;
    return records.filter(row => wanted.has(row.id) && !except.includes(row.id)).sort((a, b) => rank(a) - rank(b)).slice(0, LINKED);
  }

  // The records, and the way to another page ---------------------------------------------------

  const form = document.querySelector('[data-topic-search]');
  // The web, or the disk when this page is on it. Never javascript: or data:.
  function safeHref(value, base) {
    if (typeof value !== 'string' || !value || value === '#') return '';
    try {
      const url = new URL(value, base || document.baseURI);
      return ['http:', 'https:', location.protocol].includes(url.protocol) ? url.href : '';
    } catch { return ''; }
  }
  let arriving = null;
  function load() {
    arriving = arriving || new Promise((resolve, reject) => {
      const address = safeHref(form?.dataset.records), script = document.createElement('script');
      const done = () => {
        clearTimeout(late);
        const made = window.AI_LEARN_RECORDS;
        if (Array.isArray(made?.rows)) {
          const root = new URL('..', address);
          resolve({small: made.small || [], rows: made.rows.map(row => ({...row, href: safeHref(row.href, root), page: Boolean(row.page)}))});
          return;
        }
        arriving = null; script.remove(); reject(new Error('The records did not arrive.'));
      };
      const late = setTimeout(done, PATIENCE);
      if (!address || window.AI_LEARN_RECORDS) { done(); return; }
      script.onload = script.onerror = done; script.src = address;
      document.head.append(script);
    });
    return arriving;
  }
  /** Only a press asks a model. This one was on another page, so it is told to the next, and once. */
  function handOver(question, href) {
    try { sessionStorage.setItem(HANDED, question); } catch { /* That page offers a button instead. */ }
    window.location.assign(`${href.split('#')[0]}#ask=${encodeURIComponent(question)}`);
  }
  function handedOver(question) {
    try {
      const given = sessionStorage.getItem(HANDED);
      sessionStorage.removeItem(HANDED);
      return given !== null && given === question;
    } catch { return false; }
  }
  window.AI_LEARN_EXPLORE = {find, load, handedOver};
  if (!form) return;

  // The box ------------------------------------------------------------------------------------

  const field = form.elements.q, mode = form.elements.mode, results = form.querySelector('[data-search-results]');
  const says = form.querySelector('[data-explore-says]'), recent = form.querySelector('[data-recent]');
  let site = '';
  try { site = JSON.parse(form.closest('[data-learn-page]').querySelector('.learn-page-data').textContent).site_id || 'default'; } catch { /* No list of questions then. */ }
  const make = (tag, className = '', text = '') => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  };
  const button = (text, press, className = '') => {
    const node = make('button', className, text);
    node.type = 'button'; node.addEventListener('click', press);
    return node;
  };
  const link = (text, href, className = '') => {
    const node = make(href ? 'a' : 'span', className, text);
    if (href) node.href = href;
    return node;
  };
  const clean = text => String(text || '').replace(/\s+/g, ' ').trim();
  const hasService = () => Boolean(window.AI_LEARN_TEXT_GENERATION_API?.chatEndpoint?.());
  const quoted = list => list.map(word => `“${word}”`).join(', ').replace(/, ([^,]*)$/, ' or $1');
  const plural = (number, one) => `${number} ${one}${number === 1 ? '' : 's'}`;

  function entry(record) {
    const node = make('li', 'learn-explore-row'), summary = clean(record.summary);
    node.append(link(record.title, record.href, 'learn-explore-title'), make('span', 'learn-explore-kind', record.called || record.kind));
    if (summary) node.append(make('p', '', summary.length > 180 ? `${summary.slice(0, 180).replace(/\s+\S*$/, '')}…` : summary));
    return node;
  }
  function list(records) { const node = make('ul', 'learn-explore-list'); node.append(...records.map(entry)); return node; }
  function offer(title, text, act) {
    const node = make('div', 'learn-explore-offer'), words = make('p');
    words.append(make('strong', '', title), make('span', 'learn-meta', text));
    node.append(words, act);
    return node;
  }
  /** The page where an answer belongs: a record with sources and room for questions. For a film or a
   *  picture that is the topic it is linked to, if there is one. */
  function homeOf(found) {
    const strong = found.matches.filter(match => match.strong).map(match => match.record).filter(record => record.page);
    const linked = strong.length ? found.linked.filter(record => record.page) : [];
    return strong.find(record => ['topic', 'problem', 'source'].includes(record.kind)) || linked.find(record => record.kind === 'topic') || strong[0] || null;
  }
  function research(question, record) {
    const here = record.href.split('#')[0] === window.location.href.split('#')[0].split('?')[0];
    if (here && window.AI_LEARN_ANSWERS?.ask) window.AI_LEARN_ANSWERS.ask(question); else handOver(question, record.href);
  }

  function show(question, found) {
    const nodes = [], home = homeOf(found), strong = Boolean(found.matches[0]?.strong), source = isAddress(question);
    if (found.missing.length && !source) nodes.push(make('p', 'learn-meta', `No record has ${quoted(found.missing)}.`));
    if (found.matches.length) nodes.push(list(found.matches.map(match => match.record)));
    if (found.linked.length) nodes.push(make('h3', 'learn-explore-head', `Linked to “${found.matches[0].record.title}”`), list(found.linked));
    if (strong && home && !source && hasService()) {
      nodes.push(offer('Want an answer instead of a list?', `AI writes it from these records and names them. It opens on “${home.title}”.`,
        button('Research this question', () => research(question, home), 'learn-primary')));
    }
    if (!strong) {
      const topic = safeHref(source ? form.dataset.newSource : form.dataset.newTopic);
      if (topic) {
        nodes.push(source ? offer('Add this source', 'The address is filled in. You describe the source, and the maintainers check it.', link('Create a source', `${topic}#address=${encodeURIComponent(question)}`, 'learn-explore-go'))
          : offer('Start this topic', 'Your question is filled in. AI helps you to write the page, and the maintainers check it.', link('Create a topic', `${topic}#idea=${encodeURIComponent(question)}`, 'learn-explore-go')));
      }
      const whole = safeHref(form.getAttribute('action'));
      if (whole && !source) nodes.push(offer('Search the whole site', 'All pages, not only the records of AI Learn.', link('Search the site', `${whole}?q=${encodeURIComponent(question)}`, 'learn-explore-go')));
    }
    results.replaceChildren(...nodes);
    says.textContent = strong ? `${plural(found.matches.length, 'record')} found.`
      : source ? 'This address is not one of the sources yet.'
        : found.matches.length ? 'No record is about all of this. These come closest:' : 'AI Learn has nothing about this yet, so there is no answer to give.';
  }
  let turn = 0;
  async function search(event) {
    event?.preventDefault();
    const question = clean(field.value).slice(0, 600), mine = ++turn;
    closeRecent();
    if (!question) { field.value = ''; form.reportValidity?.(); return; }  // The browser says it in the reader's language.
    results.replaceChildren(); says.textContent = 'Searching…';
    let all;
    try { all = await load(); } catch {
      if (mine !== turn) return;
      says.textContent = 'The records could not be loaded. Check your connection.';
      results.replaceChildren(button('Try again', () => search()));
      return;
    }
    if (mine !== turn) return;
    const found = find(all.rows, question, all.small), home = homeOf(found);
    if (mode.value === 'research' && home && hasService() && !isAddress(question)) { says.textContent = `Opening the answer on “${home.title}”…`; research(question, home); return; }
    show(question, found);
  }
  form.addEventListener('submit', search);

  // A choice between two ways is one only where a model can answer.
  const ways = form.querySelector('[data-explore-mode]');
  function choices() { ways.hidden = !hasService(); if (ways.hidden) mode.value = 'search'; }
  choices();
  for (const event of ['ai-assistant-model-api-ready', 'ai-assistant-endpoint-api-ready', 'load']) window.addEventListener(event, choices);

  // Recent -------------------------------------------------------------------------------------

  const FEW = 6;
  let whole = false, asking = 0;
  /** "27 minutes ago", in the reader's language. */
  function ago(date) {
    const seconds = (Date.parse(date) - Date.now()) / 1000, steps = [[60, 'second'], [60, 'minute'], [24, 'hour'], [7, 'day'], [4.35, 'week'], [12, 'month'], [Infinity, 'year']];
    let value = seconds;
    for (const [size, unit] of steps) {
      if (Math.abs(value) < size) return unit === 'second' ? 'just now' : new Intl.RelativeTimeFormat(document.documentElement.lang || undefined, {numeric: 'auto'}).format(Math.round(value), unit);
      value /= size;
    }
    return '';
  }
  async function questions() {
    const kept = window.AI_LEARN_DRAFTS;
    if (!kept?.across || !site) return [];
    let rows = [], records = [];
    try { rows = await kept.across(site, 'answers'); } catch { return []; }
    if (!rows.length) return [];
    try { records = (await load()).rows; } catch { return []; }
    const byId = new Map(records.map(record => [record.id, record])), seen = new Set();
    // Two versions of an answer are one question. A question whose page is gone cannot be opened.
    return rows.filter(row => {
      const key = `${row.about}\n${row.request}`, record = byId.get(row.about);
      if (seen.has(key) || !record?.page) return false;
      seen.add(key); row.record = record;
      return true;
    });
  }
  function question(row) {
    const node = make('li'), open = link('', `${row.record.href}#ask=${encodeURIComponent(row.request)}`);
    open.append(make('span', 'learn-recent-question', row.request), make('span', 'learn-recent-about', row.record.title), make('time', 'learn-recent-time', ago(row.created_at)));
    open.title = row.request;
    open.addEventListener('click', () => closeRecent());
    node.append(open);
    return node;
  }
  const closeRecent = () => { asking += 1; recent.hidden = true; whole = false; };
  async function openRecent() {
    if (field.value.trim()) { closeRecent(); return; }
    const mine = ++asking;
    const rows = await questions();
    if (mine !== asking || field.value.trim()) return;
    if (!rows.length) { recent.hidden = true; return; }
    const head = make('div', 'learn-recent-head'), nodes = [head];
    head.append(make('span', 'learn-recent-name', whole ? 'My questions' : 'Recent'));
    if (!whole && rows.length > FEW) head.append(button(`Show all ${rows.length}`, () => { whole = true; openRecent(); }, 'learn-recent-all'));
    if (whole) {
      const days = new Map(), day = row => new Date(row.created_at).toLocaleDateString(document.documentElement.lang || undefined, {weekday: 'long', day: 'numeric', month: 'long'});
      rows.forEach(row => days.set(day(row), [...(days.get(day(row)) || []), row]));
      for (const [name, those] of days) { const items = make('ul'); items.append(...those.map(question)); nodes.push(make('p', 'learn-recent-day', name), items); }
    } else { const items = make('ul'); items.append(...rows.slice(0, FEW).map(question)); nodes.push(items); }
    nodes.push(make('p', 'learn-meta', 'Your answered questions, only on this device. Each can be deleted on its page.'));
    recent.replaceChildren(...nodes);
    recent.hidden = false;
    if (whole) recent.querySelector('a')?.focus();
  }
  field.addEventListener('focus', () => { if (recent.hidden) openRecent(); });
  field.addEventListener('click', () => { if (recent.hidden) openRecent(); });
  field.addEventListener('input', () => openRecent());
  form.addEventListener('keydown', event => {
    if (event.key !== 'Escape' || recent.hidden) return;
    // It closes the list and nothing else. The field opens it with the focus, so it is closed after that.
    event.preventDefault(); field.focus(); closeRecent();
  });
  // A press on the list leaves the focus in the field: some browsers give it to nothing, and the list would go before the press counts.
  recent.addEventListener('mousedown', event => event.preventDefault());
  form.addEventListener('focusout', () => setTimeout(() => {
    const at = document.activeElement;
    if (!recent.hidden && at !== field && !recent.contains(at)) closeRecent();
  }, 0));
})();
