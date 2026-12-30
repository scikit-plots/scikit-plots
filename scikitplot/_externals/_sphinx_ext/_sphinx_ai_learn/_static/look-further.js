/* Where a reader can look further for a title: the records of this site that are about it, and the search pages that the site chose
 * (ai_learn_look_further, _searches.py). The page makes every link from the title. No model is asked, because a model invents addresses.
 *
 * window.AI_LEARN_LOOK_FURTHER = {
 *   show(root, title)     fills the part (look-further.html) for a title, or hides it for ''
 *   links(rows, title)    the search pages of the site for one title: rows of {name, href}
 * }
 * Nothing leaves the page before a press. The records are read once, when the first title is shown.
 */
(() => {
  'use strict';
  const MOST = 5, one = (root, name) => root?.querySelector(`[data-look-${name}]`);
  /** The same address as search_links() in _searches.py: encodeURIComponent leaves five signs as they are, Python does not. */
  function links(rows, title) {
    const words = encodeURIComponent(title.replace(/\p{Surrogate}/gu, '')).replace(/[!'()*]/g, sign => `%${sign.charCodeAt(0).toString(16).toUpperCase()}`);
    return rows.map(({name, url}) => ({name, href: url.replace('{title}', () => words)}));
  }
  function linkTo(text, href, away) {
    const node = document.createElement('a'), words = document.createElement('bdi');
    node.href = href;
    words.textContent = text;
    node.append(words);
    if (away) { node.target = '_blank'; node.rel = 'noopener noreferrer'; node.append(' ↗'); }
    return node;
  }
  const inLine = nodes => nodes.flatMap((node, at) => (at ? [' · ', node] : [node]));

  const shown = new WeakMap();
  async function show(root, title) {
    if (!root) return;
    const words = String(title || '').trim();
    if (shown.get(root) === words) return;
    shown.set(root, words);
    root.hidden = !words;
    if (!words) return;
    let pages = [];
    try { pages = JSON.parse(root.dataset.lookSearches || '[]'); } catch { /* A template of a site can have another form. */ }
    const away = one(root, 'away'), here = one(root, 'here');
    if (away) {
      away.hidden = !pages.length;
      one(root, 'title').textContent = words;
      one(root, 'links').replaceChildren(...inLine(links(pages, words).map(({name, href}) => linkTo(name, href, true))));
    }
    if (!here) return;
    const explore = window.AI_LEARN_EXPLORE;
    here.textContent = 'Searching…';
    let said;
    try {
      const all = await explore.load(), found = explore.find(all.rows, words, all.small).matches.filter(match => match.strong && match.record.href).map(match => match.record);
      // A page with this very title comes first and says so: two pages about one thing help nobody.
      const isSame = record => record.title.localeCompare(words, undefined, {sensitivity: 'base'}) === 0, rows = [...found.filter(isSame), ...found.filter(record => !isSame(record))].slice(0, MOST);
      said = rows.length ? inLine(rows.map(record => { const node = linkTo(record.title, record.href); return isSame(record) ? [node, ' (the same title)'] : [node]; })).flat() : ['nothing about this yet.'];
    } catch { said = ['the records could not be read. Load the page again to try it once more.']; }
    // Another title can have come meanwhile.
    if (shown.get(root) === words) here.replaceChildren(...said);
  }
  window.AI_LEARN_LOOK_FURTHER = {show, links};
})();
