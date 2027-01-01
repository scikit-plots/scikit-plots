/* The form with which a reader creates something: one for every kind of thing.
 *
 * It says in one line what is chosen, keeps what was typed, clears the form and takes that back. It sends nothing. The
 * script of a kind reads the answers and makes the request of them, so a new look of the form changes no request.
 *
 *   window.AI_LEARN_FORM
 *     answers(root, context)    the fields of a form or of a panel: {read, write, first, tell, over, show}
 *     bind(root, {...})         the form of a page: the same, with {form, keep, say, start, take}
 *
 * `context` is what generation-context.js gives for a form that asks what it is about.
 * The answers have the same names for every kind:
 *
 *   title      a title, or '' for one that the AI or the topic gives
 *   wish       what the reader wants, in own words
 *   standard   whether the standard text of the site goes along
 *   whom       {audiences, purposes, skills, roles}
 *   set        the settings of this kind: a value for each choice, true or false for each tick
 *   about      what it is about: snapshot() of generation-context.js
 *
 * One entry in the browser is for all forms of a site (`learn-form:v1:<site>`), so a wish that was typed for a video is there
 * when the reader takes a document. The settings are kept for each kind. An entry can be about many things and a medium about
 * one, so both are kept: a medium takes what was chosen last, and the others wait for the next entry.
 */
(() => {
  'use strict';
  const LENSES = {audiences: 'audience', purposes: 'purpose', skills: 'skill', roles: 'role'};
  // The longest text of a form has 48,000 characters, and each may need several as JSON.
  const MOST_KEPT = 1.5 * 1024 * 1024, MOST_FORMS = 20, MOST_BARE = 5;
  const one = (root, selector) => root?.querySelector?.(selector) || null;
  const all = (root, selector) => root?.querySelectorAll ? [...root.querySelectorAll(selector)] : [];
  const table = value => (value && typeof value === 'object' && !Array.isArray(value) ? value : {});
  const text = value => (typeof value === 'string' ? value : '');
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const words = input => String(input.closest('label')?.textContent || '').replace(/\s+/g, ' ').trim();
  const count = (number, what) => `${number.toLocaleString('en')} ${what}${number === 1 ? '' : 's'}`;

  /** The fields of a form. Whoever asks gets the answers, never a field. */
  function answers(root, context = null) {
    const wish = one(root, '[data-form-wish]'), title = one(root, '[data-form-title]'), standard = one(root, '[data-form-standard]');
    const settings = all(root, '[data-form-setting]'), adds = all(root, '[data-form-add]');
    const lens = name => all(root, `[data-form-${name}]`), key = (input, name) => input.getAttribute(`data-form-${name}`);
    const said = name => one(root, `[data-form-line="${name}"] [data-form-said]`);

    function read() {
      const set = {};
      for (const field of settings) {
        if (field.type === 'checkbox') set[field.dataset.formSetting] = field.checked;
        else if (field.checked) set[field.dataset.formSetting] = field.value;
      }
      return {
        title: title ? title.value.trim() : '', wish: wish ? wish.value : '', standard: Boolean(standard?.checked), set,
        whom: Object.fromEntries(Object.entries(LENSES).map(([group, name]) => [group, lens(name).filter(input => input.checked).map(input => key(input, name))])),
        about: context?.snapshot() || {},
      };
    }
    /** Set what is given, and nothing else. What this version of the page does not offer stays as it is. */
    function write(given) {
      const next = table(given), set = table(next.set), whom = table(next.whom);
      if (title && typeof next.title === 'string') title.value = next.title;
      if (wish && typeof next.wish === 'string') wish.value = next.wish;
      if (standard && typeof next.standard === 'boolean') standard.checked = next.standard;
      for (const field of settings) {
        const name = field.dataset.formSetting, value = set[name];
        if (field.type === 'checkbox') { if (typeof value === 'boolean') field.checked = value; }
        else if (settings.some(other => other.dataset.formSetting === name && other.value === value)) field.checked = field.value === value;
      }
      for (const [group, name] of Object.entries(LENSES)) {
        const wanted = Array.isArray(whom[group]) ? whom[group].map(String) : null, inputs = lens(name);
        // A group that needs a choice keeps the one it has when none of the given ones is offered.
        if (!wanted || (inputs[0]?.closest('[data-form-needed]') && !inputs.some(input => wanted.includes(key(input, name))))) continue;
        for (const input of inputs) input.checked = wanted.includes(key(input, name));
      }
      if (next.about) context?.restore(next.about);
      // Other words stand in the fields now: what was said about the last ones (readable.js) goes.
      for (const line of all(root, '.learn-field-note')) line.hidden = true;
      tell();
    }
    const first = read();

    /** What the lines say: the choices that matter most (`data-form-named`), and of the others what the reader changed. */
    function tell() {
      const now = read(), line = (name, parts) => { const node = said(name), all = parts.filter(Boolean).join(' · '); if (node && node.textContent !== all) node.textContent = all; };
      line('whom', Object.entries(LENSES).map(([group, name]) => {
        const inputs = lens(name), box = inputs[0]?.closest('fieldset');
        return box?.hasAttribute('data-form-named') || !same(now.whom[group], first.whom[group]) ? inputs.filter(input => input.checked).map(words).join(', ') || box?.dataset.formNone : '';
      }));
      line('settings', [
        title?.closest('[data-form-line]') && now.title ? `“${now.title}”` : '',
        ...settings.filter(field => field.type !== 'checkbox' && field.checked && (field.closest('[data-form-named]') || field.value !== first.set[field.dataset.formSetting])).map(words),
        ...[...settings.filter(field => field.type === 'checkbox'), standard].filter(Boolean).map(field => (field.checked === field.defaultChecked ? '' : field.dataset[field.checked ? 'formOn' : 'formOff'])),
      ]);
      const things = context?.chosen() || [], where = said('about');
      if (where && context) {
        where.dataset.formEmpty ??= where.textContent;
        line('about', [things.length > 1 ? `${things[0]} and ${things.length - 1} more` : things[0] || (context.policy === 'exclusive' && now.wish.trim() ? 'Only what you write below' : where.dataset.formEmpty)]);
        where.toggleAttribute('data-form-chosen', things.length > 0);
        one(root, '[data-form-line="about"] [data-form-verb]').textContent = things.length ? 'Change' : 'Choose';
      }
      // The names of the models come from the service, and the reader can change the model in the chat of the site, too.
      const model = one(root, '[data-generation-authority-label]'), service = one(root, '[data-studio-generation]');
      line('model', [model ? model.textContent.trim() : 'This site chooses the model', service?.dataset.state === 'test' || service?.hasAttribute('data-paused') ? one(service, 'strong')?.textContent : '']);
      for (const add of adds) add.setAttribute('aria-pressed', String(now.wish.includes(add.dataset.formAdd)));
      const room = one(root, '[data-form-room]'), most = Number(wish?.dataset.formMost) || 0, used = now.wish.trim().length;
      if (room) {
        room.hidden = !most || used <= most * 0.8;
        room.textContent = room.hidden ? '' : used > most ? `${count(used - most, 'character')} too many. Nothing is cut.` : `${used.toLocaleString('en')} of ${most.toLocaleString('en')} characters`;
        room.dataset.state = used > most ? 'over' : '';
      }
    }
    /** The first field that holds too much, or null: {field, by}. */
    function over() {
      for (const field of all(root, '[data-form-most]')) {
        const by = field.value.trim().length - Number(field.dataset.formMost);
        if (by > 0) return {field, by};
      }
      return null;
    }
    /** Bring a field into sight, with its tab and every line around it open, and put the keyboard there. */
    function show(field) {
      const node = typeof field === 'string' ? one(root, field) : field, tab = node?.closest('[data-generation-context-panel]');
      if (tab) context?.setActive(tab.dataset.generationContextPanel);
      for (let place = node?.closest('details'); place; place = place.parentElement.closest('details')) place.open = true;
      node?.focus();
    }

    // What a press opens comes into sight. A line that stands low in the window would open below it, or behind the main button.
    root.addEventListener('click', event => {
      const line = event.target.closest?.('summary')?.parentElement;
      // It is open after this press, not yet now.
      if (line) setTimeout(() => { if (line.open) line.scrollIntoView({block: 'nearest', behavior: window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'}); });
    });
    root.addEventListener('click', event => {
      const add = event.target.closest?.('[data-form-add]');
      if (!add || !wish) return;
      const sentence = add.dataset.formAdd, before = wish.value, at = before.indexOf(sentence);
      // The next press takes away this sentence with the space beside it, and nothing else.
      wish.value = at < 0 ? [before.trimEnd().replace(/[\p{L}\p{M}\p{N}]$/u, '$&.'), sentence].filter(Boolean).join(' ')
        : before.slice(0, at).replace(/ $/, '') + before.slice(at + sentence.length).replace(at ? '' : /^ /, '');
      wish.dispatchEvent(new Event('input', {bubbles: true}));
    });
    const more = one(root, '[data-form-more]');
    more?.addEventListener('click', () => {
      more.parentElement.setAttribute('data-form-all', '');
      one(root, '[data-form-late]').focus();
    });
    root.addEventListener('change', event => {
      const group = event.target.closest?.('[data-form-needed]'), note = one(group, '[data-form-note]');
      if (!group) return;
      const empty = !all(group, 'input').some(input => input.checked);
      if (empty) event.target.checked = true;
      if (note) note.textContent = empty ? 'One of them stays chosen. Choose another one first.' : '';
    });
    for (const act of ['input', 'change', 'ai-learn-context-change', 'ai-learn-studio-status']) root.addEventListener(act, tell);
    const model = one(root, '[data-generation-authority-label]');
    if (model && window.MutationObserver) new MutationObserver(tell).observe(model, {childList: true, characterData: true, subtree: true});
    tell();
    return {read, write, first, tell, over, show};
  }

  /** What an entry was about, for a medium: the thing that was chosen last. */
  function oneOf(many) {
    const {last} = many, chosen = table(last);
    const has = kind => (Array.isArray(many[`${kind}_ids`]) ? many[`${kind}_ids`] : []);
    const kind = ['topic', 'source'].find(name => name === chosen.kind) || ['topic', 'source'].find(name => has(name).length)
      || (text(many.url).trim() ? 'url' : text(many.prompt).trim() ? 'prompt' : '');
    const id = ['topic', 'source'].includes(kind) ? (kind === chosen.kind ? chosen.id : has(kind)[has(kind).length - 1]) : '';
    return {policy: 'exclusive', active: kind, topic_ids: kind === 'topic' ? [id] : [], source_ids: kind === 'source' ? [id] : [], url: text(many.url), prompt: text(many.prompt)};
  }
  /** What a medium was about, for an entry that is about nothing yet. */
  function manyOf(single) {
    const is = kind => single.active === kind, ids = kind => (is(kind) && Array.isArray(single[`${kind}_ids`]) ? single[`${kind}_ids`] : []);
    return {policy: 'composable', active: is('source') ? 'source' : 'topic', topic_ids: ids('topic'), source_ids: ids('source'), url: is('url') ? text(single.url) : '', prompt: is('prompt') ? text(single.prompt) : ''};
  }
  const isAbout = about => Boolean(about && (about.topic_ids?.length || about.source_ids?.length || about.part || text(about.url).trim() || text(about.prompt).trim()));

  const NOTHING = {title: '', wish: '', about: {active: '', topic_ids: [], source_ids: [], url: '', prompt: ''}};
  /** Whether a kept form has words of the reader, or a thing that was chosen. Settings alone are not worth an offer. */
  function begun(row) {
    const {title, wish, about} = table(row), {entry, media} = table(about);
    return Boolean(text(title).trim() || text(wish).trim() || isAbout(entry) || isAbout(media));
  }
  /** Whether a kept form has words of the reader. A link alone can choose a thing. */
  function written(row) {
    const {title, wish, about} = table(row);
    return [title, wish, ...Object.values(table(about)).flatMap(one => [table(one).url, table(one).prompt])].some(words => text(words).trim());
  }
  const newId = () => `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
  const setOf = ({set, standard}) => ({...set, ...(typeof standard === 'boolean' ? {standard} : {})});
  /** A day in words. */
  function day(at) {
    const date = new Date(at), now = new Date();
    if (Number.isNaN(date.getTime())) return 'before';
    if (date.toDateString() === now.toDateString()) return 'today';
    return `on ${date.toLocaleDateString('en', {month: 'long', day: 'numeric', ...(date.getFullYear() === now.getFullYear() ? {} : {year: 'numeric'})})}`;
  }

  /**
   * The form of a page. It speaks in one sentence beside its main button: `say(words, state)`, where `state` is idle, working,
   * success, warning or error.
   *
   * Each tab has a form of its own. It goes along from one kind to the next, and is there after a reload. What was written at
   * another time or in another tab is offered above the fields and never put in by itself: the wish for one subject is not the
   * wish for the next one.
   *
   * `missing` says what the request still needs, in words, or nothing, and `away` why the service cannot make it now. `before`
   * gives the form that a version until December 2026 saved for this kind, as answers with `at`, and `forgetBefore` takes it away. `spoke` is called before each new sentence.
   */
  function bind(root, {site = 'default', context = null, missing = () => '', away = () => '', before = () => null, forgetBefore = () => {}, spoke = () => {}} = {}) {
    const form = one(root, '[data-create-form]') || root, fields = answers(form, context);
    const kind = form.dataset.formKind, group = form.dataset.formGroup, other = group === 'entry' ? 'media' : 'entry', name = `learn-form:v1:${site}`;
    const sentence = one(form, '[data-generation-status-message]'), state = () => sentence?.dataset.state;
    const undo = one(form, '[data-form-undo]'), clear = one(form, '[data-form-clear]'), note = one(form, '[data-form-kept]'), left = one(form, '[data-form-left]'), only = one(form, '[data-form-only]');
    const kinds = one(form, '[data-form-line="kinds"]'), main = one(form, '[data-generation-submit]');
    // `me`: the form of this tab, or '' as long as it has none. `at` and `known`: when it was stored last, as far as this page
    // knows, and its answers then. `news`: the sentence tells what just happened, and stays until the reader changes something.
    let timer = 0, me = '', at = '', known = fields.first, news = false;

    // What the form says.
    /** A screen reader says the sentence whenever it is written, so the same one is written once. */
    function write(words, now) {
      if (!sentence) return;
      spoke();
      sentence.dataset.state = now;
      if (sentence.textContent !== words) sentence.textContent = words;
    }
    function say(words, now = 'idle') { news = true; write(words, now); }
    /** Something was done with the fields. What is being made at the same time is more important. */
    function report(words) { if (state() !== 'working') say(words); }
    /** What a press would do now. It is said before the press, and never over a message of something that is being made. */
    function rest() {
      if (state() === 'working') return;
      const gap = missing(), why = away(), service = one(root, '[data-studio-status-line]');
      news = false;
      write(gap || (why ? `${why} You can copy the request.` : `Ready: one request. Press “${main?.textContent.trim()}”. Nothing is published.`), 'idle');
      // The sentence below would say the same once more.
      if (service) service.hidden = Boolean(why) && (!gap || gap.startsWith(why));
    }

    // What the browser keeps: the last readers and settings, and a few forms with an id, the newest first.
    function kept() {
      try { const raw = localStorage.getItem(name); return raw && raw.length <= MOST_KEPT ? table(JSON.parse(raw)) : {}; } catch { return {}; }
    }
    const rows = old => (Array.isArray(old.forms) ? old.forms : []).filter(row => text(table(row).id) && begun(row));
    /** The forms that have room: the newest ones with words, and a few that only have a thing that was chosen. */
    function roomFor(forms) {
      let bare = 0, most = 0;
      return forms.filter(row => (written(row) ? (most += 1) <= MOST_FORMS : (bare += 1) <= MOST_BARE));
    }
    /**
     * False when this browser does not store it. When there is no room for all, one that has no words goes first, then the oldest
     * one. `gone` counts the forms with words that went.
     */
    let gone = 0;
    function store({forms, ...rest}) {
      let kept = roomFor(forms);
      for (;;) {
        const raw = JSON.stringify({...rest, forms: kept});
        try {
          if (raw.length <= MOST_KEPT) {
            localStorage.setItem(name, raw);
            gone = forms.filter(written).length - kept.filter(written).length;
            return localStorage.getItem(name) === raw;
          }
        } catch { /* It is full: once more with one form less. */ }
        const least = kept.map(written).lastIndexOf(false);
        if (kept.length < 2) return false;
        kept = kept.filter((_, at) => at !== (least > 0 ? least : kept.length - 1));
      }
    }
    const habits = ({whom, set, standard}) => ({whom, set, standard});
    const ofThisTab = () => { try { return text(sessionStorage.getItem(name)); } catch { return ''; } };
    /** From now on this is the form of this tab, as it stands in the fields. */
    function hold(id, when = '') {
      me = id; at = when; known = fields.read();
      try { sessionStorage.setItem(name, id); } catch { /* The next page begins with an empty form, and offers this one. */ }
    }
    const remark = words => { if (note && note.textContent !== words) note.textContent = words; };
    /** Whether the next form may push the oldest one out. */
    function tight() {
      try { return rows(kept()).filter(written).length >= MOST_FORMS || localStorage.getItem(name)?.length > MOST_KEPT * 0.8; } catch { return false; }
    }
    const resting = () => (tight() ? `Kept in this browser. There is room for ${MOST_FORMS} forms at most: a new one can push the oldest one out.` : 'Kept in this browser until you clear it.');
    /** Store what was changed here, and take over what another page changed meanwhile. False when this browser does not store it. */
    function keep() {
      clearTimeout(timer); timer = 0;
      const now = fields.read(), is = field => same(now[field], known[field]);
      if (Object.keys(now).every(is)) return true;
      // `when` is later than what it replaces: other pages see a change by its time, and two can come in one millisecond.
      const old = kept(), forms = rows(old), mine = forms.find(row => row.id === me) || {}, still = field => Boolean(mine.id) && is(field);
      const id = me || newId(), when = new Date(Math.max(Date.now(), (Date.parse(mine.at) || 0) + 1)).toISOString(), elsewhere = Boolean(mine.id) && text(mine.at) !== at;
      const done = store({
        whom: is('whom') && old.whom ? old.whom : now.whom,
        set: is('set') && is('standard') ? table(old.set) : {...table(old.set), [kind]: setOf(now)},
        forms: [{
          id, at: when, title: still('title') ? mine.title : now.title, wish: still('wish') ? mine.wish : now.wish,
          about: still('about') ? mine.about : {...table(mine.about), [group]: now.about, last: group}, whom: still('whom') ? mine.whom : now.whom,
          set: still('set') && still('standard') && table(mine.set)[kind] ? mine.set : {...table(mine.set), [kind]: setOf(now)},
        }, ...forms.filter(row => row !== mine)].filter(begun),
      });
      if (done) { hold(id, when); if (elsewhere) again(); else tellOne(); }
      remark(!done ? 'This browser does not keep the form. Stay on this page until you are done.'
        : gone ? 'Kept in this browser. There was no room for all forms, so the oldest one is gone.' : resting());
      return done;
    }
    const soon = () => { clearTimeout(timer); timer = setTimeout(keep, 250); };
    /** What stands in the fields makes room for something else. It is kept, also when another tab threw it out meanwhile. */
    function aside() {
      keep();
      const now = fields.read();
      if (begun({...now, about: {[group]: now.about}}) && !rows(kept()).some(row => row.id === me)) { known = habits(known); keep(); }
    }

    /**
     * What a form is about here. An entry can be about many things and a medium about one, so the last choice goes along. Words that
     * wait in the fields of a medium stay there. When the entry brings other words for the same field, the old ones are a `spare`
     * form of their own, so nothing is written over.
     */
    function aboutHere(row) {
      const about = table(table(row).about), own = table(about[group]), others = table(about[other]);
      if (about.last === group || !isAbout(others) || (group === 'entry' && isAbout(own))) return {about: own};
      if (group === 'entry') return {about: manyOf(others)};
      const next = oneOf(others), clash = ['url', 'prompt'].some(field => text(own[field]).trim() && text(next[field]).trim() && text(own[field]) !== text(next[field]));
      return {about: {...next, url: next.url || text(own.url), prompt: next.prompt || text(own.prompt)}, spare: clash ? own : null};
    }
    /** Make room for the words that would be written over. True when there was something to do. */
    function spareWords(row) {
      const {about, spare} = aboutHere(row);
      if (!spare) return false;
      const old = kept();
      return store({...old, forms: rows(old).flatMap(one => (one.id !== row.id ? [one]
        : [{...one, about: {...one.about, [group]: about, last: group}}, {id: newId(), at: one.at, title: '', wish: '', about: {[group]: spare, last: group}}]))});
    }
    /** Put a kept form into the fields, or an empty one. Its readers and settings are its own, else the last ones. */
    function put(row, old) {
      const from = table(row);
      const {standard = fields.first.standard, ...set} = table(table(from.set)[kind] || table(old.set)[kind]);
      fields.write({title: text(from.title), wish: text(from.wish), about: {...NOTHING.about, ...aboutHere(row).about}, whom: from.whom || old.whom, set, standard});
    }
    /** The form that an earlier version saved: a list of one or none, without an id. */
    function earlier() {
      const saved = before();
      return saved ? [{id: '', at: saved.at, title: saved.title, wish: saved.wish, about: {[group]: saved.about, last: group}, whom: saved.whom, set: {[kind]: setOf(saved)}}] : [];
    }
    /** The form that comes after the one of this tab, from the newest to the oldest and around, or null. */
    function another() {
      const list = [...rows(kept()), ...earlier()], at = list.findIndex(row => me && row.id === me), next = list[(at + 1) % list.length];
      return next && next !== list[at] ? next : null;
    }
    /** A medium takes one of the things that an entry is about, and says so as long as nothing else is chosen here. */
    function tellOne() {
      const about = table(rows(kept()).find(row => row.id === me)?.about), {topic_ids: topics, source_ids: sources, url, prompt} = table(about.entry);
      const many = [...(topics || []), ...(sources || []), text(url).trim(), text(prompt).trim()].filter(Boolean).length;
      if (only) only.hidden = about.last !== 'entry' || many < 2;
    }
    function offer() {
      const row = another();
      tellOne();
      if (!left) return;
      left.hidden = !row;
      if (row) one(left, '[data-form-left-said]').textContent = `You ${row.id ? 'wrote something' : 'saved a form'} here ${day(row.at)}.`;
    }
    /** What stands in the fields is a form of its own now. False when this browser does not store it. */
    function begin() { me = ''; known = habits(known); const done = keep(); offer(); return done; }
    /** Fill the form with other answers, such as those of an earlier result. */
    function take(answers, said) { aside(); fields.write({...NOTHING, ...answers}); begin(); say(said); }

    /** The form of this tab, as it was kept. */
    function again() {
      let old = kept(), row = rows(old).find(row => row.id === me);
      if (row && spareWords(row)) { old = kept(); row = rows(old).find(row => row.id === me); }
      put(row, old);
      at = text(row?.at); known = fields.read(); offer(); rest(); remark(resting());
    }
    /** Another page may have changed something. The same form shows the same everywhere, so nobody goes on with old words. */
    function catchUp() {
      const row = rows(kept()).find(row => row.id === me);
      if (!row && at && begun({...known, about: {[group]: known.about}})) remark('Not kept any more: another page deleted it, or needed the room. It is kept again as soon as you change something.');
      if (!row || text(row.at) === at) { offer(); return; }
      if (timer) keep();
      again();
    }
    const things = ({topic_ids, source_ids, url, prompt, part = null}) => [topic_ids, source_ids, url, prompt, part];
    /** The page is opened. `bring` fills in what a link brought, and tells whether it did. */
    function start(bring = () => false) {
      me = ofThisTab(); again();
      // The address of a page that is loaded again still has what the link brought.
      let how = '';
      try { how = performance.getEntriesByType('navigation')[0]?.type; } catch { /* Then somebody followed a link. */ }
      if (me && ['reload', 'back_forward'].includes(how)) return;
      const was = fields.read();
      fields.write(NOTHING);
      const brought = bring(), now = fields.read();
      // A link to what the form is about already changes nothing.
      if (!brought || (!now.wish && same(things(now.about), things(was.about)))) { fields.write(was); rest(); return; }
      // Anybody can write a link to a form. Words that came with one are somebody else's, so the page asks to read them.
      const from = document.referrer || '', words = now.wish || text(now.about.url);
      begin();
      if (from.startsWith(`${window.location.origin}/`)) say('Filled in from the page you came from.');
      else if (words) say(`These words came with a link${from ? ' from another site' : ''}. Read them before you send them.`, 'warning');
      else say('Filled in from the link that you opened.');
    }

    for (const act of ['input', 'change', 'ai-learn-context-change']) form.addEventListener(act, () => { soon(); rest(); });
    // The service answered: what a press would do is known better now.
    form.addEventListener('ai-learn-studio-status', () => { if (state() === 'idle' && !news) rest(); });
    // On a wide screen all kinds are in sight. On a phone they are one line, like every other choice.
    const wide = window.matchMedia?.('(min-width: 720px)'), spread = () => { if (kinds) kinds.open = Boolean(wide?.matches); };
    wide?.addEventListener?.('change', spread); spread();
    // Whoever leaves the page right after a letter does not lose it.
    const flush = () => { if (timer) keep(); };
    window.addEventListener('pagehide', flush);
    document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'hidden') flush(); });
    window.addEventListener('storage', event => { if (event.key === name) catchUp(); });
    // An earlier page of this tab, out of the memory of the browser. The next page may have begun another form.
    window.addEventListener('pageshow', () => {
      const id = ofThisTab();
      if (id && id !== me) { me = id; again(); } else catchUp();
    });
    // A browser sends a form at Enter in a field, also on a tick. Here only the button sends, and a tick is ticked.
    form.addEventListener('keydown', event => {
      const field = event.target;
      if (event.key !== 'Enter' || field.tagName !== 'INPUT') return;
      event.preventDefault();
      if (['checkbox', 'radio'].includes(field.type) && !event.repeat) field.click();
    });
    // What was left: open it, or delete it. The second press of a double click would be about the next one.
    const about = one(form, '[data-form-line="about"] > summary'), openLeft = one(form, '[data-form-open]');
    /** The buttons are gone when nothing else is left. The next line takes the keyboard then: a field would bring up the keys of a phone. */
    function goOn() { offer(); if (left.hidden) about?.focus(); }
    openLeft?.addEventListener('click', event => {
      if (event.detail > 1) return;
      aside();
      let row = another();
      if (row?.id && spareWords(row)) row = rows(kept()).find(one => one.id === row.id);
      if (row) {
        put(row, kept());
        if (row.id) hold(row.id, text(row.at)); else if (begin()) forgetBefore();
        report('This is what you left here.');
      }
      goOn();
    });
    // What Undo takes back, the last press first. It is gone with the page. Somebody may have gone on with the form that comes
    // back, here or in another tab: then both stay, and this one gets an id of its own.
    const steps = [], free = (id, forms) => (id && id !== me && !forms.some(row => row.id === id) ? id : newId());
    function undone(words, takeBack) { steps.push(takeBack); if (undo) undo.hidden = false; report(`${words} Press Undo to get it back.`); }
    one(form, '[data-form-delete]')?.addEventListener('click', event => {
      if (event.detail > 1) return;
      const row = another(), old = kept();
      if (row) {
        if (row.id) store({...old, forms: rows(old).filter(other => other.id !== row.id)}); else forgetBefore();
        undone('Deleted.', () => {
          // It comes right after the form of this tab, so it is offered at once.
          const now = kept(), forms = rows(now);
          store({...now, forms: [...forms.filter(other => other.id === me), {...row, id: free(row.id, forms)}, ...forms.filter(other => other.id !== me)]});
          offer(); report('It is back.'); openLeft.focus();
        });
      }
      goOn();
    });
    // The first press of a double click can move the line of buttons, so the second one lands here. It clears nothing, and the keyboard stays.
    clear?.addEventListener('mousedown', event => { if (event.detail > 1) event.preventDefault(); });
    clear?.addEventListener('click', event => {
      if (event.detail > 1) return;  // See above.
      aside();
      const old = kept(), row = rows(old).find(other => other.id === me), was = {me, at, answers: fields.read()};
      if (!row && same(was.answers, fields.first)) report(steps.length ? 'The form is empty. Press Undo to get it back.' : 'The form is empty already.');
      else {
        fields.write({...fields.first, ...NOTHING}); hold(newId());
        store({whom: known.whom, set: {...table(old.set), [kind]: setOf(known)}, forms: rows(old).filter(other => other !== row)});
        undone('The form is empty again.', () => {
          // What was typed since then is a form of its own, and is offered.
          const now = kept(), forms = rows(now), id = free(was.me, forms);
          store({whom: old.whom, set: {...table(now.set), [kind]: table(old.set)[kind]}, forms: row ? [{...row, id}, ...forms] : forms});
          fields.write(was.answers); hold(id, was.at);
          offer(); report('Everything is back.'); fields.show('[data-form-wish]');
        });
      }
      offer(); fields.show('[data-form-wish]');
    });
    undo?.addEventListener('click', () => {
      aside();
      const step = steps.pop();
      undo.hidden = !steps.length;
      step?.();
    });
    return {...fields, form, keep, say, rest, start, take};
  }

  window.AI_LEARN_FORM = {answers, bind};
})();
