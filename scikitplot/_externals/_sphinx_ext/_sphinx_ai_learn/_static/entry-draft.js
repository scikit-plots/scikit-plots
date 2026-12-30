/* What a new entry is asked for, and how the answer becomes a draft: a title and the overview, or a title and an instruction.
 * The other parts of a page come later, one by one, from its own page (section-generation.js).
 *
 * window.AI_LEARN_ENTRY_DRAFT = {
 *   ask(kind, title)                   the words that tell a model what to write; title is the one that the reader typed, or ''
 *   extras(kind, gaps, questions)      the same for the two ticks of the settings; '' without one
 *   read(kind, reply, {title, url})    {draft, aside}: the draft that an answer holds, and the words that stood around it, or ''. A text
 *                                      that somebody waited or paid for is never refused for its form or its length
 *   problem(draft)                     why this draft cannot be sent as it is: what is empty or too long, or ''
 *   parts(draft)                       what a reader can read and change: rows of {key, label, value, list, needed, most, line}
 *   change(draft, title, values)       the draft with other words; values has the text of each key. An error says what is missing
 *   text(draft)                        the whole draft as Markdown, without its title
 * }
 * It knows no page and no service. A text is read with text.js, so a draft and a published page have the same rules.
 */
(() => {
  'use strict';
  const MOST = {title: 200, body: 50000, description: 2000, instruction: 16000}, SUMMARY = 300;
  /** The part of a record that holds its overview, for each kind, and its name on the page (SUMMARY_SECTION and the sections in _registry.py). */
  const OVERVIEW = {topic: ['summary', 'Overview'], problem: ['statement', 'Statement'], source: ['overview', 'Overview']};
  const CONTRACT = {'topic-prompt': 'learn.topic-prompt-draft.v1', skill: 'learn.skill-draft.v1'}, RECORD = 'learn.record-creation-draft.v1';
  const LISTS = {evidence_gaps: 'Knowledge gaps', related_questions: 'Questions to go on', evidence_needed: 'Evidence needed', metadata_questions: 'To check about this source'};
  const LISTS_OF = {topic: ['evidence_gaps', 'related_questions'], problem: ['evidence_needed'], source: ['metadata_questions']};
  const WANTED = {
    topic: 'Write the overview of a topic: what it is, why it matters, and how it works.',
    source: 'Write the overview of a source: what it is about, what it shows, and what it is good for. Use only the text that is given. Do not state an author, a publisher, a date or a number that is not in it.',
    problem: 'Write the statement of an open problem. The first sentence says what has to be found out. Then say what is known, what is missing, and why it matters. Keep what was observed apart from what is only an idea.',
    'topic-prompt': 'Write a prompt that people use again and again. The first paragraph is one sentence that says what it is for. Below it comes the instruction itself: how to work with the given sources, what to do when evidence is missing, and what not to claim.',
    skill: 'Write a skill: a way of working that an AI follows. The first paragraph is one sentence that says what it is for. Below it comes the instruction itself: clear steps in their order, its limits, and what to do when evidence is missing.',
  };
  const FENCE = /^[ \t]{0,3}(`{3,}|~{3,})[ \t]*([^`\s]*)[^`]*$/, HEADING = /^[ \t]{0,3}(#{1,6})[ \t]+(\S.*)$/, BOLD = /^[ \t]*\*\*([^*\n]+)\*\*[ \t]*$/;
  const NAMED = /^[ \t]*(?:\*\*)?title(?:\*\*)?[ \t]*:(?:\*\*)?[ \t]*(\S.*)$/i;
  const text = value => (typeof value === 'string' ? value.replace(/\r\n?/g, '\n').trim() : '');
  const marks = () => window.AI_LEARN_TEXT;

  function ask(kind, title = '') {
    return [
      WANTED[kind] || WANTED.topic,
      OVERVIEW[kind] ? `Write only this ${kind === 'problem' ? 'statement' : 'overview'}. The other parts of the page are written later, one by one.` : '',
      title ? `The title is “${title}”. Do not write it again.` : 'The first line is the title, as "# Title", with at most ten words. An empty line follows.',
      `Return only this text: no JSON, no words before or after it, and no code fence around the whole text. ${marks().MARKS}`,
    ].filter(Boolean).join(' ');
  }

  /** The ticks "gaps in the evidence" and "questions". In a prompt or a skill they are about the answers that it leads to. */
  const extras = (kind, gaps, questions) => (CONTRACT[kind]
    ? [gaps && 'The instruction says how to name what is uncertain and which evidence is missing.', questions && 'It asks to end each answer with two or three questions that help to go on.']
    : [gaps && 'Say what is uncertain, and which evidence is missing.', questions && 'End with two or three questions that help to go on.']).filter(Boolean).join(' ');

  /** Words without their marks: "**Step** size" is "Step size". */
  const plain = value => {
    const flat = parts => parts.map(([, inner]) => (Array.isArray(inner) ? flat(inner) : inner)).join('');
    return flat(marks().words(value)).replace(/\s+/g, ' ').trim();
  };
  /** At most `most` characters, cut between two words. */
  function short(value, most) {
    if (value.length <= most) return value;
    const cut = value.slice(0, most - 1), space = cut.lastIndexOf(' ');
    return `${(space > most / 2 ? cut.slice(0, space) : cut.replace(/[\uD800-\uDBFF]$/, '')).trimEnd()}…`;
  }
  /** Where a sentence ends. A point behind a short form or one letter, or before a small letter, ends nothing: "Dr. Smith", "e.g. owls". */
  const END = /[.!?؟।]+["'”’)\]]*(?=\s|$)|[。！？]+[」』”’）]*/g;
  const SHORT_FORM = /(?:^|[\s("“])(?:\p{L}|(?:\p{L}\.)+\p{L}|dr|mr|mrs|ms|prof|st|jr|sr|vs|etc|cf|ca|al|no|nr|fig|vol|pp|ed|eds|approx|bzw|usw|vb|vd|örn)\.$/iu;
  function* ends(value) {
    for (const found of value.matchAll(END)) {
      const end = found.index + found[0].length, isPoint = found[0] === '.';
      if (!(isPoint && (SHORT_FORM.test(value.slice(Math.max(0, end - 12), end)) || /^\s+\p{Ll}/u.test(value.slice(end, end + 8))))) yield end;
    }
  }
  /** Whole sentences from the start of `value`, up to `most` characters. A first sentence that is longer is cut between two words. */
  function sentences(value, most) {
    if (value.length <= most) return value;
    let last = 0;
    // Only the start is searched: a long row of points would take minutes.
    for (const end of ends(value.slice(0, most + 60))) {
      if (end > most) break;
      last = end;
    }
    return last ? value.slice(0, last) : short(value, most);
  }
  /** The line below a title in a list: from the first paragraph, or from the first thing that has words. */
  function summaryOf(body) {
    const blocks = marks().blocks(body), first = blocks.find(([kind, , [words]]) => kind === 'text' && !/[:：]\**$/.test(words) && !BOLD.test(words)) || blocks.find(([kind]) => kind !== 'code' && kind !== 'table');
    return first ? sentences(plain(first[2].join(' ')), SUMMARY) : '';
  }

  /** A title for a text without one: its first sentence, without the point at its end. */
  function nameOf(body) {
    const line = (summaryOf(body) || body.split('\n').find(row => /[\p{L}\p{N}]/u.test(row) && !FENCE.test(row)) || body.split('\n').find(row => row.trim()) || '').slice(0, SUMMARY);
    const [end = line.length] = ends(line);
    return short(line.slice(0, end).trim().replace(/(?<![.])[.。:：]$/, ''), 120);
  }

  /** Names of a part, which are no title of an entry. The first ones are those that a request asks for. */
  const PART = /^(?:what it is(?: for)?|why it matters|how it works|overview|summary|introduction|background|statement|description|purpose|goal|instructions?|steps|limits|prompt|skill|topic|source|open problem)$/i;
  const same = (a, b) => a.localeCompare(b, undefined, {sensitivity: 'accent'}) === 0;
  /** A few words that stand around an answer: "Here is the overview:". A list, a heading or a long text is a part of the answer. */
  function isAside(lines) {
    const words = lines.filter(line => line.trim());
    return words.length <= 3 && words.join('').length <= 400 && !words.some(line => FENCE.test(line) || HEADING.test(line) || BOLD.test(line) || /^[ \t]*(?:\||[-*•][ \t]|\d+[.)][ \t])/.test(line));
  }
  const joined = (...texts) => texts.map(text).filter(Boolean).join('\n\n');

  /**
   * The answer without a fence around it, and the words outside of that fence.
   *
   * A fence is around the answer when the blocks of code inside are whole: "code, a sentence, code" is two blocks, and stays as it
   * is. A fence named markdown can lack its end, as in an answer that stopped. One without a name, or named as a plain text, must
   * have it, and no block without a name inside: nobody could tell where that one ends.
   */
  function unfenced(value) {
    const lines = value.split('\n'), first = lines.findIndex(line => FENCE.test(line)), kept = {value, aside: ''};
    if (first < 0 || !isAside(lines.slice(0, first))) return kept;
    const [, mark, language] = FENCE.exec(lines[first]), isMarkdown = /^(?:markdown|md)$/i.test(language), isJson = /^json$/i.test(language);
    if (!isMarkdown && !isJson && language && !/^(?:text|txt|plaintext|plain)$/i.test(language)) return kept;
    const isEnd = line => line.trim().length >= mark.length && [...line.trim()].every(sign => sign === mark[0]);
    /** How the blocks between two lines stand: '' when all are whole, else what the last open one is. null: they do not fit. */
    const inside = (from, to) => {
      let open = '';
      for (const line of lines.slice(from, to)) {
        const found = FENCE.exec(line);
        if (!found) continue;
        if (found[2]) { if (open) return null; open = 'named'; } else if (open) open = ''; else if (isMarkdown) open = 'plain'; else return null;
      }
      return open;
    };
    let last = lines.length - 1;
    while (last > first && !isEnd(lines[last])) last -= 1;
    const whole = last > first && inside(first + 1, last) === '' && isAside(lines.slice(last + 1));
    const begins = HEADING.test(lines.slice(first + 1).find(line => line.trim()) || '');
    if (!whole && !((isMarkdown && ['', 'named'].includes(inside(first + 1))) || (begins && !lines.slice(first + 1).some(line => FENCE.test(line))))) return kept;
    const inner = text(lines.slice(first + 1, whole ? last : undefined).join('\n'));
    if (!inner || (isJson && !parsed(inner))) return kept;
    return {value: inner, aside: joined(lines.slice(0, first).join('\n'), whole ? lines.slice(last + 1).join('\n') : '')};
  }

  /** The notes that a model wrote to itself before its answer. Without an answer behind them they are the answer. */
  function thought(value) {
    const found = /^<(think|thinking|reasoning)>([^]*?)<\/\1>([^]*)$/i.exec(value);
    return found && text(found[3]) ? {value: text(found[3]), aside: text(found[2])} : {value, aside: ''};
  }
  /** The head of a file, between two lines of dashes: "name: ..." and "description: ...". */
  function headed(value) {
    const found = /^---[ \t]*\n([^]*?)\n---[ \t]*(?:\n([^]*))?$/.exec(value), rows = found ? found[1].split('\n').filter(line => line.trim()) : [], head = {}, rest = [];
    if (!found || !text(found[2]) || !rows.every(line => /^(?:[ \t]|-[ \t]|[\w-]+[ \t]*:)/.test(line)) || !rows.some(line => /^(?:name|title|description)[ \t]*:/i.test(line))) return {value, head, aside: ''};
    for (const line of rows) {
      const [, key, words] = /^(name|title|description)[ \t]*:[ \t]*(\S.*)$/i.exec(line) || [];
      if (key && !/^[|>][+-]?$/.test(words)) head[key.toLowerCase()] = unquoted(words.trim()); else rest.push(line);
    }
    return {value: text(found[2]), head, aside: rest.join('\n')};
  }
  /** Words without the marks of a quotation around all of them. “Hello” and “goodbye” keep theirs. */
  function unquoted(value) {
    const found = /^["“„«']([^]*)["”“»']$/.exec(value);
    return found && !/["“”„«»]/.test(found[1]) ? found[1].trim() : value;
  }

  /**
   * The title and the text of an answer, and the words before its title.
   *
   * A title is "# Title" or "Title: ...", in the first line or behind one line of words. In the first line it can also be a smaller heading or a
   * bold line, when no other one of its kind follows, or a short line without an end. Everything else is a part of the text and stays there.
   */
  function titled(value, typed) {
    const lines = value.split('\n'), filled = lines.flatMap((line, at) => (line.trim() ? [at] : [])).slice(0, 2);
    const rank = line => (HEADING.exec(line)?.[1].length ?? (BOLD.test(line) ? 7 : 0));
    let isCode = false;
    const ranks = lines.map(line => { if (FENCE.test(line)) isCode = !isCode; return isCode ? 0 : rank(line); });
    let title = '', at = -1;
    for (const line of filled) {
      const row = lines[line], isFirst = line === filled[0];
      if (FENCE.test(row) || /^[ \t]*\|/.test(row)) break;
      const named = NAMED.exec(row)?.[1], size = ranks[line], alone = size && !ranks.some((other, place) => place > line && other && other <= size);
      const isLine = isFirst && !size && !named && lines.length > line + 1 && !lines[line + 1].trim() && row.trim().length <= 80 && isAside([row]) && !/[.!?:;,…。！？：]$/.test(row.trim());
      if (!named && !(size === 1 && alone) && !(isFirst && ((size && alone) || isLine)) && !(isFirst && size === 1)) continue;
      if (!isFirst && !isAside(lines.slice(0, line))) break;
      const raw = named || HEADING.exec(row)?.[2] || BOLD.exec(row)?.[1] || row;
      const words = raw.length <= 2 * MOST.title ? unquoted(plain(raw.replace(/[ \t]+#+[ \t]*$/, '')).replace(/^title[ \t]*:[ \t]*/i, '')) : '';
      if (words && words.length <= MOST.title && !PART.test(words) && !/[:：]$/.test(words)) { title = words; at = line; }
      if (at >= 0 || size === 1) break;
    }
    const aside = at > 0 ? text(lines.slice(0, at).join('\n')) : '', rest = lines.slice(at + 1).join('\n');
    // The reader's own title stays. Another one that the model wrote is a part of its text.
    const keeps = at >= 0 && typed && !same(title, typed), body = at < 0 ? value : text(keeps ? `${lines[at]}\n${rest}` : rest);
    return body ? {title: title || nameOf(body), body, aside, after: keeps ? text(rest) : body, other: keeps ? lines[at].trim() : ''} : {title, body: value, aside: '', after: value, other: ''};
  }

  function parsed(value) {
    if (value[0] !== '{') return null;
    try { return JSON.parse(value); } catch { return null; }
  }
  const bodyOf = row => text(row?.body) || text(row?.content) || text(row?.text);
  const isDraft = (value, kind) => Boolean(value && (CONTRACT[kind] ? text(value.instruction) : text(value.summary) || (Array.isArray(value.sections) && value.sections.some(bodyOf))));
  /** An answer in JSON, as a site with an instruction of its own can ask for it: alone or with a few words around it. */
  function draftIn(value, kind) {
    const start = value.indexOf('{'), end = value.lastIndexOf('}') + 1, around = [value.slice(0, start), value.slice(end)];
    if (start < 0 || end <= start || !around.every(words => isAside(words.split('\n')))) return null;
    const found = parsed(value.slice(start, end));
    return isDraft(found, kind) ? {found, aside: joined(...around)} : null;
  }
  /** What a draft has no place for goes into `rest`, so that the reader sees it. */
  function fromObject(kind, value, typed) {
    const rest = {}, name = (item, spare) => item.toLowerCase().replace(/[^a-z0-9-]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 64) || spare;
    const known = ['title', 'kind', 'contract', 'status', ...(CONTRACT[kind] ? ['description', 'instruction'] : ['summary', 'domains', 'sections', ...LISTS_OF[kind]])];
    for (const [key, item] of Object.entries(value)) if (!known.includes(key) && item && String(item).trim()) rest[key] = item;
    const strings = key => {
      const items = (Array.isArray(value[key]) ? value[key] : text(value[key]).split('\n')).map(item => (typeof item === 'number' ? String(item) : text(item).replace(/\s*\n\s*/g, ' '))).filter(Boolean);
      if (items.length > 20) rest[key] = items.slice(20);
      return items.slice(0, 20);
    };
    const made = draft => ({...draft, aside: Object.keys(rest).length ? JSON.stringify(rest, null, 1) : ''});
    if (CONTRACT[kind]) {
      const instruction = text(value.instruction);
      return made({title: typed || text(value.title), description: text(value.description) || summaryOf(instruction), instruction});
    }
    const used = new Set(), sections = [], rows = Array.isArray(value.sections) ? value.sections : [], empty = rows.filter(row => row && !bodyOf(row));
    for (const row of rows.filter(bodyOf)) {
      let id = name(text(row.id), `section-${sections.length + 1}`);
      while (used.has(id)) id = `${id.slice(0, 60)}-${used.size + 1}`;
      used.add(id);
      sections.push({id, title: text(row.title).slice(0, MOST.title) || `Section ${sections.length + 1}`, body: bodyOf(row)});
    }
    const [id, heading] = OVERVIEW[kind];
    // The overview is the first part of the page, also when the answer had it only as a summary.
    if (text(value.summary) && !used.has(id)) sections.unshift({id, title: heading, body: text(value.summary)});
    const named = strings('domains').map(item => [item, name(item, '')]), domains = named.map(([, id_]) => id_).filter(id_ => /^[a-z]/.test(id_)), odd = named.filter(([, id_]) => !/^[a-z]/.test(id_)).map(([item]) => item);
    if (odd.length) rest.domains = [...odd, ...(rest.domains || [])];
    // A page takes 32 parts.
    if (sections.length > 32 || empty.length) rest.sections = [...sections.splice(32), ...empty];
    return made({title: typed || text(value.title), summary: sentences(text(value.summary), 2000) || summaryOf(sections[0].body), domains, sections,
      ...Object.fromEntries(LISTS_OF[kind].map(key => [key, strings(key)]))});
  }
  function fromText(kind, value, typed) {
    const {value: words, head, aside: more} = headed(value), found = titled(words, typed || head.title || ''), {body, after, other} = found;
    const title = typed || head.title || (found.title === nameOf(body) && head.name) || found.title, aside = joined(more, found.aside);
    if (!CONTRACT[kind]) {
      const [id, heading] = OVERVIEW[kind];
      return {title, summary: summaryOf(after), domains: [], sections: [{id, title: heading, body}], aside: joined(aside, head.description)};
    }
    if (head.description) return {title, description: head.description, instruction: body, aside};
    // One sentence says what it is for, and the instruction follows. Without such a sentence all of it is the instruction.
    const [, first, rest] = /^([^]*?)\n[ \t]*\n([^]*)$/.exec(after) || [], isSentence = first && first.length <= 600 && marks().blocks(first).every(([block]) => block === 'text') && !BOLD.test(first);
    // Another title than the typed one has no place between the two.
    return isSentence ? {title, description: plain(first), instruction: rest.trim(), aside: joined(aside, other)} : {title, description: summaryOf(after) || title, instruction: body, aside};
  }

  function read(kind, reply, {title = '', url = ''} = {}) {
    const typed = text(title).slice(0, MOST.title), notes = thought(text(reply)), answer = unfenced(notes.value);
    if (!answer.value) throw new Error('The answer has no text.');
    const whole = draftIn(answer.value, kind), {aside: inner, ...made} = whole ? fromObject(kind, whole.found, typed) : fromText(kind, answer.value, typed);
    const draft = {contract: CONTRACT[kind] || RECORD, kind, ...made, title: made.title || nameOf(made.instruction || made.sections[0].body) || 'Untitled'};
    if (kind === 'source') Object.assign(draft, {url, metadata_questions: draft.metadata_questions || [], requires_metadata_review: true});
    if (kind === 'problem') draft.status = 'open';
    return {draft, aside: joined(notes.aside, answer.aside, whole?.aside, inner)};
  }

  function parts(draft) {
    if (CONTRACT[draft.kind]) {
      return [
        {key: 'description', label: 'What it is for', value: text(draft.description), needed: true, most: MOST.description},
        {key: 'instruction', label: 'Instruction', value: text(draft.instruction), needed: true, most: MOST.instruction},
      ];
    }
    // A draft of an earlier version, or one that a site changed, can lack anything.
    const sections = (Array.isArray(draft.sections) ? draft.sections : []).filter(row => row && typeof row === 'object'), rows = sections.map((row, index) => (
      {key: `section:${index}`, label: text(row.title) || `Part ${index + 1}`, value: text(row.body), needed: true, most: MOST.body}));
    if (!rows.length) rows.push({key: 'summary', label: 'Overview', value: text(draft.summary), needed: true, most: 2000});
    for (const [key, label] of Object.entries(LISTS)) {
      if (Array.isArray(draft[key]) && draft[key].length) rows.push({key, label, value: draft[key].map(text).filter(Boolean).join('\n'), list: true, most: 20000, line: key === 'metadata_questions' ? 500 : 800});
    }
    return rows;
  }
  /** Why a draft cannot be sent as it is, or ''. Nothing is cut: the reader shortens it. */
  function problem(draft) {
    const tooLong = (label, by) => `“${label}” is ${by.toLocaleString('en')} character${by === 1 ? '' : 's'} too long.`;
    if (!text(draft.title)) return 'Enter a title.';
    if (text(draft.title).length > MOST.title) return tooLong('Title', text(draft.title).length - MOST.title);
    for (const part of parts(draft)) {
      if (part.needed && !part.value) return `“${part.label}” is empty. Write it first.`;
      if (part.value.length > part.most) return tooLong(part.label, part.value.length - part.most);
      const lines = part.list ? part.value.split('\n') : [], long = lines.findIndex(line => line.length > part.line);
      if (lines.length > 20) return `“${part.label}” takes 20 lines at most.`;
      if (long >= 0) return tooLong(`${part.label}, line ${long + 1}`, lines[long].length - part.line);
    }
    return '';
  }
  function change(draft, title, values) {
    const next = JSON.parse(JSON.stringify(draft)), first = text(draft.sections?.[0]?.body);
    next.title = text(title);
    for (const {key, list} of parts(draft)) {
      if (!(key in values)) continue;
      const value = text(values[key]), section = /^section:(\d+)$/.exec(key);
      if (section) next.sections.filter(row => row && typeof row === 'object')[section[1]].body = value;
      else next[key] = list ? value.split('\n').map(line => line.trim()).filter(Boolean) : value;
    }
    // The line of the lists follows the text that it was made from. One that somebody wrote stays.
    if (first && draft.summary === summaryOf(first)) next.summary = summaryOf(next.sections[0].body);
    const wrong = problem(next);
    if (wrong) throw new Error(wrong);
    return next;
  }
  function whole(draft) {
    const rows = parts(draft).filter(part => part.value), single = rows.length === 1;
    return rows.map(({label, value, list}) => `${single ? '' : `## ${label}\n\n`}${list ? value.split('\n').map(line => `- ${line}`).join('\n') : value}`).join('\n\n');
  }
  window.AI_LEARN_ENTRY_DRAFT = {ask, extras, read, problem, parts, change, text: whole};
})();
