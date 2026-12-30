/* What a new entry is asked for, and how the answer becomes a draft: a title and the overview, or a title and an instruction.
 * The other parts of a page come later, one by one, from its own page (section-generation.js).
 *
 * window.AI_LEARN_ENTRY_DRAFT = {
 *   ask(kind, title)                   the words that tell a model what to write; title is the one that the reader typed, or ''
 *   extras(kind, gaps, questions)      the same for the two ticks of the settings; '' without one
 *   read(kind, reply, {title, url})    the draft that an answer holds. A text that somebody waited or paid for is never refused for its form
 *   parts(draft)                       what a reader can read and change: rows of {key, label, value, list, needed, most}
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
  const WANTED = {
    topic: 'Write the overview of a topic: what it is, why it matters, and how it works.',
    source: 'Write the overview of a source: what it is about, what it shows, and what it is good for. Use only the text that is given. Do not state an author, a publisher, a date or a number that is not in it.',
    problem: 'Write the statement of an open problem. The first sentence says what has to be found out. Then say what is known, what is missing, and why it matters. Keep what was observed apart from what is only an idea.',
    'topic-prompt': 'Write a prompt that people use again and again. The first paragraph is one sentence that says what it is for. Below it comes the instruction itself: how to work with the given sources, what to do when evidence is missing, and what not to claim.',
    skill: 'Write a skill: a way of working that an AI follows. The first paragraph is one sentence that says what it is for. Below it comes the instruction itself: clear steps in their order, its limits, and what to do when evidence is missing.',
  };
  const text = value => (typeof value === 'string' ? value.replace(/\r\n?/g, '\n').trim() : '');
  const marks = () => window.AI_LEARN_TEXT;

  function ask(kind, title = '') {
    return [
      WANTED[kind] || WANTED.topic,
      OVERVIEW[kind] ? 'Write only this overview. The other parts of the page are written later, one by one.' : '',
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
  /** Whole sentences from the start of `value`, up to `most` characters. A first sentence that is longer is cut between two words. */
  const END = /[.!?؟।]+["'”’)\]]*(?=\s)|[。！？]+[」』”’）]*/g;
  function sentences(value, most) {
    if (value.length <= most) return value;
    let end = 0;
    // Only the start is searched: a long row of points would take minutes.
    for (const found of value.slice(0, most + 60).matchAll(END)) {
      const next = found.index + found[0].length;
      if (next > most) break;
      end = next;
    }
    return end ? value.slice(0, end) : short(value, most);
  }
  /** The line below a title in a list: from the first paragraph, or from the first thing that has words. */
  function summaryOf(body) {
    const blocks = marks().blocks(body), first = blocks.find(([kind, , [words]]) => kind === 'text' && !/[:：]\**$/.test(words)) || blocks.find(([kind]) => kind !== 'code' && kind !== 'table');
    return first ? sentences(plain(first[2].join(' ')), SUMMARY) : '';
  }

  /** A title for a text without one: its first sentence, without the point at its end. */
  function nameOf(body) {
    const line = summaryOf(body) || (body.split('\n').find(row => row.trim()) || '').slice(0, SUMMARY), [first] = line.matchAll(END);
    return short((first ? line.slice(0, first.index + first[0].length) : line).trim().replace(/(?<![.])[.。]$/, ''), 120);
  }

  /** The text in a fence that is around all of it. A text that only begins and ends with code stays as it is. */
  function unfenced(value) {
    const found = /^(`{3,}|~{3,})[ \t]*([A-Za-z]*)[ \t]*\n([^]*?)\n[ \t]*\1[ \t]*$/.exec(value);
    if (!found) return value;
    const [, fence, language, inner] = found, named = /^(?:markdown|md|text|txt|plaintext|json)$/i.test(language);
    return named || (!language && !inner.split('\n').some(line => line.trimStart().startsWith(fence))) ? inner.trim() : value;
  }

  const HEADING = /^[ \t]{0,3}#{1,6}[ \t]+(\S.*)$/, BOLD = /^[ \t]*\*\*([^*\n]+)\*\*[ \t]*$/, NAMED = /^[ \t]*(?:\*\*)?title(?:\*\*)?[ \t]*:(?:\*\*)?[ \t]*(\S.*)$/i;
  /** Names of a part, which are no title of an entry. */
  const PART = /^(?:overview|summary|introduction|statement|description|instructions?|prompt|skill|topic|source|open problem)$/i;
  const same = (a, b) => a.localeCompare(b, undefined, {sensitivity: 'accent'}) === 0;
  /** The title and the text of an answer. A heading, a bold line or "Title:" counts within the first three lines with words. */
  function titled(value, typed) {
    const lines = value.split('\n');
    let title = '', at = -1;
    for (let line = 0, seen = 0; line < lines.length && seen < 3; line += 1) {
      if (!lines[line].trim()) continue;
      if (/^[ \t]*(?:`{3}|~{3}|\|)/.test(lines[line])) break;
      seen += 1;
      const found = NAMED.exec(lines[line]) || HEADING.exec(lines[line]) || BOLD.exec(lines[line]);
      const words = found && found[1].length <= 2 * MOST.title ? plain(found[1].replace(/[ \t]+#+[ \t]*$/, '').replace(/^title[ \t]*:[ \t]*/i, '')).replace(/^["“”']+|["“”']+$/g, '').trim() : '';
      if (words && words.length <= MOST.title && !PART.test(words) && !/[:：]$/.test(words)) { title = words; at = line; break; }
    }
    // The reader's own title stays. Another one that the model wrote is a part of its text.
    if (at >= 0 && (!typed || same(title, typed))) lines.splice(at, 1);
    const body = lines.join('\n').trim() || value;
    return {title: typed || title || nameOf(body), body};
  }

  /** An answer that is one JSON object, as sites with an instruction of their own can ask for it, or null. */
  function wholeObject(value, kind) {
    if (value[0] !== '{') return null;
    let found;
    try { found = JSON.parse(value); } catch { return null; }
    if (!found || typeof found !== 'object') return null;
    const whole = CONTRACT[kind] ? text(found.instruction) : text(found.summary) || (Array.isArray(found.sections) && found.sections.some(row => text(row?.body)));
    return whole ? found : null;
  }
  function fromObject(kind, value, typed) {
    const strings = (list, most) => (Array.isArray(list) ? list.map(text).filter(Boolean).map(item => item.slice(0, most)).slice(0, 20) : []);
    const name = (item, spare) => item.toLowerCase().replace(/[^a-z0-9-]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 64) || spare;
    if (CONTRACT[kind]) {
      const instruction = text(value.instruction);
      return {title: typed || text(value.title), description: text(value.description) || summaryOf(instruction), instruction};
    }
    const used = new Set(), sections = [];
    for (const row of (Array.isArray(value.sections) ? value.sections : []).filter(row => text(row?.body)).slice(0, 16)) {
      let id = name(text(row.id), `section-${sections.length + 1}`);
      while (used.has(id)) id = `${id.slice(0, 60)}-${used.size + 1}`;
      used.add(id);
      sections.push({id, title: text(row.title).slice(0, MOST.title) || `Section ${sections.length + 1}`, body: text(row.body)});
    }
    const summary = sentences(text(value.summary), 2000), [id, heading] = OVERVIEW[kind];
    // The overview is the first part of the page, also when the answer had it only as a summary.
    if (summary && !used.has(id)) sections.unshift({id, title: heading, body: text(value.summary)});
    const lists = {topic: ['evidence_gaps', 'related_questions'], problem: ['evidence_needed'], source: ['metadata_questions']}[kind];
    return {title: typed || text(value.title), summary: summary || summaryOf(sections[0].body), domains: strings(value.domains, 64).map(item => name(item, '')).filter(Boolean), sections,
      ...Object.fromEntries(lists.map(key => [key, strings(value[key], key === 'metadata_questions' ? 500 : 800)]))};
  }
  function fromText(kind, value, typed) {
    const {title, body} = titled(value, typed);
    if (!CONTRACT[kind]) {
      const [id, heading] = OVERVIEW[kind];
      return {title, summary: summaryOf(body), domains: [], sections: [{id, title: heading, body}]};
    }
    // One sentence says what it is for, and the instruction follows. Without such a sentence all of it is the instruction.
    const [, first, rest] = /^([^]*?)\n[ \t]*\n([^]*)$/.exec(body) || [], isSentence = first && first.length <= 600 && marks().blocks(first).every(([block]) => block === 'text');
    return isSentence ? {title, description: plain(first), instruction: rest.trim()} : {title, description: summaryOf(body) || title, instruction: body};
  }

  function read(kind, reply, {title = '', url = ''} = {}) {
    const typed = text(title).slice(0, MOST.title), value = unfenced(text(reply));
    if (!value) throw new Error('The answer has no text.');
    const found = wholeObject(value, kind), made = found ? fromObject(kind, found, typed) : fromText(kind, value, typed);
    const draft = {contract: CONTRACT[kind] || RECORD, kind, ...made, title: short(made.title, MOST.title) || nameOf(made.instruction || made.sections[0].body)};
    if (kind === 'source') Object.assign(draft, {url, metadata_questions: draft.metadata_questions || [], requires_metadata_review: true});
    if (kind === 'problem') draft.status = 'open';
    check(draft);
    return draft;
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
      if (Array.isArray(draft[key]) && draft[key].length) rows.push({key, label, value: draft[key].map(text).filter(Boolean).join('\n'), list: true, most: 20000});
    }
    return rows;
  }
  /** Say what cannot be kept. The longest text is named, and nothing is cut. */
  function check(draft) {
    if (!text(draft.title)) throw new Error('Enter a title.');
    for (const part of parts(draft)) {
      if (part.needed && !part.value) throw new Error(`“${part.label}” is empty. Write it first.`);
      if (part.list && part.value.split('\n').length > 20) throw new Error(`“${part.label}” takes 20 lines at most.`);
      const long = part.value.length - part.most;
      if (long > 0) throw new Error(`“${part.label}” is ${long.toLocaleString('en')} character${long === 1 ? '' : 's'} too long.`);
    }
  }
  function change(draft, title, values) {
    const next = JSON.parse(JSON.stringify(draft)), first = text(draft.sections?.[0]?.body);
    next.title = text(title).slice(0, MOST.title);
    for (const {key, list} of parts(draft)) {
      if (!(key in values)) continue;
      const value = text(values[key]), section = /^section:(\d+)$/.exec(key);
      if (section) next.sections.filter(row => row && typeof row === 'object')[section[1]].body = value;
      else next[key] = list ? value.split('\n').map(line => line.trim()).filter(Boolean) : value;
    }
    // The line of the lists follows the text that it was made from. One that somebody wrote stays.
    if (first && draft.summary === summaryOf(first)) next.summary = summaryOf(next.sections[0].body);
    check(next);
    return next;
  }
  function whole(draft) {
    const rows = parts(draft).filter(part => part.value), single = rows.length === 1;
    return rows.map(({label, value, list}) => `${single ? '' : `## ${label}\n\n`}${list ? value.split('\n').map(line => `- ${line}`).join('\n') : value}`).join('\n\n');
  }
  window.AI_LEARN_ENTRY_DRAFT = {ask, extras, read, parts, change, text: whole};
})();
