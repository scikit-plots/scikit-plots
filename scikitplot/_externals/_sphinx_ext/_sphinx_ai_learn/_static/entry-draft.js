/* What a new entry is asked for, and how the answer becomes a draft: a title and the overview, or a title and an instruction.
 * The other parts come one by one, below the draft (draft-parts.js) or from the page (section-generation.js). They are no part of what this
 * file reads and changes: a part that was written alone has a `provenance` of its own, and stays as it is.
 *
 * window.AI_LEARN_ENTRY_DRAFT = {
 *   ask(kind, title)                   the words that tell a model what to write; title is the one that the reader typed, or ''
 *   extras(kind, gaps, questions)      the same for the two ticks of the settings; '' without one
 *   read(kind, reply, {title, url})    {draft, aside, around, doubts}: the draft that an answer holds, never refused for its form or its length.
 *                                      Every word of its text is in the draft. aside: what is surely no text, such as notes that a model
 *                                      wrote to itself. around: the text begins or ends with words that can be a greeting.
 *                                      doubts: what only a reader can decide. 'code': nothing says for sure where a block of code begins
 *                                      or ends. 'notes': the title or the text has a mark that a model sets around its notes
 *   body(reply, title)                {value, aside, doubts}: 'words' is `around` of read(). The text of one part, without a fence around it and without its own title above it
 *   problem(draft)                     why this draft cannot be sent as it is: what is empty or too long, or ''
 *   parts(draft)                       what a reader can read and change: rows of {key, label, value, list, needed, most, line}
 *   change(draft, title, values)       the draft with other words; values has the text of each key. An error says what is missing
 *   left(doubts, from, next)           the doubts that are still open after a change: those about words that nobody touched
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

  /** A title for a text without one: its first sentence, without the point at its end. Data that begins a line of its own ends that sentence. */
  function nameOf(whole) {
    const rows = whole.split('\n'), data = rows.findIndex(row => /^[ \t]*(?:\{[ \t]*(?:"|$)|\[[ \t]*(?:\{|$))/.test(row)), head = rows.slice(0, Math.max(data, 0));
    const body = !head.some(row => FENCE.test(row)) && summaryOf(head.join('\n')) ? head.join('\n') : whole, line = (summaryOf(body) || body.split('\n').find(row => /[\p{L}\p{N}]/u.test(row) && !FENCE.test(row)) || body.split('\n').find(row => row.trim()) || '').slice(0, SUMMARY);
    const [end = line.length] = ends(line);
    return short(line.slice(0, end).trim().replace(/(?<![.])[.。:：]$/, ''), 120);
  }

  /** Names of a part, which are no title of an entry. The first ones are those that a request asks for. */
  const PART = /^(?:what it is(?: for)?|why it matters|how it works|overview|summary|introduction|background|statement|description|purpose|goal|instructions?|steps|limits|prompt|skill|topic|source|open problem)$/i;
  const same = (a, b) => a.localeCompare(b, undefined, {sensitivity: 'accent'}) === 0;
  /** A few words that can stand around an answer: "Here is the overview:". A list, a heading or a long text cannot. */
  function isBrief(lines) {
    const words = lines.filter(line => line.trim());
    return words.length <= 3 && words.join('').length <= 400 && !words.some(line => FENCE.test(line) || HEADING.test(line) || BOLD.test(line) || /^[ \t]*(?:\||[-*•][ \t]|\d+[.)][ \t])/.test(line));
  }
  const joined = (...texts) => texts.map(text).filter(Boolean).join('\n\n');

  /** The title that a line gives as "# Title" or "Title: ...", or ''. */
  const titleIn = line => nameIn(NAMED.exec(line)?.[1] || (/^[ \t]{0,3}#[ \t]/.test(line) ? HEADING.exec(line)?.[2] : '') || '');

  /**
   * The answer without a fence around it, and whether words stood outside of that fence. They stay in the text, at their place.
   *
   * A fence is around the answer when nothing stands outside of it, or when it begins with the title that was asked for. Every other
   * one is an example in the text and stays: what a model shows as wrong must not become the page. With a typed title none was asked
   * for. The blocks of code inside have to be whole: "code, a sentence, code" is two blocks. A fence can lack its end, as in an answer
   * that stopped.
   *
   * A mark without a name can open a block or end one, and the lines beside it say which: one that opens has an empty line before it and
   * code behind it, one that ends has code before it and an empty line behind it. Where they do not say it, a fence that begins with the
   * title that was asked for is around the answer, and every other one stays as it is. A shorter mark than the first one ends nothing.
   *
   * A wrong example, a sentence and the right one can have the same marks as an entry with code in it. `isUnsure` says so, and the reader
   * decides. Where the marks speak for two examples, the answer stays as it came: a title can be wrong then, but no sentence is.
   */
  function unfenced(value, typed, kind) {
    const lines = value.split('\n'), first = lines.findIndex(line => FENCE.test(line)), kept = {value, around: false, isUnsure: false};
    if (first < 0 || !isBrief(lines.slice(0, first))) return kept;
    const [, mark, language] = FENCE.exec(lines[first]), isMarkdown = /^(?:markdown|md)$/i.test(language);
    if (!isMarkdown && language && !/^(?:text|txt|plaintext|plain|json)$/i.test(language)) return kept;
    const title = titleIn(lines.slice(first + 1).find(line => line.trim()) || ''), isAnswer = Boolean(title && !typed);
    const isEnd = line => line.trim().length >= mark.length && [...line.trim()].every(sign => sign === mark[0]);
    /** How the blocks between two lines stand: '' when all are whole, else what the last open one is. null: they do not fit. */
    let isUnsure = false;
    const inside = (from, to = lines.length) => {
      let open = '';
      isUnsure = false;
      for (let at = from; at < to; at += 1) {
        const found = FENCE.exec(lines[at]);
        if (!found || found[1][0] !== mark[0] || found[1].length < mark.length) continue;
        const before = Boolean(lines[at - 1].trim()), behind = Boolean(lines[at + 1]?.trim()), opens = !before && behind, ends = before && !behind;
        if (found[2]) { if (open) return null; open = 'named'; continue; }
        if (open === 'plain' && opens) return null;
        if (open) { isUnsure = isUnsure || (open === 'plain' && !ends && at + 1 < to); open = ''; continue; }
        if (ends || !(opens || (isMarkdown && isAnswer))) return null;
        isUnsure = isUnsure || !opens;
        open = 'plain';
      }
      return open;
    };
    let last = lines.length - 1;
    while (last > first && !isEnd(lines[last])) last -= 1;
    const whole = last > first && inside(first + 1, last) === '' && isBrief(lines.slice(last + 1));
    if (!whole && !((isMarkdown && ['', 'named'].includes(inside(first + 1))) || (title && !lines.slice(first + 1).some(line => FENCE.test(line))))) return {...kept, isUnsure: isMarkdown || Boolean(title && isEnd(lines[lines.length - 1]))};
    const inner = text(lines.slice(first + 1, whole ? last : undefined).join('\n')), before = text(lines.slice(0, first).join('\n')), after = whole ? text(lines.slice(last + 1).join('\n')) : '';
    if (!inner || (/^json$/i.test(language) && !isDraft(parsed(inner), kind)) || ((before || after) && !isAnswer)) {
      // Words around a block are a greeting when the block is the answer: it says so, or it holds most of the words. Else it is an example in a text.
      return {...kept, around: Boolean(before || after) && (isMarkdown || inner.length > before.length + after.length)};
    }
    return {value: joined(before, inner, after), around: Boolean(before || after), isUnsure};
  }

  /** The notes that a model wrote to itself before its answer. Some services take their first mark away. Without an answer behind them they are the answer. */
  function thought(value) {
    const found = /^<(?:think|thinking|reasoning)>([^]*?)<\/(?:think|thinking|reasoning)>([^]*)$/i.exec(value) || /^([^]*?)\n[ \t]*<\/(?:think|thinking)>[ \t]*\n([^]*)$/i.exec(value);
    // Alone in its line, and not inside of a block of code: a text can speak about this mark.
    // Behind the last sentence of the notes it is an end when the title follows at once. "Notes end with </think>" is a sentence about it.
    // Known limit: a text that ends a sentence, names this mark and goes on with a title loses that sentence to the place below the draft.
    const inLine = !found && !/<think/i.test(value) && /^([^]*?)<\/(?:think|thinking)>[ \t]*\n\s*([^]*)$/i.exec(value);
    if (inLine && /[.!?…。！？]["'”’»)\]*]*[ \t]*$/.test(inLine[1]) && titleIn(inLine[2].split('\n')[0]) && inLine[1].split('\n').filter(line => FENCE.test(line)).length % 2 === 0) return {value: text(inLine[2]), aside: text(inLine[1])};
    const isEnd = found && text(found[2]) && (value[0] === '<' || !(/<think/i.test(value) || found[1].split('\n').filter(line => FENCE.test(line)).length % 2));
    return isEnd ? {value: text(found[2]), aside: text(found[1])} : {value, aside: ''};
  }
  /** Whether a text has a mark of such notes outside of its code. Nobody but its reader knows whether it speaks about the mark. */
  function hasNotes(value) {
    let isCode = false;
    return value.split('\n').some(line => { if (FENCE.test(line)) { isCode = !isCode; return false; } return !isCode && /<\/?(?:think|thinking|reasoning)>/i.test(line.replace(/`[^`]*`/g, '')); });
  }
  /** The head of a file, between two lines of dashes: "name: ..." and "description: ...". */
  function headed(value) {
    const found = /^---[ \t]*\n([^]*?)\n---[ \t]*(?:\n([^]*))?$/.exec(value), rows = found ? found[1].split('\n').filter(line => line.trim()) : [], head = {}, rest = [];
    if (!found || !text(found[2]) || !rows.every(line => /^(?:[ \t]|-[ \t]|[\w-]+[ \t]*:)/.test(line)) || !rows.some(line => /^(?:name|title|description)[ \t]*:/i.test(line))) return {value, head, rest};
    for (const line of rows) {
      const [, key, words] = /^(name|title|description)[ \t]*:[ \t]*(\S.*)$/i.exec(line) || [];
      if (key && !/^[|>][+-]?$/.test(words)) head[key.toLowerCase()] = unquoted(words.trim()); else rest.push(line);
    }
    return {value: text(found[2]), head, rest};
  }
  /** Words without the marks of a quotation around all of them. “Hello” and “goodbye” keep theirs. */
  function unquoted(value) {
    const found = /^["“„«']([^]*)["”“»']$/.exec(value);
    return found && !/["“”„«»]/.test(found[1]) ? found[1].trim() : value;
  }

  /** The words of a line that can be a title, or ''. */
  function nameIn(raw) {
    if (raw.length > 2 * MOST.title) return '';
    const words = unquoted(plain(raw.replace(/[ \t]+#+[ \t]*$/, '')).replace(/^title[ \t]*:[ \t]*/i, ''));
    return words.length <= MOST.title && !PART.test(words) && !/[:：]$/.test(words) ? words : '';
  }

  /**
   * The title and the text of an answer. ahead: the words before the title, which stay in the text.
   *
   * "# Title" and "Title: ..." count in the first line, or behind one line of words. In the first line a smaller heading, a bold line or
   * a short line without an end counts, too, when no other one of its kind follows. Where the reader typed a title, only a line that says
   * the same goes: the model was asked not to write another one, so everything else belongs to the text.
   */
  function titled(kind, value, typed) {
    const lines = value.split('\n'), [first, second] = lines.flatMap((line, at) => (line.trim() ? [at] : []));
    const without = (at, title) => ({title, body: text(lines.filter((_, line) => line !== at).join('\n')) || value, ahead: text(lines.slice(0, at).join('\n'))});
    const behind = second !== undefined && isBrief(lines.slice(0, second)) ? second : undefined;
    if (typed) {
      const at = [first, behind].find(line => line !== undefined && titleIn(lines[line]) && same(titleIn(lines[line]), typed));
      return at === undefined ? {title: typed, body: value, ahead: ''} : without(at, typed);
    }
    let isCode = false;
    const ranks = lines.map(line => { if (FENCE.test(line)) isCode = !isCode; return isCode ? 0 : HEADING.exec(line)?.[1].length ?? (BOLD.test(line) ? 7 : 0); });
    const alone = at => !ranks.some((other, place) => place > at && other && other <= ranks[at]);
    if (titleIn(lines[first])) return without(first, titleIn(lines[first]));
    if (behind !== undefined && titleIn(lines[behind]) && (!ranks[behind] || alone(behind))) return without(behind, titleIn(lines[behind]));
    const row = lines[first], isHeading = ranks[first] > 1 && ranks[first] < 7;
    const isLine = !ranks[first] && lines.length > first + 1 && !lines[first + 1].trim() && row.trim().length <= 80 && isBrief([row]);
    const title = (isHeading && alone(first)) || (((ranks[first] === 7 && alone(first)) || isLine) && !/[.!?:;,…。！？：]\**$/.test(row.trim())) ? nameIn(HEADING.exec(row)?.[2] || BOLD.exec(row)?.[1] || row) : '';
    if (!title) return {title: nameOf(value), body: value, ahead: ''};
    // In a skill or a prompt such a line can be a rule. So it gives the name, and stays.
    return CONTRACT[kind] && !isHeading ? {title, body: value, ahead: ''} : without(first, title);
  }

  function parsed(value) {
    if (value[0] !== '{') return null;
    try { return JSON.parse(value); } catch { return null; }
  }
  const bodyKey = row => ['body', 'content', 'text'].find(key => text(row?.[key])), bodyOf = row => text(row?.[bodyKey(row)]);
  const isDraft = (value, kind) => Boolean(value && (CONTRACT[kind] ? text(value.instruction) : text(value.summary) || (Array.isArray(value.sections) && value.sections.some(bodyOf))));
  /** What a draft has no place for goes into `rest`, so that the reader sees it. */
  function fromObject(kind, value, typed) {
    const rest = {}, name = (item, spare) => item.toLowerCase().replace(/[^a-z0-9-]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 64) || spare;
    const known = ['title', 'kind', 'contract', 'status', ...(CONTRACT[kind] ? ['description', 'instruction'] : ['summary', 'domains', 'sections', ...LISTS_OF[kind]])];
    const isSaid = item => (Array.isArray(item) ? item.length > 0 : Boolean(item) && String(item).trim() !== '');
    for (const [key, item] of Object.entries(value)) if (!known.includes(key) && isSaid(item)) rest[key] = item;
    // What a known field holds in a form that nobody expects.
    for (const key of ['title', 'summary', 'description']) if (isSaid(value[key]) && typeof value[key] !== 'string') rest[key] = value[key];
    if (isSaid(value.sections) && !Array.isArray(value.sections)) rest.sections = value.sections;
    if (isSaid(value.status) && !(kind === 'problem' && value.status === 'open')) rest.status = value.status;
    const strings = key => {
      const all = Array.isArray(value[key]) ? value[key] : typeof value[key] === 'string' ? value[key].split('\n') : isSaid(value[key]) ? [value[key]] : [];
      const plainly = item => (typeof item === 'number' ? String(item) : text(item).replace(/\s*\n\s*/g, ' ')), items = all.map(plainly).filter(Boolean);
      const left = [...items.slice(20), ...all.filter(item => isSaid(item) && !plainly(item))];
      if (left.length) rest[key] = left;
      return items.slice(0, 20);
    };
    if (typed && text(value.title) && !same(text(value.title), typed)) rest.title = value.title;
    const made = draft => ({...draft, aside: Object.keys(rest).length ? JSON.stringify(rest, null, 1) : ''});
    if (CONTRACT[kind]) {
      const instruction = text(value.instruction);
      return made({title: typed || text(value.title), description: text(value.description) || summaryOf(instruction), instruction});
    }
    const used = new Set(), sections = [], rows = Array.isArray(value.sections) ? value.sections : [], odd = rows.filter(row => row && !bodyOf(row));
    for (const row of rows.filter(bodyOf)) {
      let id = name(text(row.id), `section-${sections.length + 1}`);
      while (used.has(id)) id = `${id.slice(0, 60)}-${used.size + 1}`;
      used.add(id);
      const more = Object.entries(row).filter(([key, item]) => !['id', 'title', bodyKey(row)].includes(key) && item && String(item).trim());
      if (more.length || text(row.title).length > MOST.title || (typeof row.title !== 'string' && isSaid(row.title))) odd.push({title: row.title, ...Object.fromEntries(more)});
      sections.push({id, title: text(row.title).slice(0, MOST.title) || `Section ${sections.length + 1}`, body: bodyOf(row)});
    }
    const [id, heading] = OVERVIEW[kind], summary = sentences(text(value.summary), 2000);
    if (used.has(id) && summary !== text(value.summary)) rest.summary = value.summary;
    // The overview is the first part of the page, also when the answer had it only as a summary.
    if (text(value.summary) && !used.has(id)) sections.unshift({id, title: heading, body: text(value.summary)});
    const named = strings('domains').map(item => [item, name(item, '')]), domains = named.map(([, id_]) => id_).filter(id_ => /^[a-z]/.test(id_)), strange = named.filter(([, id_]) => !/^[a-z]/.test(id_)).map(([item]) => item);
    if (strange.length) rest.domains = [...strange, ...(rest.domains || [])];
    // A page takes 32 parts.
    if (sections.length > 32 || odd.length) rest.sections = [...sections.splice(32), ...odd];
    return made({title: typed || text(value.title), summary: summary || summaryOf(sections[0].body), domains, sections,
      ...Object.fromEntries(LISTS_OF[kind].map(key => [key, strings(key)]))});
  }
  function fromText(kind, value, typed) {
    const {value: words, head, rest} = headed(value), found = titled(kind, words, typed || head.title || ''), {body, ahead} = found;
    // The name in the head of a file is a title when the text has none.
    const isName = !typed && !head.title && head.name && found.title === nameOf(body), title = isName ? head.name : found.title, after = ahead ? text(body.slice(ahead.length)) || body : body;
    if (head.name && !isName) rest.unshift(`name: ${head.name}`);
    if (typed && head.title && !same(head.title, typed)) rest.unshift(`title: ${head.title}`);
    if (!CONTRACT[kind]) {
      const [id, heading] = OVERVIEW[kind];
      if (head.description) rest.push(`description: ${head.description}`);
      return {title, summary: summaryOf(after), domains: [], sections: [{id, title: heading, body}], aside: rest.join('\n'), ahead};
    }
    const made = (description, instruction) => ({title, description, instruction, aside: rest.join('\n'), ahead});
    if (head.description) return made(head.description, body);
    // One sentence says what it is for, and the instruction follows. Without such a sentence all of it is the instruction.
    const [, first, more] = /^([^]*?)\n[ \t]*\n([^]*)$/.exec(after) || [], isSentence = first && first.length <= 600 && marks().blocks(first).every(([block]) => block === 'text') && !BOLD.test(first) && (first !== title);
    return isSentence ? made(plain(first), joined(ahead, more)) : made(summaryOf(after.startsWith(`${title}\n`) ? after.slice(title.length) : after) || title, body);
  }

  function read(kind, reply, {title = '', url = ''} = {}) {
    const typed = text(title).slice(0, MOST.title), notes = thought(text(reply)), answer = unfenced(notes.value, typed, kind);
    if (!answer.value) throw new Error('The answer has no text.');
    // JSON is an answer when it stands alone, as a site with an instruction of its own can ask for it. In a text it is an example.
    const found = parsed(answer.value), isObject = isDraft(found, kind), {aside: inner, ahead = '', ...made} = isObject ? fromObject(kind, found, typed) : fromText(kind, answer.value, typed);
    const draft = {contract: CONTRACT[kind] || RECORD, kind, ...made, title: made.title || nameOf(made.instruction || made.sections[0].body) || 'Untitled'};
    if (kind === 'source') Object.assign(draft, {url, metadata_questions: draft.metadata_questions || [], requires_metadata_review: true});
    if (kind === 'problem') draft.status = 'open';
    const isNoted = hasNotes(`${draft.title}\n\n${whole(draft)}`), doubts = [!isObject && answer.isUnsure && 'code', isNoted && 'notes'].filter(Boolean);
    return {draft, aside: joined(notes.aside, inner), around: !isObject && !isNoted && (answer.around || Boolean(ahead)), doubts};
  }

  /** The rows that were written with the overview. The others have a writer of their own. */
  const together = draft => (Array.isArray(draft.sections) ? draft.sections : []).filter(row => row && typeof row === 'object' && !row.provenance);
  function body(reply, title) {
    const notes = thought(text(reply));
    const bare = value => { const [first, ...rest] = value.split('\n'), heading = HEADING.exec(first); return heading && same(plain(heading[2]), title) ? text(rest.join('\n')) : value; };
    const found = unfenced(bare(notes.value), title, 'topic'), value = bare(found.value), isNoted = hasNotes(value);
    return {value, aside: notes.aside, doubts: [found.isUnsure && 'code', isNoted && 'notes', found.around && !isNoted && 'words'].filter(Boolean)};
  }

  function parts(draft) {
    if (CONTRACT[draft.kind]) {
      return [
        {key: 'description', label: 'What it is for', value: text(draft.description), needed: true, most: MOST.description},
        {key: 'instruction', label: 'Instruction', value: text(draft.instruction), needed: true, most: MOST.instruction},
      ];
    }
    // A draft of an earlier version, or one that a site changed, can lack anything.
    const sections = together(draft), rows = sections.map((row, index) => (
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
    const next = JSON.parse(JSON.stringify(draft)), first = text(together(draft)[0]?.body);
    next.title = text(title);
    for (const {key, list} of parts(draft)) {
      if (!(key in values)) continue;
      const value = text(values[key]), section = /^section:(\d+)$/.exec(key);
      if (section) together(next)[section[1]].body = value;
      else next[key] = list ? value.split('\n').map(line => line.trim()).filter(Boolean) : value;
    }
    // The line of the lists follows the text that it was made from. One that somebody wrote stays.
    if (first && draft.summary === summaryOf(first)) next.summary = summaryOf(together(next)[0].body);
    const wrong = problem(next);
    if (wrong) throw new Error(wrong);
    return next;
  }
  function whole(draft) {
    const rows = parts(draft).filter(part => part.value), single = rows.length === 1;
    return rows.map(({label, value, list}) => `${single ? '' : `## ${label}\n\n`}${list ? value.split('\n').map(line => `- ${line}`).join('\n') : value}`).join('\n\n');
  }
  /** The doubts that are left when a reader has changed a draft: those about words that are still the same. */
  function left(doubts, from, next) {
    const isText = whole(from) === whole(next), isTitle = from.title === next.title;
    return doubts.filter(doubt => (doubt === 'notes' ? (isText && hasNotes(whole(next))) || (isTitle && hasNotes(next.title)) : isText));
  }
  window.AI_LEARN_ENTRY_DRAFT = {ask, extras, read, body, problem, parts, change, left, text: whole};
})();
