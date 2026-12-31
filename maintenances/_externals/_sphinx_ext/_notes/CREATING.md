# How content is created

Read this page before you change a form, a request to a model, a draft, a source or an open problem of AI Learn. It says how a
page comes to be, what each step promises to the reader, and how you add a new kind of thing. [`DESIGN.md`](DESIGN.md) says why,
[`UI_DESIGN.md`](UI_DESIGN.md) how it looks, [`AI_LEARN.md`](AI_LEARN.md) where the code is.

## The idea

When no rule below answers a question, these sentences do.

- **Begin small, stay whole.** One sentence and a title are a complete entry. Everything else can come tomorrow, by somebody else.
- **The site knows no subject.** A film, a plant, a spare part, a chapter, a check list and a proof are the same five blocks.
- **People decide, a model helps.** It writes a first version of a text. It decides no fact, no link and nothing that becomes public.
- **What is known, what is thought and what is missing look different.** A gap is no fault. A hidden gap is one.
- **Mine and ours are two places.** What I mark is mine and stays with me. What we publish was seen by a person.
- **It is still there in ten years.** Plain files, open forms, no service that must live on.

### Five blocks for every subject

| Block | What it is | A film | A spare part | A lesson |
|---|---|---|---|---|
| **Thing** | one entry with a name, its other names and a short text | the film, also by its first title | the pump, also by its number | the lesson |
| **Facts** | short values that can be sorted and compared: a number with a unit, a day, a choice, a list | year, minutes, country | how many, where, last check | level, minutes |
| **Links with a meaning** | from one thing to another, read from both ends | "plays in", "follows" | "belongs to", "replaces" | "needs first" |
| **Texts** | overview and parts, with versions and sources | what it is about, how it was made | how to change it | explanation, exercises |
| **My marks** | in my browser: status, how far, my own note | seen, "5 of 12" | checked today | done |

Today a site has things, texts and a part of the marks. Facts, named links and "how far" are planned:
`one-template-for-any-subject-domain.md`.

- A **fact** comes from a person or a source and names it, because two good sources can differ. It says when it holds for a part only.
  A model may propose one, and the proposal is marked until somebody took it.
- Something that nobody would look up alone is a fact of another thing, not an entry: an episode, a screw, an exercise.
- A picture or a text of somebody else needs a license, and the entry names it. A fact is free, a description is not.
- What gives away the end of a story is closed until the reader opens it, and it is in no list, no heading, no search result and no overview.
- A quotation is word for word from a named edition, with its place. A model names the place, never the words.
- A collection says its rule. What a pattern or a model chose is a proposal until a person looked at it.
- Where groups read a text differently, their readings stand side by side with a source each. The site chooses none.
- An address stays. When two entries become one, the old address leads to it.

## The path

```text
 question -> records of the site that fit -> read
         \-> none fits -> the form -> overview -> draft -> one part after the other -> review -> public page
                                                                                                    |
                               next question, related problem, better version, new source  <--------+
```

1. **Search first.** What the site has is shown before anything new is made. That costs nothing and prevents two pages about one thing.
2. **The overview comes first.** One short text says what the thing is. All other parts are written from it and from the sources.
3. **One part at a time.** Each part has its own button, its own request, its own failure. A part that nobody wrote says so.
4. **A person looks.** Then it is public, with the name of who proposed it and the model that wrote it.
5. **A page is a start.** It leads to the next question, and everybody can make each part again.

## Rules

*Held by* names a test or a case. *Planned* names the ledger note where the work is described: until it is done, the rule is a goal
and not yet the truth.

| # | Rule | Why | State |
|---|---|---|---|
| 1 | A new entry begins with its overview, and with nothing else. | A short text is quick to read, to correct and to throw away. A whole page of guesses is not. | Held by `learn.entry-draft-is-read-and-changed` |
| 2 | A model is asked for a plain text, never for a data format. | Every model can write a text. One wrong comma in a data format loses the whole answer. | Held by `test_entry_draft_js.py` |
| 3 | An answer that came is shown, whatever it looks like. | Somebody waited and perhaps paid for it. | Held by `test_entry_draft_js.py` |
| 4 | The page makes what it can know by itself: the title from the first heading, the short text from the first paragraph, links from the title. | It costs nothing and invents nothing. A model invents addresses. | Held by `test__searches.py` |
| 5 | A press says before what it sends, and one press sends one request. | Consent, and no surprise on the bill. | Held by `learn.section-line` |
| 6 | An address never sends. Opened, shared or loaded again, it fills in a form or shows what is there. | A link can come from anybody. | Held by `test_answer_js.py` |
| 7 | What a part needs is said before the press, not after it. | A button that cannot work is a trap. | Held by `test_record_generation_js.py` |
| 8 | A text without a source says so where it stands. | The surer a text sounds, the less a reader asks. | Held by `test__pages.py` |
| 9 | "Not looked at yet", "nothing found" and "could not be read" are three different sentences. | An empty list that means all three means nothing. | Planned: `an-open-problem-is-a-dead-end.md` |
| 10 | Nobody can publish without a review, also not a program with a key. | Words that a model wrote to itself reach the public otherwise. | Held by `test__publication.py` |
| 11 | A source is anything that somebody can check, and the page says where to find it. | A book on a shelf is a source. | Planned: `a-source-is-only-a-web-address.md` |
| 12 | No single provider of sources is built in as the only one. | The next site is about owls, and owls are not in an archive of papers. | Planned: `a-source-is-only-a-web-address.md` |
| 13 | A picture, a film and a recording have words beside them that say the same. | Not everybody can see or hear it. | review |

## What a model is asked for, and what we do with it

| Kind | The model writes | The page adds |
|---|---|---|
| topic, source, open problem | a first line `# Title`, then the overview | the short text of the lists, who, when, which model, from which records |
| a part of a page | the text of this part | the same |
| topic prompt, skill | a first line `# Title`, one sentence what it is for, then the instruction | the same |

An answer goes through these steps, in this order. The first one that fits ends the way:

1. It was cut at the length limit, or is longer than a draft may be: say so, show all of it, and send it only after somebody repaired it.
2. It is one JSON object and nothing else: read it as a draft, as models answered until 2026. With words around it, it is an example.
3. It is a text: a `# Title` in the first line, or behind one line of words, is the title. A title that the reader typed wins. Without both, the first sentence is the title.
4. It is empty: say so. The form stays as it is.

Every word of a text stays in the draft, also a greeting: only a reader can know what belongs to it. What is surely no text (notes that a
model wrote to itself, fields of data without a place) stands below the draft, and the page says so.
Nothing is repaired by guessing, and no second request goes out by itself.

## Sources

The reader enters **one** thing, and the page recognizes what it is. The order matters: the first that fits.

| What was entered | Recognized by | The page shows |
|---|---|---|
| an address, `https://…` | how it begins | a link |
| the number of a paper, `10.…/…` or `doi:…` | its form | a link to `https://doi.org/…` |
| the number of a preprint, `2612.01234` | its form | a link to the preprint |
| words: "ISBN …, chapter 3", "shelf 4, folder B" | everything else | the words, without a link |
| nothing | | "Nobody has said where to find this source." |

- What a reader sees of a source is what the reader entered. A title or an author from another server comes only after a press that
  names the server, and can be corrected.
- A new provider is one row of a table with a name, a form and an address. It is optional for a site, and nothing breaks without it.
- Keys of a provider are at the proxy, never in a page.
- Where readers look further is a choice of the site (`ai_learn_look_further`). None is built in, and a site is told a title only after a press.
- A claim names the source and the place in it: a section, a page, a minute.

## Open problems

- **Statement**: one sentence that begins with what has to be found out. **Background**: what is known, and why it matters.
  **References**: the source, and the place in it where the question is raised. **Related**: topics and other problems.
- **From a page to a new entry.** The part that shows records of a kind has the button that makes one (`CREATES` in `_registry.py`), and each
  point of a part that names what is missing leads to the form with its words (`GAP_SECTIONS`). The form gets the record as what it is about.
- **The way back.** A topic or a problem is linked with the records that it was made from when it is published (`_made_from()` in
  `_publication.py`), and both pages show it. The reviewer sees the link in the file, and can take it out. A source gets no such link: what
  it is evidence for is a claim, and a person decides about it.
- One problem that several sources raise is one record with several references (`_join.py`).
- Somebody who worked on a problem adds a **finding**: what was tried, what came out, how to repeat it. A finding that failed is
  one too. It goes through the same review as every other text, and it does not close the problem by itself.

## Procedures

### Before you build

1. Read `DESIGN.md`, this page, and the ledger notes that *Planned* names. Do not explore again what stands here.
2. See the real page of today twice. Write down a number or take a picture.
3. Draw the new one into the real page, with made-up names and texts, and show it to the maintainer. Build after a yes.

### Add a kind of thing that a reader can create

1. One row in `KINDS` (`_form.py`), at the place where it stands in the order. `test__form.py` holds the order.
2. The words of its request in `entry-draft.js`, a plain text as above.
3. The part that its overview belongs to, `SUMMARY_SECTION` in `_registry.py`.
4. What may be published of it, `_publication.py`: every field has a limit, and an unknown one is refused.
5. Its case in `docs_stack_ui_data/cases/`, and its request in `docs_stack_ui_data/requests/`.

### Change a request

1. The file with the requests changes in the same pull request, so that a reviewer reads what the model will read.
2. Try it with the stub models of the proxy, with a model that chats around its answer, and with an answer that is cut.
3. Say in the pull request what it costs: more or fewer words than before.

### Check a draft before it becomes public

1. Every number, name and claim: is it in the source, at that place? If there is no source, does the page say so?
2. Does a sentence talk to itself ("wait", "let me", "I need to", "[?]")? Then a model forgot to remove its notes. Send it back.
3. Read it aloud. Would a newcomer understand it?
4. Is there a page about the same thing? Then it is a new version, not a new page.

### Learn from something outside

Look at how others solve a task, and write down **why** it works, in our words, as a rule above. No name, look, word or picture of
another product goes into a rule, a text or a page (`DESIGN.md`, rule 12). What did not work is as useful as what did.
