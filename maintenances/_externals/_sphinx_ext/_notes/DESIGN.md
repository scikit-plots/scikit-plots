# What we build, and why

Read this page before you plan a change to the Assistant, AI Learn, the page feedback, the collections or the
template. It says what the product is, what stays true and what is already decided, so that people and AI
sessions who never met end in one product.

| Question | Answer |
|---|---|
| What is true today? | the code, its schemas and its tests |
| What is it for, and what must stay true? | this page |
| How is content created, and how does a part look and behave? | [`CREATING.md`](CREATING.md), [`UI_DESIGN.md`](UI_DESIGN.md) |
| Where is a thing kept, and who may see it? | [`STORAGE.md`](STORAGE.md) |
| How is it tried like a reader does? | [`UI_TESTING.md`](UI_TESTING.md) |
| What comes next? | [`OPEN_WORK.md`](OPEN_WORK.md) |

When this page and the code disagree, one of them is wrong. Change that one in the same pull request.

## What it is

**A site where one person or a team collects, checks and explains a subject for years.** The subject can be
anything: a course, technical documentation, a checklist, an inventory, a book, a game, animals, plants,
architecture, art, mathematics. Learn is one such site, about machine learning. The template is the start of the
next one. The engine must not know the subject.

| Who | Comes to | Must never need |
|---|---|---|
| Reader | find, understand, ask, mark | an account, a key or a model |
| Contributor | start a topic, add a source, write a part or have it written | to know Git or JSON |
| Site owner | choose the words, the parts, the places, the services | to change code |
| Maintainer | decide what becomes public | to trust a model |

### Where it runs, and for whom

| | One person, offline | A team on an intranet | A public site |
|---|---|---|---|
| read | the built files, from the disk | an own web server | any host |
| make | a model on this computer behind an own service, and the pages over an own web server (a service refuses a page from the disk); without a model by hand in the files | an own service with own keys | a service with a key, or the reader's own |
| **mine**: drafts, answers, marks, switched-on prompts | in this browser | in the browser of each member | in the browser of each reader |
| **published**: the same for everybody | file, `learn_content.py apply` | pull request, or the same file | pull request, read by a person |

It is one page, one request and one planner in all columns. What is personal is never sent by itself, and what is
published is never personal.

## How it fits together

```text
 source ------------> topic <------------ open problem
 evidence          the centre             what is not known yet
                        |
      texts, videos, audios, documents, whiteboards
      made from the topic and its sources, and made again when they can be better

 question --> records that fit --> answer on the page of the best one --> draft --> review --> published
          \-> no record fits ---> a new topic starts with this question
```

- **The topic is the centre, and sources are its evidence.** A source is anything that somebody can check: a page of
  a documentation, a paper, a book, a film. A topic may have none yet, and then its page says so.
- **An open problem is a gap with a name.** It leads to the topics and sources that it needs.
- **Everything that is made can be made again**: by another person, another model, for other readers. The new
  version stands beside the earlier ones. Nobody has to start over.
- **The meaning is fixed, the words are free.** There are few kinds of records, and each always means the same, so
  that checking, publishing and rating work everywhere. What a reader sees is the choice of the site.

## What stays true

| # | Rule | Why | Held by |
|---|---|---|---|
| 1 | The JSON in Git is the only source. Pages are made from it, and the same input gives the same files. | Anybody can check, copy and rebuild it, in ten years as well. | `test__materialize.py` |
| 2 | A build asks no model and no server for content. | It works offline, costs nothing and cannot change by itself. | [`AI_LEARN.md`](AI_LEARN.md), "Safe editing rules" |
| 3 | The site is complete without AI. A model adds something, it never carries something. | Services end, cost money and refuse. | `learn.rating-no-service`, `learn.offline` |
| 4 | Nothing becomes public before a person has looked. What AI wrote says so. | A model can be wrong with confidence. | `test__publication.py`, `test__disclosure_markers.py`, `catalogue.who-wrote-a-topic` |
| 5 | Nothing is made up. A gap, a failure and a missing source are said as they are, and an answer names its records. | One invented source costs the trust in all others. | `learn.cut-reply`, `learn.no-text` |
| 6 | What somebody typed, made or paid for is not lost: not by a press, a reload, a second tab or a failure. | It cannot be made again. | `test_draft_store_js.py`, `learn.draft-after-reload` |
| 7 | Nothing leaves the browser before a press that says so, and what becomes public is shown before it. Keys are at the proxy, never in a page, a record or a setting. | A page is public, and so is its source. | `test__credentials.py`, `learn.secret-in-draft`, `learn.what-becomes-public`, `learn.a-file-instead` |
| 8 | A record, a draft, an address and the reply of a model are data. They are never run and never obeyed. | Anybody can write one. | `test_url_sinks_js.py`, `learn.hostile-draft` |
| 9 | One function for one thing, one place for one action. The old way goes when the new one comes. | Two ways drift apart, and each repair is then done once too few. | review |
| 10 | It works with no record, with one and with thousands, and with thousands of versions of one text. What a page carries grows with that page, not with the site and not with its history. | A site that grows for years must not get slower for its first reader. | sites `empty` and `many` of `docs_stack_ui.py`, `learn.many-versions`; the limits that are left are in `one-template-for-any-subject-domain.md` |
| 11 | It works for every subject and every language. No list in the code decides what a subject is. | The next site is about owls, in Turkish. | review |
| 12 | We learn from others why something works. We copy neither look nor words. | The product is its own, and so is its license. | review |
| 13 | Every version of a text keeps its recipe: the records that it was made from, the model, for whom it was written. What nobody knows is left out. | Only then can it be made again, compared, and found out of date. | `test__recipe.py`, `catalogue.how-a-text-was-made` |

When two rules pull in different directions: **true, then safe (nothing private gets out, nothing is lost), then usable
by everybody, then simple, then fast, then pretty.**

## How a change is made

1. **Name the reader and the question.** Who stands where, and wants to know or do what? If nobody does, stop.
2. **See it on the real page**, twice, with a number or a picture. An opinion about code is not a finding.
3. **Find the one cause.** Ask why until the answer is a place in the code. Look where else it acts.
4. **Read what is decided**: this page, the part in `UI_DESIGN.md`, the ledger note. Continue a note, never start a second.
5. **Think of the edges** below before the first line of code.
6. **Show it first.** A change that readers see is shown to the maintainer as a picture of the real page, before and
   after, and is published after a yes.
7. **Make the smallest change that is complete**, and remove what it replaces.
8. **Prove it.** New tests fail on the old code. A mutation of the new code makes them fail. A real browser does it on
   every site that has it, wide and on a phone. A size and a time are measured, not assumed.
9. **Publish one cause per pull request**, then look at it on the template and on Learn. Both are ready in minutes;
   the main documentation takes over an hour.
10. **Leave the tree clean.** What is left over gets a note. What was decided gets a row on this page.

Ask the maintainer only when the choice is theirs: the look, what becomes public, what costs money, what is taken away.
Decide everything else, and say what you chose and why.

### The edges

| Edge | Ask |
|---|---|
| Amount | nothing, one, two, a page, five thousand |
| Service | none, slow, refused, cut off in the middle |
| Reader | presses twice, reloads, has two tabs, blocks storage, is offline, goes back |
| Screen | phone, keyboard only, screen reader, dark, large letters, paper |
| Language | accents, no spaces between words, right to left, a word longer than the line |
| Subject | read the text aloud with "recipe", "owl" or "spare part" in the place of "model" |
| Trust | the record was written by somebody who wants to harm |
| Time | a second run changes nothing; a year later the reason can still be found |

## Decided

By the maintainer. Do not propose the opposite without a new fact.

| Date | Decision | Where it is worked out |
|---|---|---|
| 2026-12-21 | No second way for old versions before 1.0. | `.claude/new-chat-template.md` |
| 2026-12-23 | A place is named after its site: `<owner>/<site>-<kind>`, and a copy ends in `-backup`. | `STORAGE.md`, rule 2 |
| 2026-12-24 | The page of a record keeps its cards, with all actions in sight. An article with menus was tried and taken back (#1414). | `UI_DESIGN.md`, "The page of a record in AI Learn" |
| 2026-12-24 | A video shows the player of its platform, with picture and title. An empty box before the press was tried and taken back (#1422). | `UI_DESIGN.md`, "A video" |
| 2026-12-24 | A vendored extension keeps the logic of its author. | `UI_DESIGN.md`, "A video" |
| 2026-12-24 | A press on a question of *Continue Learning* opens its answer on a page of its own (#1420). | `UI_DESIGN.md`, "A question of Continue Learning" |
| 2026-12-24 | The search of AI Learn finds records of AI Learn only. Other pages of a site are put off, not refused. | this row |
| 2026-12-24 | A list of records is asked through the same box as a record, and the list is the answer. The heading *Trending* went. | `UI_DESIGN.md`, "A list of records" |
| 2026-12-24 | The template serves any subject, one person as well as a team, and a topic that is not there yet can be started. | `one-template-for-any-subject-domain.md` |
| 2026-12-24 | The panel can be moved, and an open one comes along to the next page, but not on a phone (#1435, #1438). | `UI_DESIGN.md`, "The panel" |
| 2026-12-24 | A reader asks about marked text; it goes with one question and never before **Send** (#1441). | `UI_DESIGN.md`, "The panel" |
| 2026-12-24 | Every version keeps its recipe. On it stand, in this order: make it again with one press, say when a source has changed since, compare and combine, sources without a web address, room for thousands of topics, then the words and parts of a site's own. | `one-template-for-any-subject-domain.md` |
| 2026-12-24 | What an author wrote for the model becomes public only when the author ticks it, for each draft again. | `UI_DESIGN.md`, "Before a draft is sent" |
| 2026-12-24 | `_sphinx_rawfiles` stays in the tree. Its removal is put off (#1406). | this row |
| 2026-12-24 | The check before sending asks about what the reader brings, not about what the site publishes itself. | `_publishedOnPages` in `ai-assistant.js` |
| 2026-12-25 | A text can be made again without a limit, and no version is deleted. The page shows the published one and the newest four; a page of their own has all. | `UI_DESIGN.md`, "Who wrote it" |
| 2026-12-25 | A question that did not arrive waits and goes by itself. A failure is one card with one thing to do, not an answer with buttons. | `UI_DESIGN.md`, "An answer that did not come" |
| 2026-12-25 | The PDF button stays as it is, also on a site without a PDF, where it opens the home page. A real PDF makes a page too heavy, and it is rarely needed. | this row |
| 2026-12-25 | The service does not take the text of a file out of a link that a page from before #1462 has made. The sites are kept up to date instead. | this row |
| 2026-12-27 | The panel steps aside when the keyboard comes to something that it covers. The page does not scroll for it: that freed none of 22 (#1535). | `UI_DESIGN.md`, "The panel" |
| 2026-12-30 | A page has one overview, made like every other section: one press, this section, nothing else. The media stand in one menu with switches, and one page has all of them. | `UI_DESIGN.md`, "The page of a record in AI Learn" |
| 2026-12-30 | One form makes all nine kinds, and the same in small makes a section. *For whom*, *Settings* and *Model* are one line each that opens at a press. *Create* opens a form, only *Generate* sends. The kinds have one order. | `UI_DESIGN.md`, "The form that creates something" |
| 2026-12-30 | Only a topic has media on its page. A source is there to track the real work that a site relies on. | the README of `_sphinx_ai_learn`, "Media" |
| 2026-12-30 | *Generate draft* writes the overview of an entry, as a plain text. Every other part is made one by one, with a button of its own. | `CREATING.md`, "The path" |

## Not decided yet

The way to words, parts and fields of a site's own, and to sources without a web address, is worked out in the ledger
note `one-template-for-any-subject-domain.md`. A proposal there is a proposal. It becomes a decision with a row above.

## How to change this page

- It says what holds now, without a history. A decision that was taken back is replaced by the new one with its reason.
- A rule needs a reason, and something that holds it: a test, a case, or an honest "review".
- What is about one part belongs to `UI_DESIGN.md`, what is about a place to `STORAGE.md`. Here is only a link.
- It stays short enough to be read in five minutes. `test_docs_stack_notes.py` fails when it gets long, or names a file,
  a test or a case that is gone.
