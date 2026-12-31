---
title: "_sphinx_ai_learn: the template site only fits machine-learning topics; a clone cannot describe its own domain, re-generate, or bring its own sources"
status: open
kind: "api"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "goal review for sphinx-ai-learn-template as a generic long-term media site (2026-12-21)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "feature"
towncrier_fragment: ""
---

# _sphinx_ai_learn: the template site only fits machine-learning topics; a clone cannot describe its own domain, re-generate, or bring its own sources

## Summary

sphinx-ai-learn-template should be an open-source starting point for a
long-term, collaborative, AI-assisted media site on **any** subject: a
course, technical documentation, an inventory, a checklist, a book, a game,
a natural-history catalogue (animals, plants), architecture, art,
mathematics. Today a clone gets a machine-learning site and has to edit
code to become anything else.

## Why it matters

- The value of the site grows with time: sources accumulate, sections gain
  versions, contributors add evidence. That only pays off if the site's
  shape fits the subject from the first day.
- Media made with one model or prompt today should be re-made with a
  better one tomorrow, from the same sources, without starting over.
- Sources scattered across drives, bookmarks and chats become chaos; the
  site should be where they are recorded, checked and cited.

## Current evidence

- `_schema.py` `DOMAINS`: eight fixed machine-learning and data domains
  (configurable only through the Sphinx value `ai_learn_domains`, which
  `site.toml` does not expose).
- `_form.py`: the readers, purposes, tasks and roles, the ready sentences and
  every word of the forms are one table in the code (`LENSES`, `WISHES`,
  `KINDS`). A site cannot change them yet.
- `_registry.py` `TOPIC_SECTIONS_BEFORE_PROMPTS` /
  `TOPIC_SECTIONS_AFTER_INTERACTIONS`: the Topic page structure (Summary,
  Topic to Video, Open Problems, Continue Learning, ...) is code.
- Record kinds are fixed (`_schema.py` `KINDS`; `topic`, `problem`,
  `source`, `skill` and four media kinds), and their user-facing names
  ("Topics", "Open Problems", "Sources") are literals in templates.
- Already generic and reusable: Skills and Topic Prompts are registries a
  site extends without code, and fan out to every Topic; sections keep an
  append-only generations ledger with per-generation contributors and
  feedback; drafts record model, lenses, context IDs and base revision.
- `site.toml` / `copier.yml` ask for name, author, site ID, repository and
  theme, nothing about the subject.
- **Size.** Measured on 2026-12-21 with generated Topics of the full page
  structure (31 files each): the catalog is refused between 400 and 450 Topics
  (`_schema.MAX_BYTES`, 2 MiB for all records with their published texts). Next
  come `MAX_JSON_FILES` 20,000 (about 620 such Topics) and `MAX_SUBJECTS` 1,000.
  Speed is not the limit: 400 Topics load in 1.8 s and write in 4.9 s with a
  104 MiB peak.
  That is the materializer alone. The whole build, measured on 2026-12-23 with
  402 generated Sources of 5 files each: 285 s, a peak of 3.6 GiB, 2,171 pages,
  419 MiB. The content of the public Learn site, 50 records: 35 s, 0.5 GiB,
  697 pages, 74 MiB. Since then a record page holds only the records that it names: 33 KiB instead of 8.6 MiB for
  all pages of the test site `many`. What *Explore a topic* searches is one file, loaded with the first search:
  2.0 MB and 0.2 s for 1,000 records, 10 MB and 1 s for 5,000.
- **The library holds the catalog too.** Bookmarks, Collections and the three collections each contain the whole catalog, about 270 bytes a
  record: 7.6 of 37 KiB with 28 records, 2.7 MiB with 10,000.
- **Years of re-generation: done on 2026-12-25.** A text can have any number of versions, and
  they do not count for the 2 MiB. The file of one text has room for about 5,000
  (`_materialize.MAX_JSON_BYTES`, 16 MiB), and the planner names the file when it is full.
- **Tried on 2026-12-24** with a checklist, an inventory, an animal and a Turkish building as topics of a copy of the
  template, made with `tools/learn_content.py new`:
  - The records, categories of any name (`#safety`, `#birds`) and headings of their own work without a change of code.
  - The page of the inventory has 18 headings in sight, and two of them have a text: *Topic* and *Shelf A*. Below them every
    topic has *Compare models through explicit assumptions* and *Validate probability outputs before using them for
    decisions*, also the barn owl.
  - A book on a shelf is refused as a source: `error: a source needs --url`.
  - A table and check boxes are shown since the same day. A box shows what the text says; ticking it is phase 2.

- **Done on 2026-12-25:** every published text, overview and new record keeps its recipe (rule 4 without the operations;
  `PUBLICATION_LIFECYCLE.md`, "The recipe of a text"). Left of it: videos, audios, documents and whiteboards name only
  `made_with`, and the instruction of a topic prompt is not among the records that a text was made from.

## Root cause / current understanding

Verified: the presentation vocabulary, page structure and lens options were
written for the first site (machine learning) and never separated from the
generic engine (records, sources, generations, publication), which already
works for any subject.

## Expected behavior

Design rules:

1. **Fixed semantics, configurable vocabulary.** Internal kinds stay a
   small fixed set with fixed meaning (subject, source, open question,
   skill, prompt, media), so validation, publication, identity and
   feedback stay generic. Everything a reader sees is configuration: kind
   names (a "Topic" may be a Lesson, Item, Species, Chapter or Room),
   section templates per kind, the domain taxonomy, and the lens options.
2. **Domain packs.** One versioned file, `learn-ai/domain-pack.json`
   (contract `learn.domain-pack.v1`; not "site profile", which is the
   proxy's word for a site's capabilities), holds that configuration and is
   validated like content. The template ships packs (general, course,
   technical docs, inventory, checklist/procedure, book/reading, natural
   history, collection/catalogue for art and architecture, game design);
   Copier asks for one, and `tools/learn_content.py pack
   {list,show,use,validate}` switches or checks it later. A pack is a
   starting point, edited freely; nothing in code assumes a pack.
3. **Typed fields where prose is not enough.** A pack may declare
   structured fields per kind (text, number with unit, enum, date, list,
   URL, checklist item with state), so an inventory item has a quantity
   and location, a species has a taxonomy, a procedure has ordered checks.
   Drafts carry them, review shows them, pages render them as tables, and
   the same validation runs in the browser, the workflow and offline.
4. **Grounded composition, logged.** Generation works from explicit
   context with named operations: *compare* (two or more records into a
   structured comparison), *combine* (several sources into one synthesis),
   *specialize* (one record for another audience, purpose or depth),
   *customize* (a user brief). An operation is a recipe with several records.
   The recipe of a generation gets the operation when there is one.
5. **One-click re-generation, any model, any media.** Every published
   section and media item offers "re-generate": same settings, another
   model, another lens or another media form, prefilled from its logged
   lineage. The result is a private draft linked to its parent; publishing
   adds a generation (never overwrites), and review chooses the active one.
6. **Sources as durable records.** A source records what it is, where it
   lives and how it was checked: canonical URL or local path, content
   SHA-256, version or retrieval date, licence, storage (in the repository
   when small and redistributable; otherwise an external pointer: a
   local path, an object-store URL, never a credential), extracted text
   location, and explicit check states ("not checked" is not "none").
   Local files are digitized in the checkout by the extraction tool
   (text, PDF, office documents, e-books, images, audio transcripts),
   offline, and the record keeps the checksum so a changed file is
   noticed.
7. **Long-term tracking.** Each record has a lifecycle (draft, reviewed,
   active, superseded, archived). When a source's checksum or version
   changes, the sections generated from it are flagged "source changed
   since generation" until re-generated or confirmed. A scheduled check
   (in the clone's CI) reports stale sections, unreachable sources and
   unchecked metadata as an issue or summary.
8. **Easy for a newcomer, open for an expert.** A clone becomes its own
   site through Copier answers and one pack choice, with no code edit; the
   guides show one path for each common domain. Experts edit the pack,
   add fields, prompts and skills, or bring their own models and storage.
   Everything also works offline (the AI Learn note on drafts and
   publication, rule 8).

### What a catalogue needs besides (2026-12-30)

The maintainer asked that the template also serves catalogues and wikis: films, series, books, figures of a story, animals, plants, parts of
a store. Rules 1 to 8 hold. Six large catalogues and wikis were read like a reader does, and what they need was compared with what a
record can hold today. These points are missing:

9. **Other names.** A thing has a name and any number of others: a first title, a short form, a number, the name in another language.
   Search, the check for a double and `_join.py` know all of them. Today only the title counts. One name for several things gets a page of
   its own: each with its kind and one line, the most wanted first.
10. **Links with a meaning.** `related` is a list without a reason. A pack names the kinds of links with a word for each end ("follows",
    "is followed by"), which kinds of things they join, and whether there can be several. A link is written once, at one end, and shown at
    both. A build refuses a link to nothing and says which record has it.
    A link can say more: as what ("plays Ada, voice only"), until when ("former"), under which name. Two things can have several links: one
    person writes and directs.
11. **Facts can be used.** A list shows them as columns, sorts and filters by them, and compares two things side by side. The catalog of the
    browser holds only the facts that a list needs.
    A fact can hold for a part only: for one country, one edition, from a day on ("161 chapters, on 16 March 2021"). It then says so. Two
    sources can differ: the entry keeps the value that somebody chose, its source, and the other value beside it.
12. **Many at once.** A table (CSV or JSON) becomes records: each row has a key of its own, so the same table again changes nothing, and a
    changed row is a change of that record. A dry run says first what is new, changed, the same or wrong, row by row. A wrong row stops
    nothing else, and nothing is written before a yes.
13. **How far am I.** A mark has the words of the pack ("Seen", "Planned", "Checked"), and where a thing has a length, a count: "5 of 12".
    A reader can take all marks along as a file, and put them into another browser without a double. A mark can be set from a list, with one
    press on the card, and "wanted" and "done" are two marks.
14. **Closed parts.** An author marks a part or a fact as "gives away the story". It is closed on the page and absent from lists, search,
    previews and what a model gets for a short text. The heading of a closed part is neutral: a table of contents with "The end of Ada"
    gives it away as well. An overview never tells the end.
15. **Rights.** Facts, texts and pictures that come from somebody else name where they are from and under which license. A pack can ask for
    it. Without one, a picture is a link and no copy.
16. **An address stays.** The number of a thing is its address, and words in it may change. When two entries are joined, or one is replaced, the
    old address leads to the new one. Today the oldest of the joined drafts keeps its address, and those of the others are gone.
17. **How complete is it.** An entry says what is missing, from the fields and parts that its pack asks for, and each missing thing has its
    button. It is a list for helpers, never a mark for a person.
18. **One story, several works.** A book, its film and its game are three things with links, not one with three sets of facts. What is the same in
    all of them stands once.
19. **A work with a fixed text**: a scripture, a law, a play, a standard. It is one thing with **places** (book, chapter and verse; article and
    paragraph; act, scene and line), not thousands of entries. The site has the text of each edition as a file with its license, or only a
    link. A pack names the steps of a place, their order in the work, and other ways to count, because editions can number differently.
    A place can be a range. Today `locator` is free text, and nothing can sort or check it.
20. **A quotation is exact.** It names the edition and the place, and the build compares it word for word with the text of that edition. A
    model names a place and never writes the words: the site puts them in. Where the site has no text, the quotation says "not compared".
    Two editions can stand side by side.
21. **A collection says its rule.** "All places where the author speaks of the work" is a choice. It says what belongs to it, what does not,
    and who chose. What a search pattern or a model found is a proposal until a person looked at it, and the page says how many of them
    somebody has checked. In a public collection that was made with patterns, words of the story stood as words of a speaker, and a
    warning about others who say "I am ..." was counted as such a statement. A count beside a list is only as good as its rule.
22. **Several readings.** Where groups read a text differently, each reading stands beside the others, with who holds it and a source. The
    site chooses none, and a model is told to name the readings and not to judge them. The text, a reading and a note of the reader look
    different, so that nobody takes one for the other.
23. **One thing in several languages.** A page in another language is the same thing, and each page leads to the others. Where a page is
    missing here and is there in another language, the link says both: "not here yet" and "read it in English". A page that
    is translated in part says how far, beside the name of each language, and what is missing is one press away. The words around the pages are the note `the-pages-speak-only-english.md`.
24. **A first page that leads in.** For somebody who comes without a question: a few chosen pages, the newest ones, those that became much
    better, and one by chance. Then all kinds, and all pages by subject, by place, by person and by license. A site chooses which of them it shows.
25. **Work that waits for a helper.** Lists that the site makes by itself: pages without a source, pictures that nobody has named, pages
    that many links lead to and nobody wrote, wishes. Each row has its button. A newcomer finds something small to do there.
26. **One thing in several shapes.** A subject can be a short explanation, a course in chapters, a list of words, a text with its
    quotations, or a table of facts. Each shape has its own purpose, and they lead to each other because they are about the same thing. A
    page also says for whom it is: "for children from 8 to 12", "you know what a matrix is". The same subject for another reader is another
    shape, not a second thing.

They change the order below only in one point: 9 and 10 belong to phase 1, because a pack without links cannot describe a catalogue. 11 goes
with phase 2, 12 with phase 4, 13 with phase 5, 14 to 18 are small enough to come alone, and 19 to 22 are a pack of their own
after phase 4, because they need the text of a source on the site. 23 waits for the note about the words, 24 and 25 come
alone, and 26 comes with phase 2, because a shape is a kind with fields and parts of its own.

## Affected paths and ownership

- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/`: `_schema.py`,
  `_registry.py`, `_materialize.py`, `_pages.py`, `_publication*.py`,
  `_templates/learn/`, `_static/`, a new domain-pack module and contract.
- scikit-plots/sphinx-ai-learn-template: `copier.yml`, `site.toml`,
  `tools/learn_content.py`, packs, guides, CI (the scheduled check).
- scikit-plots/learn: adopts the "general" or a "machine-learning" pack
  so its pages do not change.
- `scikitplot.corpus` readers for local source extraction (optional
  dependency; offline).

## Constraints and non-goals

- No backward compatibility (maintainer decision 2026-12-21); learn moves
  to a pack that reproduces its current pages.
- Internal kinds are not user-definable: a new behaviour is a new kind in
  the engine, with its own validation; a new name is configuration.
- No model output becomes public without review; no credential in a pack,
  a source record or a page.
- Not a general CMS: the unit stays a reviewed JSON record in git.

## Edge cases to cover

- A pack that renames a kind to a word another kind uses; two packs with
  the same section ID meaning different things (a switch must migrate or
  refuse).
- A typed field changed after records exist (number to enum; a removed
  enum value): validation names every record to fix.
- A source file that is large, private or not redistributable; a moved
  local file (same checksum, new path); a cloud pointer that expires.
- Re-generation from a lineage whose context record was deleted.
- A site with one record and a site with tens of thousands. Today's limits
  stop at about 400 full Topics; phase 0 removes them before any pack invites
  an inventory or a species catalogue (pagination, build time and incremental
  rebuilds stay bounded).
- The 33rd generation of a section (step 4f of the publication note).
- Right-to-left and non-Latin vocabularies in packs.
- Two things with one name (a film and its new version, a plant and a figure): the year or the kind tells them apart, in the address too.
- A link that goes round: a part of itself, or three things that follow each other in a circle.
- A figure with 400 links, a series with 1,200 episodes: a list with "Show more", never one page of 1,200 rows.
- A table with a column that nobody knows, a row twice, a key that was given to another thing last year.
- A place that one edition has and another one lacks, or numbers differently; a quotation from the middle of a verse; a range over two chapters.
- A text that is read from right to left, with signs above and below the letters: the comparison may not drop them in silence.
- A mark on a thing that has more episodes today than when it was marked.

## Proposed direction

Phases, each a set of one-root-cause pull requests. The maintainer chose the
order on 2026-12-24: 3 (make it again), 5 (say when a source has changed), 3
(compare, combine, specialize), 4, 0, 1 and 2. The
publication note's increments 1-2 are done, and so is what phase 3 needs besides: a
re-made section does not replace the reader's draft.

0. **Room to grow.** Split the page catalog so that its size is per kind and
   page instead of one 2 MiB document; raise the file and subject limits with
   the measurements repeated at 10,000 records; keep the newest generations of
   a section in place and move older ones to an archive file that pages load on
   demand, so history is never deleted and never blocks a new version.
1. **Domain packs**, one pull request each:
   a. the contract `learn.domain-pack.v1` and its validator, with the
      "machine-learning" pack holding exactly today's constants (every page
      byte-identical);
   b. the engine reads kind names and the domain list from the pack;
   c. lenses from the pack instead of literal HTML;
   d. section templates per kind from the pack;
   e. the "general" pack, the Copier question and `learn_content.py pack`.
2. **Typed fields** per kind, through drafts, review, pages and the
   offline path.
3. **Re-generation**: "Make it again" on sections and media, filled in from
   the recipe; recipes of media; then the operations (compare, combine,
   specialize, customize).
4. **Sources as durable records** and local digitization (checksum,
   storage, check states, extraction tool).
5. **Long-term tracking**: lifecycle states, "source changed" flags, the
   scheduled stale-content report.
6. **Packs for the other domains** with a short guide each.

## Verification / acceptance criteria

- A new clone choosing "inventory" builds a site whose pages, creation
  studios and AI requests say "Item", show quantity and location fields,
  and offer inventory sections, with no code edit.
- learn, on the machine-learning pack, builds pages identical to today's.
- A section re-generated with another model shows its parent and context
  revisions, and both generations remain.
- A changed local source file flags the sections generated from it.
- A table of 5,000 rows is read twice: the second time changes no file. Time and memory are measured and stand in this note.
- A site about films, one about a store and one about a course are built from three packs in the tests, and no word of one is on another.
- A quotation with one changed word stops the build, which names the edition, the place and both texts.
- Each phase: tests fail on the previous tree, mutations fail them, suites
  pass with warnings as errors; the offline path gives identical output.

## Documentation impact

The template README and guides (one per domain pack), `PUBLICATION_LIFECYCLE.md`,
the `_sphinx_ai_learn` README, a domain-pack reference.

## Release-note promotion

Required at phase 1.
