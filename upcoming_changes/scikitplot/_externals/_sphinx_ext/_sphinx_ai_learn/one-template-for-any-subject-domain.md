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
- `_templates/learn/ai-lens-profile.html`: audiences, purposes, skills and
  role lenses are literal HTML (Young learner, Skeptical reviewer, ...).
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
2. **Domain packs.** One versioned file, `learn-ai/site-profile.json`
   (contract `learn.site-profile.v1`), holds that configuration and is
   validated like content. The template ships packs (general, course,
   technical docs, inventory, checklist/procedure, book/reading, natural
   history, collection/catalogue for art and architecture, game design);
   Copier asks for one, and `tools/learn_content.py profile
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
   *customize* (a user brief). Every generation logs its lineage: context
   IDs with the revision each was read at, the operation, lenses, model and
   runtime, and its parent generation when it re-makes one. Pages show
   "made from" and "re-made from" links.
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

## Affected paths and ownership

- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/`: `_schema.py`,
  `_registry.py`, `_materialize.py`, `_pages.py`, `_publication*.py`,
  `_templates/learn/`, `_static/`, a new site-profile module and contract.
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
- A site with one record and a site with tens of thousands (pagination,
  build time, incremental rebuilds stay bounded).
- Right-to-left and non-Latin vocabularies in packs.

## Proposed direction

Phases, each a set of one-root-cause pull requests, after the drafts and
publication note's increments 1-2:

1. **Site profile contract and packs**: `learn.site-profile.v1`
   (vocabulary, domains, lenses, section templates), its validation, the
   engine reading it instead of constants, the "general" and
   "machine-learning" packs (learn keeps its pages), Copier question and
   `learn_content.py profile`.
2. **Typed fields** per kind, through drafts, review, pages and the
   offline path.
3. **Lineage and re-generation**: logged operations (compare, combine,
   specialize, customize), parent generation, "re-generate" on sections
   and media.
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
- Each phase: tests fail on the previous tree, mutations fail them, suites
  pass with warnings as errors; the offline path gives identical output.

## Documentation impact

The template README and guides (one per domain pack), `PUBLICATION_LIFECYCLE.md`,
the `_sphinx_ai_learn` README, a site-profile reference.

## Release-note promotion

Required at phase 1.
