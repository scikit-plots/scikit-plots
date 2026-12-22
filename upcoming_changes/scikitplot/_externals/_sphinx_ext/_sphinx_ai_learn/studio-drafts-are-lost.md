---
title: "_sphinx_ai_learn: the studios lose generated drafts"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "page-by-page audit of the docs stack in a real browser (2026-12-22)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_learn: the studios lose generated drafts

## Summary

Priority 1. A generated draft costs the site money and the reader time, and
the nine studios lose it in five ordinary situations. "Your Topics" (and its
siblings) then still lists the lost draft, because only its title was stored.

## Why it matters

The site grows with every merged contribution. Today each merge deletes the
unsent drafts of every other contributor, because the draft's storage key
contains the catalog revision.

## Current evidence

Real Chrome, the template site, the real proxy and a fake provider:

| Situation | Result |
|---|---|
| Generate twice (text studios) | the second draft replaces the first; the library lists both, only the second can be opened |
| The site is rebuilt after a merge | the draft and the saved form are gone |
| Two tabs, the first generates again | "changed in another tab"; the reply that was just paid for is thrown away |
| Reload a media studio (document, audio, whiteboard) | the result is gone; its card still says "Ready" and offers only "Archive" |
| Generate a section of a Topic page twice, then reload | only the latest is kept; it stands in the page instead of the published text, while its panel says "Ready to create a private AI draft". Its key also contains the catalog revision |

Double clicking "Generate Now" is safe: one request is sent.

Code: `_static/record-generation.js` (`resultKey` with `data.revision`,
`persistGenerated`, `rememberGeneratedDraft`: "Metadata-only receipt"),
`_static/generation-ui.js` (`bindPrivateLibrary`, `bindRequestActions`), the
four media studio scripts, `_static/section-generation.js`,
`_static/overview-generation.js` (read, not exercised).

## Root cause / current understanding

Verified: there is one result slot per studio and catalog revision in
`localStorage`, and a separate list of titles. No store holds the drafts.

## Expected behavior

One draft store for every studio, section and overview, on the reader's
device:

1. **Nothing generated is replaced or dropped.** Each result is its own
   entry, saved before it is shown. The library opens, edits, compares,
   exports, publishes and deletes any entry.
2. **A rebuilt site keeps every draft.** The catalog revision is a field of the
   entry, not part of its key. A draft made against an older catalog says so;
   publication already replans it (#1266).
3. **The same settings again** (same kind, inputs, lenses, depth and model):
   before anything is sent, the studio says "You already made this on
   <date>" with *Open it* and *Make another version*. Versions of one request
   are grouped and numbered.
4. **The same settings by several people**: each has private drafts. At
   publication, text equal to a published generation (compared without
   provenance, time or credit) is answered "already published" with its link and
   opens nothing. Different text becomes a new generation of the subject. When
   another review for the subject is open, the receipt links to it.
5. **Several tabs** see each other's entries; none overwrites another.
6. **Limits are visible.** Entries are bounded in number and bytes; the reader
   is asked before the oldest archived one is removed. When storage is
   unavailable, the result stays on the page with *Download* and says so.

## Affected paths and ownership

The `_static` scripts above, `_templates/learn/generation-library.html`,
`user-library.html`, `_publication_request_cli.py` (equal-content answer).

## Constraints and non-goals

- No account and no server storage. The browser never holds a provider key.
- No backward compatibility is needed for the old `learn-record-result:v1`
  and `learn-record-studio:v2` keys; one read-once import of an existing draft
  is still required, because losing it is this bug.
- The model's text is untrusted: it is shown as text or sanitised, never as
  raw HTML.

## Edge cases to cover

Private browsing, full or blocked storage, a very large document, binary media
(audio, image) up to its published limit, two tabs, a clock that moves back, an
unknown newer entry format, a draft whose subject was deleted, and a cancelled
generation.

## Proposed direction

`_static/draft-store.js` on IndexedDB (binary media, large text, several tabs)
with one entry contract `learn.local-draft.v1`: `id`, `kind`,
`request_fingerprint` (SHA-256 of the canonical inputs), `version`, `created_at`,
`base_revision`, `state` (`draft`, `sent`, `published`, `archived`), `draft`,
`receipt`. All studios write through it. Pull requests:

1. The store and its tests, and the five text studios on it.
2. Sections and overviews.
3. The four media studios.
4. "Already published" in the publication planner.

## Verification / acceptance criteria

The table above becomes an automated real-browser test, one row per case, for
every studio, and each row passes.

## Documentation impact

`_sphinx_ai_learn/README.md` and the template's contributor guide.

## Release-note promotion

One fix fragment per pull request.
