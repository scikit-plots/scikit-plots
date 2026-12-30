# Open work on the docs stack, in order

What the product is and what is decided: [`DESIGN.md`](DESIGN.md).

Start here to continue the work on the Assistant, AI Learn, Feedback and the proxy, from any
machine or chat. Each row is one ledger note with its evidence, design and acceptance tests. Take
the first row nobody has claimed, claim it with a pull request whose body says `Claims: <note>`
(`.claude/rules/parallel-sessions.md`), and remove the row in the pull request that closes the note.

Order: what leaks or loses a reader's data, work or money, then what stops them, then what confuses them, then growth.

| # | Note, under `upcoming_changes/scikitplot/_externals/_sphinx_ext/` | In one line |
|---|---|---|
| 1 | `_sphinx_ai_learn/a-paid-answer-can-be-lost.md` | the 201st draft, a reload while a text is written, and an answer with words around its JSON are paid for and gone |
| 2 | `_sphinx_ai_learn/drafts-duplicate-subjects-and-publish-to-one-repo.md`, steps 4c-4h | a text for other readers takes the place of the published one, and the same text again opens another pull request; nobody learns what became of a sent draft |
| 3 | `_sphinx_ai_learn/studios-hide-the-main-action.md` | what the AI made is raw JSON that nobody can edit; only ready values; three media of one topic need three presses |
| 6 | `_sphinx_ai_assistant/proxy-capabilities-not-scoped-per-site.md`, steps 3-8 and pictures per site | enforcement, per-site limits, image providers |
| 7 | `_sphinx_ai_learn/accessibility-of-learn-pages.md` | contrast, targets, headings |
| 9 | `_sphinx_ai_learn/one-template-for-any-subject-domain.md` | room to grow, then domain packs, lineage, sources, tracking |
| 10 | `_sphinx_ai_learn/media-files-need-a-place-outside-the-repository.md` | a reader cannot store what a studio made; nothing makes copies by itself |
| 11 | `_sphinx_ai_learn/publication-works-only-with-github.md` | a site on GitLab, Bitbucket or Hugging Face takes no contribution |
| 12 | `_sphinx_ai_assistant/a-shared-link-ends-with-the-server.md` | every restart ends all shared links and forgets who may take back what |
| 13 | `_sphinx_ai_assistant/a-chat-ends-with-its-tab.md` | kept chats cannot go to another device; withdrawal codes and bookmarks do not go with their chat |
| 14 | `_sphinx_feedback/feedback-stored-per-site-and-channel.md`, steps 8-10 | the form does not say that an answer becomes public; nothing prepares a store |
| 15 | `_sphinx_ai_assistant/records-of-all-sites-are-kept-together.md` | ratings and given chats of all sites in one dataset |
| 16 | `../../../tools/maint_tools/docs-stack-audit-harness-not-in-repo.md` | crawl every page at four sizes, with axe-core |
| 17 | `_sphinx_ai_assistant/the-panel-cannot-be-moved.md` | two pieces of code move the window of a file preview |
| 18 | `_sphinx_ai_learn/two-sites-still-name-the-old-search-look.md` | a heading and a setting that no page shows any more |

The notes about the studios (`studio-…`, `studios-…`, `drafts-…`) touch the same scripts: one person at a
time.

Every defect here should have a case in `tools/maint_tools/docs_stack_ui_data/cases/`; see
[`UI_TESTING.md`](UI_TESTING.md).

## Repairs in the panel (audit of 2026-12-25)

Each row is one pull request, in this order. The first is about what a reader gives away: take it before row 3
above. The notes are in `_sphinx_ai_assistant/`, the last one is in `upcoming_changes/tools/maint_tools/`.

| Note | In one line |
|---|---|
| `the-privacy-question-comes-when-nothing-private-goes-out.md` | it asks about an address that the page prints, and about a file that stays here |
| `a-fresh-installation-answers-with-test-words.md` | a new site answers "Stub echo", with a wrong warning |
| `small-words-are-too-pale.md` | sixteen texts below 4.5 to 1, half of them in **Endpoint Configuration** |
| `a-public-link-shows-raw-text.md` | no tables, no code. The maintainer has a picture of the new page and has not decided yet |
| `a-saved-conversation-shows-what-was-written-for-the-ai.md` | words for the AI stand in the reader's question |
| `the-copy-check-of-learn-gives-up-at-once.md` | red, because GitHub was busy for a moment |

All of this was seen in Chrome. Safari, Firefox, a real phone and a screen reader were not tried in this audit.

## Plan: creating content (2026-12-30)

One pull request each, in this order. The rules are in [`CREATING.md`](CREATING.md).

| Step | What a reader can do after it | Note, in `_sphinx_ai_learn/` |
|---|---|---|
| 1 | *done*: get an overview from every model, read it, change it, and never lose an answer. Still open: links to look further, made by the page | `studios-hide-the-main-action.md`, point 1 |
| 2 | write the other parts of a draft one by one, before it is sent | `studios-hide-the-main-action.md`, point 1 |
| 3 | start an open problem or a topic from the page that it is about | `a-topic-does-not-lead-to-its-open-problems.md` |
| 4 | go from one problem to the next, and see where a source raises it | `an-open-problem-is-a-dead-end.md`, points 1 to 3 |
| 5 | add a book, a paper by its number, or a page | `a-source-is-only-a-web-address.md` |
| 6 | add what came out of work on a problem | `an-open-problem-is-a-dead-end.md`, point 4 |
| 7 | make a site about films, a store or plants: own words, facts, named links, a table of many entries, "5 of 12" | `one-template-for-any-subject-domain.md`, phases 0, 1 and 2, points 9 to 13 |
| 8 | read and write in the language of the site: first the texts of the model, then the words of the pages | `the-pages-speak-only-english.md` |

## Plan: lists, library, videos (2026-12-23)

Done: a list knows all its records (#1384); audit of the library (#1385); three ways for a long list to go on (#1388, "How a long list goes on"
in `_sphinx_collection/README.md`). Next, one pull request each, in this order:

1. **Dropped: videos that load after a press.** #1396 did it and was taken back on 2026-12-24 (`UI_DESIGN.md`, *A video*). Do not propose it again.
2. **One video after the other, with a swipe**: `_sphinx_youtube_gallery/one-video-after-the-other.md`. It must keep the players of step 1.
3. **The reader's library** on `learn-catalog.js` instead of the catalog in five pages, with the search and the filters of a list. The
   keyboard stays, the move of old marks goes. Done: one function for marks, `marksOf` in `topic.js`, also listens to other tabs (#1522);
   messages have a place of their own with **Undo** (#1536); a collection has as many columns as fit, and no buttons for them (#1543);
   marks keep title and day, and a record that is gone is named (#1556). Notes: `a-bookmark-keeps-neither-name-nor-date`, `list-controls-lose-the-keyboard`.
4. **Remove the first interface** (directive `ai-learn`) and `tests/_browser`: `code-that-no-site-and-no-test-uses.md`.
5. **Done: scripts only where a page needs them** (#1524): by the parts of the page, from one table, `_scripts.py`.
6. **Done: the three shared colors hold on the whole page** (`topic.css`, `test__topic_colors.py`).
7. Audits `learn-record`, `learn-publication`, then `gallery-video`, `site-frame`, `proxy-answers`, `same-everywhere`.

For the test tool: `areas.json` watches the whole `_static` for every area, so each merge marks all of them as changed; name the files of each area.
When #1385 and #1388 are both merged, the case `library.newest-first` needs `press | End` before it presses *Alder*.

## Working rules learned the hard way

- Push every commit **before** opening the pull request, and check that the merge commit contains
  the last one. #1276 was merged with only its first commit; its code never reached `main`.
- Run **all** `_sphinx_ext` suites, not only the folder you changed: tests of one extension read the
  source of another (#1277, #1280).
- Unit tests alone missed every item in rows 1-3. Use the page in a real browser before saying it works.
