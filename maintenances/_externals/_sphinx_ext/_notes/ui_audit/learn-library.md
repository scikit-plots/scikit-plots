# UI audit: learn-library

- Commit: `59d8da66677f026fb2350081d8721a76b96505b0`
- Sites and windows: template, learn / desktop, phone; test site many with 16 marks; two tabs; refused storage; without scripts
- Controls: 24 in the code, 23 used

| Control | Result |
|---|---|
| Bookmark on the page of a record | `_sphinx_ai_learn/a-record-page-does-not-see-another-tab.md` |
| Reading status on the page of a record | `_sphinx_ai_learn/a-record-page-does-not-see-another-tab.md`, `_sphinx_ai_learn/a-switch-says-done-when-nothing-was-stored.md` |
| Collections: four cards, their counts and links | ok |
| Collections in a browser that refuses to store, or runs no scripts | `_sphinx_ai_learn/a-switch-says-done-when-nothing-was-stored.md` |
| Bookmarks: which records, in which order | repaired in #1556; the search is left in `_sphinx_ai_learn/a-bookmark-keeps-neither-name-nor-date.md` |
| A collection: which records | repaired in #1556; the search is left in `_sphinx_ai_learn/a-bookmark-keeps-neither-name-nor-date.md` |
| Title of a card | ok |
| Reading status on a card | `_sphinx_ai_learn/list-controls-lose-the-keyboard.md`, `_sphinx_ai_learn/messages-are-overwritten-by-the-count.md` |
| Remove bookmark and Bookmark on a card | `_sphinx_ai_learn/list-controls-lose-the-keyboard.md`, `_sphinx_ai_learn/messages-are-overwritten-by-the-count.md` |
| ← Collections, ← Back to Collections | ok |
| Grid 2, 3, 4, 5 | `_sphinx_ai_learn/grid-buttons-do-nothing.md` |
| Display up to, Load 12 more | `_sphinx_ai_learn/list-controls-lose-the-keyboard.md` |
| Line with the count | `_sphinx_ai_learn/messages-are-overwritten-by-the-count.md` |
| Text of an empty page | ok |
| A change in another tab, seen on Bookmarks and Collections | `_sphinx_ai_learn/list-controls-lose-the-keyboard.md` |
| Broken and hostile values in the storage | ok |
| Moving marks of an older version | `_sphinx_ai_learn/code-that-no-site-and-no-test-uses.md` |
| The whole catalog in each of the five pages | `_sphinx_ai_learn/one-template-for-any-subject-domain.md` |
| Studio: drafts and results after a reload and in another studio | ok |
| Studio: Open, Delete and its question | ok |
| Studio: Archive, its question, Restore | ok |
| Studio: Show Active, Archived, All | ok |
| Studio: a draft of an earlier version, a damaged draft | ok |
| A browser that deletes what a site stored | not tested: needs Safari and seven days |

## Suggestions

- "Save my marks to a file" and "Load": a browser may delete them. Safari does when the reader has not used the site for seven days, and
  the page does not say so. Source: [WebKit, Tracking Prevention](https://webkit.org/tracking-prevention/), "7-Day Cap on All
  Script-Writeable Storage"
- One sentence instead of three: "Saved learning records from this browser", "Saved records … are kept in this browser", "… bookmarks in
  this browser" stand on one page. Source: UI_TESTING.md, question 1
- The studios say "Everything you make stays here until you delete it", and below it "Your browser may delete what a site stored". Keep the
  second. Source: UI_DESIGN.md, true comes first
- An **Undo** in the message after a bookmark is removed or a status changed. Source: UI_DESIGN.md, rule 7
- Bookmarks as one of the filters of a list, "Only my bookmarks", instead of a page with fewer abilities than a list. Source: UI_DESIGN.md, rule 3
