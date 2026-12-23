# UI audit: learn-catalogue

- Commit: `e4c01f92399d9a5dcc859c0d988fe3f9938424fc`
- Sites and windows: template, learn / desktop, phone; the content of the public Learn site; 0, 13, 16, 32 and 402 records
- Controls: 42 in the code, 40 used

| Control | Result |
|---|---|
| Home: eleven cards, twelve on the public Learn site | `_sphinx_ai_learn/home-cards-say-the-name-twice.md` |
| Create a Topic and its like above nine lists | ok |
| Bookmarks and Collections beside the heading | `_sphinx_ai_learn/controls-outside-a-list-have-no-style.md` |
| Heading of a list | `_sphinx_ai_learn/home-cards-say-the-name-twice.md` |
| Search field: type, Enter, clear | `_sphinx_ai_learn/lists-know-only-their-first-twelve-records.md`, `_sphinx_ai_learn/a-list-does-not-say-what-it-found.md` |
| Search button | ok |
| More search options, both variants | `_sphinx_ai_learn/a-list-does-not-say-what-it-found.md` |
| Category | `_sphinx_ai_learn/lists-know-only-their-first-twelve-records.md` |
| Timeframe | `_sphinx_ai_learn/lists-know-only-their-first-twelve-records.md` |
| Sort by | `_sphinx_ai_learn/lists-know-only-their-first-twelve-records.md`, `_sphinx_ai_learn/topics-show-signals-that-no-topic-has.md` |
| Display up to | `_sphinx_ai_learn/lists-know-only-their-first-twelve-records.md`, `_sphinx_ai_learn/accessibility-of-learn-pages.md` |
| ↓ Desc and ↑ Asc | `_sphinx_ai_learn/lists-know-only-their-first-twelve-records.md`, `_sphinx_ai_learn/accessibility-of-learn-pages.md` |
| Reset | `_sphinx_ai_learn/list-controls-lose-the-keyboard.md` |
| Lines with counts above and below a list | `_sphinx_ai_learn/a-list-does-not-say-what-it-found.md` |
| Heads of the columns: title, date | `_sphinx_ai_learn/lists-know-only-their-first-twelve-records.md`, `_sphinx_ai_learn/accessibility-of-learn-pages.md` |
| Title and summary of a record | `_sphinx_ai_learn/right-to-left-titles-are-set-left-to-right.md` |
| Six signals of a topic | `_sphinx_ai_learn/topics-show-signals-that-no-topic-has.md` |
| Details of a problem and a source | `_sphinx_ai_learn/a-cited-source-says-related-0.md` |
| Open original source | ok |
| Load 12 more of a list | `_sphinx_ai_learn/lists-know-only-their-first-twelve-records.md`, `_sphinx_ai_learn/messages-are-overwritten-by-the-count.md`, `_sphinx_ai_learn/list-controls-lose-the-keyboard.md` |
| Next 12 and Previous 12, with and without scripts | ok |
| Address: search, time, order, number, hostile values | ok |
| Address with a category of a later page | `_sphinx_ai_learn/lists-know-only-their-first-twelve-records.md` |
| Back and forward in the browser | ok |
| A list without a record | `_sphinx_ai_learn/a-list-does-not-say-what-it-found.md` |
| Video card and its player | `_sphinx_ai_learn/videos-load-again-at-every-letter.md` |
| Audio, document and whiteboard card | ok |
| Viewer: thumbnails, slideshow, full screen | ok |
| Viewer: zoom by button, key, wheel and click, drag | ok |
| Viewer: Previous and Next, arrow keys, counter | `_sphinx_ai_learn/a-long-word-pushes-the-viewer-controls-out.md` |
| Viewer: Close, Escape, click beside, Tab stays inside | ok |
| Viewer: pinch and swipe | not tested: needs a touch screen; the code has neither |
| Switch of a prompt or a skill and its message | `_sphinx_ai_learn/a-switch-says-done-when-nothing-was-stored.md` |
| Title, View prompt, View skill | ok |
| Display up to and Load 12 more of prompts | `_sphinx_ai_learn/controls-outside-a-list-have-no-style.md`, `_sphinx_ai_learn/list-controls-lose-the-keyboard.md` |
| Collections: four cards with counts | ok |
| A collection: Back to Collections, its texts when empty | ok |
| A collection: grid 2, 3, 4, 5 | `_sphinx_ai_learn/grid-buttons-do-nothing.md` |
| A collection: reading status, Remove bookmark | `_sphinx_ai_learn/messages-are-overwritten-by-the-count.md`, `_sphinx_ai_learn/list-controls-lose-the-keyboard.md` |
| Another tab, damaged storage, a record that is gone | ok |
| Scripts and requests of a list | `_sphinx_ai_learn/pages-carry-what-they-do-not-use.md` |
| Older interface, directive ai-learn | not tested: no page of a site has it, see `code-that-no-site-and-no-test-uses.md` |

## Suggestions

- One line per topic: title, one sentence, category and date. Today a topic takes 130 px on a computer and 378 px on a phone, so twelve of
  them are five screens. Source: UI_DESIGN.md, its order "usable by everybody, then simple"
- **Display up to** and **Load 12 more** do the same. Keep the button. Source: UI_DESIGN.md, rule 3
- Show the options as they are set, "All categories", "Any time", "Newest first", beside the search field instead of behind ⋮. A chosen one
  is then seen without a press. Source: UI_DESIGN.md, rule 2; ⋮ is not among the icons that stand alone
- A list hides nothing when less than one page is left: thirteen prompts are shown as twelve and a button for the last. Source: UI_DESIGN.md, rule 3
- The home page could show the three newest topics under its cards, so that a first visit begins with something to read. Source: UI_TESTING.md, question 1
