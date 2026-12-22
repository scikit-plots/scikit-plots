# UI audit: assistant-info-sheets

- Commit: `16d3711a667a10e232edf8459a6e00e85822b654`
- Sites and windows: main, learn / desktop, phone (phone: layout and texts)
- Controls: 25 in the code, 23 used

| Control | Result |
|---|---|
| Open menu, by mouse and by key | `_sphinx_ai_assistant/menus-under-an-answer-do-not-behave-like-menus.md` |
| More, by mouse, by O and by the arrow keys left and right | ok |
| Letters of the menu, with the menu open and closed | ok |
| ⋮ More options of the panel | `_sphinx_ai_assistant/menus-under-an-answer-do-not-behave-like-menus.md` |
| Row Alt+Shift+A and Esc at the end of the menu | `_sphinx_ai_assistant/keyboard-icon-hides-the-panel.md` |
| Usage Policy | `_sphinx_ai_assistant/privacy-texts-do-not-match-what-is-sent.md` |
| Privacy & Responsibility | `_sphinx_ai_assistant/privacy-texts-do-not-match-what-is-sent.md` |
| Terms of Service | `_sphinx_ai_assistant/privacy-texts-do-not-match-what-is-sent.md` |
| Keyboard shortcuts | `_sphinx_ai_assistant/shortcut-list-shows-keys-that-do-nothing.md` |
| Project Links, from the menu and from Website or Source beside the title | `_sphinx_ai_assistant/project-links-and-titles-are-cut-off.md`, `_sphinx_ai_assistant/project-links-show-the-default-endpoint.md` |
| The addresses behind the four cards, new tab, no opener | ok |
| Following the cards | not tested: they lead to public sites, which the local build cannot reach |
| × of the five sheets | ok |
| Escape in a sheet | `_sphinx_ai_assistant/sheets-lose-the-keyboard.md` |
| Alt+Shift+A with an open sheet | `_sphinx_ai_assistant/sheets-lose-the-keyboard.md` |
| Click on a text, then a key | `_sphinx_ai_assistant/sheets-lose-the-keyboard.md` |
| Tab through a sheet, scrolling with the keyboard | ok |
| Menu inside a sheet, then another sheet | ok |
| Selecting and copying a text | ok |
| Another page with an open sheet: closed there | ok |
| New chat, export, minimize, maximize in the head | `_sphinx_ai_assistant/project-links-and-titles-are-cut-off.md` |
| Contrast of the sheets, light and dark | ok |
| Right click and Shift+Right click on the keyboard row | not tested: known from the area assistant-panel |
| A site without the assistant's service (`panel_api_enabled` off) | `_sphinx_ai_assistant/privacy-texts-do-not-match-what-is-sent.md` |
| A browser without speech recognition | `_sphinx_ai_assistant/shortcut-list-shows-keys-that-do-nothing.md` |

## Suggestions

- One entry **About and privacy** instead of three texts that repeat each other (usage, privacy, terms); the keys stay for
  those who know them. Source: UI_DESIGN.md, rule 3
- Say in the panel, beside the first question, what a question sends, with a link to the text. Today the way there is
  menu, More, Privacy. Source: UI_DESIGN.md, rule 8
- **Active Endpoint**, "Proxy status page (GET /)", is for the owner of the site: move it to the endpoint sheet.
  Source: UI_DESIGN.md, rule 3
- One name for one thing: the button says **Website** and opens **Project Links**; **More**, **More options** and **More
  actions** are three controls of one panel. Source: UI_DESIGN.md, rule 1
