# UI audit: assistant-panel

- Commit: `4366d414fc86422fb78b9443b3e603f08552937e`
- Sites and windows: main, learn / desktop, phone
- Controls: 29 in the code, 27 used

| Control | Result |
|---|---|
| Open AI Assistant (floating button) | `_sphinx_ai_assistant/reopening-at-once-hides-everything.md` |
| Floating button held down | not tested: the long press needs a touch screen |
| Alt+Shift+A | `_sphinx_ai_assistant/shortcut-depends-on-the-typed-letter.md` |
| Three edges to change the size | `_sphinx_ai_assistant/send-is-outside-a-low-panel.md` |
| Open menu | ok |
| Start a new chat | `_sphinx_ai_assistant/new-chat-deletes-at-once.md` |
| Export conversation | not tested: belongs to the area assistant-share-export |
| Minimize panel | `_sphinx_ai_assistant/reopening-at-once-hides-everything.md`, `_sphinx_ai_assistant/focus-is-lost-when-the-pressed-button-disappears.md` |
| Right click on Minimize | `_sphinx_ai_assistant/keyboard-icon-hides-the-panel.md` |
| Maximize panel | `_sphinx_ai_assistant/focus-is-lost-when-the-pressed-button-disappears.md` |
| Collapse full screen | `_sphinx_ai_assistant/focus-is-lost-when-the-pressed-button-disappears.md` |
| Close AI Assistant | `_sphinx_ai_assistant/reopening-at-once-hides-everything.md`, `_sphinx_ai_assistant/focus-is-lost-when-the-pressed-button-disappears.md` |
| ⋮ of a narrow panel, its four entries, arrow keys and Escape | ok |
| Keyboard icon under the title | `_sphinx_ai_assistant/keyboard-icon-hides-the-panel.md` |
| Suggested questions | ok |
| Your question | `_sphinx_ai_assistant/enter-sends-an-unconfirmed-word.md`, `_sphinx_ai_assistant/unsent-question-is-lost-on-another-page.md`, `_sphinx_ai_assistant/long-questions-are-cut-without-a-word.md`, `_sphinx_ai_assistant/text-direction-is-always-left-to-right.md` |
| Enter | `_sphinx_ai_assistant/enter-sends-an-unconfirmed-word.md` |
| Shift+Enter | ok |
| Slash commands: arrows, Tab, Escape | ok |
| Alt+U | ok |
| Send question | `_sphinx_ai_assistant/send-is-outside-a-low-panel.md`, `_sphinx_ai_assistant/long-questions-are-cut-without-a-word.md` |
| Send pressed twice sends once | ok |
| Send with an empty field sends nothing | ok |
| Stop current assistant response | ok |
| Closing or minimizing during an answer keeps the answer | ok |
| Reload or another page during an answer | `_sphinx_ai_assistant/leaving-during-an-answer-is-called-a-failure.md` |
| New chat during an answer stops it | ok |
| Escape in a menu, during an answer, in the panel | `_sphinx_ai_assistant/focus-is-lost-when-the-pressed-button-disappears.md` |
| Tab through the panel | `_sphinx_ai_assistant/focus-moves-behind-the-open-panel.md` |
