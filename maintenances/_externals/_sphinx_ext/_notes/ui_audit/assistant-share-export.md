# UI audit: assistant-share-export

- Commit: `094ba252b138391536a70b5b963b217e10e04a4f`
- Sites and windows: main, learn / desktop; main / phone (layout, page of a link, page's Share sheet)
- Controls: 30 in the code, 28 used

| Control | Result |
|---|---|
| Export conversation, its menu: JSON, HTML, Text, YAML, TOML | `_sphinx_ai_assistant/export-and-save-file-give-different-files.md` |
| Switch Share link or Download | `_sphinx_ai_assistant/export-and-save-file-give-different-files.md` |
| Share this page: open, close | ok |
| Address field | `_sphinx_ai_assistant/page-share-shows-an-old-address.md` |
| Copy link | `_sphinx_ai_assistant/page-share-shows-an-old-address.md`, `_sphinx_ai_assistant/copy-says-done-when-nothing-was-copied.md` |
| Email, X, LinkedIn, Reddit, Hacker News | ok |
| Export in the page's Share sheet: open, five formats, switch | `_sphinx_ai_assistant/export-and-save-file-give-different-files.md` |
| Save or share conversation: open, ×, Escape | ok |
| Summary: turns, messages, size | ok |
| Warning about hidden characters, Inspect | `_sphinx_ai_assistant/inspect-shows-no-hidden-characters.md` |
| Five formats by mouse and arrow keys | `_sphinx_ai_assistant/share-sheet-texts-overlap.md` |
| Save file | ok |
| Local preview | `_sphinx_ai_assistant/share-options-shown-are-not-the-ones-used.md` |
| Self-contained link | ok |
| Global link: create | `_sphinx_ai_assistant/a-shared-link-publishes-file-names.md`, `_sphinx_ai_assistant/new-chat-while-a-link-is-made-locks-sharing.md` |
| Global link: update | `_sphinx_ai_assistant/the-state-of-a-published-link-is-guessed.md` |
| Global link: lost reply, Retry safely | ok |
| Standard, Minimal, Complete, Customize | `_sphinx_ai_assistant/share-options-shown-are-not-the-ones-used.md`, `_sphinx_ai_assistant/a-shared-link-publishes-file-names.md` |
| Seven boxes under Content & privacy | `_sphinx_ai_assistant/share-options-shown-are-not-the-ones-used.md`, `_sphinx_ai_assistant/a-shared-link-publishes-file-names.md` |
| Advanced | ok |
| Delete legacy local Share artifacts | `_sphinx_ai_assistant/old-share-links-leave-code-behind.md` |
| Review before sharing: Go back, Share unchanged, Redact | not tested: opened only; it belongs to every way of sending and has no area of its own yet |
| Copy link, Copy data link, Copy share link | `_sphinx_ai_assistant/copy-says-done-when-nothing-was-copied.md` |
| Open | `_sphinx_ai_assistant/open-on-a-self-contained-link-never-works.md` |
| Inspect an address | ok |
| Revoke, Forget, Remove from browser | `_sphinx_ai_assistant/a-published-link-cannot-be-revoked-after-a-reload.md` |
| Check status | ok |
| List of created artifacts | `_sphinx_ai_assistant/new-chat-while-a-link-is-made-locks-sharing.md` |
| Page of a published link, HTML | ok |
| Download on the page of a published link | not tested: seen, not pressed |

## Suggestions

- One line per destination, in words a reader knows: "Save file", "Preview", "Link that holds the whole conversation", "Public link, 30 days".
  Today four cards have three texts each, such as "revocable while the private edit capability is available". Source: UI_DESIGN.md, rule 1
- Show the options that decide what is published (**Content & privacy**) above the main button, open, when **Global link** is chosen. Source: UI_DESIGN.md, rule 8
- "Links" instead of "Created artifacts", and only links in the list. A record of a saved file with **Forget** changes nothing on the
  computer. Source: UI_DESIGN.md, rules 1 and 3
- The page of a published link says "Resources: 1 · context 1 · raw 0 · not-sent 0" and a file name. Say "1 page attached". Source: UI_DESIGN.md, rule 1
- The main button is below the lower edge when the sheet opens. A fixed foot, as in a dialog, keeps it in reach. Source: UI_DESIGN.md, rule 3
