# How the docs stack should look and behave

An audit finds what is broken. This page says what "good" is, so that repairs by different people end
in one product. It is short on purpose. When a repair and this page disagree, change one of them in
the same pull request.

Order of priority: **true, then safe, then usable by everybody, then simple, then pretty.** A color or
an icon never hides that a button does the wrong thing.

## Rules

| # | Rule | Where it comes from |
|---|---|---|
| 1 | A button names its result. "Download diff", not "Export artifact". | `UI_TESTING.md`, question 1 |
| 2 | An icon alone is enough only for close, copy, search, menu, thumbs. All others have a word beside them, or at least a tooltip and an accessible name. | [NN/g on controls for AI answers](https://www.nngroup.com/articles/prompt-controls-genai/) |
| 3 | One place for one action. Related actions stand together; rare ones are in one menu. | same |
| 4 | A message is on top, near what was pressed, and announced. "Done" appears only when it is done. | [WCAG 2.2, 4.1.3](https://www.w3.org/TR/WCAG22/#status-messages) |
| 5 | Every menu follows one pattern: focus to the first entry, arrows, Escape closes only the menu, focus back to the button. | [ARIA menu button pattern](https://www.w3.org/WAI/ARIA/apg/patterns/menu-button/) |
| 6 | A control is at least 24 by 24 px; on touch the goal is 44. Text has a contrast of 4.5 to 1. | [WCAG 2.2, 2.5.8, 2.5.5 and 1.4.3](https://www.w3.org/TR/WCAG22/) |
| 7 | Nothing the reader typed or paid for is lost by one press. Either the press can be undone or it asks: in its place, with the name of what goes, and with the keyboard on *Cancel*. No dialog of the browser, an isolated panel cannot open one. | `OPEN_WORK.md`, its order |
| 8 | Before content leaves the browser, the reader has pressed something that says what goes where. | proposed here: consent is an act of the reader, not a default |
| 9 | Colors, spaces and corners come from the theme's variables (`--pst-…`) with a fallback. Color is never the only sign. | [PyData theme](https://pydata-sphinx-theme.readthedocs.io/en/stable/user_guide/styling.html); [WCAG 1.4.1](https://www.w3.org/TR/WCAG22/#use-of-color) |
| 10 | A site changes the theme through its variables. It never sets `width`, `display` or `position` on an element whose state the theme controls. | *Collapse Sidebar* left an empty column on two sites, 2026-12-22 |

Readers know chat pages from elsewhere: Enter sends, Stop replaces Send, copy and thumbs are under the
answer. Keep these habits. They are conventions, not a brand: no look, name or icon of another product
is copied.

## The parts

### An answer

- Text over the full width of the panel, without a bubble. The question keeps its bubble.
- Markdown as in the [GitHub specification](https://github.github.com/gfm/): tables, nested lists,
  quotes. Inline code letter by letter.
- One row below it, in this order: **Copy**, **Helpful**, **Not helpful**, **Try again**, **More**.
  The newest answer always shows it. Older ones show it on hover and keyboard focus, and always on touch.
- *Try again* holds "with another model…". *More* holds Listen, Share, Bookmark, Contribute.

### Code and files

- A code block: language at the left, **Copy** and **Download** at the right of the same line. Always visible.
- A card only for a file the model named, or from 15 lines on: icon, **name**, type, size. Press to preview.
- A changed file offers **Download diff** (`git apply`), **Download commit** (`git am`), **Download file**.

### Chats

- *Start a new chat* and opening another one delete nothing. What is typed and not sent stays in the field.
- The empty panel offers the last three chats first, then what the site proposes to ask.
- Where chats are kept is one choice with three places, and the line below it says for how long. The device is
  used only after somebody chose it.

### A rating

- One press stores it. One line opens below: a text field "What was missing?" and, when the site can
  receive it, **Send to the maintainers (public)**. No second scale of faces.

### A long list

- Twelve first. **Show 12 more** names what one press gives. After one press the rest comes by itself; a site can choose
  a button each time, or a feed. One function does this for lists and galleries (`sk-show-more.js`).
- Never a press for a few last rows, never a second control for the same thing ("Display up to").
- A list that grows by itself never takes the end away from somebody who walks with the keyboard, and Back leads to the
  row that was left.
- What was found stands above the list. How much of it is shown stands at the end, where one can ask for more.

### A video

- A link with its name, a sign for play and who sends it: "Plays from YouTube". The player comes after the press, in the same
  place (rule 8). One function for all (`sk-player.js`).
- One at a time, and none where nobody can see it. The keyboard goes into the player with the press.

### A menu, a sheet, a message

- One function for each kind, used everywhere. A new menu is a list of entries, not new code.
- Phone: a menu near the lower edge opens as a sheet from below.
- A message stands at the top of the conversation, where it covers no button that was just pressed, or in
  the corner of the page when the panel is closed. Errors stay longer than good news.

### Settings

- The panel head has at most four controls: menu, title, new chat, close. Size, endpoints, privacy,
  terms, links and shortcuts are in the menu.

## How to get there

Repairs first, in the order of who loses what. Then one part at a time, so that each step can be used:

1. one function for messages, one for menus, one for copying
2. an answer, then code and files
3. ratings
4. the head of the panel and settings
5. the same parts in AI Learn and in the page feedback

A step is done when its cases pass on every site and in both windows, the old code is gone, and
`run --gaps` names no new control without a case.

## Before you propose something

Say what you saw (a number, a picture, a case), which rule or source it follows from, what it costs,
and what it replaces. "Nicer" is no reason; "fewer buttons, same abilities" is one.
