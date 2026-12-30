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
| 6 | A control is at least 24 by 24 px; on touch the goal is 44. Text has a contrast of 4.5 to 1. Small text has no `opacity`, and takes a color of the theme as `--ai-assistant-main-text`, `-good-text` or `-bad-text`. | [WCAG 2.2, 2.5.8, 2.5.5 and 1.4.3](https://www.w3.org/TR/WCAG22/) |
| 7 | Nothing the reader typed or paid for is lost by one press. Either the press can be undone or it asks: in its place, with the name of what goes, and with the keyboard on *Cancel*. No dialog of the browser, an isolated panel cannot open one. | `OPEN_WORK.md`, its order |
| 8 | Before content leaves the browser, the reader has pressed something that says what goes where. | proposed here: consent is an act of the reader, not a default |
| 9 | Colors, spaces and corners come from the theme's variables (`--pst-…`) with a fallback. Color is never the only sign. | [PyData theme](https://pydata-sphinx-theme.readthedocs.io/en/stable/user_guide/styling.html); [WCAG 1.4.1](https://www.w3.org/TR/WCAG22/#use-of-color) |
| 10 | A site changes the theme through its variables. It never sets `width`, `display` or `position` on an element whose state the theme controls. | *Collapse Sidebar* left an empty column on two sites, 2026-12-22 |

Readers know chat pages from elsewhere: Enter sends, Stop replaces Send, copy and thumbs are under the
answer. Keep these habits. They are conventions, not a brand: no look, name or icon of another product
is copied.

## The parts

### The panel

**Chosen by the maintainer on 2026-12-24.** A reader reads, asks, checks the answer and goes to the next page. The panel serves
this way and never stands in it.

- **It comes along.** An open panel is open on the next page of the tab, in its place and with its conversation. The page is
  drawn first and keeps the keyboard. Not below 768 px of width or 481 px of height: there it would cover the page.
- **The reader chooses its place.** The head moves it, and so do the handle, the menu and the arrow keys. It never leaves the
  window, and a reload keeps its place.
- **It steps aside for the keyboard.** When Tab comes to something that the panel covers, the panel goes to the other side, and
  back with the keyboard. Scrolling does not help: side bars and the end of a page stay where they are. On a phone, in a window
  that it fills, and where it is wider and higher than half the window, no side is free: Tab goes round in the panel, and
  Escape closes it. **Chosen by the maintainer from a picture on 2026-12-27.**
- **An answer can be checked.** A link to a page of the site opens that page in the same tab. A short address is completed from
  the page of the question; everything that would leave the site by a trick stays text.
- **The question starts at the text.** *Ask about this* stands beside marked text, and the text goes with one question. It is
  shown above the question, can be taken away, and is not sent before **Send**.
- **What nobody opened asks no service.** A sheet that is only built sends nothing, and an answer that several parts need is
  kept for some minutes.

### An answer

- Text over the full width of the panel, without a bubble. The question keeps its bubble.
- Markdown as in the [GitHub specification](https://github.github.com/gfm/): tables, nested lists,
  quotes. Inline code letter by letter.
- Each block runs from its own first letter, `dir="auto"`: Arabic, Hebrew and Persian from right to left. A list, a quote and
  a table go one way as a whole, so that numbers, bar and columns stand on one side. Code, formulas and addresses run from
  left to right.
- One row below it: the time, **Copy**, **Not helpful**, **Helpful** with the feedback menu, **More**.
- To ask again has one place, at the question, beside its versions and **Edit**.
- *More* holds the choice of a model for the next message, Listen, Share and Bookmark. It is built when it is opened and
  goes when it closes: a long conversation has many answers and nobody opens most of these menus.
- No entry for something that is not there yet. *Home* was in every answer and only said that it is not set up.

### An answer that did not come

- What went wrong stands on one card with one thing to do (`_failureCard`). It is no answer: no thumbs, no
  copy, no **More**. The first sentence says what happened, the second one more.
- Where the reader has nothing to decide, there is nothing to press. Without a connection, and while a
  service starts, the question waits and goes by itself (`_waitForService`, a minute). It is sent again
  without asking only when it did not arrive: an answer is never paid twice.
- A studio of AI Learn says the same five reasons in the same words (`NO_ANSWER` in `generation-ui.js`; a test
  compares them), below its button, and never a sentence of the browser. It does not wait by itself: the form
  stays, and the reader presses again. The keyboard is then still at the button, and after a refused
  publication at **Save as file**.
- A refusal says first what the reader can do, and its button does that. One short sentence for the owner of the
  site comes last.
- A rating, a contribution and a withdrawal say the reason in the words of the service (`_refusalText`). "Not known"
  is only for a request without one. A button never takes a refusal for a yes.

### Code and files

**Chosen by the maintainer from a picture on 2026-12-24.**

- A piece of code: its language at the left, **Copy**, **Download** and **⋮** at the right of the same line, never over the
  code. Always visible. A piece without a language says "text".
- **⋮** holds what is rare: a sheet, another name, tracking, going on with it, all pieces as a zip. A piece that the model gave
  a file name has no ⋮ of its own, because the card of the file has one.
- A card only for a file the model named, or from 15 lines on. Press to preview.
- One name everywhere: `_codeFile` gives it, from the heading above the code or from the question of this answer.
- A changed file offers **Download diff** (`git apply`), **Download commit** (`git am`), **Download file**.

### Copying

The browser says whether it copied, and the panel says the same. **The words were chosen by the maintainer on 2026-12-24.**

- A check mark and "Code copied", "Answer copied", "Link copied" only when the clipboard has the text. The words name what was copied.
- Otherwise: "Not copied: your browser did not allow it. Press the button again, or select the text and copy it yourself."
  Browsers refuse when seconds went by since the press, as on a slow connection. Then a second press helps.
- The keyboard stays on the button. The same message again takes the place of the first, so that the button stays in sight.
- One function does it, `_copyAndSay` in `ai-assistant.js`. No button has a copy routine of its own.

### The page of a record in AI Learn

**Chosen by the maintainer on 2026-12-24, and the first card and the media on 2026-12-30.** Three pull requests had made an article of it, with a menu below each text and one
list of what was missing; the maintainer took that back. Repair what it does and says, and keep how it looks, unless the maintainer
asks for something else.

- Every part has a heading and a card, also one that nobody has written. All actions are in sight, none in a menu.
- All topics have one order; it is in the README of the extension, "The page of a record".
- The lists of prompts, skills and media are open. What belongs to one press is below it.
- One thing is made in one place. *Generate Now* makes the part in whose card it stands. The top of the page had a second
  button for the same text until 2026-12-30: it read the whole page, and its drafts stood in a list of their own.
- A press that sends says before what the AI gets. The settings are one press away, and never in the way.
- The reading mark, the bookmark and the facts about a record stand in the first card of every kind of record.
- A change is compared with the page as it was, side by side, on a desktop and on a phone.

### The form that creates something

**Chosen by the maintainer from pictures on 2026-12-29 and 2026-12-30.** Nine kinds had three forms, each with an order and with
words of its own, and on a phone the button to generate stood five screens down.

- One form for every kind, and the same in small for a section. Its words and settings are one table, `_form.py`.
- The way that everybody goes is short: write what you want, press *Generate*. Everything else has an answer already.
- *Model*, *For whom* and *Settings* are one line each, which opens in its place. The line names what a reader changed, so a
  closed line hides nothing. The model stands near the top, on every form and on every part of a page.
- *Create* opens a form, and only *Generate …* sends. Its button names what is made and stays in sight, at the left, because
  *Ask AI* has the right corner. The sentence above it says before the press what a press would do, or what is missing.
- The button is never gray before a press. A press on an empty form says what is missing, and puts the keyboard there.
- What somebody typed goes along from one kind to the next, in one tab, and is there after a reload. What was left at another time
  is offered, never put in by itself, so that nobody pays for the wish of the last subject.
- Nothing that was typed is lost by a press: a form that makes room for another one is offered, and *Clear* and *Delete* have an
  *Undo*. Each of them is about one form, the one that the reader sees or is told about.
- What does not fit into a request is named before the press. Nothing is cut or left out without a word.
- A mark means that it is used. A medium is about one thing, so a text that waits says that it is not used, and one press uses it.
- The standard text of the site is shown word for word, and one tick leaves it out.
- The words are those of a reader. `test__form.py` knows the words of the programmers and finds them.
- The form is plain. A site can color its ground with one number in its own CSS, `--learn-form-tint` (the maintainer wants to keep
  the colored ground of the first studios as an option).
- The order of the kinds is always the same: topic, open problem, source, topic prompt, skill, then whiteboard, video, audio, document.

### The draft of an entry

**Chosen by the maintainer from a picture on 2026-12-30.** The first version showed the data of the draft, and only an author could read it.

- It reads like the page that it will be: the title, then the overview, then who wrote it. *Edit*, *Make another version*, *Copy* and
  *Delete draft…* stand right below the text.
- *Other parts* is a list with one line for each part: its name, whether it is written, and one button. They are optional, and the
  list says so. A long list shows the first ones and a button for the rest.
- *Look further* has the records of the site that fit, and searches elsewhere. The page makes these links from the title. A link that
  leaves the site says where it goes.
- One main button sends the draft for review and says how many parts go along.
- What the page does not know it says: a part that nobody wrote, a text without a source, a title that was taken from the first line.

### A video

- A video is the player of its platform, with its picture and title, as the extension that we vendor writes it. A reader
  must see what a video is about before a press. **Chosen by the maintainer on 2026-12-24.** A grey box with a sign for
  play in its place (#1396) told nobody anything and was taken back.
- The frame loads with the page, so rule 8 does not apply to it. An author who wants less tracking has `:privacy_mode:`.

### A text of a record

- One rule says what a text can hold: paragraphs, lists, check boxes, tables, small headings, code, bold and slanted
  words. A published text, an earlier version, a draft, an answer, plain text and a PDF all follow it. `_text.py` is the
  rule, `text.js` the same for the browser, and `test__text.py` compares them. Nobody writes a second reader.
- What is no mark is shown letter by letter: HTML, links, pictures, `x**2`, half a table. Nothing is dropped, and a row
  with too many cells keeps them.
- A table scrolls in itself, never the page. Its first column stays in sight, so a reader on a phone knows the row.
- A check box shows the state that is written in the text, and is no switch. The sign stays in the page, so a copy, the
  Markdown for an AI and a page without styles have it as well. Ticking by a reader is not decided.
- A model is told the marks in one sentence, `AI_LEARN_TEXT.MARKS`, so it writes what is shown.

### Who wrote it

- What a model wrote says so where it stands: a text of a part, the summary of a record, a prompt, a skill. The name of a
  person beside it means that they proposed it. Where nobody knows, the page says nothing.
- Below it stands *How this was made*, closed: the records that the model was given, for whom it was written, the
  instruction if its author published it, and whether it was changed after the text was made, and the text that it
  replaced, one press away. An earlier version has its own. A record that was written as a whole says it once, at its top.
  A text from before says nothing extra.
- *Versions* has the published text first and then the newest others, five in all. The rest is one press away, on a page
  that has every version, the newest first. A version keeps its number, and a link to one opens it. The list says who,
  when and how it was rated; it does not say "0 ratings" a hundred times.

### Before a draft is sent

- One box for a text and a new record stands below the draft: *What is published with this text*, the
  name, the two ways out. It shows the same facts in the same words as the page will. Without a draft there is no box.
- The two ways out hold the same: **Open pull request**, and **Save as file** for a site without a service, on an intranet
  or offline. The box names the place where this site publishes, and never says "public" of a place that it does not know.
  Where a site cannot publish, the first button is off, the reason stands beside it, and the file is the main button.
  It is also the main button while the service gives no answer; the first one can then still be tried. There is always one
  main button.
- The box is made from what leaves the browser, and from nothing else. A fact that goes along and is not in it is a fault.
- An answer to either button, also a refusal, stands below the buttons, and comes into sight at the press.
- The box says that whoever can open the pull request or the file reads it at once: a check comes after that.
- The wish for the model is shown in it, unticked. Unticked, it does not leave the browser. A tick is for these words of
  this draft, and goes when either changes. A draft that was sent already says that a later tick adds nothing. An
  instruction that its author changed after the text was made can be published, and the box and the page say so.
- The box is not in *Copy page* and not in a question to the Assistant (`data-ai-assistant-skip`).

### Explore a topic

- A search shows records and never an answer of a model. An answer is one more press, on the page of the best record.
- Nothing found is said as it is, with the words that no record has. No unrelated list fills the place, and no answer
  is written without a record: a gap is the start of a new topic.
- An empty field is refused by the browser itself, in the language of the reader.
- *Recent* opens with the empty field and goes with the first letter. It holds answered questions, no searches.
- One box everywhere: above a record, on the start page, above a list. A page never has two fields that search its records.

### A list of records

- The box stands above the list and has its name, *Explore topics*. The list is the answer: nothing opens over it.
- It answers while the reader types. What has the letters stands first, then what is about the question. The best match
  is first until the reader chooses an order.
- The line above the list says what was found, in the words of the reader. It says *closest* when nothing fits, and
  never that something is missing when the texts could not be read or a filter hides it.
- A list is no dead end: below it stand the other lists that have something, and one way to begin what is missing.
- No heading says more than the site knows. *Trending* went, because nobody counts what is read.
- *Filter and sort*, *Bookmarks* and *Collections* stand beside the count, not in the box.

### A switch, a mark, a count

- A switch, a reading status and a bookmark show what the next page will find. What the browser did not store goes back,
  and the line right below the control says so, with the red edge of a problem. A choice of a switch that was stored is
  confirmed there with the name of the prompt or the skill, never with its identifier.
- Another tab can change them, and so can the page that the reader comes back from. Every place that shows one follows at once, and a line
  that is no longer true goes. A press changes what the reader pressed, and nothing that was chosen elsewhere.
- "off" is grey and "on" has the color of the theme. It is no red: most prompts are off for a new reader, and nothing is wrong.
- A count, or that a list is empty, is said only when it was read. Without storage or without scripts the page says that instead.
- What the reader marked last stands first, with its day. A mark from before #1556 has no day, and none is made up; it stands last.
- A marked record that the site no longer has is named, without a link, and counted: "2 bookmarks in this browser, 1 of them is no longer
  on this site." Only the reader removes it, and **Undo** brings its day back too.

### A question of Continue Learning

- A press opens the answer and starts it: no second button. Opening, sharing or reloading its address asks nobody.
- The answer takes the place of the page, with a way back to the question. It has a title, headings, the records it
  was written from, and says that nobody has checked it. Its last part names what the page does not say.
- New questions stand first in the reader's own list, each with its origin. The published ones stay above it, untouched.
- A failure keeps the question and every answer above it, and offers *Try again*, another model, and a copy.

### Chats

- *Start a new chat* and opening another one delete nothing. What is typed and not sent stays in the field.
- The empty panel offers the last three chats first, then what the site proposes to ask.
- Below the first answer, once in a browser: "This chat ends with this tab. Keep it on this device?" *No* is remembered too.
- The hint about speaking gets small with the first question, and only a press of the reader shows it in full again.
- Where chats are kept is one choice with three places, and the line below it says for how long. The device is
  used only after somebody chose it.

### A rating

- One bar for a text of AI Learn and for the end of a page: the question, two thumbs with their numbers, an arrow, the total.
- One press on a thumb sends that answer, and nothing else. It is final when it has arrived, and the bar says that.
- The arrow opens the details: eleven faces, a text, a public name. They are sent together, after a sentence that says what becomes
  public and where (rule 8). After a press on a thumb it asks why, once.
- A press never throws a typed text away, a lost reply never counts twice, and a refusal says why (rules 4 and 7).
- Below an answer of the panel a thumb changes the rating and never the comment. A form with an unsaved comment stays open and
  shows the new rating; its button saves both. What is typed is kept with the chat, except a text that holds a key.
- Below an answer of the panel stands whether the rating was sent, and a button when it was not. The rating itself keeps
  that (`sent`). The switch for all ratings, a receipt and the open tab do not know it for long enough.

### A long list

- Twelve first. **Show 12 more** names what one press gives. After one press the rest comes by itself; a site can choose
  a button each time, or a feed. One function does this for lists and galleries (`sk-show-more.js`).
- Never a press for a few last rows, never a second control for the same thing ("Display up to").
- A list that grows by itself never takes the end away from somebody who walks with the keyboard, and Back leads to the
  row that was left.
- What was found stands above the list. How much of it is shown stands at the end, where one can ask for more.

### A menu, a sheet, a message

- One function for each kind, used everywhere. A new menu is a list of entries, not new code.
- Phone: a menu near the lower edge opens as a sheet from below.
- A message stands at the top of the conversation, where it covers no button that was just pressed, or in
  the corner of the page when the panel is closed. Errors stay longer than good news.
- Red, and read out at once, is a problem: what the reader asked for did not happen or only in part, or something of theirs is
  lost or may get lost. All else is news. In the code the two are `showProblem` and `showNotification`; a bare `true` or
  `false` told nobody which one was meant.

### Settings

- The panel head has at most four controls: menu, title, new chat, close. Size, endpoints, privacy,
  terms, links and shortcuts are in the menu.

## How to get there

Repairs first, in the order of who loses what. Then one part at a time, so that each step can be used:

1. one function for messages, one for menus (the one for copying is there: "Copying")
2. an answer, then code and files
3. ratings of an answer in the panel
4. the head of the panel and settings
5. the same parts in AI Learn and in the page feedback

A step is done when its cases pass on every site and in both windows, the old code is gone, and
`run --gaps` names no new control without a case.

## Before you propose something

Say what you saw (a number, a picture, a case), which rule or source it follows from, what it costs,
and what it replaces. "Nicer" is no reason; "fewer buttons, same abilities" is one.
