# What the chat of GitHub teaches our panel

[`UI_DESIGN.md`](UI_DESIGN.md) holds our rules. This page holds one product that solves the same task, a chat beside a
page that somebody is working on, and what we take from it. We take the logic, never the look, the names or the icons.

## What this rests on

- Seven pictures the maintainer took while signed in, 2026-12-24: **Explain error** on a failed job, the small panel in
  two places, the same chat as a full page, its details, its side panel. Marked **P** below.
- The documentation of GitHub, marked **D**: [ask about a failed job](https://github.blog/changelog/2025-01-15-copilot-users-can-ask-about-a-failed-actions-job-ga),
  [chat about a pull request](https://docs.github.com/en/enterprise-cloud@latest/copilot/tutorials/explore-pull-requests).
- Our own panel at `main` `08e3a0c5`, used in a real browser with the test services.

Not seen: anything that needs a press. A visitor who is not signed in gets neither the logs nor the button, and the
documentation does not say that the panel can be moved. That it can is read from **P**: a handle in its head, and two places.

## The idea behind it

**The chat comes to the problem.** The reader does not go to a chat and describe what is wrong. The button stands
where the problem is, the question and its context are ready, and the page stays in sight. Everything below follows from that.

## Piece by piece

| What GitHub does | Our panel today | What we do |
|---|---|---|
| **Explain error** stands beside the failed step. The chat opens with the question and the job (P, D). | "Explain this page" and "Ask AI" know the page, not the place on it. Selected text is used only for exports. | Later: "Ask about this" for a code block or selected text. The question is filled in, not sent (rule 8). |
| The panel can be moved: a handle in the head (P). | The same, also with the arrow keys and with **Move to the other side** in the menu. | Keep. The window of a file preview is next: `the-panel-cannot-be-moved.md`. |
| The head shows the title of the chat; the name of the product is not there (P). | The head says "AI Assistant" in every chat. | Belongs to the list of chats, `a-chat-ends-with-its-tab.md`. |
| Head: handle, title, new, full page, smaller, more, close (P). | Menu, new, export with an arrow, smaller, larger, close: more than our own rule of four. | Export goes into the menu. A step of its own, after the list of chats. |
| Work is one folded line: "Thought and used 2 tools" (P). | The same: "Worked for 2s", and inside what was sent to whom. | Keep. |
| The answer: what failed, the line that proves it as a quote, what kind of failure it is, what to do (P). | Free text of the model. | Try it as an instruction for "Explain" questions, with real models, before it is promised. |
| Below an answer: two thumbs, information, copy, time (P). | Copy, two thumbs, an arrow, **More**, time. | Close already. The rest: `an-answer-has-too-many-controls.md`. |
| **Suggested next step**: two choices with a reason, one of them "Not now" (P). | Nothing after an answer. | Later, only for what the panel can really do, never sent by itself. |
| The same chat is a small panel and a full page (P). | Larger and smaller, with the same content. | Keep. |
| Details behind the title: state, tokens, how full the memory is, cost, "Only visible to you" (P). | What was sent is in each answer; how full the memory is, nowhere. | Later: one line in the menu, "This chat: 6 % of the model's memory". Only with a number the service gives. |
| On the full page: chats at the left, files at the right (P). | One column. | Not planned. A page of documentation is not a workplace. |

## What we do not copy

- **The panel covers the button that opened it**, and the log it explains (P). A place that covers less of the text is
  better than a panel that must be moved first.
- **The context is a number**, `748fb6ab-45e6-…` (P). Ours has the title of the page, and can be taken away before sending.
- **Two chats with the same title** (P). A title needs what tells it from the others: the page or the time.
- Each use costs one chat message of the reader's plan (D). Ours says beforehand who answers.

## Dragging, and those who cannot drag

[WCAG 2.2, 2.5.7](https://www.w3.org/WAI/WCAG22/Understanding/dragging-movements): what can be done by dragging must
also be possible with single presses. The keyboard is a requirement of its own.
