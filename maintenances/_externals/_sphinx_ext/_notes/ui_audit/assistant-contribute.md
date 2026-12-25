# UI audit: assistant-contribute

- Commit: `6634bfbfb2d3b796b0d6d9ba1d9eebd3fd27c36e`
- Sites and windows: main, learn / desktop; main, learn / phone (layout, contrast, privacy question); main / phone (sending, withdrawing)
- Controls: 40 in the code, 39 used

| Control | Result |
|---|---|
| Thumbs under an answer: rate, change, after a reload | ok |
| Detailed form: faces, comment | ok |
| Send feedback | `_sphinx_ai_assistant/send-feedback-sends-nothing.md` |
| Edit feedback | ok |
| Send to the maintainers, Send the change | `_sphinx_ai_assistant/a-rating-is-sent-without-the-privacy-question.md`, `_sphinx_ai_assistant/a-receipt-is-filed-under-what-is-open-now.md`, `_sphinx_ai_assistant/a-refusal-is-told-without-its-reason.md` |
| Check review | `_sphinx_ai_assistant/checking-a-merged-rating-ends-the-right-to-withdraw-it.md` |
| Withdraw feedback | `_sphinx_ai_assistant/withdrawing-a-rating-deletes-its-comment.md`, `_sphinx_ai_assistant/checking-a-merged-rating-ends-the-right-to-withdraw-it.md` |
| Contribute this Q&A… in the menu of a rating | ok |
| Open feedback center… in the menu of a rating | ok |
| Contribute in the head and in the menu | ok |
| Review before sending: Go back, Redact & continue, Send unchanged | `_sphinx_ai_assistant/the-privacy-question-is-behind-the-maximized-panel.md` |
| Menu of the sheet, close, Escape | ok |
| Three scopes: This Q&A, Rated answers, Whole conversation | `_sphinx_ai_assistant/contributed-answers-get-the-wrong-model.md`, `_sphinx_ai_assistant/a-contribution-publishes-the-text-of-attached-files.md`, `_sphinx_ai_assistant/the-contribution-sheet-is-hard-to-read-and-to-reach.md` |
| Included after review, Never included | `_sphinx_ai_assistant/contribution-options-and-their-description-disagree.md` |
| Why is this conversation useful? | ok |
| Contribution, Content & privacy: open, close, four presets | `_sphinx_ai_assistant/a-contribution-publishes-the-text-of-attached-files.md` |
| Contribution, Content & privacy: five boxes, three locked ones | `_sphinx_ai_assistant/contribution-options-and-their-description-disagree.md` |
| Contribution, JSON and JSONL | `_sphinx_ai_assistant/the-contribution-sheet-is-hard-to-read-and-to-reach.md` |
| Contribution, Copy | ok |
| Contribution, Download | ok |
| Consent | `_sphinx_ai_assistant/the-contribution-sheet-does-not-say-public.md` |
| Submit for review, Update existing review | `_sphinx_ai_assistant/a-receipt-is-filed-under-what-is-open-now.md`, `_sphinx_ai_assistant/a-lost-reply-makes-a-second-contribution.md`, `_sphinx_ai_assistant/a-refusal-is-told-without-its-reason.md` |
| Recover withdrawal access: private code | ok |
| Recover withdrawal access: receipt file | ok |
| Save private receipt | ok |
| Copy private withdrawal code | ok |
| Copy support reference, Copy removal request | ok |
| Check status of a contribution | `_sphinx_ai_assistant/a-receipt-is-filed-under-what-is-open-now.md` |
| Delete pending / withdraw training use, before and after a merge | ok |
| Retry same operation safely | ok |
| Tabs Feedback, Dataset contribution, Activity | ok |
| Edit detailed feedback | ok |
| Switch Maintainer feedback review | `_sphinx_ai_assistant/the-contribution-sheet-does-not-say-public.md` |
| Why is this feedback useful? | `_sphinx_ai_assistant/a-note-typed-in-the-feedback-center-is-not-kept.md` |
| Feedback, Content & privacy: presets and boxes | ok |
| Feedback, JSON and JSONL, Copy, Download | ok |
| Feedback, Review status: check, withdraw | ok |
| Activity: Manage | ok |
| Activity: Forget, Forget all | `_sphinx_ai_assistant/a-receipt-is-filed-under-what-is-open-now.md` |
| Manage a receipt of an earlier chat of the tab | not tested: the code only shows a message for it |

## Suggestions

- One sheet with one question, "Give this conversation?", and what goes, where, public or not. The sheet is 2,762 px high on a phone of 844 px,
  has 31 controls, and the consent and the main button are at its end. JSON, JSONL and receipts belong behind **Details**. Source: UI_DESIGN.md, rules 3 and 8
- Words of a reader: "Submitted. A maintainer looks at it." instead of "queued in the github review workflow; not training-eligible unless merged
  into the canonical branch". The same below a rating that was sent: "IN REVIEW · revision 1 · github · merge required for training
  eligibility" (`_feedbackReviewBadgeText`). Source: UI_DESIGN.md, rule 1
- One field for the comment, below the answer. The center has a second one for the same text. Source: UI_DESIGN.md, rule 3
- The withdrawal code for a rating as well: a contribution has one, a rating ends with its tab. Source: `a-chat-ends-with-its-tab.md`
- Take the consent away when the scope changes: ticked for **Rated answers**, it also counts for **Whole conversation**. Source: UI_DESIGN.md, rule 8
