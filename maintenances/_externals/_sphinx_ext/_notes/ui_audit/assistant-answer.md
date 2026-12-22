# UI audit: assistant-answer

- Commit: `a26564c0a948111a06cf04c34f44847afe52f8d5`
- Sites and windows: main, learn / desktop, phone
- Controls: 38 in the code, 35 used

| Control | Result |
|---|---|
| Files and pages of a question: open one | ok |
| +N more files of a question | not tested: needs more files than the panel shows, belongs to the area assistant-files |
| Show more / Show less of a long question | ok |
| Time of a question and an answer | ok |
| Ask this question again | `_sphinx_ai_assistant/ask-again-takes-over-the-text-field.md` |
| Edit and resend this question | `_sphinx_ai_assistant/ask-again-takes-over-the-text-field.md` |
| Copy this question | `_sphinx_ai_assistant/copy-says-done-when-nothing-was-copied.md`, `_sphinx_ai_assistant/messages-of-the-panel-are-hidden-behind-it.md` |
| Worked for … (activity) | ok |
| Text of an answer: tables, lists, steps, inline code | `_sphinx_ai_assistant/answers-are-shown-by-a-partial-markdown-reader.md` |
| Links in an answer | ok |
| Very long words, long lines of code, Arabic, Japanese | ok |
| Hide section / Show section | ok |
| Copy code | `_sphinx_ai_assistant/copy-says-done-when-nothing-was-copied.md` |
| Download code | `_sphinx_ai_assistant/an-answer-has-too-many-controls.md` |
| Line numbers | `_sphinx_ai_assistant/line-numbers-do-not-match-the-code.md` |
| Preview of a long file inside the answer | ok |
| Card of a snippet: preview, download | ok |
| Menu of a snippet: Open in a sheet, Save as…, Track as file…, Continue editing | `_sphinx_ai_assistant/menus-under-an-answer-do-not-behave-like-menus.md` |
| Download all snippets | ok |
| Presented files: open and close the list | ok |
| Card of a file: preview, download | `_sphinx_ai_assistant/file-cards-hide-the-file-name.md` |
| Menu of a file: Open in a sheet, Save as…, Continue editing | `_sphinx_ai_assistant/menus-under-an-answer-do-not-behave-like-menus.md` |
| Download patch, Download patch series | `_sphinx_ai_assistant/patches-only-fit-git-am-and-their-own-first-version.md` |
| Continue editing all files, Remove all | ok |
| Download all files | ok |
| Copy this answer | `_sphinx_ai_assistant/copy-says-done-when-nothing-was-copied.md`, `_sphinx_ai_assistant/messages-of-the-panel-are-hidden-behind-it.md` |
| Not helpful, Helpful | `_sphinx_ai_assistant/one-press-on-a-thumb-sends-question-answer-and-files.md`, `_sphinx_ai_assistant/one-rating-hides-all-ratings-after-reload.md` |
| Feedback options: Detailed feedback, Feedback center, Contribute this Q&A | `_sphinx_ai_assistant/menus-under-an-answer-do-not-behave-like-menus.md` |
| Detailed form: faces, comment, Send feedback, Edit feedback | `_sphinx_ai_assistant/a-thumb-deletes-the-typed-comment.md` |
| Withdraw feedback, Check review | not tested: appear only after a review was created, which the test proxy refuses |
| More actions: opens, Escape, arrow keys | `_sphinx_ai_assistant/menus-under-an-answer-do-not-behave-like-menus.md` |
| Change model, a model, View all models | ok |
| Retry | `_sphinx_ai_assistant/restored-answers-belong-to-the-last-question.md`, `_sphinx_ai_assistant/ask-again-takes-over-the-text-field.md` |
| Listen | not tested: needs a voice, belongs to the area assistant-voice |
| Share this answer | `_sphinx_ai_assistant/restored-answers-belong-to-the-last-question.md`, `_sphinx_ai_assistant/copy-says-done-when-nothing-was-copied.md` |
| Bookmark this answer | `_sphinx_ai_assistant/restored-answers-belong-to-the-last-question.md` |
| More, Home | `_sphinx_ai_assistant/an-answer-has-too-many-controls.md` |
| Buttons under an answer that failed | ok |

## Suggestions

- One place for one action: **Try again** once instead of twice, one download for one snippet, no **More** inside
  **More**. 58 buttons stand under each answer today. Source: https://www.nngroup.com/articles/prompt-controls-genai/
- Answers over the full width, without a bubble; the bubble leaves 85 % of the large panel empty and hides file names.
  Source: `_sphinx_ai_assistant/file-cards-hide-the-file-name.md`
- **Copy** and **Download** of a code block always visible in the line of its language, on a computer too, where they
  appear only on hover. Source: https://www.w3.org/WAI/WCAG22/Understanding/content-on-hover-or-focus.html
- One question for a rating: a thumb, then "What was missing?". No second scale of eleven faces.
  Source: `_sphinx_feedback/no-reason-after-one-press.md`
- The site's own version in the panel ("docs from <commit>"), because the public site can be older than `main`.
  Source: `tools/maint_tools/docs_stack_status.py`
