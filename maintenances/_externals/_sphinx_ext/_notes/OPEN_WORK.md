# Open work on the docs stack, in order

Start here to continue the work on the Assistant, AI Learn, Feedback and the proxy, from any
machine or chat. Each row is one ledger note with its evidence, design and acceptance tests. Take
the first row nobody has claimed, claim it with a pull request whose body says `Claims: <note>`
(`.claude/rules/parallel-sessions.md`), and remove the row in the pull request that closes the note.

Order: what leaks or loses a reader's data, work or money, then what stops them, then what confuses them, then growth.

| # | Note, under `upcoming_changes/scikitplot/_externals/_sphinx_ext/` | In one line |
|---|---|---|
| 1 | `_sphinx_feedback/a-secret-in-feedback-or-a-draft-becomes-public.md` | a token pasted into a comment or a draft is published in a public pull request |
| 2 | `_sphinx_ai_learn/studio-drafts-are-lost.md` | generating again, a site rebuild, a second tab or a reload loses a paid draft |
| 3 | `_sphinx_ai_assistant/panel-offers-models-that-cannot-answer.md` | the chat panel's default model is retired; the proxy knows better |
| 4 | `_sphinx_ai_learn/studio-errors-name-the-wrong-cause.md` | cut replies, missing fields and refusals are misreported |
| 5 | `_sphinx_ai_learn/drafts-duplicate-subjects-and-publish-to-one-repo.md`, steps 4b-4e | "Download handoff" cannot be imported, so there is no way around a refused publication |
| 6 | `_sphinx_ai_learn/studios-hide-the-main-action.md` | one text box and one button, buried under 45 controls |
| 7 | `_sphinx_ai_assistant/proxy-capabilities-not-scoped-per-site.md`, steps 3-8 and pictures per site | enforcement, per-site limits, image providers |
| 8 | `_sphinx_ai_learn/accessibility-of-learn-pages.md` | contrast, targets, headings |
| 9 | `_sphinx_ai_assistant/focus-moves-behind-the-open-panel.md` | keyboard and touch in the open panel |
| 10 | `_sphinx_ai_learn/one-template-for-any-subject-domain.md` | room to grow, then domain packs, lineage, sources, tracking |
| 11 | `_sphinx_feedback/feedback-stored-per-site-and-channel.md` | dedicated feedback repositories |
| 12 | `_sphinx_ai_learn/section-feedback-can-count-one-reader-twice.md` | a changed rating after a lost reply is counted next to the first |
| 13 | `../../../tools/maint_tools/docs-stack-audit-harness-not-in-repo.md` | keep the real-browser audit in the repository |

Rows 2, 4, 5 and 6 touch the same studio scripts: one person at a time.

## Working rules learned the hard way

- Push every commit **before** opening the pull request, and check that the merge commit contains
  the last one. #1276 was merged with only its first commit; its code never reached `main`.
- Run **all** `_sphinx_ext` suites, not only the folder you changed: tests of one extension read the
  source of another (#1277, #1280).
- Unit tests alone missed every item in rows 1-6. Use the page in a real browser before saying it works.
