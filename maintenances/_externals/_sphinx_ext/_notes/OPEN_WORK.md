# Open work on the docs stack, in order

Start here to continue the work on the Assistant, AI Learn, Feedback and the proxy, from any
machine or chat. Each row is one ledger note with its evidence, design and acceptance tests. Take
the first row nobody has claimed, claim it with a pull request whose body says `Claims: <note>`
(`.claude/rules/parallel-sessions.md`), and remove the row in the pull request that closes the note.

Order: what leaks or loses a reader's data, work or money, then what stops them, then what confuses them, then growth.

| # | Note, under `upcoming_changes/scikitplot/_externals/_sphinx_ext/` | In one line |
|---|---|---|
| 1 | `_sphinx_ai_learn/studio-drafts-are-lost.md` | generating again, a site rebuild, a second tab or a reload loses a paid draft |
| 2 | `_sphinx_feedback/typed-comment-is-lost-on-reload.md` | a reload or a look at another page empties the feedback form |
| 3 | `_sphinx_feedback/long-comments-are-cut-without-a-word.md` | everything after 2,000 characters is dropped and the rest is sent |
| 4 | `_sphinx_ai_learn/studio-errors-name-the-wrong-cause.md` | cut replies, missing fields and refusals are misreported |
| 5 | `_sphinx_ai_learn/drafts-duplicate-subjects-and-publish-to-one-repo.md`, steps 4b-4e | "Download handoff" cannot be imported, so there is no way around a refused publication |
| 6 | `_sphinx_feedback/no-reason-after-one-press.md` | after *Not helpful* nobody can say why |
| 7 | `_sphinx_ai_learn/studios-hide-the-main-action.md` | one text box and one button, buried under 45 controls |
| 8 | `_sphinx_ai_assistant/new-chat-deletes-at-once.md` | one press on a small icon deletes the conversation for good |
| 9 | `_sphinx_ai_assistant/proxy-capabilities-not-scoped-per-site.md`, steps 3-8 and pictures per site | enforcement, per-site limits, image providers |
| 10 | `_sphinx_ai_learn/accessibility-of-learn-pages.md` | contrast, targets, headings |
| 11 | `_sphinx_ai_assistant/focus-moves-behind-the-open-panel.md` | keyboard and touch in the open panel |
| 12 | `_sphinx_feedback/focus-is-lost-after-sending.md` | the keyboard loses its place after every rating |
| 13 | `_sphinx_ai_learn/one-template-for-any-subject-domain.md` | room to grow, then domain packs, lineage, sources, tracking |
| 14 | `_sphinx_feedback/feedback-stored-per-site-and-channel.md` | dedicated feedback repositories |
| 15 | `_sphinx_ai_learn/section-feedback-can-count-one-reader-twice.md` | a changed rating after a lost reply is counted next to the first |
| 16 | `../../../tools/maint_tools/docs-stack-status-misses-the-main-docs.md` | the main documentation falls weeks behind and nothing says so |
| 17 | `../../../tools/maint_tools/docs-stack-audit-harness-not-in-repo.md` | crawl every page at four sizes, with axe-core |

The notes about the studios (`studio-…`, `studios-…`, `drafts-…`) touch the same scripts: one person at a
time.

Every defect here should have a case in `tools/maint_tools/docs_stack_ui_data/cases/`; see
[`UI_TESTING.md`](UI_TESTING.md).

## Working rules learned the hard way

- Push every commit **before** opening the pull request, and check that the merge commit contains
  the last one. #1276 was merged with only its first commit; its code never reached `main`.
- Run **all** `_sphinx_ext` suites, not only the folder you changed: tests of one extension read the
  source of another (#1277, #1280).
- Unit tests alone missed every item in rows 1-4. Use the page in a real browser before saying it works.
