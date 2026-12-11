## Task: CI-15 - the PR labeler stopped: pull_request_target blocked by default (2026-12-11, PR 1141)

### Context
- Every `pr_labeler.yml` run since 2026-12-02 ended in `startup_failure`
  (run 48785940908: "GitHub restricts `pull_request_target` on public
  repositories by default"). GitHub's default Actions event policy now
  blocks that event in public repositories. No pull request got file,
  module or title labels since then: the title labels `36 - Build` and
  `14 - Release` start wheel builds in `ci_wheels_conda.yml`. The
  reviewer checklist was last posted on #1000; #1085 onward have none.
- Two ways out: (a) an Actions policy that allows `pull_request_target`
  again, a repository setting that reopens what GitHub closed; (b) no
  privileged pull-request trigger. Chosen (b); (a) stays the maintainer's
  decision.

### Design (as built)
- `pr_labeler_trigger.yml`: `pull_request` (the same five types),
  `permissions: {}`, one `echo`; it only marks the event.
- `pr_labeler.yml`: `workflow_run` of the trigger, `types: [requested]`
  (a first-time contributor's run waiting for approval is reported at
  once). Job `find` (`pull-requests: read`) asks
  `.github/scripts/pr_labeler.cjs` for the open pull requests whose head
  repository, branch and commit are the run's (REST `head=OWNER:BRANCH`;
  `workflow_run.pull_requests` is empty for forks). Job `label` (matrix
  over them, write permissions) runs the same three labelers with
  `pr-number`/`issue-number`, then posts the checklist and draft hint at
  most once (a marker; the old comments count). Both jobs check out
  `.github` at the default branch only; nothing from the pull request is
  checked out, downloaded or run.
- Guards: `generate_pr_labeler.py check` fails when the labeler uses
  `pull_request_target` or names a trigger workflow that does not exist or
  has no `pull_request` trigger (`workflow_wiring_errors`; the workflows
  are parsed once for both workflow checks). `security_review.py` S7 flags
  `workflow_run` triggers; S3 reads `.cjs`/`.mjs` as code and flags
  `child_process` (the table had missed this PR's own script).
- `node .github/scripts/pr_labeler.cjs N` previews, read-only through
  `gh`, what the workflow would do for pull request N. Lesson REPO-L17.

### Known limits
- github/issue-labeler v3.5 stops when a pull request's body is null and
  the event carries no pull request, so such a pull request gets no title
  label; `notify` logs a warning. 0 of the last 400 pull requests had a
  null body (the template fills it). v3.5 is the latest release.
- A `workflow_run` workflow runs only from the default branch: its first
  real run is after the merge.

### Results Review - 2026-12-11
- `pr_labeler.cjs`: 25 Node tests; 9 mutations, each failing a test.
  `test_pr_labeler.py` (suite + preview against a stand-in `gh`): OK on
  3.8 and 3.13.
- Preview against the live API: #1140 -> would label #1140 and post the
  checklist; merged #1139 -> nothing. The old checklist and draft hint on
  #864, #912, #950, #1000 are recognised (no duplicate).
- `generate_pr_labeler.py check`: PASS; the old `pull_request_target`
  workflow gives both errors. 6 mutations of the wiring check, each failing
  a targeted test. `tools/maint_tools/tests`: 3.8 (pytest only) 442 passed,
  21 skipped; 3.8 with PyYAML 461 passed; 3.13 462 passed.
- zizmor 1.33.1 `--offline` (default and pedantic): no findings, 1 ignored
  (`workflow_run`); actionlint 1.7.12: none; pre-commit: all hooks pass but
  zizmor's online audit (no network here).
- After the merge: the next pull-request event starts "PRs 🤖
  Labeler/Notifier" on `workflow_run` and labels that pull request.
