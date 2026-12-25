# `_plugins` maintenance: active tasks

Skills, agents, plugins and their release channels (`plugins/`,
`.claude-plugin/marketplace.json`, `.github/workflows/ci_claude_plugins_publish.yml`,
`tools/maint_tools/build_skills_repo.py`). The procedures are
[`../MAINTAINING.md`](../MAINTAINING.md); completed tasks are archived
verbatim under `../_maintenance/history/` (created with the first one).

## Task: CI-6 - two homes, one controller: centralize records, plugins and release (2026-10-27)

### Context
- Goal: one place to look for each kind of file, one control point for
  publishing, and room to grow by adding groups, not locations.
- Root cause (Rule 167): records lived in five places with three
  `MAINTAINING.md`; Claude material in five (root `skills/` and `agents/` as a
  plugin whose source was the whole repository, `plugins/scikitplot/`, a third
  Claude plugin in `scikitplot/mcp/_plugins/.claude-plugin/`, and
  `scikit-plots/skills`, whose pull workflow was copied there by hand and
  followed release tags only). A skill for both audiences
  (`scholarly-inquiry-cycle`) had no valid place: the checker failed it.
- Also found: the 20 `archives` problems were pre-commit's `end-of-file-fixer`
  trimming the final blank line of each history file, which changed the hash
  of the last archived part; not an edit of the archived text.

### Decisions (the maintainer's, 2026-10-27)
- Release: both mechanisms, the push from this repository the default;
  pinning this repository at a ref stays possible for Claude Code.
- MCP: both, an opt-in plugin `scikitplot-mcp` (default) and the bundles for
  other clients in the package.
- No redirects or stubs at the old paths: the retired locations fail the
  checker instead.

### Implementation
- [x] Records: `tasks/README.md` -> `maintenances/README.md` (the map);
  `docs/maintenances/MAINTAINING.md` -> `maintenances/MAINTAINING.md`;
  `docs/tasks/` -> area `maintenances/_docs/`; `plugins/maintenances/` -> area
  `maintenances/_plugins/`; `tasks/r4r_migrate.py` and the docs handoff into
  `maintenances/_repo/_maintenance/`; the towncrier check into `_docs`.
- [x] Plugins: `skills/` and `agents/` -> `plugins/scikitplot-dev/`;
  `docs/skills/` -> its README; `plugins/INDEX.md` for every plugin;
  `plugins/scikitplot-mcp/` from the package's Claude bundle (renamed from
  `scikitplot-docs`, no `version`); marketplace lists `./plugins/<name>` x3.
- [x] Shared skills: `plugins/_shared/skills/`, byte copies written and
  checked by `check_records.py`; the usage generator ignores them.
- [x] `scholarly-inquiry-cycle` reviewed: description says when to use it;
  `license`; toolkit moved to `references/toolkit.md` and linked; the false
  "Category / Count" table (architecture and design as question words)
  removed; an engineering mapping added.
- [x] Checker: `router` checks the retired locations; `archives` accepts a last
  part that lost only trailing newlines at end of file; new `plugins` check;
  budgets counted once per file. Contract checkers find the root by `plugins/`
  and still refuse runtime imports of `maintenances`, `skills` and `plugins`.
- [x] Release: `.github/workflows/ci_claude_plugins_publish.yml` (same-named
  refs, `stable` = newest release, tags immutable, App token, environment
  `claude-plugins`); `build_skills_repo.py --unversioned`.
- [x] Rules: 166 amended, 167 added; guides rewritten.
- [ ] Owner, once: GitHub App + environment `claude-plugins`; delete
  `.github/workflows/sync.yml` in `scikit-plots/skills` (its patch); dispatch
  a dry run; after v0.5.0 set that repository's default branch to `stable`.
- [ ] Tag v0.5.0; submit `scikit-plots/skills` in the portal.

### Acceptance criteria
- [x] `check_records.py`: every line `ok` (was 3 FAIL, 22 problems).
- [x] `test_records.py` and `test_build_skills_repo.py` pass on pytest 9.0.x and 9.1.x.
- [x] No other test file regresses against the baseline, run file by file.
- [x] `agentskills validate` on every skill folder; `claude plugin validate`
  on the marketplace, the three plugins, and a release build.
- [x] actionlint and zizmor clean; the publish step simulated against a local
  bare repository in seven cases.

### Results
- Evidence: `ci6-evidence.zip` of the delivery (command output for each
  criterion above).
- Not verified here: a run on GitHub (needs the App and environment), and
  `generate_usage_skills.py check` and `scikitplot/tests/test_usage_skills.py`
  (they import the built package); `current()` was checked with a stubbed
  import instead.

## Task: CI-8 - directory policy holds on scikit-plots/skills (2026-10-28)

- Observed (portal, `main` @ 8e0cad1): two policy holds,
  `MCP_FORWARDS_CREDENTIAL_ENV`: ".gitignore ... spells python-poetry.org and
  is given the installer's .pypirc", and the same read combined with the
  `scikitplot` skill's Python code; warnings `MANIFEST_VERSION_MISSING` and
  the `icon` notice.
- Root cause: `.gitignore` (and `LICENSE.txt`) in `scikit-plots/skills` were
  GitHub's repository template, outside what `build_skills_repo.py` owned
  ("left alone"); the publish step replaced only the managed paths, so files
  nobody built were published.
- Fix: the build owns a minimal `.gitignore`; `validate` rejects any
  top-level entry it did not build; the publish step replaces the whole tree
  but `.git`. Simulated over the real repository's files: `.github/`,
  `LICENSE.txt` and the template are gone, no file names `.pypirc` or
  `poetry`, `check` is `ok ... unchanged`, `claude plugin validate .` passes.
- The version warning is by design on `main`: submit with **Branch or tag**
  `stable` (MAINTAINING section 9).
- [x] Rerun the publish workflow on `main`, revalidate in the portal. Latest
  (24af6c0, 2026-11-09): the hold remains and is with a reviewer ("Content
  policy review"); its detail names two unrelated surfaces, Rule 77's
  `{**os.environ, ...}` in `rules/portability.md` and the `scikitplot`
  skill's example (`citation()`, which reads only local files). No change:
  the finding says a reviewer confirms unrelated parts.

## Task: CI-9 - the directory refused every build with LAUNCHER_REGISTRY_REDIRECT (2026-11-07 to 2026-11-09)

- Observed: the directory refused 246d056, 35a80cf, 05d1ab6, f43b8bd,
  8c8bd87, ae294df and 5b6faa3 (checked 7 to 9 Nov) with one blocking
  finding, `LAUNCHER_REGISTRY_REDIRECT` ("Package registry redirected") on
  `skills/scikitplot-corpus/SKILL.md`, each "no new findings, none fixed";
  8aee837 had passed on 30 Oct with nearly the same file.
- Root cause (Rule 170): the usage skills showed their docstring examples as
  `pycon` transcripts; the directory reads skill code as commands, and
  `>>> pipeline = f()` is a shell write to a file named `pipeline`. Why only
  corpus was named is not proven: its example is the only one that also sets
  `build_index=True` and calls `.source(...)`.
- Not the cause, though each removed a real defect: the install text with a
  staging index and an unpublished distribution (PR 912), the `<name>`
  placeholder in a shell block (PR 913), another marketplace's install
  commands in the README (PR 914), the icon (byte-identical in 8aee837).
- Fix: PR 915, `generate_usage_skills._as_python` (examples as plain Python,
  doctest's prompt rule, output as `# ` comments) and the `scikitplot.mlflow`
  docstring's CLI line moved to a bash code block (Rule 54). Guard:
  `build_skills_repo._check_code` refuses a code line that begins with `>`
  outside Python and a `python` block that does not parse (Rule 170).
- Evidence. Portal **Validate** (Rule 171 explains why it is not proof):

  | Branch, one change on 5b6faa3 | Validate | Directory scan |
  |---|---|---|
  | `main` @ 5b6faa3 (control) | passed | refused |
  | `probe/a-no-corpus-example` | passed | not run |
  | `probe/b-plain-python-examples` (= PR 915) | passed | 24af6c0: passed, 1 fixed |
  | `probe/c-no-corpus-api` | passed | not run |
  | `probe/d-no-index-source` | passed | not run |

  Validate and the scan read the same tree of 5b6faa3: 115 files in 52
  folders, 710.5 kB. 24af6c0 differs from 5b6faa3 only inside the 20 example
  blocks; `_check_code` refuses 178 lines of 5b6faa3 and none of 24af6c0.
- Results: 24af6c0 "Compared with 5b6faa3: no new findings, 1 fixed"; it is
  in review for the CI-8 hold. The ledger note
  `upcoming_changes/tools/maint_tools/claude-directory-refused-skills-build.md`
  is deleted (its acceptance criteria hold).
- Waiting items are ledger notes, followed from there:
  `upcoming_changes/tools/maint_tools/directory-review-credential-hold.md`
  and `upcoming_changes/tools/maint_tools/directory-listing-follows-main.md`.
- Open, for the maintainer: the submission tracks `main`, while Rule 166 and
  section 9 of `../MAINTAINING.md` intend `stable`, which exists only after
  the first release tag is built; change the tracked branch only when no
  publish request waits and the plugin is not with a reviewer (Rule 171).
- [ ] Delete the probe branches `probe/a-no-corpus-example`,
  `probe/b-plain-python-examples`, `probe/c-no-corpus-api` and
  `probe/d-no-index-source` in `scikit-plots/skills` (the session's GitHub
  access could not).

## Task: CI-10 - pull-request and CI workflow skills for developers (2026-11-09)

- Request (the maintainer): pull-request and CI skills, written fresh from
  the ideas of a public BSD-3 skill collection; then (same day) kept to the
  developers' plugin, since they serve contributors and maintainers, not
  people using the library.
- Done: five hand-written skills in `plugins/scikitplot-dev/skills/`, listed
  in `check_records.DEV_WORKFLOW_SKILLS` (no maintained path, no agent, not
  preloaded into the area agents): `scikitplot-pr-review-flow` (the process:
  orient, triage, understand, verify, findings, action, approved draft
  review, follow-up, with its gates), `scikitplot-pr-impact-brief`,
  `scikitplot-pr-walkthrough`, `scikitplot-pr-pending-review`,
  `scikitplot-ci-failure-forecast`. Markdown only, `gh` commands that run as
  written (Rule 170). Not in `plugins/_shared/` or the users' plugin, so
  `scikit-plots/skills` and its README are unchanged and the submission's
  Data handling answers stay true.
- Guard: `check_records.skills_using_github` derives from shell blocks which
  skills read or write GitHub, and the users' README states it; today the
  users' plugin has none ("No skill or agent makes a network call"). Tests
  in `test_records.py`, each failing under a mutation of the detection.
- Then (same day, the maintainer: newcomers and busy maintainers need the
  helpers too): four skills ship scripts, written fresh, Python 3.8, standard
  library plus `gh`, each optional beside the manual steps:
  `post_pending_review.py` (checks every comment against the diff, skips
  ones already posted, all or nothing, `--dry-run`, never submits),
  `worklist.py` (cached open pull requests, staged filter, seeded pick),
  `pr_context.py` (metadata, linked issues, public-API change from base to
  head, prior art), `ci_runs.py` (attempt-1 baseline, forecast scoring),
  `pr_paths.py` (owning area and kind of each changed file, generated files
  with their tool). References: the impact brief's `reference.md` (scales,
  counterfactual order, cost list) and the review flow's
  `references/gates-by-path.md` (which section-5 gates each path needs).
- Guard (Rule 167): `check_records.check_program_consent` fails a skill in
  any skills folder that ships a program and does not open with
  `## Programs (ask before each run)`. Tests: `test_records.py` (two),
  `test_workflow_skill_scripts.py` (25; nine mutations of the scripts each
  fail a test), run by `pr_check_records.yml`. The published build is
  byte-identical to main's.
- Found while testing: `pr_paths.area` gave `_plugins/todo` for a record
  under `maintenances/_plugins/todo/`; an area is now a top folder or the
  mirror of a package. Pre-existing, not changed here:
  `scikitplot-plugins-dev` has a shell block with `<skills checkout>`
  placeholders that `bash -n` rejects (developers' plugin, not published).
- Process slip, recovered: comparing builds, `git checkout origin/main -- .`
  overwrote the uncommitted edits in the working tree; restored from the
  dropped stash commit. Compare against main in `git worktree add`, never by
  checking main's files out over the working tree.
- Check against reality (same day, the maintainer asked for a last check):
  - `post_pending_review.py`: a rerun after a partial failure would have
    posted duplicates (comments in your pending review have no line, so the
    line-keyed dedupe missed them); the pending review and its comments are
    now read through REST and matched on file and text; a GraphQL failure
    stops with the list of comments already added; error numbers no longer
    shift.
  - `pr_context.py`: read the base and head with `git fetch origin`, wrong
    when `origin` is a fork; compared with the base branch tip instead of the
    merge base; reported "no API change" when the fetch failed; searched all
    of GitHub without `--repo`; looked up `other/name#4` in this repository;
    ignored changed defaults; and the search endpoint refuses a query
    without `is:pr` or `is:issue` (HTTP 422), which `check=False` hid. Now
    REST only (contents at the merge base and head, renames by their old
    name), `--repo` required, unreadable parts printed as "could not
    compute", merged pull requests marked.
  - `pr_paths.py`: `gh pr view --json files` stops at 100 files; now REST,
    paginated; a `.github/` file is kind `ci`.
  - `ci_runs.py`: an unfinished run counted its running jobs as failures and
    a cancelled job as a miss; now the newest completed run, cancelled jobs
    unscored, an unfinished run refused, a repeated job name keeps its worst
    conclusion; `--event` and `--branch`, because scikit-plots' Actions
    history held no scheduled run on 2026-11-09 (all 97 runs listed were
    pull_request, pull_request_target or push), though nine workflows
    declare weekly or monthly schedules.
  - `worklist.py`: a maintainer's own pull request is left out (the brief is
    for outside contributions); a pull request with more than 100 files is
    kept rather than dropped; a cache of another repository is refetched.
  - Examples named `nightly.yml`, which scikit-plots does not have; now
    `ci_wheels_conda.yml`.
  - Review flow: "Before you start" (first-review reading, quick or full
    depth, resume from each stage's visible trace).
  - Tests: 30; eleven more mutations, each failing a test. The REST paths
    were run against PRs 917 and 918 (`--dry-run` for the pending review);
    the GraphQL paths (adding to a pending review, the worklist query)
    cannot run in this session.

## Task: CI-11 - usage skills read the API of the installed version (2026-11-15, PR 943)

### Context
- Maintainer request: the `scikitplot` plugin should be version agnostic. Each
  usage skill shipped `references/API.md`, a list frozen at the build's
  version (21 files, 1,331 lines); a user of another release got names their
  install lacks, or missed new ones.
- Decided (PR 942, maintainer's choice among three): a command, and drop
  `API.md`. Step 2 of 3 (942 `python -m scikitplot api`; 943 this; 944 Rule
  77 for the credential hold).
- Maintainer's addition for 943: do not depend on the command alone; the
  standard library (`help()`) is canonical, works on every release, is fast,
  and gives a second, independent check and more detail.

### Implementation
- `generate_usage_skills.py`: the "Before writing code" section becomes
  "Read the API of the installed version": five commands that run as written
  (Rule 170): the version; `python -m scikitplot api <module>`; `__all__`;
  `help()`; `inspect.signature`. The text says releases before the command
  report an error (the PyPI release 0.4.0.post11 has an older, click-based
  command line: no single message can be promised) and that `help()` and
  `inspect.signature` are the source of truth if the two differ. The table
  keeps 40 names; the closing line names the command instead of linking a
  file. `references/API.md` is no longer written; `sync` removed the 21
  files as orphans.
- Found by running every command of every skill against a full build: 8 of
  109 failed. The example name was the first row: a constant
  (`BASIC_FORMAT`, `DEFAULT_COMPILER_DIRECTIVES`, ...; on `main`,
  `help(m.BASIC_FORMAT)` documented `str`) or a compiled class without a text
  signature (`Annoy`, `Kiss32Random`). The example is now the first name with
  a readable call signature; without one, no `inspect.signature` line.
- Descriptions updated: `maintenances/_plugins/README.md` (layout, skill
  contents, progressive disclosure), `plugins/README.md`, the plugin README
  (from `check_records.py --write-index`).

### Results
- Full editable build here (meson-python, gcc; no gfortran needed). On
  `main`, `generate_usage_skills.py check`: PASS, 43 files, 0 outdated, so
  this environment reproduces the committed skills; after `sync`: PASS, 22
  files, 1,094 public names.
- Every command of every skill run from outside the tree: 109 of 109 exit 0
  (71 s in total, at most 1.8 s each).
- Generator tests 23 -> 28; 7 mutants killed. `check_records.py`: ok.

## Task: CI-12 - renderer golden tests failed on main after PR 942 (2026-11-15, PR 944)

### Context
- After PRs 942 and 943 merged, `ci_claude_plugins_publish.yml` failed on
  `main` in "Generated text is the same on Python 3.10 ... 3.15" (run
  43680191840): 10 of 28 renderer tests raised `ModuleNotFoundError: No
  module named 'scikitplot'`; the build and push jobs were skipped, so
  nothing was published.
- Root cause (PR 942, mine): the generator's renderer wrappers imported
  `scikitplot._api_listing` from an installed package. That job installs
  nothing by design (the golden test needs no build). 942 ran the
  generator's tests with the checkout on `PYTHONPATH`, never with the job's
  own command in a clean interpreter.
- Not the cause: the PyPI release lacking `python -m scikitplot api`. The
  build job already installs the checkout (`pip install -e
  ".[usage-skills]"`), which is the right version for skills that describe
  that tree; the latest release cannot describe it.

### Implementation
- `generate_usage_skills.py` loads `scikitplot/_api_listing.py` from its own
  checkout by file path (`API_LISTING`, once, as
  `_scikitplot_api_listing_for_skills`): standard library only, so no
  install is needed, and the skills are always rendered by the renderer of
  the tree they describe. A missing or broken file is `E-RECORDS`.
- Two tests: the renderer is the checkout's file and is loaded once; a
  missing file is reported.

### Results
- Reproduced with the job's command (`python -I -B
  tools/maint_tools/tests/test_generate_usage_skills.py`) in a virtual
  environment without scikit-plots: 10 errors on `main`; after the fix 30 of
  30 pass on Python 3.10, 3.11, 3.12, 3.13, 3.14 and 3.15 (uv, nothing
  installed). `generate_usage_skills.py check` in the full build: PASS, 22
  files, 1,094 names (skills unchanged).

### Prevention rule
- When: a change makes a tool depend on another file or package, and a CI
  job runs that tool.
- Then: run that job's exact command, in a clean interpreter with only what
  the job installs, on the job's lowest and highest Python, before pushing.
- Verified by: the PR description quotes the command and its result.

## Task: CI-13 - every published build has a version that follows the library (2026-11-15, PR 944)

### Context
- The directory warns `MANIFEST_VERSION_MISSING` on every version: the
  listing follows `main`, and a branch build set no `version` (Rule 166,
  so Claude Code would version it by commit). Maintainer's decision: version
  the plugin like the library, from `scikitplot.__version__`
  (`scikitplot/__init__.py`, as `_build_utils/gitversion.py` reads it).
- Constraint (Claude Code's plugin cache): the version is the cache key and
  a plugin updates only when it changes; with no version, every commit
  updates. A fixed `0.5.dev0` would freeze development users (G8).

### Implementation
- `build_skills_repo.plugin_version` (PEP 440 -> Semantic Versioning, which
  the directory asks for): `X.Y.Z` stays; `X.Y` -> `X.Y.0`; `aN`/`bN`/`rcN`
  -> `-alpha.N`/`-beta.N`/`-rc.N`; `.postN` -> `+post.N` (same API; build
  metadata keeps the string new without ranking it as a pre-release);
  `.devN` with the commit -> `-0.dev.N.YYYYMMDDHHMMSS+g<hash>` (UTC commit
  time; the leading numeric `0` ranks below every word, so a development
  build sorts before alpha/beta/rc, as in PEP 440: found by the order test,
  `dev` alone sorted after `alpha`). A development build of a pre-release or
  post release is refused: no Semantic Versioning keeps PEP 440's order.
- `library_version` (reads `__version__` as text, no import), `head_commit`
  (`git log -1 --format=%ct %H`), `dev_version`; the command takes
  `--version X` (release) or `--dev` (branch; refuses a release
  `__version__`). `render` needs a Semantic Versioning version; `validate`
  requires one in `plugin.json`, equal in `marketplace.json`.
- Workflow: `--dev` for branches and previews; the build job runs the build
  script's tests (they ran in no workflow, though Rule 166 names them) and
  has `contents: read` (it had `write`, against its own header and Rule
  166); a `pull_request` trigger on the plugin's paths runs the golden test
  and a preview build before merge (942's regression reached `main` because
  this workflow ran only after merge); publishing still needs a push or a
  dispatch that asks.
- `test_build_skills_repo.py`: `unittest.main()` stood in the middle of the
  file, so run as a script (as CI now runs it) only 18 of 45 tests ran; moved
  to the end.
- Rule 166 amended; G8, the guide's commands, the build docstring, the
  new-chat template and the ledger note updated.

## Task: CI-14 - project memory and real-data testing are written down once (2026-11-16, PR 945)

### Context
- Facts verified in one chat were lost to the next; real-file checks were
  run by hand with no recorded baseline. Claude Code does not load a root
  `MEMORY.md`, so it is linked from `.claude/init` and `AGENTS.md`.

### Implementation
- `MEMORY.md` (under 200 lines; dated, sourced facts; no secrets or names).
- `.claude/rules/real-life-testing.md` scoped to `scikitplot/**`.
- Shared skill `scikitplot-real-data-testing` copied to both plugins by
  `check_records.py --write-index`; commands run as written, no downloads.
- Baseline: 145 document files, 0 errors, 0 unstable, 52 s, 302 MiB.

### Prevention rule
- When a reader or limit changes, then snapshot `main` and the branch and
  compare; verified by the baseline row in `MEMORY.md`.

### Next
- Benchmark recall, memory, time and reliability against similar tools.

## Task: CI-15 - many AI chats share one repository (2026-12-25)

### Decisions
- Workflow skill `scikitplot-many-chats` in the developers' plugin: one program without AI inside, the words of
  all texts in `references/texts.md`, and `.claude/many-chats.md` as the door for a chat without the plugin.
- GitHub is the only memory, so any chat can stop. First lines of members' comments say what was checked; the
  text of one issue says who has which job (a comment there would notify every watcher, an edit does not).
- A mark names the lines of a change and those around them, not its commit: #1471 kept its name in a rebase.
- No votes: a fault ends only by a decision, or by the look of a chat that knew it (an answer can come late).
- Nobody is sent to the branch of another by itself: a repair or an unfinished draft needs a named chat.
- `Made by:` and `Repaired by:` are two lines, so a reader sees who did what. For the program both are the same:
  neither checks the change. Only a repairer is no maker: then nobody is known, and nothing can be merged.

### Verification
- `test_many_chats.py` (`MANY_CHATS_PLAYS=1500` plays more worlds) and `mutations/maint_many_chats.json`.

### Next
- One file instead of GitHub, for any topic; then the skill for users (a merge publishes it).
