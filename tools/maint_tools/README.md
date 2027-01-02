# Maintenance tools

Repository-local maintenance helpers live here. They are intended to be safe for
humans, CI, and AI-assisted maintenance without requiring prior chat history.

## CI `.pre-commit-config.yaml` configuration

```yaml
ci:
  # Only tells pre-commit.ci to skip that hook; it does not disable it locally.
  # Your local hook will still run on commit if you’ve installed the Git hook with: `pre-commit install`
  # keeps pre-commit.ci from running these hooks in its environment; it doesn’t stop your local pre-push hooks.
  # [check-records, check-skills, check-affiliated-index, check-path-lengths, check-pr-labeler, check-towncrier-sections, check-apis-reference, check-citation]
  skip:
    - check-records
    - check-skills
    - check-affiliated-index
    - check-path-lengths
    - check-pr-labeler
    - check-towncrier-sections
    - check-apis-reference
    - check-citation


repos:

  # Sync with tools/maint_tools/README.md
  - repo: local
    hooks:
      - id: check-records
        name: Run check records
        entry: python -I -B maintenances/_repo/_maintenance/tools/check_records.py
        language: unsupported
        # They'll run once when you push, rather than on every commit.
        # pre-commit install --hook-type pre-push
        stages: [pre-push]
        # scripts should run on every commit regardless of changed files
        always_run: true
        # types: [python]
        pass_filenames: false
        # files: \.py$

      - id: check-skills
        name: Run check skills
        entry: python -I -B tools/maint_tools/generate_usage_skills.py check
        language: unsupported
        stages: [pre-push]
        always_run: true
        pass_filenames: false

      - id: check-affiliated-index
        name: Run check affiliated index
        entry: python -I -B tools/maint_tools/generate_affiliated_index.py check
        language: unsupported
        stages: [pre-push]
        always_run: true
        pass_filenames: false

      - id: check-path-lengths
        name: Run check path lengths
        entry: python -I -B tools/maint_tools/check_path_lengths.py check
        language: unsupported
        stages: [pre-push]
        always_run: true
        pass_filenames: false

      - id: check-pr-labeler
        name: Run check pr labeler
        entry: python -I -B tools/maint_tools/generate_pr_labeler.py check
        language: unsupported
        stages: [pre-push]
        always_run: true
        pass_filenames: false

      - id: check-towncrier-sections
        name: Run check towncrier sections
        entry: python -I -B tools/maint_tools/generate_towncrier_sections.py check
        language: unsupported
        stages: [pre-push]
        always_run: true
        pass_filenames: false

      - id: check-citation
        name: Run check citation files
        # Needs jinja2; regenerate with: python tools/citation/citation_ref.py sync --apply
        entry: python -I -B tools/citation/citation_ref.py check
        language: unsupported
        stages: [pre-push]
        always_run: true
        pass_filenames: false

      # A mutation spec quotes code. Whoever edits that code seldom knows the
      # spec, so every commit is checked; it reads files only.
      - id: mutation-specs
        name: Mutation specs quote the code as it is
        entry: python -I -B tools/maint_tools/submodule_check.py specs
        language: python
        always_run: true
        pass_filenames: false

      # Importability only (not API coverage): every module, _get_submodule
      # target and autosummary name of docs/source/apis_reference.py imports,
      # as the docs build (conf.py, templates, autosummary) imports it.
      # Needs a built/installed scikit-plots (-I: not the source tree).
      - id: check-apis-reference
        name: Run check apis reference imports
        entry: python -I -B -m scikitplot._build_utils.generate_apis_reference --repo-root . imports
        language: unsupported
        stages: [pre-push]
        always_run: true
        pass_filenames: false
```

## CLI policy for Python helpers

New Python maintenance CLIs should follow the repository's hardened CLI pattern
used by `scikitplot.mcp`:

- importing the module must not parse arguments or mutate the repository;
- build arguments in a `_parser()` function;
- expose `main(argv=None, *, stdout=None, stderr=None) -> int` when practical;
- finish with `raise SystemExit(main())` only under `if __name__ == "__main__"`;
- make read-only behavior the default;
- require an explicit flag such as `--apply` for mutations;
- return non-zero status for validation failures or refused unsafe actions;
- provide deterministic output and a machine-readable mode when automation
  benefits from it;
- avoid network access unless the command explicitly exists for a network task;
- validate repository-relative paths before writing or deleting files.

These rules make helpers testable, scriptable, and safe to call repeatedly.
`tests/test_cli_policy.py` checks every `*.py` file in this directory, so a
new helper is covered without being listed: its module body is only imports,
definitions, constant assignments and one `if __name__ == "__main__":` guard
that calls `main`; nothing reads `sys.argv` or `sys.stdin` or calls
`parse_args` at import time; `--help` exits 0 from outside the checkout, with
the same output each run; and no `sklearn` path appears.

The helpers inherited from scikit-learn were removed in PR 909:
`bump-dependencies-versions.py`, `check_xfailed_checks.py`,
`sort_whats_new.py`, `update_tracking_issue.py` and `whats_missing.sh`. No
workflow called them (only the archived configs under `tools/zz_yanked/`),
each one did its work at import time or crashed there, and each one encoded
scikit-learn's own repository: its paths (`sklearn/_min_dependencies.py`,
`doc/whats_new/`), its changelog format (release notes here are Towncrier
fragments, checked by `generate_towncrier_sections.py` and
`pr_check_changelog.yml`), its private estimator-check API and its GitHub
repository.

## Towncrier ownership helper

`generate_towncrier_sections.py` is the canonical helper for release-note section
coverage. The durable ownership policy is stored in
`[tool.scikitplot.maintenance.towncrier]` in `pyproject.toml`.

Common commands:

```sh
# Validate policy, pyproject configuration, fragment directories and fragments.
python tools/maint_tools/generate_towncrier_sections.py check

# Show the expected sections derived from the current repository tree.
python tools/maint_tools/generate_towncrier_sections.py list

# Preview synchronization. This never writes.
python tools/maint_tools/generate_towncrier_sections.py sync --prune-empty

# Apply the same deterministic synchronization after reviewing the preview.
python tools/maint_tools/generate_towncrier_sections.py sync --apply --prune-empty

# Machine-readable forms for CI/AI callers.
python tools/maint_tools/generate_towncrier_sections.py check --json
python tools/maint_tools/generate_towncrier_sections.py sync --prune-empty --json
```

The helper currently derives owners from:

- immediate Python packages under `scikitplot/`;
- immediate components under `libs/`;
- immediate components under `tools/`;
- explicitly configured top-level owner sections; and
- selected deeper Python packages declared in
  `[tool.scikitplot.maintenance.towncrier.nested_owner_sections]`.

The nested-owner mapping is intentionally opt-in. Keys are exact parent package
paths and values are relative child package paths; dotted child paths are allowed
for deeper ownership boundaries. The normal base owner remains active, so unlisted
nested packages continue to roll up to the nearest default owner. For example:

```toml
[tool.scikitplot.maintenance.towncrier.nested_owner_sections]
"scikitplot.externals" = ["_probscale", "array_api_compat"]
"scikitplot._externals._sphinx_ext" = ["_sphinx_ai_assistant"]
```

The helper validates that every requested parent and child is an importable package
in the checkout. Missing paths, invalid dotted names, duplicate/redundant owners, and
conflicts with `exclude_owner_sections` fail explicitly rather than silently changing
release-note ownership. Explicit exclusions such as test-only or archived trees are
declared in `pyproject.toml`, not hidden in the script.

`sync --apply` may rewrite only the marked auto-generated owner block in
`pyproject.toml`, create missing section directories, and remove stale section
directories only when `--prune-empty` is supplied and those directories are
empty or contain only `.gitkeep`. It refuses to delete populated stale sections.

## API reference generator

`scikitplot/_build_utils/generate_apis_reference/` is the canonical maintenance
package for `docs/source/apis_reference.py`. Its adjacent
`apis_reference.py.in` is the durable, human-editable template; the docs file is
generated output and should be reproducible from that template. The package is
installed with Scikit-Plots, exposes importable parsing/customization helpers,
and keeps runtime symbol verification separate from offline rebuilds.

```sh
# Verify generated output exactly matches the canonical template.
python -m scikitplot._build_utils.generate_apis_reference rebuild --check

# Preview a full rebuild. No package API imports and no write.
python -m scikitplot._build_utils.generate_apis_reference rebuild

# Recreate the generated file even if it was deleted.
python -m scikitplot._build_utils.generate_apis_reference rebuild --apply

# Runtime verification requires an installed/importable Scikit-Plots build.
python -m scikitplot._build_utils.generate_apis_reference check
python -m scikitplot._build_utils.generate_apis_reference check --strict-coverage

# Only what the docs build needs (CI and the pre-push hook): every target imports.
python -I -m scikitplot._build_utils.generate_apis_reference --repo-root . imports
python -I -m scikitplot._build_utils.generate_apis_reference --repo-root . imports --strict --json
python -m scikitplot._build_utils.generate_apis_reference plan
python -m scikitplot._build_utils.generate_apis_reference inventory
```

Do not hand-edit `docs/source/apis_reference.py` for durable changes. Edit
`generate_apis_reference/apis_reference.py.in`, run `rebuild`, and review the
diff. Advanced Python tooling may call `reference_blueprint_copy()` to derive an
isolated mutable mapping from the template and pass it to
`build_reference_source()`. Non-literal trusted expressions such as
`_get_guide(...)` and `_get_submodule(...)` are preserved as validated
`PythonExpression` values; rebuild does not execute them.

The existing `generate` command remains the installed-package symbol-list
planner: it detects stale names and unambiguous new exports without executing
the docs configuration. Its dry-run output is discovery evidence; accepted
symbol changes must be written back to the canonical `.py.in` template and a
clean `rebuild --check` must follow.

### `imports`: what makes the documentation build fail

The documentation build imports three kinds of target from the reference, and
`imports` imports exactly those, nothing else, in seconds:

| Target | Imported by | A failure |
|---|---|---|
| `_get_submodule(parent, child)` | `conf.py`, when it imports `apis_reference.py` (`strict=True`) | stops the build before any page; `strict=False` only warns |
| each `APIS_REFERENCE` module | the page template (`imp0rt`) and `.. automodule::` | stops or breaks that page |
| each `autosummary` / `classes` / deprecated name | autosummary (attribute, else submodule of that name) | a missing stub, an error with `-W` |

Each failure is an **error** (exit 1) or, when the cause is a third-party
module that is not installed or a capability error with status `absent`,
**unavailable** (reported; exit 1 only with `--strict`, for an environment
that installs every documentation dependency). A missing `scikitplot.*`
module (a generated file the build did not produce, such as
`config/__config__.py`) is always an error. A module that fails is reported
once, not once per name. Coverage (public names that are not documented) is
`check --strict-coverage`'s job, not this one's.

CircleCI's `build_scikitplot` job runs `imports` right after it installs the
build, so an import error fails in seconds, before `build_docs` and its
gallery start. Run it from the
repository root with `-I`, so the installed build is imported, not the source
tree in the working directory, and pass `--repo-root .` (an installed copy of
the tool does not know where the checkout is).

Runtime generation remains conservative: prefer `__all__` when present,
otherwise inventory locally defined public objects; exclude module objects by
default; auto-assign only unambiguous symbols; and report optional/compiled
import failures as unverified rather than using them as deletion evidence.

## Affiliated / partial-distribution index generator

`generate_affiliated_index.py` keeps `docs/source/affiliated/index.rst` aligned
with the partial distributions under `libs/` without creating a second package
registry. Ownership is read from `scikitplot/_distributions.py`; packaging facts
are read from `libs/_tools/registry.py`; the surrounding human-authored narrative
lives in `docs/source/affiliated/index.rst.in`.

```sh
# Fail when the generated page is stale.
python tools/maint_tools/generate_affiliated_index.py check

# Render the expected page without writing it.
python tools/maint_tools/generate_affiliated_index.py render

# Preview a synchronization as a diff.
python tools/maint_tools/generate_affiliated_index.py sync

# Apply only after reviewing the preview.
python tools/maint_tools/generate_affiliated_index.py sync --apply
```

The helper does not import `scikitplot`, does not use the network, and validates
that the ownership and packaging registries describe the same distributions.
The page intentionally calls these entries *partial distributions*, not
independent affiliated projects: they are maintained from the same repository
and share the `scikitplot` namespace.

## Path-length helper (Windows checkouts)

`check_path_lengths.py` keeps every tracked path short enough for Git on
Windows, which refuses a full path of 260 characters or more unless
`core.longpaths` is set. A Git-based `pip install ... #subdirectory=libs/<name>`
clones the whole repository, so one long file name anywhere breaks every such
install. The budget is derived, not chosen: 259 usable characters minus the
longest clone directory pip can create (a 20-character account name and the
longest distribution name among `scikit-plots` and `libs/*`).

```sh
python tools/maint_tools/check_path_lengths.py budget                      # the model and the number
python tools/maint_tools/check_path_lengths.py check                       # exit 1 on a new violation
python tools/maint_tools/check_path_lengths.py check --prefix-length 108   # one user's prefix
python tools/maint_tools/check_path_lengths.py suggest                     # rename plan (read-only)
python tools/maint_tools/check_path_lengths.py fix --apply                 # git mv + rewrite references
```

Every tracked path is within the budget. A path outside the maintenance planes
that cannot be shortened at once may be listed with a reason in
`path_length_baseline.txt` (absent while nothing is listed); a listed path that
no longer violates fails the check, so the list only shrinks. `fix` renames
only Markdown under `maintenances/`, deterministically (shared directory
affixes, then filler words, then trailing words; a leading identifier is
kept), and refuses a name it cannot shorten or that would collide.

Until a checkout is fixed, a Windows user can still install with
`git config --global core.longpaths true` (Git for Windows), or by enabling
long paths in Windows itself.

## Test module names (`check_test_module_names.py`)

pytest's default import mode imports a test file in a directory without
`__init__.py` under its bare file name. Two such files with the same name stop
the whole session at collection ("import file mismatch"), and every partial
distribution's own test run fails the same way.

```bash
python tools/maint_tools/check_test_module_names.py            # scikitplot/
python tools/maint_tools/check_test_module_names.py scikitplot maintenances/cleanprompt
```

Each argument is one test session. The check computes the name exactly as
pytest's `prepend` mode does (dotted package path when the directory has
`__init__.py`, bare stem otherwise) and lists every clash. CI runs it in
`pr_check_test_module_names.yml`. A drop-in archive cannot delete files: when
a file is renamed, delete the old one, or this check fails on the clash.


## Enhancement-proposal index (`check_spep_index.py`)

`docs/source/devel/SPEP/index.rst` lists each proposal under a toctree whose
caption is a status; each `spepNNN/proposal.rst` states its own `:Status:`.

```bash
python tools/maint_tools/check_spep_index.py          # exit 1 on a mismatch
python tools/maint_tools/check_spep_index.py --json
```

It fails when a proposal is not listed, is listed twice (issue #38 listed
SPEP000 under four statuses), sits under a caption other than its status,
has a status the template does not define, or when the folder number, the
title (`SPEPNNN: ...`) and the label (`.. _spep_NNN:`) disagree. Its test
module checks the real index, so `pr_check_maint_tools.yml` holds it.

## Refused requirements (`check_refused_requirements.py`)

Some distributions must never be required, because they cannot be installed
next to the one the code needs: two distributions that ship the same import
package overwrite each other's files, and the result depends on the installer.
The wrong name is usually the import name, so it gets added again in good
faith.

```bash
python tools/maint_tools/check_refused_requirements.py
```

The check reads every requirement list (`pyproject.toml`,
`libs/*/pyproject.toml`: build requirements, dependencies, extras and
dependency groups; `requirements/*.txt`) and fails when one names a
distribution in the tool's `REFUSED` table, printing what to require instead
and the recorded reason. Names are compared after PEP 503 normalization, so
`pdfminer.six` is not `pdfminer`. CI runs it in
`pr_check_refused_requirements.yml`.

Current entries:

| Refused | Require instead | Why |
|---|---|---|
| `pdfminer` | `pdfminer.six` | Both install the package `pdfminer`. Installed together they left one that cannot import `pdfminer.high_level`, which `scikitplot.corpus.PDFReader` needs. |

Add an entry only with a reproduced reason, and write what was observed into
its `reason`.

## CPU baseline (`check_cpu_isa.py`)

Every compiled extension must run on the CPU baseline that `meson_cpu`
builds for (`-Dcpu-baseline=min`: x86-64-v2 on x86_64, as for NumPy's
wheels). An unconditional `-march=native` once put the build machine's
AVX-512 into published wheels, and `import` ended with SIGILL elsewhere.
Three levels, policy in `cpu_isa_policy.json`:

```bash
# Build recipes (meson.build, meson.options, setup.py, pyproject.toml):
# string literals only, so a flag in a comment is not an input.
python tools/maint_tools/check_cpu_isa.py source
# Built x86-64 ELF extensions (files, directories, .whl, or an installed
# package found without importing it); needs objdump.
python tools/maint_tools/check_cpu_isa.py binary --package scikitplot
# Import each extension natively, then on an emulated baseline CPU.
python tools/maint_tools/check_cpu_isa.py smoke --package scikitplot \
  --emulator "qemu-x86_64 -cpu Nehalem" --control numpy \
  --emulator-env OPENBLAS_CORETYPE=Nehalem
```

`binary` classifies by instruction bytes (VEX, EVEX, XOP prefixes) plus an
explicit list of legacy-encoded mnemonics above x86-64-v2; functions that
are compiled for more on purpose and chosen at run time behind a CPUID
check go into `binary.dispatched_symbols` with their reason. Exit status 0
pass, 1 violation, 2 could not check (nothing scanned is never a pass).
`test_check_cpu_isa.py` runs `source` on this repository in
`pr_check_maint_tools.yml`; `tools/wheels/cibw_test_command.sh` runs
`binary` on every Linux x86_64 wheel; `ci_wheels_conda.yml` runs `smoke` on
one manylinux x86_64 wheel.

## Labeler generator (`generate_pr_labeler.py`)

Three files drive labeling, all checked by one tool and by CI
(`pr_check_labeler.yml`):

| file | edited | used by |
|------|--------|---------|
| `.github/labeler-by-module.yml` | generated | `pr_labeler.yml` (`actions/labeler`) |
| `.github/labeler-issue.yml` | generated | `pr_labeler.yml` and `issue_labeler.yml` (`github/issue-labeler`) |
| `.github/labeler.yml` | by hand | `pr_labeler.yml` (`actions/labeler`) |

```bash
python tools/maint_tools/generate_pr_labeler.py check            # read-only; CI runs this
python tools/maint_tools/generate_pr_labeler.py sync             # preview
python tools/maint_tools/generate_pr_labeler.py sync --apply     # write the generated files
python tools/maint_tools/generate_pr_labeler.py explain --title "BUG, TST: x" scikitplot/corpus/_base.py
python tools/maint_tools/generate_pr_labeler.py list --json
```

Sources of truth, all in the repository:

- **Module and library labels** come from the Towncrier owner sections
  (`[tool.scikitplot.maintenance.towncrier]`, the same discovery as
  `generate_towncrier_sections.py`): a new package gets its label as soon as it
  gets its release-note section. Run the Towncrier `sync --apply` first, then
  this one. A `libs/<dist>` label also fires for every path the distribution
  ships (`scikitplot/_distributions.py`). Satellites (user guide, gallery,
  maintenance plane, fragments) are added only when they exist.
- **Title labels** come from one registry,
  `[tool.scikitplot.maintenance.labeler.title_prefixes]` and `title_keywords`.
  A prefix needs an explicit terminator (`BUG: x`, `[Bug]: x`, `[BUG] x`,
  `MAINT(ci): x`, `BUG, TST: x`), case-insensitive; `Fix typo`, `Bug in reader`
  and `DOCKER image` get nothing. Keywords match whole words.
- **Templates** `tools/maint_tools/templates/*.yml.in` hold the file headers;
  `@GENERATED_RULES@` is replaced by the rules, so a deleted generated file is
  recreated exactly by `sync --apply`.

`check` fails on: a stale generated file; a glob outside the supported subset
(`[A-Za-z0-9._-]`, `*`, `?`, whole `**` segments, one leading `!`, no
trailing `/**`); an unknown key (the labeler only logs it); a negated glob in
`any-glob-*` (true for every other file, so the label fires on almost every
pull request); a curated label that is also a module label; a label longer
than GitHub's 50 characters (use `label_aliases`); a label named by an issue
template, a workflow `contains(...labels.*.name, '...')` or the gilesbot
changelog settings that no rule defines (`manual_labels` lists the ones set
by hand). Curated globs that match no file are warnings (errors with
`--strict`).

## Security review of a change

`security_review.py` prints the S1 to S8 table of
`.claude/contributor-profile.md` (section 1a) for a diff: each hit as
`file:line [kind]`, `none` when a check finds nothing. The workflow "CI
Security Review" runs it on every pull request and writes the table to the
job summary.

```bash
# Against the merge base of main (what a pull request would show).
python tools/maint_tools/security_review.py --base origin/main
# Any diff on standard input.
git diff -U0 origin/main...HEAD | python tools/maint_tools/security_review.py -
```

A hit is a place to look, not a verdict: hits in documentation are labelled
`doc` and do not ask for approval. Exit status 1 only when S1 finds a
credential pattern (a private key or a token format); the matched value is
never printed. Session links and per-user noreply addresses are reported,
not failed. Standard library only; the same diff always gives the same
table.

## Prune old workflow runs

`prune_workflow_runs.py` deletes old GitHub Actions runs (and their logs) in
bulk; the manual workflow "CI Prune Workflow Runs" runs it. A dry run unless
`--apply` is given (in the workflow: untick `dry_run`).

```bash
# List what would go: everything but the newest 25 runs (the first page).
GH_TOKEN=... python tools/maint_tools/prune_workflow_runs.py --repo OWNER/NAME
# Delete runs older than one day, keeping the newest 25.
GH_TOKEN=... python tools/maint_tools/prune_workflow_runs.py --repo OWNER/NAME \
    --older-than-days 1 --apply
```

Filters (all must hold): `--keep-latest N`, `--older-than-days D`,
`--before YYYY-MM-DD`, `--workflow NAME_OR_FILE`; `--max-delete` (default 500)
bounds one go. Running or queued runs and the current run are never deleted.

Deleting a run deletes its checks from the commit. So that it stays visible
that pull requests were tested, one successful run is kept for each of the 60
newest merged ones (`--keep-checked-prs`). The OpenSSF Scorecard looks at the
last 30 (*CI-Tests*).

## Time and peak memory of a command (`run_measured.py`)

A benchmark of a submodule needs the same two numbers every time: wall time
and peak memory. `run_measured.py` runs a command (no shell), repeats it,
and reports both per run, in mebibytes on every POSIX system:

```bash
python -B tools/maint_tools/run_measured.py --repeat 3 --json /tmp/m.json \
  -- python -B maintenances/corpus/_maintenance/tools/reader_snapshot.py \
     snapshot my_files --out /tmp/s.json
```

The peak is each run's own (`os.wait4`), the largest single process among
the command and the descendants it waited for, not a running maximum over
earlier runs. It does not depend on the caller: the command forks from a
small launcher (`python -I -S`), because a child's peak starts at the size
of the process it forks from (`python -c pass` read 216 MiB from a caller
holding 200 MiB). `--timeout SECONDS` ends the whole process group (status
124, as `timeout(1)`; no peak). The exit status is the first failing run's.
Windows reports no peak (`null`). Tests: `tests/test_run_measured.py`, run
in CI with the other helper tests (`pr_check_maint_tools.yml`).

## Vendored copies before an upgrade (`vendor_check.py`)

`tools/Makefile` vendors external projects with `vendor_repo.sh`, and
`verify_vendor.py` checks a lock against its tree. Before changing a
target's ref, three questions need an answer with evidence:

```bash
# What has upstream released since each pin? (newest stable tag, default head)
python -B tools/maint_tools/vendor_check.py upstream
# Does `make TARGET` at the current ref give back HEAD's tree? Anything left
# after line endings, whitespace, lock and README is a hand edit the
# upgrade would drop (exit 1).
python -B tools/maint_tools/vendor_check.py repro numcpp
# Does the copy parse on the declared floor, and import on a given Python?
python -B tools/maint_tools/vendor_check.py floor scikitplot/externals/array_api_extra \
  --feature 3.8 --python /path/to/python3.10 --path /tmp/standin --import scikitplot.externals.array_api_extra
```

`floor` also lists module-level imports of names newer than the floor
(`typing.Self`, `numpy.typing.NDArray`, ...; the table is `FLOOR_TYPING_NAMES`
in `fix_submodule_import_v2.py`): the parse check accepts them, but they fail
at import. `fix_submodule_import_v2.py --guard-typing` moves the
annotation-only ones under `TYPE_CHECKING`; anything else needs a patch.

A folder that keeps its own `README.md` (`meson_cpu/`) vendors with
`--readme-name VENDOR.md`: the lock records `"readme": "VENDOR.md"`, and
`--update-hash`, `verify_vendor.py` and `repro` use that name.

When the upstream import name is not the folder name without leading
underscores (`_sphinxcontrib_youtube` is `sphinxcontrib.youtube`), vendor with
`--import-name NAME`: the lock records `"import_name"`, and `selfimports`
looks for that name. The provenance README names paths relative to the
checkout, and an upstream `LICENCE` (British spelling) is copied like a
`LICENSE`.

After `make TARGET`, run the whitespace hooks on the new files and
`vendor_repo.sh --target-dir DIR --update-hash`, so the lock matches the
committed tree and `verify_vendor.py` passes. Tests (no network, no build):
`python -m pytest -q -c /dev/null tools/maint_tools/tests/test_vendor_check.py`.

## One submodule without the full build (`submodule_check.py`)

`scikitplot` has compiled extensions, so an interpreter without them built
cannot import the library. A submodule that imports nothing else from it
runs its suite under an empty parent package (a stand-in), and a mutation
spec proves its tests guard what a change claims:

```bash
# Suite of one submodule on another interpreter (exit status is pytest's).
python -B tools/maint_tools/submodule_check.py standin rank_bm25 /tmp/standin \
  --run /path/to/python3.8 -- -q

# Every edit in the spec must make the suite fail (exit 1 if one survives).
python -B tools/maint_tools/submodule_check.py mutate tools/maint_tools/mutations/rank_bm25.json
```

`standin` rebuilds the destination on every run and deletes only a directory
it created (marker `.scikitplot-standin`). What the submodule imports from the
rest of `scikitplot` when it is imported (its tests included) is read from its
source with `ast`: a name not given with `--with` is refused, naming the
flags to add, and `--with-auto` adds every such name, following their own
needs. `--with` takes packages or single modules (`--with _distributions`),
and `--warnings-as-errors` writes a `pytest.ini` that turns every warning into
an error. A failed run prints pytest's last 40 lines, stderr included.
cleanprompt's `maintenances/cleanprompt/_maintenance/tools/standin.py` is a
thin wrapper over this builder.

A stand-in holds what a submodule needs to be imported, nothing more: imports
inside functions (optional, lazy siblings) and third-party optional
dependencies are not provided, so a suite that exercises them needs the full
build. rank_bm25, lean and cleanprompt run in full; mcp's suite does not
(it uses corpus lazily and the MCP SDK). `mutate` runs the unmutated suite
first and concludes nothing if it fails; each mutation's `old` text must
occur exactly once in its file. Committed specs: `mutations/`; a test checks
that each still matches the source. Tests: `tests/test_submodule_check.py`.

## Refresh a maintenance area's records (`area_evidence.py`)

Any runtime change makes an area's `TRACKER.json` and `EVIDENCE.json` stale,
and its `check_trackers.py` then fails. After the change has been reviewed
and verified, one command refreshes them:

```bash
python -B tools/maint_tools/area_evidence.py refresh random \
  --gate module_tests GREEN maintenances/random/_maintenance/evidence/module-tests.log \
         "170 passed on CPython 3.12 and on 3.13t with the GIL disabled"
```

It runs `check_trackers.py --update`, writes the new fingerprint, sets each
named gate (status, log, SHA-256), and captures the maintenance log again by
running the `$ COMMAND` lines it records (or `--command`, for a log that
records none; `python -B -m pytest PATH...` is accepted when every path is
in the area and option values are joined, for contract tests with no
`__main__` runner). The capture runs while the records are consistent and goes
through a temporary file, so the log does not show the failure of its own
hash check. A command in that log that exits non-zero sets its gate RED
and the refresh fails, since some checkers do not run the contract tests
themselves. Otherwise the area's checker gives the verdict: exit 0 for PASS, 1 otherwise,
2 for a refused request (nothing written). A log that was not named, and
changed after it was recorded, is not re-hashed, so that drift stays a
failure. An area that already passes is left untouched.

An area that keeps `lanes` in place of `gates` (`cleanprompt`, `datasets`,
`levenshtein`, `logging`) records its fingerprint itself: the tool runs its
`check_trackers.py --update`, adds the date and checks again. Its lanes are
edited by hand, so `--gate` and `--command` are refused there. An update that
is refused, or that is not enough, leaves every file as it was.

A change that was reviewed in several areas, such as a rule renamed in many
comments, needs one command:

```bash
python -B tools/maint_tools/area_evidence.py refresh --stale
```

It refreshes each area whose checker does not pass. An area that is refused, or
still fails, is named with its reason and does not stop the others (exit 1).

`check` runs the checkers of all areas side by side, one for each processor and
at most 8 (`--jobs N`). Tests: `tests/test_area_evidence.py`.

## Sweeps of the whole package (`sweep_static.py`, `sweep_runtime.py`)

A review of one submodule finds what its reviewer looks for; a sweep finds
one class of problem in every first-party submodule at once, and repeats
exactly. Both write a text summary and, with `--json OUT`, a sorted JSON
file to compare two runs.

```bash
# Patterns in the source (vendored code and tests left out), no import:
python -B tools/maint_tools/sweep_static.py                       # per category: new, acknowledged, areas
python -B tools/maint_tools/sweep_static.py --categories          # what each category means
python -B tools/maint_tools/sweep_static.py --list floor-isinstance-union
python -B tools/maint_tools/sweep_static.py --floor 3.9 --fail-on floor-isinstance-union

# What importing each public submodule does, each in a fresh interpreter:
python -B tools/maint_tools/sweep_runtime.py --python VENV/bin/python --api --json /tmp/r.json
```

The encoding checks report a call only when its encoding is provably
missing: `encoding=` or the encoding's position fills it, and a `**mapping`
splat (`**UTF8`) may, so neither is reported; binary modes are never
reported, whether the mode is the built-in `open`'s second argument or
`Path.open`'s first (corrected in PR 973, which removed 36 false findings of 46).

`sweep_static.py` counts a finding as acknowledged when its line carries
`# noqa` with the matching ruff code, so a decision already taken is not
reported as new; `--fail-on CATEGORY` exits 1 on an unacknowledged one.

The `import-*` categories (absolute self-imports, a relative import retried
absolute when an exception is raised, `sys.path` edits, modules loaded from
file paths, `import_module("scikitplot....")`) run on test files too, and
only in the areas `import_resolution_policy.json` enforces. There a site is
acknowledged only when the policy lists its file and category with the
exact count, a kind (`ratchet`, `entry-point`, `isolation`) and why; `# noqa`
does not count. Counts only fall:

```bash
python -B tools/maint_tools/sweep_static.py --import-areas all          # report every area
python -B tools/maint_tools/sweep_static.py --write-import-policy        # lower counts after a fix
python -B tools/maint_tools/sweep_static.py --write-import-policy --allow-new   # enforce a new area
```

To enforce another area, add its folder to `enforced`, run the last
command, and fix sites down from there.
`sweep_runtime.py` reports import errors (a dependency a base install
lacks), import time, warnings and log records at import, heavy libraries
pulled in, undocumented public callables, names in `__all__` whose access
raises something other than `AttributeError`, the `api` listing status
(`--api`) and naming clusters: one idea spelled several ways across the
public API (`seed` and `random_state`). It never imports the package
itself; `--pythonpath DIR` puts a tree before the installed one. Tests:
`tests/test_sweep_static.py`, `tests/test_sweep_runtime.py`. Keep such
helpers here, with tests, rather than in a scratch folder (Rule 173).

## Pinned environment policy (`env_policy.py`)

`docker/environments.json` is the only list of Python versions that have
pinned uv and Pipenv environments: `all` (3.8 to 3.15), `main` (the ones
committed under `docker/env_uv/` and `docker/env_pipenv/`), `default` (the
root copy), `runners` (the runner image per version), `env_markers`
(requirements left out of some environments) and `pipenv_uv_floors`. Both lock workflows build their matrix with it.

```bash
python -B tools/maint_tools/env_policy.py check              # policy vs dropdowns vs stores
python -B tools/maint_tools/env_policy.py versions --scope all
python -B tools/maint_tools/env_policy.py matrix --input full --json
```

`check` exits 1 on drift and lists versions in `main` whose files are not
generated yet as pending. To move a version out of this repository, remove
it from `main` and its store folders in the same change. Tests:
`tests/test_env_policy.py` (the last class checks the repository itself).

## Ledger notes from a probed catalog (`ledger_notes.py`)

When a sweep, a benchmark or a capability review yields many findings, write
them as one JSON catalog in `catalogs/` instead of drafting Markdown by hand.
Each entry carries the `upcoming_changes/TEMPLATE.md` fields and the probes
that would fail if its claim were wrong ("no reader for `.dcm`", "no public
name matching `rerank`", "this pattern appears nowhere in the public code").

```bash
python -B tools/maint_tools/ledger_notes.py example > tools/maint_tools/catalogs/YYYY-MM-topic.json
python -B tools/maint_tools/ledger_notes.py snapshot CATALOG --python VENV/bin/python --out /tmp/snap
python -B tools/maint_tools/ledger_notes.py render CATALOG --snapshot /tmp/snap            # plan
python -B tools/maint_tools/ledger_notes.py render CATALOG --snapshot /tmp/snap --apply    # write
python -B tools/maint_tools/ledger_notes.py check CATALOG --snapshot /tmp/snap             # later: stale or closed notes
```

`check` also fails for a catalog note that is no longer on disk: a pull
request that closes a note by deleting its file removes the catalog entry
too, or the next `render --apply` writes the closed note again. `check` needs
a snapshot, so the same test without one runs with the records checks
(`check_records.py`, check `catalogs`) in pre-push and CI.

`render` writes nothing while a probe fails, creates missing notes, leaves
identical ones alone and reports hand-edited ones (`--force` overwrites), so
a rerun changes nothing. An existing note keeps its `discovered_during`
line (the commit and date the gap was found on): `--ref` and `--date` fill
only new notes, so a later render of an unchanged catalog reports the notes
unchanged rather than differing. `check` exits 1 when a probe no longer holds: the
gap was closed or the code moved, and the note needs closing or updating.
`snapshot` asks an installed interpreter (run from an empty directory, so the
source tree is not imported) for the reader registry and the `api` listings
the catalog's probes name. `catalogs/2026-11-sweeps-and-capability-review.json`
is the catalog behind the 117 notes of PR 959 and a worked example of every
probe kind. Name no private file, person or outside source in a catalog.
Tests: `tests/test_ledger_notes.py`.

## Docstring examples, as a ratchet (`doctest_ratchet.py`)

The examples in docstrings are documentation that can be executed, and
pytest does not collect module doctests here (`--doctest-rst` only), so they
drift. This helper runs every first-party module's examples and compares the
result with `doctest_baseline.json`, which lists the modules that do not pass
yet and how many examples fail in each.

```bash
python -B tools/maint_tools/doctest_ratchet.py check --python VENV/bin/python                         # all submodules
python -B tools/maint_tools/doctest_ratchet.py check --python VENV/bin/python --changed-from origin/main
python -B tools/maint_tools/doctest_ratchet.py scan  --python VENV/bin/python --submodule scikitplot.corpus
python -B tools/maint_tools/doctest_ratchet.py write --python VENV/bin/python                         # after fixing examples
```

- **What fails:** a module with more failing examples than the baseline
  allows. A module not in the baseline allows none, so a new module is
  checked from its first commit.
- **What doesn't:** an improvement. It's reported, and fails only with
  `--strict`; run `write` to lower the baseline, which never raises a count.
  A module that can't be imported where the check runs (an optional
  dependency) is reported and left alone. A baseline count of `null` means
  not measured yet; `write` measures it where the module imports.
- **How it runs:** each top-level submodule in its own child interpreter,
  each module in a fresh temporary folder (an example writes the files it
  reads), offline (an example that needs the network carries
  `# doctest: +SKIP` with the reason), `ELLIPSIS | NORMALIZE_WHITESPACE`.
  Vendored code is left out: any folder with a `vendor.lock.json`, and the
  baseline's `exclude` (`scikitplot.externals`, `scikitplot.cexternals`).
- **Where it runs:** CI's test job, once per run, after the tests. Pull
  requests check the submodules they change, or every submodule when they
  change the helper or the baseline; pushes to main and the weekly run check
  all of them, since dependency upgrades break examples too.

The baseline is measured where it is enforced: optional dependencies and
versions change some counts (a module that cannot be imported locally may run,
and fail, in CI). The test job therefore uploads an artifact, `doctest-ratchet-<shard>`,
holding this run's `results.json` and `doctest_baseline.json` lowered to it.
To fix a submodule's examples: `scan --submodule NAME` to see them, fix them,
push, then commit the artifact's `doctest_baseline.json`, or run
`write --results results.json`, which reads the saved scan instead of scanning.
`init --results results.json` writes a first baseline from a saved scan.
CI is the environment that enforces the baseline: with fewer optional
dependencies a local `check` can report a module as worse because an example
needs a library that is missing; such an example should skip cleanly without
it (`# doctest: +SKIP`, or a guarded import), which is part of fixing that
submodule. Tests:
`tests/test_doctest_ratchet.py` (no build needed; it runs a small fake package
through real child interpreters).

## A backup of what readers answer (`feedback_backup.py`)

Copies the approved answers of the AI Assistant, of page feedback and of AI Learn from the place of each site to
`<owner>/<site>-feedback-backup`, on GitHub, Hugging Face, GitLab, Bitbucket or Codeberg. The workflow *Backup Reader
feedback* runs it; the sites and stores are in `.github/ci/feedback_backup.json`.

```bash
python tools/maint_tools/feedback_backup.py list
python tools/maint_tools/feedback_backup.py run --to github --dry-run     # needs BACKUP_GITHUB_KEY
```

## The documentation sites, used like a reader (`docs_stack_ui.py`)

Performs what readers do, in a real browser, on small local copies of the three sites with the real
AI proxy, a fake AI provider and a fake GitHub. One record in `docs_stack_ui_data/cases/` is both a
case and its description in `maintenances/_externals/_sphinx_ext/_notes/ui_cases/`; the guide is
`UI_TESTING.md` beside it.

```bash
python tools/maint_tools/docs_stack_ui.py check                     # records and guide
python tools/maint_tools/docs_stack_ui.py build /tmp/sites --template ../sphinx-ai-learn-template
python tools/maint_tools/docs_stack_ui.py run --html /tmp/sites --case feedback --show
python tools/maint_tools/docs_stack_ui.py run --html /tmp/sites --gaps    # controls no case uses
python tools/maint_tools/docs_stack_ui.py run --html /tmp/sites --part 2/6 --json > 2.json   # a sixth
python tools/maint_tools/docs_stack_ui.py report 1.json 2.json --gaps     # the parts together
```
