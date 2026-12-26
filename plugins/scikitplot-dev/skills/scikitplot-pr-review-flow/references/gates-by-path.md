# Which checks a change needs, by the paths it touches

For stage 4 of `scikitplot-pr-review-flow`. Find each changed path's kind and
owning area first:

```sh
PR=123
python3 plugins/scikitplot-dev/skills/scikitplot-pr-walkthrough/scripts/pr_paths.py "$PR" --repo scikit-plots/scikit-plots
```

Then run every row whose paths the pull request touches. The authority is
section 5 of `.claude/new-chat-template.md`; this table only says which of
its checks apply. Run from the repository root.

| The pull request touches | Run |
|---|---|
| any file | `python -B maintenances/_repo/_maintenance/tools/check_records.py`; `python -B tools/maint_tools/check_path_lengths.py check` |
| `scikitplot/<area>/` (source) | that area's tests on the newest CPython and on Python 3.8 (`python -m pytest scikitplot/<area>`), with and without optional dependencies; `maintenances/<area>/_maintenance/check_trackers.py` when it exists; `python -B maintenances/<area>/_maintenance/tools/check_contract.py --update` where it exists, after the last change of the code (without `--update` where the tool does not know it); the probes under `maintenances/<area>/_maintenance/evidence/` |
| a test module (`test_*.py`) | `python -B tools/maint_tools/check_test_module_names.py` |
| a public name, signature or docstring of `scikitplot/` | `python tools/maint_tools/generate_usage_skills.py check` (needs the package with its optional dependencies; `sync` when stale) |
| `plugins/scikitplot/` or `plugins/_shared/` (published) | `python tools/maint_tools/build_skills_repo.py build --out DIR --dev`, then compare `DIR` with a clone of `scikit-plots/skills` to list what the merge publishes (Rules 166, 170) |
| `plugins/`, `maintenances/` | `check_records.py --write-index`, then `git checkout -- maintenances/_repo/_maintenance/HISTORY_INDEX.md` (gotcha G1) and confirm a second run changes nothing |
| `upcoming_changes/` (a folder appears or goes) | `python -B tools/maint_tools/generate_pr_labeler.py check`; `sync --apply` when it fails |
| `docs/source/whats_new/upcoming_changes/` (a fragment) | `python -B tools/maint_tools/generate_towncrier_sections.py --repo-root . check`; one bullet, named for the pull request that adds it |
| `libs/` | `python -B -m libs._tools check` |
| `scikitplot/cleanprompt/` | also `maintenances/cleanprompt/_maintenance/tools/generate_coverage_docs.py --check`, `python -m scikitplot.cleanprompt packs --check` (after `packs --compile` when a pack changed), `python -B maintenances/cleanprompt/_maintenance/tools/output_digest.py --check`, and Python 3.8 without the compiled library: `python -B maintenances/cleanprompt/_maintenance/tools/standin.py DEST --run PYTHON38` |
| `.github/` (kind `ci`) | the workflow's own run on the pull request; after merge, `scikitplot-ci-failure-forecast` for the next scheduled run |

## Reading a result

- A check that also fails on the base branch is pre-existing: name it in the
  review, do not count it against the pull request.
- A generated file that differs from what its tool writes is a finding even
  when the tests pass: the source and the output have drifted.
- A gate that cannot run here (no compiled build, a missing optional
  dependency, the directory portal) is reported as not run, with the reason;
  it is not reported as passed.
