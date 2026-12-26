---
title: "Engineering Rule 170 names an option that build_skills_repo.py does not have any more"
status: open
kind: "docs-contract"
area: "tools/maint_tools"
decision: ""
discovered_during: "checks of the prompts for notes (pull request 1482)"
release_note: "not-required"
towncrier_section: "unknown"
towncrier_type: "other"
towncrier_fragment: ""
---

# Engineering Rule 170 names an option that build_skills_repo.py does not have any more

## Summary

Rule 170 (code in a published skill runs as written) says how it is verified:
`build_skills_repo.py build --out DIR --unversioned`. The program has no such
option any more. Who repeats the check gets an error.

## Why it matters

The command is the proof of the rule. A person or a chat that wants to repeat
it cannot, and the text is published in `scikit-plots/skills`, too.

## Current evidence

    $ python -B tools/maint_tools/build_skills_repo.py build --out DIR --unversioned
    build_skills_repo.py: error: one of the arguments --version --dev is required

Exit code 2. With `--dev` in place of `--unversioned` the same command works.

    git grep -n -e "--unversioned"

shows the text in `rules/delivery.md` (one source and two copies). The other
places are records of what was run on a day, and stay as they are.

## Root cause / current understanding

Verified: the program has no such option now. It had one before: records of
November 2026 show it running (`directory-review-credential-hold.md`). Not
looked up: which change took it away. No check reads the commands in the rules.

## Expected behavior

The command in the rule runs as it is written.

## Affected paths and ownership

- `plugins/_shared/skills/scikitplot-engineering-rules/rules/delivery.md`, the
  source. `check_records.py --write-index` copies it into both plugins.

## Constraints and non-goals

The rule is published: a change on `main` makes a new version of
`scikit-plots/skills`. Read `directory-review-credential-hold.md` and
`maintenances/_plugins/MAINTAINING.md`, section 9, first.

## Edge cases to cover

Do other rules name an option that its program does not know? The function
`unknown_options` of `pr_prompt.py` finds them in a text.

## Proposed direction

Write `--dev`, run the command, make the copies again.

## Verification / acceptance criteria

`git grep -n -e "--unversioned"` finds nothing in `plugins/`, and the command of
the rule ends with exit code 0.

## Documentation impact

`none`

## Release-note promotion

None is needed.
