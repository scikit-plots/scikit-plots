---
title: "_sphinx_ai_assistant: downloaded patches name only git am and often cannot be applied"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-answer"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: downloaded patches name only git am and often cannot be applied

## Summary

**Download patch** gives a mailbox for `git am`. Readers who use `git diff` and `git apply` are not told that it works for them and get mail headers they do not need. Two common patches cannot be applied with either command.

## Why it matters

Stops readers: the file they want to change is on their computer, and the patch for it is refused.

## Current evidence

Main commit `a26564c0`, local build with the test proxy, Chrome, main and learn, computer and phone unless a line says otherwise. Each was seen at least twice.

Downloaded in the browser, applied with git 2.x in an empty repository and in one that has the file.

| Patch | `git am` | `git apply` |
|---|---|---|
| two new files | ok | ok |
| version 1 to 2, file is there | ok | ok |
| **patch series after a second version**, reader never applied the first | refused at `src/app.py` | refused, "No such file" |
| **file attached by the reader, then changed by the model** | refused: says `new file mode`, but the file exists | refused |

The second case adds "The previous revision was not retained", although the reader had just attached it. The menu says "Apply with git am" and nothing else.

## Root cause / current understanding

`_gitPatchText` always writes the mailbox around the diff. It compares with `entry.base`, the version before the last one: a series therefore leaves out what earlier versions added. `_registerGeneratedArtifact` does not take an attached file of the same name as the base.

## Expected behavior

Two downloads with the same change: a **diff** (`git apply`, `patch -p1`, editors) first, and a **commit** (`git am`). Both start from what the reader has: the attached file if there was one, otherwise nothing.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_gitPatchText`, `_generatedArtifactDownloadPatch`, `_generatedArtifactDownloadPatchSeries`, `_fileOverflowItems`, `_registerGeneratedArtifact`

## Constraints and non-goals

Nothing is applied for the reader and no name is invented for the author. [`git apply`](https://git-scm.com/docs/git-apply) changes files without a commit; [`git am`](https://git-scm.com/docs/git-am) makes commits. Say so in the menu.

## Edge cases to cover

- a file without a last line break
- names with spaces, quotes or other scripts
- a first version that is no longer kept
- a file with Windows line ends
- an empty change

## Proposed direction

One diff writer; the mailbox is a wrapper around it. Remember the first version of each file next to the previous one.

## Verification / acceptance criteria

`test_git_patch_export.mjs` applies both formats with real git in the four situations above. The tool `docs_stack_ui.py` has no git, so it only checks that both downloads exist: `answer.patch-formats`.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
