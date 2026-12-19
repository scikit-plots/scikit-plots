---
title: "_sphinx_ext: relative-path checks use Path.is_absolute, which misses Windows roots and drives"
status: open
kind: "security"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "Windows Verify failure of tests/_paths.proxy_guide on main 35659f36 (2026-12-19)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ext: relative-path checks use Path.is_absolute, which misses Windows roots and drives

## Summary

Several checks decide that an untrusted path stays inside a folder with `Path(x).is_absolute() or ".." in parts`. On Windows `"/x"`, `"\\x"` and `"C:x"` are not absolute, yet `folder / "/x"` leaves the folder (to the drive root, or to another drive's current directory). The test helper `tests/_paths.proxy_guide` had this gap and was fixed with a check that refuses a drive or root under either path flavour; the runtime checks have not been reviewed yet.

## Why it matters

The AI Learn materializer and publication CLI run on contributors' machines and in Windows CI; a crafted relative path in a manifest or an archive could name a file outside the folder it is meant to stay in.

## Current evidence

- `git grep -n "is_absolute()" -- scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn` lists, outside tests: `_sphinx_ai_learn/_materialize.py` (276, 974, 2148), `_sphinx_ai_learn/_publication_cli.py:80`, `security/promote_release.py` (185, 265, 281), `security/verify_release_evidence.py:228`, `_page_feedback/_service/_config.py` (330, 703).
- Checked by hand: `PureWindowsPath("/etc").is_absolute()` is `False`, `PureWindowsPath("/etc").anchor` is `"\\"`.

## Root cause / current understanding

`is_absolute` answers "does this path need no base?", not "does joining it keep it inside the base?".

## Expected behavior

One shared check (refuse a drive or root under either flavour, refuse `..`, then confirm the joined path stays inside the base) used by every site that joins an untrusted relative path.

## Affected paths and ownership

- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/`
- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/`

## Constraints and non-goals

`_page_feedback` is a byte mirror of `_sphinx_feedback`: change the source and resync. Sites that require an absolute path (configuration) are not this.

## Edge cases to cover

- `"/x"`, `"\\x"`, `"C:x"`, `"C:\\x"`, `"//server/share/x"`, `"a/../../x"`, `"a\\..\\..\\x"`
- A POSIX file name that contains a backslash

## Proposed direction

Read each site, decide whether its input is untrusted and joined to a base, and replace the check with the shared one; test each with the cases above on every platform (the cases need no Windows host: `PureWindowsPath` decides them).

## Verification / acceptance criteria

- Each site refuses the edge cases on Linux and Windows CI
- A mutation spec kills the "POSIX flavour only" mutant at each site

## Documentation impact

none

## Release-note promotion

Required: `unknown` / `fix`, one bullet, when the change lands.
