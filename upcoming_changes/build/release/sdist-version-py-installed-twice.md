---
title: "A build from the sdist installs scikitplot/version.py twice"
status: blocked
kind: "packaging"
area: "build/release"
discovered_during: "check_install_overlap.py on an unpacked sdist (PR 1172)"
release_note: "required"
towncrier_section: "build-packaging"
towncrier_type: "fix"
towncrier_fragment: ""
---

# A build from the sdist installs scikitplot/version.py twice

## Summary

In a git checkout, `version.py` does not exist and `scikitplot/meson.build`
generates it with a `custom_target`. In an sdist, `version.py` is shipped, and
the `else:` branch of that `if not fs.exists('version.py')` installs it with
`py.install_sources(['version.py'], subdir: 'scikitplot')`. The root
`install_subdir('scikitplot', install_dir: py.get_install_dir())` installs the
same file to the same place, so a wheel built from the sdist has two
`scikitplot/version.py` members.

## Why it matters

Same defect class as the 49 `_sphinx_ai_assistant/_static` files fixed in
PR 1172: meson-python writes the member twice ("Duplicate name"), and tools
unpack a zip with duplicate names differently. Every downstream build from the
sdist (conda-forge, distributions, `pip install` without a wheel) is affected.

## Current evidence

```sh
python -m build --sdist -o /tmp/sd .
tar -xzf /tmp/sd/*.tar.gz -C /tmp/sdx
python -B tools/maint_tools/check_install_overlap.py check --repo /tmp/sdx/scikit_plots-*
# overlap scikitplot/meson.build:74 py.install_sources: 1 file(s) already
# installed by install_subdir('scikitplot'), e.g. scikitplot/version.py
```

The same check passes on a checkout (no `version.py` there).

## Root cause / current understanding

Verified: two install rules with one destination in the sdist case. The
`else:` branch was written for a tree that did not install itself whole.

## Expected behavior

A build from the sdist installs `scikitplot/version.py` once, with the sdist's
content; a build from a checkout still generates and installs it once.

## Affected paths and ownership

- `scikitplot/meson.build` (the `py.install_sources(['version.py'], ...)` branch)
- `meson.build` (root `install_subdir('scikitplot')`)
- Owner: `maintenances/cexternals/_annoy` evidence, because
  `scikitplot/meson.build` is an input of its `input_digest`.

## Constraints and non-goals

- Keep the removed rule as commented legacy with the reason (project practice).
- Re-record `cexternals/_annoy`'s evidence in the same pull request
  (`python -B tools/maint_tools/area_evidence.py refresh cexternals/_annoy ...`);
  never type a digest.
- Do not change how the checkout build generates `version.py`.

## Edge cases to cover

- Checkout build: `version.py` generated, installed once.
- sdist build: shipped `version.py` installed once and unchanged.
- `meson dist` of a tree that already has a stale `version.py`.

## Proposed direction

Comment out the `py.install_sources(['version.py'], ...)` branch (the root rule
installs the shipped file), then add an sdist step to CI that runs
`check_install_overlap.py check --repo <unpacked sdist>` next to the existing
"sdist builds with the default CPU options" step.

## Verification / acceptance criteria

- `check_install_overlap.py check --repo <unpacked sdist>` passes.
- A wheel built from the sdist has exactly one `scikitplot/version.py`, and
  `import scikitplot; scikitplot.__version__` matches the sdist version.
- `area_evidence.py check` reports `cexternals/_annoy` PASS.

## Documentation impact

none

## Release-note promotion

Required: `build-packaging/<PR>.fix.rst`.

Blocked on: an annoy evidence refresh in the same pull request (run by a
maintainer; see `MEMORY.md`).
