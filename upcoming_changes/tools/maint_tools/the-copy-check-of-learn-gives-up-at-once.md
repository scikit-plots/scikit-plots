---
title: "learn: the check of the copied extensions gives up at once when GitHub is busy"
status: open
kind: "reliability"
area: "tools/maint_tools"
discovered_during: "checks of scikit-plots/learn (2026-12-25)"
release_note: "not-required"
towncrier_section: "unknown"
towncrier_type: "other"
towncrier_fragment: ""
---

# learn: the check of the copied extensions gives up at once when GitHub is busy

## Summary

`vendor-check` in `scikit-plots/learn` fetches two scripts of this repository from `raw.githubusercontent.com`, once. When GitHub answers "503" at that moment, the check is red, although the copy is fine.

## Why it matters

A red check that says nothing about the change costs a look and a second run, and teaches people not to look.

## Current evidence

Run 51705938481 of `scikit-plots/learn` failed twice on 2026-12-25 with `curl: (22) The requested URL returned error: 503`, before anything was compared.

## Root cause / current understanding

`.github/workflows/vendor-check.yml` there: `curl -fsSL "${base}/${name}"`, without a second try.

## Expected behavior

A short failure of the network is tried again. A file that does not exist (404) still ends the check at once.

## Affected paths and ownership

- `.github/workflows/vendor-check.yml` in `scikit-plots/learn`; the scripts it fetches, `vendor_repo.sh` and `vendor_check.py`, are here in `tools/maint_tools/`

## Constraints and non-goals

The check stays, and stays strict: it compares the same files with the same hash.

## Edge cases to cover

- 503, 429, a connection that breaks off
- 404 for a wrong commit
- GitHub is away for an hour: the check fails and says why

## Proposed direction

`curl -fsSL --retry 5 --retry-delay 5 --retry-connrefused`. It tries again for 408, 429 and 5xx, and not for 404. `--retry-all-errors` would also repeat a 404. Tried on 2026-12-25 with curl 8.5 and a small local server: "503" twice and then the file is green after 4 s, 404 ends at once.

## Verification / acceptance criteria

A run with a wrong commit in `vendor.lock.json` fails within seconds and names the address. The next "503" of GitHub does not make the check red.

## Documentation impact

none

## Release-note promotion

None: it is a check of another repository.
