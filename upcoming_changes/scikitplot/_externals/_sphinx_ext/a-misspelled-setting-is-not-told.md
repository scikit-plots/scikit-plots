---
title: "_sphinx_ext: there is no list of all settings"
status: open
kind: "docs-contract"
area: "scikitplot/_externals/_sphinx_ext"
discovered_during: "review of the docs stack (December 2026)"
release_note: "required"
towncrier_section: "documentation"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ext: there is no list of all settings

## Summary

The build tells a misspelled or removed setting since #1531. Nobody can read which settings there are: the user guide has
no list of them.

## Why it matters

Whoever sets up a site has to look into the code to find a name, or writes one from memory.

## Current evidence

The Assistant has 129 settings. The user guide and its README name 38 of them (2026-12-25).

## Root cause / current understanding

Verified: the tables in the user guide are written by hand, and nothing compares them with what the extensions register.

## Expected behavior

The user guide has one list of all settings of our extensions, written from the registry, so that it cannot fall behind.

## Affected paths and ownership

- `docs/source/user_guide/_externals/_sphinx_ext/`
- `SETTING_PREFIXES` in `scikitplot/_externals/_sphinx_ext/_extension_setup.py` says how the settings of each extension
  begin.

## Constraints and non-goals

The list is made while the documentation is built, or a check fails when it is old. No list by hand.

## Edge cases to cover

- a setting with a long default, such as the list of providers
- old settings that are registered only to say that nobody reads them any more
- an extension whose optional packages are missing where the documentation is built

## Proposed direction

A small directive of the documentation that reads the settings of the running build. What a setting does stands in
comments beside its registration today. Sphinx 7.4 and newer take a `description` there, older ones do not.

## Verification / acceptance criteria

A setting that is added to an extension stands in the list without another change.

## Release-note promotion

One fragment, type `enhancement`.
