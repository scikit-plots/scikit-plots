---
title: "_sphinx_ext: a setting that no extension knows is not told"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext"
discovered_during: "review of the docs stack (December 2026)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ext: a setting that no extension knows is not told

## Summary

A misspelled or removed setting in `conf.py` does nothing, and the build says nothing.

## Why it matters

Whoever sets up a site changes a line, sees no change and looks for the fault in the wrong place. It can be a setting that protects something.

## Current evidence

- A site with `ai_assistant_panl_title = "..."`, Sphinx 9.2: the build is silent (2026-12-25).
- `docs/source/conf.py` here: `ai_assistant_panel_feedback_log`. No code reads it.
- `docs/source/conf.py` in `learn`: `ai_learn_explorer_search_variant`. No code reads it since the lists have one look.
- The Assistant has 129 settings. The user guide and its README name 38 of them, so a wrong name is easy to write.

## Root cause / current understanding

Verified: Sphinx passes over a name in `conf.py` that nobody registered. Our extensions do not look for such names either.

## Expected behavior

The build warns about a name that begins like one of ours and is not registered, and names the nearest one.

## Affected paths and ownership

- the `setup` of the extensions below `_sphinx_ext/` with settings of their own
- the two `conf.py` above
- the user guide: one list of all settings, written from the registry, so that it cannot fall behind

## Constraints and non-goals

A warning, no error: a site can be older or newer than the extensions. Names of other extensions are not our business. `nitpicky` builds and `-W` need a type for `suppress_warnings`.

## Edge cases to cover

- a setting of an extension of ours that is not loaded
- a helper of the author in `conf.py` that begins with the same letters: with an underscore in front it is left alone
- settings given with `-D`

## Proposed direction

One shared function for the event `config-inited`. Sphinx keeps the names of `conf.py` in an attribute that is not public, so read it in one place and test it with the oldest and the newest Sphinx.

## Verification / acceptance criteria

A build with a wrong name warns once and names the right one. The two `conf.py` above build without this warning after their line is gone.

## Release-note promotion

One fragment, type `enhancement`.
