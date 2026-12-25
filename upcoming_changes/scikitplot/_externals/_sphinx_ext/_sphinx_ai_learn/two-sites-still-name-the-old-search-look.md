---
title: "_sphinx_ai_learn: the template and Learn still name a heading and a setting that no page shows"
status: open
kind: "maintenance"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "one box for the lists of AI Learn (2026-12-24)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "api"
towncrier_fragment: ""
---

# _sphinx_ai_learn: the template and Learn still name a heading and a setting that no page shows

## Summary

A list of records has a box with a name of its own since the lists are asked like a record. Two things that made the old
look are left in the two sites.

## Why it matters

Somebody who changes them sees nothing change, and looks for the fault.

## Current evidence

- `explorer_header` in the `index.json` of topics, open problems, sources, videos, audios, documents and whiteboards of
  `sphinx-ai-learn-template` (`docs/learn-ai/`) and `learn` (`docs/source/learn-ai/`).
- `explorer_search_variant` in `site.toml`, `site.toml.copier`, `docs/_ext/learn_site.py`, `docs/conf.py` and
  `tests/test_site_config.py` of the template; `ai_learn_explorer_search_variant` in `docs/source/conf.py` of Learn. Sphinx
  passes over a name in `conf.py` that no extension knows.

## Root cause / current understanding

Verified: `_materialize.py` accepts the heading on a list and leaves it out, because the sites get the extensions before
they can change their content. An error there would have stopped both builds.

## Expected behavior

Neither site names them, and `explorer_header` on a list fails validation like on every other page that does not show it.

## Affected paths and ownership

The files above in the two sites, then the set of views below `explorer_header` in `_materialize.py`.

## Constraints and non-goals

The heading of the pages of all prompts and all skills stays.

## Edge cases to cover

A site that was made from the template before: its build says which file and which field.

## Proposed direction

One pull request in each site after it has the new extensions, then one here that takes the two views out of the set.

The same pull request can take what else only the site can repair, seen on 2026-12-25:

- Learn, `docs/source/youtube/index.rst`, line 125: the title "eep Learning Design Patterns" lost its first letter.
- Learn, `docs/source/conf.py`: `language = None` gives a warning in every build. It is `"en"`.
- Template, `docs/guide/authoring.rst`: it does not say which marks a text can have. The table is in
  `_sphinx_ai_learn/README.md`.

## Verification / acceptance criteria

Both sites build. A test with `explorer_header` on a list expects the error.

## Release-note promotion

None for the sites; an `api` fragment for the error.
