---
title: "_sphinx_ai_learn: the home page names each list twice and never says what is there"
status: open
kind: "docs-contract"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "UI audit: learn-catalogue"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_learn: the home page names each list twice and never says what is there

## Summary

Each card of the AI Learn home page has the name of a folder as its title and the name of the list as its only content. The heading of the topics promises a ranking that does not exist.

## Why it matters

Confuses a first-time reader: eleven boxes, twenty-two names and no hint where to begin.

## Current evidence

Main commit `add5799f`, Chrome, template and learn, and the two public sites. Each seen twice.

- "open-problems" stands above "Open Problems", "topic-prompts" above "Topic Prompts", and so on, eleven times.
- Learn has a twelfth: "template" above `https://sphinx-ai-learn-template.readthedocs.io/en/latest/index.html`. The bare address also stands in the sidebar of every AI Learn page.
- No card says how many records there are, or what they are good for.
- The topics are headed **Trending Topics**. Below them: "This is a static catalog view, not a live ranking service."
- "Audios", "Create an Audio", "Exploring Audios".

## Root cause / current understanding

`learn-ai/index.json` and `learn-ai/topics/index.json` in `learn` and in the template. The contract `learn.page.v1` gives a card only `title`, `card` and `toctree`; `_render_design_grid` (`_materialize.py`) prints the title and the entries of the toctree, so a name comes twice and a sentence has no place. An external entry has no title of its own.

## Expected behavior

- A card: the name as a link, one sentence about what the reader finds there, the number of records.
- An external entry has a title.
- "Topics" or "All topics" as the heading; "Audio" as the name.

## Proposed direction

Every list already has a name and a sentence in its own `index.json`, and the catalogue knows the number. So the home page writes itself: a search field, the newest topics, then the lists with sentence and number. `design_grid`, 150 lines of columns and paddings in both sites and 200 lines of checks here, is not needed any more. An entry on another site is written as Sphinx writes it, `Name <https://…>`. Then one content pull request for `learn` and one for the template.

## Verification / acceptance criteria

Remove `known` from `catalogue.home-names`.

## Release-note promotion

Required: an enhancement fragment.
