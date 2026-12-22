---
title: "_sphinx_feedback, _sphinx_ai_learn: a secret in a comment or a draft becomes public"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_feedback"
discovered_during: "review of the protection rules (#1285)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_feedback"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_feedback, _sphinx_ai_learn: a secret in a comment or a draft becomes public

## Summary

Priority 1. Feedback comments and AI Learn drafts are published as pull requests in public
repositories. Nothing checks them for credentials. A reader who pastes a configuration with a
token into a comment publishes that token, and a pull request cannot be made private again.

## Current evidence

- `parse_feedback_request` accepts a comment holding a `ghp_` token (run on 2026-12-22).
- `_utils/_learn_publication.py` and `_sphinx_ai_learn/_publication_cli.py` contain no check
  (read).
- The assistant's own check runs only before a chat request and before *Share*.

## Expected behavior

- The server refuses the request with 422 and names the kind, never the value: "The comment
  looks like it holds a GitHub token. Remove it and send again." The text stays in the form.
- One rule list for Python: the one of `_stub_model.py`, moved to a small module that the
  feedback package can use without the assistant; `tests/_integration/test_protection_rules.py`
  covers every copy.
- The publication workflow checks again (`learn_content.py apply`), because a request can be
  sent without a browser.
- The browser checks first, so that nothing leaves it.

## Edge cases to cover

A page about credentials (prose stays allowed), a token split over two fields, a credit name, a
draft title, a URL with a token in its query, text already in a stored draft.

## Constraints and non-goals

Only structured formats are refused. "Looks like a password" cannot be decided by a pattern and
stays a warning in the browser. A credential that was published must be revoked; the message says
so when it is found after sending.

## Verification / acceptance criteria

Every sample of `test_protection_rules.py` is refused by both routes and by `apply`; every
innocent text is accepted.

## Release-note promotion

A fix fragment.
