---
title: "_sphinx_ai_assistant: private data that looks like ordinary text raises no question"
status: open
kind: "security"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "review of the check before sending and of #1466 (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: private data that looks like ordinary text raises no question

## Summary

The check before sending finds what has a form: a name and a sign before the value, or a number with check digits. Private data without one goes out without a question.

## Why it matters

A reader who has seen the question once relies on it.

## Current evidence

`_privacyPreflightScan` in `_static/ai-assistant.js`, tried on 2026-12-25. `VALUE` is a password with letters, digits and a mark.

- `mysql -u root -pVALUE`
- `jane / VALUE`, `credentials: jane:VALUE`, `auth=("jane", "VALUE")`
- a line of `.pgpass`: `localhost:5432:db:jane:VALUE`
- `https://maps.example.org/api?key=VALUE`: the name is only `key`
- `DB_PASSWORD=VALUE` when the value has no quotes and begins with a mark such as `=`, `|` or a bracket: 1.9 % of 10,000 made-up passwords with the usual marks
- `Tel. 0555 123 45 67`: no `+`
- national numbers, such as `TC Kimlik No: 10000000146` or `SSN: 078-05-1120`, and a PIN

## Root cause / current understanding

Verified: no rule has these forms. Most of them cannot be told from ordinary text by their form alone. The national numbers can: many have check digits, like a card number and an IBAN.

## Expected behavior

What can be told from ordinary text without a guess raises the question. For the rest the privacy page of the panel says that the check does not find everything, as it does today.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_SECRET_VALUES`, `_PRIVACY_PERSONAL_PATTERNS`
- `tests/_static/ai_assistant/test_privacy_preflight.mjs`: the lists `written` and `harmless`

## Constraints and non-goals

A question about nothing is a fault too: readers then press **Send unchanged** without reading. A new rule is measured on real documentation and code first. No list of names or words that has to be kept up to date, and no model.

## Edge cases to cover

- `-p8080:80` and `-pthread` in a command
- a table with telephone extensions, order numbers or dates without separators
- a long text without blanks: each rule stays below 0.2 s for 100,000 letters

## Proposed direction

First the national numbers with check digits, one rule for each, with the word before the number where eleven digits alone are too common. Then the password that follows a name and a colon behind the word `credentials`.

## Verification / acceptance criteria

Each example above that gets a rule moves into `written`, with a look-alike in `harmless`, and a mutation in `sphinx_ai_assistant_what_people_write.json`.

## Release-note promotion

One fragment, type `enhancement`.
