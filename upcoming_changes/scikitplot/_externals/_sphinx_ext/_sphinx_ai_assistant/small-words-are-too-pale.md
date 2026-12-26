---
title: "_sphinx_ai_assistant: Small words are too pale to read"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-answer; the repair of the first eleven texts (#1488)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: Small words are too pale to read

## Summary

Sixteen small words of the panel stand out too little from their ground, half of them in **Endpoint Configuration**. The eleven texts that this note was about first can be read since #1488.

## Why it matters

WCAG 2.2, 1.4.3, and rule 6 of `UI_DESIGN.md`: 4.5 to 1. These texts are only 10 to 14 px high, and some carry news: whether a service is ready, or that an address is not safe.

## Current evidence

Every sheet of the panel in Chrome, main site, on #1488, the colors as painted by the browser.

| Where | Text | Light | Dark | Class |
|---|---|---|---|---|
| **Endpoint Configuration** | "Ready" | 2.71 | 3.24 | `ai-assistant-panel-ep-ext-info-badge--ok` |
| | "Not declared" | 3.90 | 2.13 | `ai-assistant-panel-ep-ext-info-badge--off` |
| | "SSRF advisory" | 2.63 | enough | `ai-assistant-panel-ep-ssrf-warn` |
| | the check mark of a service | 2.78 | enough | `ai-assistant-panel-ep-grid-check--on` |
| | "Add custom profile" | 4.04 | enough | `ai-assistant-panel-ep-add-toggle-label` |
| | "Active" | 4.19 | enough | `ai-assistant-panel-ep-badge--active` |
| | the arrow that opens an address | 4.38 | enough | `ai-assistant-panel-ep-open-btn` |
| | "Clear all custom profiles" | 4.38 | enough | `ai-assistant-panel-ep-io-btn--danger` |
| **Project Links** | the address on a card | 3.80 | 2.86 | `ai-assistant-panel-link-card-url` |
| | the name on a card | enough | 3.42 | in `ai-assistant-panel-link-card-text` |
| Feedback center | "Note: ..." of the rating | 3.95 | 2.77 | in `ai-assistant-panel-feedback-current-card` |
| | "Service readiness: ..." | 4.13 | 2.88 | in `ai-assistant-panel-feedback-channel-card` |
| | a number in the preview | 3.01 | enough | `ai-assistant-panel-json-token--number` |
| | "true" in the preview | enough | 3.86 | `ai-assistant-panel-json-token--boolean` |
| | the chosen format, "JSONL" | 4.38 | enough | `ai-assistant-panel-ep-io-btn` |
| Greeting | "AI Assistant" | 4.38 | enough | `strong` in the welcome |

In Furo, dark, the chosen one of **Simple** and **Advanced** has 3.05: white on `--color-brand-primary`. PyData has a partner for its main color (`--pst-color-primary-text`), Furo has none, so every button that is filled with the main color is concerned there.

Entries that cannot be used, such as a model that is not available, are left out: WCAG asks nothing of them.

## Root cause / current understanding

The main color of the theme as small text ("Add custom profile", "Active", the arrow, "JSONL", the greeting), fixed colors that are the same in light and dark ("Ready", "Not declared", the check mark), and `opacity` on text (the links, the feedback center).

## Expected behavior

4.5 in both schemes, also with the mouse or the keyboard on a control.

## Affected paths and ownership

- `_static/ai-assistant.css`: the classes of the table

## Constraints and non-goals

- Colors come from the variables of the theme (rule 9), not from new fixed ones.
- The contribution sheet has a note of its own: `the-contribution-sheet-is-hard-to-read-and-to-reach.md`.

## Edge cases to cover

- a site with other colors for its theme, and Furo
- *high contrast* of the system
- the states that need a service: an address that was refused, a service that is not ready

## Proposed direction

As in #1488: no `opacity` on text, and `--ai-assistant-main-text`, `--ai-assistant-good-text` and `--ai-assistant-bad-text` for a word in a color of the theme. A fourth one for warnings.

## Verification / acceptance criteria

- Remove `known` from `endpoints.small-words-can-be-read` in `docs_stack_ui_data/cases/assistant-endpoints.json`; the step `readable` for the other sheets, in light and dark.
- The classes of the table in `WORDS` of `test_small_words_can_be_read.mjs`.

## Documentation impact

none

## Release-note promotion

One fragment, type `fix`.
