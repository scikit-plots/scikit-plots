---
title: "_sphinx_ai_assistant: the privacy, terms and usage texts do not match what is sent"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-info-sheets"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: the privacy, terms and usage texts do not match what is sent

## Summary

**Privacy & Responsibility**, **Terms of Service** and **Usage Policy** describe an older assistant. Several sentences are not true, and what a reader needs to know is missing.

## Why it matters

Loses the control of data that the text promises. A reader who reads it before pressing a thumb or the microphone decides on wrong facts, and the owner of the site stands behind them.

## Current evidence

Main commit `16d3711a`, local build with the test proxy, Chrome.

Main and learn, computer. Each request was recorded in the browser.

| The text says | What happens |
|---|---|
| “Assistant ratings stay local” (terms, usage) | One press on **Helpful** sends the question and the answer to `/v1/feedback/review` |
| “In stub mode it makes zero network calls”, “No question leaves your browser” | With `ai_assistant_panel_api_enabled = False` and a proxy address: `GET /health` and `GET /` when the page opens; a thumb sends the question as above |
| “your text and an extract of this page are sent” | From the second question on, the earlier questions and answers are sent too (`history`), and attached files |
| “It runs no server and keeps no database”; storage and logs are “the responsibility of that provider” | The project's own proxy stands between; it stores shares, reviews and contributions |
| “forwarded … via the documentation owner's proxy” | Still said when the reader chose a profile of their own |
| nothing about the microphone | Chrome sends the sound to a web service by default ([MDN](https://developer.mozilla.org/docs/Web/API/Web_Speech_API/Using_the_Web_Speech_API)) |
| “consult … the ℹ icon in the model picker” | Models without `info_url` have no such icon; none had one here |

It does not name the server, the provider of the chosen model, or what stays after the tab is closed (bookmarks, endpoint profiles, own models, choices, in `localStorage`).

## Root cause / current understanding

`_buildPrivacySheet`, `_buildTermsSheet` and `_buildUsagePolicySheet` hold fixed text that is written once when the panel is built. It only looks at `panelApiEnabled`. New features changed what is sent, not these texts, and no test compares them.

## Expected behavior

Each sentence is true for this site, this profile and this browser at the moment it is read. The sheet names the server, the model's provider and, for each feature that is switched on, what it sends, to whom, and how to undo it.

## Affected paths and ownership

- `_static/ai-assistant.js`: the three builders
- `README.md` of `_sphinx_ai_assistant`, if it repeats the sentences

## Edge cases to cover

- a site with its own text (`ai_assistant_panel_privacy_html`, `…_terms_html`, `…_usage_policy_html`) keeps it unchanged
- the profile or the model is changed while the sheet is open
- no proxy at all; a proxy without shares or reviews
- a browser without speech recognition: no sentence about the microphone

## Proposed direction

1. One table in the code, a row for each thing that can leave the browser: when, what, where, how to undo. The features read their address from the active profile; the sheet draws the rows of the features that are on. A new feature without a row fails a test.
2. Three sheets repeat each other. Keep **Privacy & Responsibility** for facts and one page of rules; terms and usage become one. This needs a decision of the maintainer.
3. Repair [one press on a thumb](one-press-on-a-thumb-sends-question-answer-and-files.md) first or together: “ratings stay local” would then be true.

## Verification / acceptance criteria

- UI case `info.ratings-text-is-true` passes and loses its `known` entry.
- UI case `info.privacy-names-earlier-messages` passes and loses its `known` entry.
- A test sends each kind of request against the test proxy and finds its row in the sheet.
