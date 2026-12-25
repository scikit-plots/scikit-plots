---
title: "_sphinx_ai_assistant: The question about private data comes when nothing private goes out"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-share-export"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: The question about private data comes when nothing private goes out

## Summary

Before something leaves the browser, the panel asks about addresses, keys and numbers in it. It asks too often in two ways: about an address that the site itself prints, and about a file or a preview that stays on this device.

## Why it matters

Confuses the reader, and wears the warning out: who sees it for nothing presses it away when it matters. **Redact** then takes the address of the maintainers out of the answer that was asked for: "Write to `[redacted:email_address]`".

## Current evidence

Main commit `05fd59ec`, local build with the test proxy, Chrome. On a page that prints `maintainers@example.org` and `security@example.org`, ask for the contact.

| What the reader does | Question |
|---|---|
| asks the chat | none, as it should be |
| sends a rating | "Possible personal information: Email address ×4" |
| makes a public link, or a link that holds the conversation | the same |
| opens a preview, or saves a file on this device | the same |

The public link and the saved file were tried on main and on learn, the others on main. The contribution sheet has the same call; it was read, not tried.

## Root cause / current understanding

`_privacyPreflightReview` leaves out what everybody can read, when it is told so (`options.published`). Only `_sendQuestion` tells it. And no caller looks at whether anything goes out at all, although `_staysOnDevice` knows it.

## Expected behavior

- No question about what the pages of the site print, wherever it goes.
- No question about a file or a preview that stays on this device.
- For everything else that goes out, as now.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_feedbackReviewRequest`, `_saveConversationFile`, `_buildDatasetContributionSheet`, `_reviewShareSnapshot` in `_buildConversationShareSheet`, `_publishedOnPages`

## Constraints and non-goals

- What counts as private is not changed here.
- A text in the page that the reader wrote, such as a draft of AI Learn, is not published. `_publishedOnPages` asks the site for the page once more for that reason; keep it.

## Edge cases to cover

- readers type their own address beside the one of the site: the question names one, not both
- a conversation over several pages
- the page cannot be read again: no connection, a page from the disk. Then ask.
- a saved file with a key in it: it stays on the device, so no question; the sheet can say once that the file holds the conversation as it is

## Proposed direction

One function that gives the text of the pages of a conversation, for the question, the rating, the contribution and the link. `_saveConversationFile` and the preview do not ask.

## Verification / acceptance criteria

Remove `known` from `share.no-question-about-an-address-of-the-site` and `share.no-question-about-a-file-on-this-device` in `docs_stack_ui_data/cases/assistant-share-export.json`. The cases with a key or an address of the reader stay green.

## Documentation impact

`AI_ASSISTANT.md`: one sentence that says when the question comes.

## Release-note promotion

One fragment, type `fix`.
