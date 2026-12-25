---
title: "_sphinx_ai_assistant: The service keeps a file that an older page sends along with a link"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-share-export"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: The service keeps a file that an older page sends along with a link

## Summary

Since #1462 a page never puts the text of attached files into a link. A page that was built before still does, and the service stores and shows it. A version of the documentation that is not built again keeps such a page.

## Why it matters

Leaks data of the reader: the text and the name of a file on a public page, on versions that are not built again.

## Current evidence

Main commit `05fd59ec`, local build with the test proxy, Chrome. A share was sent to `POST /v1/share` as such an older page sends it, with the block `<user-attachments>` in `turns/0/user/text` and `records/0/text`. The service answered 200, and the page of the link shows the text of the file and its name.

## Root cause / current understanding

The rule stands only in the page. `canonicalize_share_snapshot` of the service and `_canonicalShareSnapshot` of the worker check form and size, not this block.

## Expected behavior

The service takes the block out before it stores anything, and the question stays.

## Affected paths and ownership

- `_hf_spaces_proxy/_space/_utils/_share_contract.py`: `canonicalize_share_snapshot`, `_canonical_record`
- `_cf_worker/index.js`: `_canonicalShareSnapshot`

## Constraints and non-goals

- Links that exist are not changed.
- No refusal: the reader of an old page could not do anything about it.

## Edge cases to cover

- the block twice, or without its end
- a question that only talks about the block
- a request that is repeated while the service is updated: `_canonical_payload_digest` is made from the clean text, so it no longer fits the stored one, and the reader gets 409

## Proposed direction

The rule of `_splitQuestionWithAttachments`, once in Python and once in the worker, with one list of examples for all three.

## Verification / acceptance criteria

A test of the service and one of the worker send the share of an older page. Nothing of the file is in the store, in the page or in the download. A page cannot show it any more, so there is no browser case.

## Documentation impact

README of the proxy.

## Release-note promotion

One fragment, type `fix`.
