---
title: "_sphinx_ai_assistant: A public link shows the raw text of an answer"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-share-export"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: A public link shows the raw text of an answer

## Summary

The page behind a public link prints an answer as it was stored: `**ROC curve**`, "```python", `|:--|:--|`. Code has no frame and no **Copy**, and a table is a few lines with bars. Above it are words for programmers: "Global Share · HTML · ai-conversation-global-share-html.html" and "Resources: 1 · context 1 · raw 0 · not-sent 0".

## Why it matters

Confuses the reader. It is the one page that is read by somebody who does not know the documentation, and it looks broken.

## Current evidence

Main commit `05fd59ec`, local build with the test proxy, Chrome.

1. Ask a question whose answer has bold words, code and a table.
2. **Share**, public link, create it, open it.
3. The page holds `**` and "```", no `pre` and no `table`. The file that its **Download HTML** gives is the same.

The page does not say until when the link works, and nothing tells a stranger that nobody has checked the answer.

## Root cause / current understanding

Three programs draw a conversation: the panel (`_mdToHtml`), the service and the Cloudflare worker. Only the panel can read Markdown. The two others print the text letter by letter. That is safe, but answers have tables and code.

## Expected behavior

- bold words, lists, tables and code as in the panel, with **Copy** on code
- above it the title, "1 page attached", and until when the link works
- one line: an AI wrote this, nobody has checked it, look at code before you run it

## Affected paths and ownership

- `_hf_spaces_proxy/_space/_utils/_share_contract.py`: `render_share_viewer_shell`, `_render_html`, `_resource_summary`, `_resource_html`
- `_hf_spaces_proxy/_space/_server.py`: `share_viewer` and its Content Security Policy
- `_cf_worker/index.js`: `_shareViewerHtml`, `_renderShare`, `_shareResourceSummary` and the same policy
- `_static/ai-assistant.js`: `_mdToHtml`

## Constraints and non-goals

- The page shows the text of strangers on the address of the service. Nothing in it may run, load a picture from elsewhere, or lead to an address other than http(s). The policy gets stricter, not weaker: today it is `script-src 'unsafe-inline'`.
- What is stored does not change, so links that exist are drawn better, too.

## Edge cases to cover

- an answer with HTML, `<script>`, a `javascript:` link, the address of a picture, an open code fence, right-to-left text, the longest one that is allowed
- a question with a file: its text is never in it
- JavaScript is switched off
- phone, dark mode, printing

## Proposed direction

One program for all three. A script takes `_mdToHtml` and the functions it needs (about 20 KB) out of the panel and writes them into the page of the service and of the worker, as `_utils/sync_page_feedback_runtime.py` does for the page feedback; a test keeps them equal. A script that never changes at run time can be allowed by its hash instead of `'unsafe-inline'`. The download is made by the same program, and `_render_html` goes.

A picture of such a page was shown to the maintainer on 2026-12-25, without an answer yet. **To decide:** a button "Open the page" on it. *Standard* gives only the title of the page along, not its address.

## Verification / acceptance criteria

- The same conversation gives the same page in the panel, the service and the worker.
- Chrome, computer and phone: no `**` on the page, one `pre` for each piece of code, one `table` for each table, and **Copy** gives the code letter by letter.
- The hostile answers of the tests of `_mdToHtml` go through it.
- No browser case yet: `docs_stack_ui.py` cannot look into the tab that opens.

## Documentation impact

README of the proxy.

## Release-note promotion

One fragment, type `fix`.
