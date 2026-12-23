---
title: "_sphinx_ai_learn: the studios bury their one action and speak in internal terms"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "page-by-page audit of the docs stack in a real browser (2026-12-22)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_learn: the studios bury their one action and speak in internal terms

## Summary

Priority 2. A studio needs one sentence from the reader and one button. It
shows about 45 controls first, uses words only its authors know, and presents
the result as raw JSON that cannot be edited.

## Why it matters

A newcomer cannot tell what is required, what the choices change, or what
happens after generating. An expert must scroll past all of it every time.

## Current evidence

- On a 390 px phone the page is 5,295 px tall and "Generate Now" starts at
  4,333 px: more than five screens down. Before it: a nine-item menu, three
  chips, four context tabs, 25 lens checkboxes, a model box and a credit field.
- The nine-item studio menu is shown in full above every form.
- Words on the page: "Generation authority", "Draft runtime", "Shared Assistant",
  "handoff", "lenses", "receipt", "catalog mutation", "deterministic-wav".
- "Refresh" is always disabled in the five text studios; the reason is only in
  a tooltip, which touch and keyboard users never see. So is the reason for every
  other disabled button.
- The result of a text studio is a JSON block. It cannot be edited there, while a
  section draft can. "Copy draft JSON", "Download handoff", "Discard draft" and
  "Open pull request" use the browser's unstyled buttons: `topic.css` has no rule
  for `.learn-actions button` in a result.
- Publishing asks through the browser's own `confirm()` box.
- Media studios require a Topic although the instructions alone would do.

## Root cause / current understanding

Verified: each pull request added a panel, and the template prints all of them at
the same level. Presentation follows the internal data flow instead of the
reader's task.

## Expected behavior

One layout for all nine studios, and the same parts, smaller, on a Topic page (the desk of a section starts with
its text box and **Generate Now** since #1402; its options are still not collapsed):

1. **Say what you want**: one text box with two or three examples to start from,
   and **Generate** directly below it. That is the whole required path, visible
   without scrolling on a phone.
2. **One status sentence** in plain words: what will answer, whether it costs a
   real request, where a draft can be published. Chips only when something needs
   attention.
3. **Options**: one collapsed line that states the current choice ("For
   beginners · balanced · no extra sources") and opens the context, audience,
   depth and model controls. The last choice is remembered.
4. **How this works**: a collapsed guide per studio in small separate parts (what
   you get; what to write; which model answers; what happens to your text; how it is
   published; when something fails), each one openable alone. Dismissed once, it
   stays closed.
5. **Result**: readable, with *Edit*, *Compare with another version*, *Copy*,
   *Download* and one main action, *Propose for publication*. JSON is under
   "Technical details".
6. **Buttons** share one component with clear ranks (main, secondary, quiet,
   dangerous), a busy state and a visible reason when disabled. *Discard* offers
   undo instead of asking first.

Every present setting stays available; nothing is removed for experts.

## Affected paths and ownership

`_templates/learn/*generation*`, `ai-lens-profile.html`, `section-ai-generation.html`,
`overview-actions.html`, `_static/topic.css`, `_static/generation-ui.js` and the
studio scripts.

## Constraints and non-goals

- Works without JavaScript as far as reading goes, in light and dark, and with each
  theme the template offers.
- No new front-end framework or build step.
- The live status from #1276 (see the audit index) is the base of point 2.

## Edge cases to cover

320 px to 2560 px, 200 % text zoom, keyboard only, screen reader, long titles and
right-to-left text, reduced motion, no endpoint (offline), 1 and 1,000 Topics in the
context picker.

## Proposed direction

1. Buttons, result view and editing (text studios).
2. The short path and collapsed options (all nine).
3. "How this works" content for each studio.
4. The same components on Topic pages.

## Verification / acceptance criteria

- On a 390 x 844 phone the text box and Generate are visible without scrolling.
- A first draft needs one text entry and one press.
- No word from the list above is on a page outside "Technical details".
- Every disabled control has its reason as visible text.
- axe reports no violation on the nine studios in light and dark.

## Documentation impact

The studio descriptions in the template's guide.

## Release-note promotion

An enhancement fragment per pull request.
