---
title: "_sphinx_ai_assistant: The menu More reaches behind the input area"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-answer"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: The menu More reaches behind the input area

## Summary

*More* below an answer opens a menu. With *Change model* opened in it, its lower part is behind the input area: *View all models*, *Listen*, *Share* and *Bookmark* are there and cannot be reached, also not by scrolling in the menu. On a phone *Change model* itself is cut off at the top.

## Why it matters

Stops the reader: what is cut off is what the menu was opened for.

## Current evidence

Main commit `05fd59ec`, local build with the test proxy, Chrome. A site with 14 models, 19 entries in the menu. Out of reach means: covered or cut off at every position of the menu's own scroll bar.

| Window | Menu, px from the top | The conversation is visible | Out of reach |
|---|---|---|---|
| 1300 × 900 | 78 to 887 | 97 to 689 | 6 |
| 1200 × 560 | 19 to 547 | 54 to 414 | 5 |
| tablet, 820 × 1100 | 213 to 1087 | 220 to 861 | 5 |
| phone, 390 × 844 | 219 to 836 | 297 to 604 | 6 |

## Root cause / current understanding

`_positionBubbleMoreMenuWithinPanelBody` gives the whole panel as the bound (`boundarySelector`), on purpose: in a low panel the message list was too short for the menu. But the menu lives in that list (`position: absolute`), and the list cuts off what leaves it. So the menu is placed where nobody sees it.

Verified: with the message list as the bound, all 19 entries can be reached at the four sizes. The menu is then 291 px high on the phone and scrolls in itself.

## Expected behavior

Every entry can be reached, by mouse, finger and keyboard, before and after *Change model* is opened. The menu does not lie behind the input area.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_positionBubbleMoreMenuWithinPanelBody`, `_positionAnchoredPopupWithinPanelBody`, `_buildBubbleMore`, `_addModelChoice`
- `_static/ai-assistant.css`: `.ai-assistant-panel-bubble-action-more-menu`

## Constraints and non-goals

- `_positionAnchoredPopupWithinPanelBody` also places the menu of a file and the window with the faces. They keep their place.
- A panel whose message list is only 181 px high was the reason for the wider bound. It must work there, too.
- `UI_DESIGN.md`: near the lower edge of a phone a menu opens as a sheet from below.

## Edge cases to cover

- one model, 5, 100
- the last answer, right above the input area, and the first one of a long conversation
- the input area grows while the menu is open
- the end of the entries by the keyboard: *End*, arrows

## Proposed direction

The smallest repair is to take `boundarySelector` away. Better for a low panel: the menu leaves the list and stands in the panel, as the other menus do (`_positionMenuNearTrigger`). Then it can use the whole height.

## Verification / acceptance criteria

Remove `known` from `answer.more-with-models-in-reach` in `docs_stack_ui_data/cases/assistant-answer.json` (computer and phone).

## Documentation impact

none

## Release-note promotion

One fragment, type `fix`.
