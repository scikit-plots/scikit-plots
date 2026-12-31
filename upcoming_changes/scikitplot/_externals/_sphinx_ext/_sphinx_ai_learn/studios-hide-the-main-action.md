---
title: "_sphinx_ai_learn: a result speaks in terms of its authors, and the same is asked again"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "page-by-page audit of the docs stack in a real browser (2026-12-22)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_learn: a result speaks in terms of its authors, and the same is asked again

## Summary

Priority 2. A reader can now ask for anything in one short form (#1377, #1586 and the pull request that made the one
form), and read and change what comes back. The box below it still speaks in terms of its authors, and a video, a recording and a picture of one topic are three times the same work.

## Why it matters

A newcomer who reads "handoff" or "receipt" does not know whether the press worked. Who wants three media fills in one form three times.

## Current evidence

Used in Chrome on the site `learn` of `docs_stack_ui.py build`, 1280 px and 390 px wide.

- **Words that only authors know** stand in the box below a result and in the messages after a press: "handoff", "receipt",
  "catalog", "stub mode", and below a section "learn.section-generation.v2", "learning-section-agent".
- **Publishing asks through the browser's own `confirm()` box.**
- **The same is asked again.** *Compare* is a ready sentence, a purpose and a task. *Practitioner* and *Educator* are readers and
  roles.
- **One topic, three media, three forms.** The wish and the topic go along by themselves now; the press does not.
- **Only ready values.** A reader cannot ask for 90 seconds, for "my daughter, 9 years" or for another language.
- A wish that was typed for a section is gone after a reload. The forms of entries and media keep it.

## Repaired

| What | Where |
|---|---|
| Four media with one form | #1377 |
| The overview is a section like every other one, and its settings are folded | #1586 |
| One form for all nine kinds and for a section: one order, one table of words, one button that stays in sight, everything kept | the pull request that has this note |
| Below a draft stand the records of the site about its title, and the searches that the site chose | `_searches.py`, `look-further.js` |
| The other parts of a topic, a source and a problem are written below the draft, and one button says what goes along | `draft-parts.js` |
| A draft of an entry reads like a page and has *Edit*, *Make another version* and *Copy text* | *Generate draft* asks for the overview, as a text |

On a phone of 390 px the page of a new video was 5,241 px high, and its button stood at 4,202 px below 53 controls. Now it is
1,926 px high, and the button is in sight as it opens (the site `learn` of `docs_stack_ui.py build`, 2026-12-30).

## Root cause / current understanding

Verified: the words were written for the people who checked the first version. The ready values are lists that are checked at both ends (`_form.py`, the schema of a recipe), so a value of one's own has no place yet.

## Expected behavior

1. **Result of a skill, a prompt and a medium**: one main action, *Send for review*, as below the draft of a topic. JSON is one of the ways to save it.
2. **Values of one's own** beside the ready ones: a length in seconds or minutes, a reader, a purpose, a language.
3. **Several media with one press**, each a job of its own, and one that fails does not stop the others.
4. The words of the box and of the messages come from the table of the forms, `_form.py`.
5. *Discard* offers undo instead of asking first.

## Affected paths and ownership

`_templates/learn/record-generation.html`, `publication-box.html`, `_static/record-generation.js`, `publication-box.js`, `_form.py`.

## Constraints and non-goals

- A new look changes no request: `docs_stack_ui_data/requests/learn-requests.json` holds them letter by letter.
- No guide for each form, as this note asked before: a form that needs one is too hard. Each field says beside itself what it does.
- Works in light and dark, and with each theme the template offers. No new front-end framework or build step.
- What a reader wrote for the model becomes public only after a tick (`UI_DESIGN.md`, "Before a draft is sent").

## Edge cases to cover

A draft of an earlier version, a draft whose end is missing, two tabs that edit one draft, a text from right to left, a title that is
longer than the line, no service, no room in the browser.

## Verification / acceptance criteria

- No word from the list above is on a page.
- 90 seconds can be asked for, and the service gets it.
- One press makes a video and a document of one topic, and either can fail alone.
- axe reports nothing new on the nine forms, in light and dark.

## Documentation impact

The README of the extension, "The form for everything that a reader creates".

## Release-note promotion

An enhancement fragment per pull request.
