---
title: "_sphinx_ai_assistant: earlier versions of a question end with the page"
status: open
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "editing a question in its place (2026-12-24)"
release_note: "optional"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "feature"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: earlier versions of a question end with the page

## Summary

A question that is changed or asked again keeps its earlier versions, with everything that
was said after them. They are in the page only. After a reload the conversation is there as it
was on the screen, and the arrows are gone. The title of the arrows says so.

## Current evidence

Case `answer.ask-again-replaces-the-answer`: "2 / 2" before the reload, one question and one
answer after it.

## Expected behavior

The versions are stored with the conversation, under the same choice of the reader and with
the same limits, and deleted with it.

## Affected paths and ownership

`_static/ai-assistant.js`: `_versions` (question to its versions) and `_saveTranscript`. Best
done together with the list of earlier chats, which changes how a conversation is stored.

## Verification / acceptance criteria

The browser case goes back to version 1 after a reload.

## Release-note promotion

A feature fragment.
