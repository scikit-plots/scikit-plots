---
title: "_sphinx_ai_assistant: The command for Ollama misses two things"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-models"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: The command for Ollama misses two things

## Summary

**Model Configuration**, **Use a model on this computer** gives a command to copy. In two cases a reader follows it and does not get what it promises:

1. A page that was opened from the disk gets `OLLAMA_ORIGINS=file:// ollama serve`. The browser does not send `file://` but `null`, so the server does not know the page and refuses it.
2. The command says nothing about the length of the context. The README does: about 4,000 tokens are usual, and a long page is cut off without a word.

## Why it matters

The first stops the reader. The second gives an answer that looks right and was made without a part of the page.

## Current evidence

Main commit `05fd59ec`, Chrome. The page `file:///…/guide.html` was opened, and a small program at port 11434 wrote down what arrived after **Show its models**: `GET /v1/models`, `Origin: null`. The form on that page shows the command with `file://`, and after the press "it does not allow this site: … shows how to allow it", which leads back to the same command. A real Ollama was not at hand.

## Root cause / current understanding

`_appendLocalModelSection` puts `location.origin` into the command of `_LOCAL_SERVERS`. The length stands only in the README, because the command had one job when it was written.

## Expected behavior

- From the disk: a command that works, or one sentence that this needs a page from a web server, for example `python -m http.server`.
- The command for Ollama has `OLLAMA_CONTEXT_LENGTH=16384`, with one short sentence why.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_LOCAL_SERVERS`, `_appendLocalModelSection`
- `README.md`, "A model on the reader's computer"

## Constraints and non-goals

- `OLLAMA_ORIGINS=*` or `null` lets every page of every site use the model. Do not suggest it without saying so.
- A longer context needs more memory. 16384 is what the README names.

## Edge cases to cover

- Windows, where a variable is set in another way, and the app that starts by itself
- LM Studio, llama.cpp: where is the length set there?

## Proposed direction

Text and command per server in `_LOCAL_SERVERS`; for `file:` pages another text. Try it once with a real server before it is written down.

## Verification / acceptance criteria

A test reads the command for `https://…`, `http://localhost:…` and `file://`. By hand: a real Ollama takes the command and answers about the end of a long page.

## Documentation impact

README, the same section.

## Release-note promotion

One fragment, type `fix`.
