# Current developer context

This directory contains **current-state developer notes only**. It is intentionally limited to present architecture and active development contracts.

When a subsystem changes, update its corresponding file in place instead of adding another versioned Markdown report.

## What we build, and why

[`DESIGN.md`](DESIGN.md) comes first: what the product is, what stays true, how a change is made, and what is already decided.

## How content is created

[`CREATING.md`](CREATING.md) says how a page of AI Learn comes to be, from a question to the review, what a model is asked for, and
how to add a new kind of thing, a source or a request. Read it before you change one of them.

## What to work on next

[`OPEN_WORK.md`](OPEN_WORK.md) lists the open ledger notes in priority order.

## How to test the sites

[`UI_DESIGN.md`](UI_DESIGN.md) says how the parts should look and behave, with a source for each rule.

[`UI_GITHUB_CHAT.md`](UI_GITHUB_CHAT.md) compares our panel with the chat of GitHub: what we take, what we leave.

[`UI_TESTING.md`](UI_TESTING.md) says how to use every site, page and button like a reader, by hand and
automatically.

## Where things are kept

[`STORAGE.md`](STORAGE.md) says where media, ratings and chats belong, how a place is named and copied, and what
proves what a file is.

## Old and new Sphinx

[`SPHINX_VERSIONS.md`](SPHINX_VERSIONS.md) says which versions are supported, how they are tested and what to do
when one fails.

## Module guides

- [`AI_ASSISTANT.md`](AI_ASSISTANT.md) — Sphinx AI Assistant, browser runtime, proxy/model services, multimodal routes, resource handling, feedback surfaces, and security boundaries.
- [`AI_LEARN.md`](AI_LEARN.md) — JSON-first AI Learn materialization, page generation, publication, feedback/provenance, and authoring/runtime contracts.
- [`SPHINX_COLLECTION.md`](SPHINX_COLLECTION.md) — shared collection browser, `gallery-grid`, YouTube core/gallery adapters, player directives, and search/status ownership.
- [`SPHINX_FEEDBACK.md`](SPHINX_FEEDBACK.md) — privacy-minimal page feedback contracts, static UI, aggregation, service storage, and provider review.
- [`SPHINX_EXTENSION_STACK.md`](SPHINX_EXTENSION_STACK.md) — local-development versus installed-release extension authority and cross-module import rules.
- [`TEST_COVERAGE.md`](TEST_COVERAGE.md) — how much of the stack its tests run, with the day of the measurement.

## Source of truth

The code under `scikitplot/_externals/_sphinx_ext/` is authoritative. These notes summarize current contracts to make a fresh development session faster; they must not override code, schemas, tests, or security checks.

## Documentation rule

Keep root Markdown small and module-oriented:

1. Do not add versioned progress reports or chronological implementation journals here.
2. Update the relevant current-state module file instead.
3. Put detailed operator documentation beside the owning module when it is required by tests or operations.
4. Keep examples/content Markdown under `docs/source/` unchanged unless the content itself is being edited.
5. Prefer present-tense architecture, invariants, entry points, and verification commands over historical explanation.
