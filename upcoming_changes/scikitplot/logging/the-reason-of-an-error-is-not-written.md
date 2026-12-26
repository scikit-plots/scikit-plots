---
title: "logging: the log says that something failed, but never why"
status: open
kind: "bug"
area: "scikitplot/logging"
discovered_during: "Preparation of the task structured-json-logs on main 481a8c7 (2026-12-26)"
release_note: "required"
towncrier_section: "scikitplot.logging"
towncrier_type: "fix"
towncrier_fragment: ""
---

# logging: the log says that something failed, but never why

## Summary

`logger.exception(...)` and `exc_info=True` write only the message. The error itself and the place where it happened are dropped, because `GoogleLogFormatter`, the formatter that the package logger uses by default, does not write them.

## Why it matters

The log says that something failed and never why. The package calls `logger.exception` in many places and trusts that the reason is written. Python's own formatter writes it.

## Current evidence

Main commit `481a8c7`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import io
import logging

import scikitplot.logging as sp_logging

for formatter in (logging.Formatter(), sp_logging.GoogleLogFormatter()):
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(formatter)
    logger = logging.getLogger(type(formatter).__name__)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        {}["price"]
    except KeyError:
        logger.exception("the plot could not be made")
    text = stream.getvalue()
    print(type(formatter).__name__, "| tells the error:", "KeyError" in text)
print(type(sp_logging.get_logger().handlers[0].formatter).__name__, "is the default")
```

It prints:

```text
Formatter | tells the error: True
GoogleLogFormatter | tells the error: False
GoogleLogFormatter is the default
```

The three forms `text`, `json` and `pprint` of the formatter drop it.

## Root cause / current understanding

Verified. `GoogleLogFormatter.format` builds the line itself and does not call `super().format`. It never looks at `record.exc_info`, `record.exc_text` and `record.stack_info`.

In a trial, adding `formatException` and `formatStack` to the message gave the full reason, and the tests of `test__logging.py` still passed.

## Expected behavior

The text form writes the error below the message, as Python does. The `json` and `pprint` forms keep it in a field of its own.

## Affected paths and ownership

- `scikitplot/logging/_logging.py`
- `scikitplot/logging/tests/test__logging.py`

## Constraints and non-goals

- A record without an error looks as it does today.
- New fields such as a run id, and one line for each record, belong to `structured-json-logs.md`, which changes the same file.

## Edge cases to cover

- `exc_info` is `(None, None, None)`: a call of `logger.exception` outside an `except` block
- Two handlers: the text of the error is kept in `record.exc_text`, so that it is not made twice
- `stack_info=True`
- An error with a cause (`raise ... from ...`)

## Proposed direction

Do what `logging.Formatter.format` does after the message: fill `record.exc_text` once and add it, then the stack.

## Verification / acceptance criteria

- For each of the three forms a test logs an error and finds its name and its line in the output
- The test fails before the change

## Documentation impact

The list of fields in the docstring of `GoogleLogFormatter`.

## Release-note promotion

Required: `scikitplot.logging` / `fix`, one bullet, when the change lands.
