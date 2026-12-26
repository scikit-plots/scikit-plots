---
title: "seaborn: the module cannot be imported with a Matplotlib before 3.8"
status: open
kind: "compatibility"
area: "scikitplot/seaborn"
discovered_during: "Check of PR 1499, tried again on main 481a8c7 (2026-12-26)"
release_note: "required"
towncrier_section: "scikitplot.seaborn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# seaborn: the module cannot be imported with a Matplotlib before 3.8

## Summary

`import scikitplot.seaborn` stops with every Matplotlib before 3.8, although 3.4 and later are allowed. On Python 3.8 it can never work, because Matplotlib 3.7.5 is the last version for it.

## Why it matters

Nothing of `scikitplot.seaborn` can be used there, for one line that the module does not need. The release 0.4.0.post11 has the same fault.

## Current evidence

The Python files of main `481a8c7`, laid over the installed release 0.4.0.post11 (its compiled parts). With Python 3.8 and Matplotlib 3.7.5:

```python
import matplotlib

print("Matplotlib", matplotlib.__version__)
try:
    import scikitplot.seaborn

    print("imported")
except ModuleNotFoundError as error:
    print("stops:", error)
```

It prints:

```text
Matplotlib 3.7.5
stops: No module named 'matplotlib.typing'
```

| Python | Matplotlib | Import |
|---|---|---|
| 3.8 | 3.7.5 | stops |
| 3.9 | 3.4.3, 3.5.3, 3.6.3, 3.7.5 | stops |
| 3.9 | 3.8.4 | works |

## Root cause / current understanding

Verified. `_decile.py` begins with `import matplotlib.typing as mpt`. That module is new in Matplotlib 3.8, and the name `mpt` is used nowhere in the file. The comment `# noqa: F401` keeps the linter from saying so.

In a trial without this line the import worked with Python 3.8, and `aucplot` and `decileplot` were drawn with Matplotlib 3.4.3 and 3.7.5 on Python 3.9.

## Expected behavior

`import scikitplot.seaborn` works with every Matplotlib version that is allowed.

## Affected paths and ownership

- `scikitplot/seaborn/_decile.py`

## Constraints and non-goals

- `scikitplot/_typing/_typing.py` has the same line. No module of the package was found that imports it.
- The lowest version of Matplotlib is a note of its own (`plots-stop-with-matplotlib-that-is-allowed.md`).
- Other modules that need a newer Python than 3.8 belong to `runtime-code-needs-newer-python-than-declared.md`.

## Edge cases to cover

- A type from `matplotlib.typing` that is wanted later: it goes under `if TYPE_CHECKING:`

## Proposed direction

Remove the line.

## Verification / acceptance criteria

- A test imports `scikitplot.seaborn` while `matplotlib.typing` is blocked in `sys.modules`
- The test fails before the change

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.seaborn` / `fix`, one bullet, when the change lands.
