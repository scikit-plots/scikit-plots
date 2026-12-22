# Kept for learning, not in use

Older versions of files of the documentation, as they were. Nothing imports, renders or tests them,
and nobody edits them: the live files are under `docs/source/`.

| Folder | Was | Until | Replaced by |
|---|---|---|---|
| `apis/` | `docs/source/apis/*.rst.template`, byte for byte as on `main` at `e66d794f` | PR 1301 (2026-12-22) | the same files, with their logic in `docs/source/apis_reference.py` |

## What `apis/` shows

- **How to do it in Jinja alone.** `module.rst.template` finds what a page documents already
  (`namespace`, `re.findall` through the global `imp0rt`), makes anchors from titles, numbers equal
  ones, and works out the module of a section, with a comment for each step (Fix A to D).
- **Why it is Python now.** `module.rst.template` worked out the module of a section;
  `index.rst.template` did not and linked `<page>.<name>`. Both were right on their own. Together,
  47 entries of `scikitplot.stats` had no link, and no test could see it, because logic inside a
  template cannot be called.
- `deprecated.rst.template` did not change; it is here so that the set is complete.

To see them at work, check out `e66d794f`: they need the `conf.py` and `apis_reference.py` of that
commit.
