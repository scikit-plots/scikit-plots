# Old and new Sphinx

| | Which Sphinx | Why |
|---|---|---|
| The extensions (`scikitplot/_externals/_sphinx_ext`) | every version from 5.0 to the newest | other projects install them, with the Sphinx they have |
| The documentation sites | one current version | a site is built in one place, and its text needs no old Sphinx |

So the pages are never rewritten for an old Sphinx, and support for an old
Sphinx is never a reason to hold a site back.

pip picks a Sphinx by the Python version (9.0 needs Python 3.11, 9.1 needs 3.12,
9.2 needs 3.13), so an ordinary job tests one version only. The workflow
`pr_check_sphinx_versions.yml` tests the versions of
`tools/maint_tools/sphinx_lanes.json`, from the oldest to the newest, and once a
week with the Sphinx that is newest on that day.

## When a version fails

1. Run it: the three commands at the top of the workflow.
2. An API that moved: import it from both places, in the one file that uses it,
   and name the version. Ask for the API, not for the version number.

   ```python
   try:
       from sphinx.util.display import status_iterator  # Sphinx 6.1
   except ModuleNotFoundError:
       from sphinx.util import status_iterator
   ```

3. A difference in Sphinx's own test helpers is no fault of an extension. Tests
   that build a site take the fixture `sphinx_test_app` of
   `_sphinx_ext/conftest.py`, which hides those differences.
4. A vendored folder changes through its patches
   (`tools/submodules/patches/<name>/`).
5. "PyPI has Sphinx X, the newest lane tests Y": raise the `python` of the lane
   `newest`.

## When an old version may go

When keeping it costs more than one such line, or no maintained Python installs
it any more. Raise `sphinx>=` in `libs/_tools/registry.py`, run
`python -m libs._tools generate`, change the lane `oldest`, and delete the
fallbacks that name a version below the new one, in the same pull request.
