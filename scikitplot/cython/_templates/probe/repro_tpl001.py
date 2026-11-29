"""CYTHON-TPL-001 repro: template/workflow/example resolvers must contain
paths to the _templates root. On a fixed tree, escapes raise ValueError.
Exit 0 = every escape refused (fixed); 1 = an escape got through (bug).
"""
import sys
from pathlib import Path

# Dev/AI probe bootstrap.
try:
    import scikitplot.cython  # noqa: F401
except ImportError:
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "scikitplot" / "__init__.py").exists():
            sys.path.insert(0, str(_cand))
            break
from scikitplot.cython._templates_api import get_template_path, get_workflow_path, get_package_example_path, _TEMPLATE_ROOT

root = _TEMPLATE_ROOT.resolve()
print("template root:", root)

_bug = False
for label, call, arg in (
    ("get_template_path", get_template_path, "/etc/hostname.pyx"),  # absolute path
    ("get_workflow_path", get_workflow_path, "../../.."),           # traversal
):
    try:
        r = call(arg)
    except ValueError as e:
        print(f"{label}({arg!r}) -> ValueError (refused, fixed): {e}")
        continue
    except FileNotFoundError as e:
        # The containment check passed and the lookup ran: an escape if the
        # path it tried lies outside the root.
        tried = str(e)
        escaped = str(root) not in tried
        print(f"{label}({arg!r}) -> FileNotFoundError, tried {tried} (escaped={escaped})")
        _bug = _bug or escaped
        continue
    inside = str(Path(r).resolve()).startswith(str(root))
    print(f"{label}({arg!r}) -> {Path(r).resolve()}  inside_root={inside}")
    _bug = _bug or not inside

print("RESULT:", "BUG: escaped the template root" if _bug else "every escape refused")
sys.exit(1 if _bug else 0)
