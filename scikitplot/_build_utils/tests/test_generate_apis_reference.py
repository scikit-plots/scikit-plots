# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import importlib.util
import io
import sys
import types
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "generate_apis_reference" / "__init__.py"
SPEC = importlib.util.spec_from_file_location("_generate_apis_reference_test", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
api_ref = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = api_ref
SPEC.loader.exec_module(api_ref)


def _reference(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "docs" / "source" / "apis_reference.py"
    path.parent.mkdir(parents=True)
    path.write_text(body, encoding="utf-8")
    return path


def _fake_module(monkeypatch, name: str, exports: dict[str, object], all_names=None):
    module = types.ModuleType(name)
    for symbol, value in exports.items():
        if callable(value) and hasattr(value, "__module__"):
            value.__module__ = name
        setattr(module, symbol, value)
    if all_names is not None:
        module.__all__ = list(all_names)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def test_load_reference_does_not_execute_document(tmp_path):
    path = _reference(
        tmp_path,
        "raise RuntimeError('must never execute')\n"
        "APIS_REFERENCE = {'fake.mod': {'sections': ["
        "{'title': 'One', 'autosummary': ['ok']} ]}}\n",
    )
    model = api_ref.load_reference(path)
    assert list(model.modules) == ["fake.mod"]
    assert model.modules["fake.mod"].documented == ["ok"]


def test_inspection_detects_stale_and_assigns_new_symbol(tmp_path, monkeypatch):
    def keep():
        pass

    def added():
        pass

    _fake_module(
        monkeypatch,
        "fake.mod",
        {"keep": keep, "added": added},
        all_names=["keep", "added"],
    )
    path = _reference(
        tmp_path,
        "APIS_REFERENCE = {\n"
        "    'fake.mod': {\n"
        "        'sections': [\n"
        "            {'title': 'One', 'autosummary': [\n"
        "                'keep',\n"
        "                'gone',\n"
        "            ]},\n"
        "        ],\n"
        "    },\n"
        "}\n",
    )
    model = api_ref.load_reference(path)
    report = api_ref.inspect_reference(
        model,
        api_ref.Policy(distribution="unused", require_distribution=False),
        require_distribution=False,
    )
    result = report.modules["fake.mod"]
    assert result.stale == ["gone"]
    assert result.missing == ["added"]
    assert result.assigned == {"added": 0}

    rendered = api_ref.render_plan(model, report)
    assert "'gone'" not in rendered.source
    assert "'added'" in rendered.source
    assert rendered.changed


def test_comment_guard_blocks_automatic_stale_prune(tmp_path, monkeypatch):
    def keep():
        pass

    _fake_module(monkeypatch, "fake.mod", {"keep": keep}, all_names=["keep"])
    path = _reference(
        tmp_path,
        "APIS_REFERENCE = {\n"
        "    'fake.mod': {'sections': [\n"
        "        {'title': 'One', 'autosummary': [\n"
        "            'keep',\n"
        "            # special compatibility alias\n"
        "            'gone',\n"
        "        ]},\n"
        "    ]},\n"
        "}\n",
    )
    model = api_ref.load_reference(path)
    report = api_ref.inspect_reference(
        model,
        api_ref.Policy(distribution="unused", require_distribution=False),
        require_distribution=False,
    )
    rendered = api_ref.render_plan(model, report)
    assert "'gone'" in rendered.source
    assert rendered.blocked_removals


def test_explicit_sources_disambiguate_missing_symbol(tmp_path, monkeypatch):
    package = types.ModuleType("fake.mod")

    def left():
        pass

    def right():
        pass

    def new_right():
        pass

    left.__module__ = "fake.mod.left_impl"
    right.__module__ = "fake.mod.right_impl"
    new_right.__module__ = "fake.mod.right_impl"
    package.left = left
    package.right = right
    package.new_right = new_right
    package.__all__ = ["left", "right", "new_right"]
    monkeypatch.setitem(sys.modules, "fake.mod", package)

    path = _reference(
        tmp_path,
        "APIS_REFERENCE = {\n"
        " 'fake.mod': {'sections': [\n"
        "   {'title': 'Left', 'sources': ['fake.mod.left_impl'], 'autosummary': ['left']},\n"
        "   {'title': 'Right', 'sources': ['fake.mod.right_impl'], 'autosummary': ['right']},\n"
        " ]},\n"
        "}\n",
    )
    model = api_ref.load_reference(path)
    report = api_ref.inspect_reference(
        model,
        api_ref.Policy(distribution="unused", require_distribution=False),
        require_distribution=False,
    )
    result = report.modules["fake.mod"]
    assert result.assigned == {"new_right": 1}
    assert not result.ambiguous


def test_same_origin_in_multiple_sections_remains_ambiguous(tmp_path, monkeypatch):
    def a():
        pass

    def b():
        pass

    def c():
        pass

    _fake_module(monkeypatch, "fake.mod", {"a": a, "b": b, "c": c}, all_names=["a", "b", "c"])
    path = _reference(
        tmp_path,
        "APIS_REFERENCE = {\n"
        " 'fake.mod': {'sections': [\n"
        "   {'title': 'A', 'autosummary': ['a']},\n"
        "   {'title': 'B', 'autosummary': ['b']},\n"
        " ]},\n"
        "}\n",
    )
    model = api_ref.load_reference(path)
    report = api_ref.inspect_reference(
        model,
        api_ref.Policy(distribution="unused", require_distribution=False),
        require_distribution=False,
    )
    assert report.modules["fake.mod"].ambiguous == {"c": [0, 1]}


def test_cli_generate_is_dry_run_until_apply(tmp_path, monkeypatch):
    def keep():
        pass

    def added():
        pass

    _fake_module(monkeypatch, "fake.mod", {"keep": keep, "added": added}, all_names=["keep", "added"])
    (tmp_path / "pyproject.toml").write_text(
        "[tool.scikitplot.maintenance.api_reference]\n"
        "reference_file = 'docs/source/apis_reference.py'\n"
        "distribution = 'unused'\n"
        "package_root = 'fake'\n"
        "public_source = 'auto'\n"
        "require_distribution = false\n"
        "include_module_objects = false\n",
        encoding="utf-8",
    )
    path = _reference(
        tmp_path,
        "APIS_REFERENCE = {'fake.mod': {'sections': ["
        "{'title': 'One', 'autosummary': ['keep']} ]}}\n",
    )
    before = path.read_text(encoding="utf-8")
    out = io.StringIO()
    err = io.StringIO()
    status = api_ref.main(
        ["--repo-root", str(tmp_path), "generate"],
        stdout=out,
        stderr=err,
    )
    assert status == 0
    assert path.read_text(encoding="utf-8") == before
    assert "+" in out.getvalue() and "added" in out.getvalue()

    out = io.StringIO()
    status = api_ref.main(
        ["--repo-root", str(tmp_path), "generate", "--apply"],
        stdout=out,
        stderr=err,
    )
    assert status == 0
    assert "'added'" in path.read_text(encoding="utf-8")


def test_module_import_has_no_cli_side_effects():
    assert callable(api_ref.main)
    assert callable(api_ref.load_reference)
    assert callable(api_ref.inspect_reference)


def test_stale_class_is_pruned_with_matching_autosummary(tmp_path, monkeypatch):
    class Keep:
        pass

    _fake_module(monkeypatch, "fake.mod", {"Keep": Keep}, all_names=["Keep"])
    path = _reference(
        tmp_path,
        "APIS_REFERENCE = {\n"
        " 'fake.mod': {'sections': [\n"
        "   {'title': 'Classes', 'autosummary': [\n"
        "      'Keep',\n"
        "      'Gone',\n"
        "   ], 'classes': [\n"
        "      'Keep',\n"
        "      'Gone',\n"
        "   ]},\n"
        " ]},\n"
        "}\n",
    )
    model = api_ref.load_reference(path)
    report = api_ref.inspect_reference(
        model,
        api_ref.Policy(distribution="unused", require_distribution=False),
        require_distribution=False,
    )
    assert report.modules["fake.mod"].stale == ["Gone"]
    assert report.modules["fake.mod"].stale_classes == ["Gone"]
    rendered = api_ref.render_plan(model, report)
    assert "'Gone'" not in rendered.source
    assert any("[classes]" in item for item in rendered.removed)


def test_dotted_optional_import_failure_is_unverified_not_stale(tmp_path, monkeypatch):
    package = types.ModuleType("fake.mod")
    package.__path__ = []
    package.__all__ = []
    monkeypatch.setitem(sys.modules, "fake.mod", package)
    path = _reference(
        tmp_path,
        "APIS_REFERENCE = {\n"
        " 'fake.mod': {'sections': [\n"
        "   {'title': 'Optional', 'autosummary': ['optional.Feature']},\n"
        " ]},\n"
        "}\n",
    )
    model = api_ref.load_reference(path)
    report = api_ref.inspect_reference(
        model,
        api_ref.Policy(distribution="unused", require_distribution=False),
        require_distribution=False,
    )
    result = report.modules["fake.mod"]
    assert result.stale == []
    assert result.unverified and result.unverified[0].startswith("optional.Feature:")


def test_cli_refuses_reference_outside_repository(tmp_path):
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    outside = tmp_path.parent / "outside_api_reference.py"
    outside.write_text("APIS_REFERENCE = {}\n", encoding="utf-8")
    out = io.StringIO()
    err = io.StringIO()
    status = api_ref.main(
        [
            "--repo-root",
            str(tmp_path),
            "--reference-file",
            str(outside),
            "--allow-uninstalled",
            "plan",
        ],
        stdout=out,
        stderr=err,
    )
    assert status == 2
    assert "inside the repository root" in err.getvalue()


def test_full_rebuild_source_round_trips_canonical_template(tmp_path):
    source = api_ref.build_reference_source()
    blueprint = api_ref.reference_blueprint_copy()
    rebuilt = _reference(tmp_path, source)
    model = api_ref.load_reference(rebuilt)
    assert list(model.modules) == list(blueprint["api_reference"])
    assert sum(len(item.sections) for item in model.modules.values()) == sum(
        len(item["sections"]) for item in blueprint["api_reference"].values()
    )
    assert source == api_ref.default_template_path().read_text(encoding="utf-8")
    assert "apis_reference.py.in" in source


def test_full_rebuild_can_recreate_deleted_reference(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        "[tool.scikitplot.maintenance.api_reference]\n"
        "reference_file = 'docs/source/apis_reference.py'\n"
        "distribution = 'unused'\n"
        "package_root = 'scikitplot'\n"
        "require_distribution = false\n",
        encoding="utf-8",
    )
    path = tmp_path / "docs" / "source" / "apis_reference.py"
    assert not path.exists()

    out = io.StringIO()
    err = io.StringIO()
    status = api_ref.main(
        ["--repo-root", str(tmp_path), "rebuild", "--apply"],
        stdout=out,
        stderr=err,
    )
    assert status == 0
    assert path.is_file()
    assert path.read_text(encoding="utf-8") == api_ref.build_reference_source()

    out = io.StringIO()
    status = api_ref.main(
        ["--repo-root", str(tmp_path), "rebuild", "--check"],
        stdout=out,
        stderr=err,
    )
    assert status == 0
    assert "full rebuild is clean" in out.getvalue()


def test_full_rebuild_check_detects_generated_file_drift(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        "[tool.scikitplot.maintenance.api_reference]\n"
        "reference_file = 'docs/source/apis_reference.py'\n",
        encoding="utf-8",
    )
    path = _reference(tmp_path, api_ref.build_reference_source() + "\n# local drift\n")
    out = io.StringIO()
    err = io.StringIO()
    status = api_ref.main(
        ["--repo-root", str(tmp_path), "rebuild", "--check"],
        stdout=out,
        stderr=err,
    )
    assert status == 1
    assert path.is_file()
    assert "requires a full rebuild" in out.getvalue()


@pytest.mark.parametrize(
    ("call", "module"),
    [
        ('_get_submodule("private.pkg", "a")', "private.pkg"),
        ('_get_submodule("private.pkg", "a", document_in="public")', None),
        ('_get_submodule("public", "a") + _get_submodule("private.pkg", "b")', "private.pkg"),
        ('_get_guide("private-index")', None),
        ("None", None),
    ],
)
def test_check_rejects_names_documented_outside_their_page(tmp_path, monkeypatch, call, module):
    """The index links ``public.f``; a section that documents ``private.pkg.f`` leaves it dead."""
    source = (
        "APIS_REFERENCE = {'public': {'sections': [{'title': 'One', "
        "'description': %s, 'autosummary': ['f']}]}}\n" % call
    )
    _reference(tmp_path, source)
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    monkeypatch.setattr(api_ref, "build_reference_source", lambda: source)
    out = io.StringIO()
    status = api_ref.main(["--repo-root", str(tmp_path), "rebuild", "--check"], stdout=out)
    assert status == (1 if module else 0), out.getvalue()
    assert ("ERROR public section One documents its names in %r" % module in out.getvalue()) == bool(module)
    assert "full rebuild is clean" in out.getvalue()


def test_blueprint_copy_supports_customization_without_template_mutation():
    original = api_ref.reference_blueprint_copy()["api_reference"]["scikitplot"]["short_summary"]
    blueprint = api_ref.reference_blueprint_copy()
    blueprint["api_reference"]["scikitplot"]["short_summary"] = "Custom summary."
    source = api_ref.build_reference_source(blueprint)
    assert '"short_summary": "Custom summary."' in source
    assert (
        api_ref.reference_blueprint_copy()["api_reference"]["scikitplot"]["short_summary"]
        == original
    )


def test_blueprint_validation_rejects_inheritance_class_outside_autosummary():
    blueprint = api_ref.reference_blueprint_copy()
    section = blueprint["api_reference"]["scikitplot"]["sections"][0]
    section["classes"] = ["NotDocumented"]
    with pytest.raises(api_ref.APIReferenceError, match="outside autosummary"):
        api_ref.build_reference_source(blueprint)


# --- importability (``imports``): what the documentation build imports --------

IMPORT_REFERENCE = '''
def _get_submodule(module_name, submodule_name, *, strict=True):
    """Docstring examples are not targets: _get_submodule("nope", "x")."""

APIS_REFERENCE = {
    "fakepkg": {
        "description": _get_submodule("fakepkg", "sub") + _get_submodule(
            "fakepkg", "gone", strict=False
        ),
        "sections": [{"title": "A", "autosummary": ["ok", "sub", "missing_name"]}],
    },
    "fakepkg.broken": {"sections": [{"title": "B", "autosummary": ["x", "y"]}]},
    "fakepkg.optional": {"sections": [{"title": "C", "autosummary": ["z"]}]},
    "fakepkg.capability": {"sections": [{"title": "D", "autosummary": ["feature"]}]},
    "fakepkg.thirdmod": {"sections": [{"title": "E", "autosummary": ["w"]}]},
}

DEPRECATED_APIS_REFERENCE = {"0.5": ["sub", "vanished"]}
'''

FAKE_PACKAGE = {
    "__init__.py": "def ok():\n    pass\n",
    "sub.py": "VALUE = 1\n",
    # A generated file that the build did not produce: a real error.
    "broken.py": "from . import _generated  # noqa\n",
    # An optional third-party dependency that is not installed.
    "optional.py": "import definitely_absent_dist_q7x  # noqa\nz = 1\n",
    # A tier reported absent by a CapabilityError-like ImportError.
    "capability.py": (
        "class CapabilityError(ImportError):\n"
        "    def __init__(self, message):\n"
        "        super().__init__(message)\n"
        "        self.status = 'ABSENT'\n\n"
        "def __getattr__(name):\n"
        "    if name == 'feature':\n"
        "        raise CapabilityError('feature requires flask (ABSENT)')\n"
        "    raise AttributeError(name)\n"
    ),
    # Imports an installed third-party package that is missing its own dependency.
    "thirdmod.py": "import thirdparty_q7x  # noqa\nw = 1\n",
    "raises.py": "raise ValueError('a submodule whose body fails')\n",
}


@pytest.fixture
def fake_package(tmp_path, monkeypatch):
    root = tmp_path / "site"
    package = root / "fakepkg"
    package.mkdir(parents=True)
    for name, text in FAKE_PACKAGE.items():
        (package / name).write_text(text, encoding="utf-8")
    (root / "thirdparty_q7x.py").write_text(
        "import definitely_absent_dist_q7x  # noqa\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(root))

    def ours(name):
        return name in ("fakepkg", "thirdparty_q7x") or name.startswith("fakepkg.")

    for name in [m for m in sys.modules if ours(m)]:
        monkeypatch.delitem(sys.modules, name)
    yield package
    for name in [m for m in sys.modules if ours(m)]:
        sys.modules.pop(name, None)


def _importability():
    return importlib.import_module(
        "scikitplot._build_utils.generate_apis_reference._importability"
    )


def test_a_simple_name_that_is_a_submodule_resolves(fake_package):
    # Regression: a submodule the package does not import itself was "stale",
    # so ``check`` failed although autosummary resolves it by importing it.
    package = importlib.import_module("fakepkg")
    assert api_ref._resolve_name(package, "fakepkg", "sub").VALUE == 1
    with pytest.raises(AttributeError):
        api_ref._resolve_name(package, "fakepkg", "missing_name")


def test_targets_are_read_without_executing(tmp_path):
    imp = _importability()
    model = api_ref.load_reference(_reference(tmp_path, IMPORT_REFERENCE))
    labels = [(t.kind, t.label, t.strict) for t in imp.import_targets(model, package_root="fakepkg")]
    assert labels[:2] == [("submodule", "fakepkg.sub", True), ("submodule", "fakepkg.gone", False)]
    assert ("submodule", "nope.x", True) not in labels  # docstring of the helper
    assert ("module", "fakepkg.broken", True) in labels
    assert ("name", "fakepkg.missing_name", True) in labels
    assert labels[-2:] == [("deprecated", "fakepkg.sub", True), ("deprecated", "fakepkg.vanished", True)]


def test_every_failure_is_classified(tmp_path, fake_package):
    imp = _importability()
    model = api_ref.load_reference(_reference(tmp_path, IMPORT_REFERENCE))
    report = imp.check_importability(model, package_root="fakepkg", resolve=api_ref._resolve_name)
    errors = "\n".join(report.errors)
    assert "name fakepkg.missing_name: AttributeError" in errors
    assert "module fakepkg.broken: ImportError" in errors
    assert "deprecated fakepkg.vanished: AttributeError" in errors
    assert "fakepkg.broken.x" not in errors  # a failed module is reported once
    assert "module fakepkg.thirdmod: ModuleNotFoundError" in errors  # broken install
    assert len(report.errors) == 4
    unavailable = "\n".join(report.unavailable)
    assert "module fakepkg.optional: ModuleNotFoundError" in unavailable
    assert "name fakepkg.capability.feature: CapabilityError" in unavailable
    assert len(report.unavailable) == 2
    assert report.warnings == [
        "submodule fakepkg.gone: ModuleNotFoundError: No module named 'fakepkg.gone'"
    ]
    assert report.failed() and report.failed(strict=True)


def test_unavailable_fails_only_when_strict(tmp_path, fake_package):
    imp = _importability()
    body = IMPORT_REFERENCE.replace('"missing_name"', '"ok"').replace(', "vanished"', "")
    body = body.replace('"fakepkg.broken": {"sections": [{"title": "B", "autosummary": ["x", "y"]}]},\n', "")
    body = body.replace('"fakepkg.thirdmod": {"sections": [{"title": "E", "autosummary": ["w"]}]},\n', "")
    model = api_ref.load_reference(_reference(tmp_path, body))
    report = imp.check_importability(model, package_root="fakepkg", resolve=api_ref._resolve_name)
    assert report.errors == [] and len(report.unavailable) == 2
    assert not report.failed() and report.failed(strict=True)


def test_an_installed_but_failing_dependency_is_an_error():
    imp = _importability()
    exc = ModuleNotFoundError("No module named 'pytest.nope'", name="pytest.nope")
    assert imp.classify_import_failure(exc, package_root="fakepkg") == "error"
    own = ModuleNotFoundError("x", name="fakepkg._generated")
    assert imp.classify_import_failure(own, package_root="fakepkg") == "error"
    # An absent dependency imported by the package's own code, re-raised by a
    # wrapper: classified by its cause and by where the import ran.
    own_code = {"__name__": "fakepkg.wrap"}
    exec(  # noqa: S102 - code that runs as the package's module
        "def load():\n"
        "    try:\n"
        "        import definitely_absent_dist_q7x  # noqa: F401\n"
        "    except ImportError as exc:\n"
        "        raise RuntimeError('wrapper') from exc\n",
        own_code,
    )
    with pytest.raises(RuntimeError) as info:
        own_code["load"]()
    assert imp.classify_import_failure(info.value, package_root="fakepkg") == "unavailable"
    # The same import run by third-party code is a broken install.
    with pytest.raises(RuntimeError) as info:
        exec(own_code["load"].__code__, {"__name__": "thirdparty_x"})
    assert imp.classify_import_failure(info.value, package_root="fakepkg") == "error"
    broken = ImportError("installed but failing")
    broken.status = "BROKEN"
    assert imp.classify_import_failure(broken, package_root="fakepkg") == "error"


def test_cli_imports_reports_and_exits(tmp_path, fake_package):
    package = importlib.import_module("scikitplot._build_utils.generate_apis_reference")
    (tmp_path / "pyproject.toml").write_text(
        "[tool.scikitplot.maintenance.api_reference]\n"
        'package_root = "fakepkg"\nrequire_distribution = false\n',
        encoding="utf-8",
    )
    _reference(tmp_path, IMPORT_REFERENCE)
    out = io.StringIO()
    status = package.main(["--repo-root", str(tmp_path), "imports"], stdout=out, stderr=io.StringIO())
    text = out.getvalue()
    assert status == 1
    assert "ERROR name fakepkg.missing_name" in text and "UNAVAILABLE module fakepkg.optional" in text
    assert text.rstrip().splitlines()[-1].startswith("imports: checked=")
    out = io.StringIO()
    status = package.main(
        ["--repo-root", str(tmp_path), "--module", "fakepkg.optional", "imports", "--json"],
        stdout=out, stderr=io.StringIO(),
    )
    import json  # noqa: PLC0415

    payload = json.loads(out.getvalue())
    assert status == 0 and payload["failed"] is False and payload["checked"] == 1  # z: not re-reported


def _check_body(tmp_path, body):
    imp = _importability()
    model = api_ref.load_reference(_reference(tmp_path, body))
    return imp, model


def test_a_strict_submodule_is_an_error_whatever_the_cause(tmp_path, fake_package):
    # Regression: an absent optional dependency of a strict _get_submodule
    # target was "unavailable", but conf.py raises on it and the build stops.
    imp, model = _check_body(tmp_path, (
        'APIS_REFERENCE = {"fakepkg": {"description": _get_submodule("fakepkg", "optional"),'
        ' "sections": [{"title": "A", "autosummary": ["ok"]}]}}\n'
    ))
    report = imp.check_importability(model, package_root="fakepkg", resolve=api_ref._resolve_name)
    assert report.errors and report.errors[0].startswith("submodule fakepkg.optional:")
    assert report.unavailable == []


def test_a_failed_warning_does_not_hide_the_module(tmp_path, fake_package):
    # Regression: a strict=False failure marked its module as failed, so the
    # module's own (strict) check was skipped and only a warning remained.
    imp, model = _check_body(tmp_path, (
        'APIS_REFERENCE = {\n'
        '  "fakepkg": {"description": _get_submodule("fakepkg", "broken", strict=False),'
        ' "sections": [{"title": "A", "autosummary": ["ok"]}]},\n'
        '  "fakepkg.broken": {"sections": [{"title": "B", "autosummary": ["x"]}]},\n'
        '}\n'
    ))
    report = imp.check_importability(model, package_root="fakepkg", resolve=api_ref._resolve_name)
    assert [w.split(":")[0] for w in report.warnings] == ["submodule fakepkg.broken"]
    assert [e.split(":")[0] for e in report.errors] == ["module fakepkg.broken"]


def test_the_module_filter_keeps_its_description_calls(tmp_path, fake_package):
    # Regression: --module X skipped the _get_submodule calls of X's description.
    imp, model = _check_body(tmp_path, IMPORT_REFERENCE)
    report = imp.check_importability(
        model, package_root="fakepkg", modules={"fakepkg"}, resolve=api_ref._resolve_name
    )
    assert any(w.startswith("submodule fakepkg.gone") for w in report.warnings)
    assert report.checked == 2 + 1 + 3 + 2  # calls, module, names, deprecated (root)


def test_capability_status_decides(tmp_path):
    imp = _importability()
    broken = ImportError("tier installed but failing")
    broken.status = "BROKEN"
    try:
        try:
            import definitely_absent_dist_q7x  # noqa: F401
        except ImportError:
            raise broken
    except ImportError as exc:
        # Regression: the absent module in __context__ outvoted "broken".
        assert imp.classify_import_failure(exc, package_root="fakepkg") == "error"


def test_a_submodule_whose_body_raises_is_unverified_not_a_crash(fake_package):
    package = importlib.import_module("fakepkg")
    with pytest.raises(api_ref.ResolutionUnavailable):
        api_ref._resolve_name(package, "fakepkg", "raises")
