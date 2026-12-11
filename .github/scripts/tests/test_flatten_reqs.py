# .github/scripts/tests/test_flatten_reqs.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for flatten_reqs.py environment-only markers and the committed policy."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flatten_reqs import (  # noqa: E402
    _build_marker_env,
    canonical_name,
    env_marker_for,
    load_env_markers,
    validate_and_write,
)

REPOSITORY = Path(__file__).resolve().parents[3]
POLICY = REPOSITORY / "docker" / "environments.json"
SCRIPT = REPOSITORY / ".github" / "scripts" / "flatten_reqs.py"

try:
    import packaging  # noqa: F401

    HAVE_PACKAGING = True
except ImportError:  # pragma: no cover - CI images ship packaging
    HAVE_PACKAGING = False


def _policy(folder: Path, env_markers: object) -> Path:
    path = folder / "policy.json"
    path.write_text(json.dumps({"env_markers": env_markers}), encoding="utf-8")
    return path


class TestLoadEnvMarkers(unittest.TestCase):
    def test_reads_and_normalizes_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _policy(
                Path(tmp),
                {"Foo_Bar": {"marker": ' python_version >= "3.10" ', "reason": "x"}},
            )
            self.assertEqual(
                load_env_markers(str(path)), {"foo-bar": 'python_version >= "3.10"'}
            )

    def test_rejects_bad_shapes(self):
        cases = {
            "not an object": [],
            "missing marker": {"a": {"reason": "x"}},
            "missing reason": {"a": {"marker": 'python_version >= "3.10"'}},
            "blank reason": {"a": {"marker": 'python_version >= "3.10"', "reason": " "}},
            "duplicate after normalizing": {
                "a_b": {"marker": 'python_version >= "3.10"', "reason": "x"},
                "A-B": {"marker": 'python_version >= "3.10"', "reason": "x"},
            },
        }
        for label, raw in cases.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError):
                    load_env_markers(str(_policy(Path(tmp), raw)))

    @unittest.skipUnless(HAVE_PACKAGING, "needs packaging")
    def test_rejects_unparsable_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _policy(Path(tmp), {"a": {"marker": "python_version >>", "reason": "x"}})
            with self.assertRaises(ValueError):
                load_env_markers(str(path))


class TestEnvMarkerFor(unittest.TestCase):
    MARKERS = {"mcp": 'python_version >= "3.10"'}

    def test_matches_name_with_extras_specifiers_and_marker(self):
        for line in (
            "mcp",
            "mcp>=2.0.0,<3",
            "MCP[cli]>=2; sys_platform != 'win32'  # why",
            "  mcp ~= 2.1",
        ):
            with self.subTest(line=line):
                self.assertEqual(env_marker_for(line, self.MARKERS), self.MARKERS["mcp"])

    def test_other_names_and_prefixes_do_not_match(self):
        for line in ("mcpx>=1", "fastmcp", "numpy", "-r mcp.txt", ""):
            with self.subTest(line=line):
                self.assertIsNone(env_marker_for(line, self.MARKERS))

    def test_canonical_name(self):
        self.assertEqual(canonical_name("Zope.Interface__x"), "zope-interface-x")


@unittest.skipUnless(HAVE_PACKAGING, "needs packaging")
class TestValidateAndWrite(unittest.TestCase):
    TEXT = "numpy>=1.23\nmcp>=2.0.0,<3  # sdk\ntomli; python_version < '3.11'\n"
    MARKERS = {"mcp": 'python_version >= "3.10"'}

    def _run(self, version: str, markers):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.txt"
            out = Path(tmp) / "out.txt"
            src.write_text(self.TEXT, encoding="utf-8")
            errors = validate_and_write(
                str(src), str(out), "dev", _build_marker_env(version), markers
            )
            self.assertEqual(errors, [])
            return out.read_text(encoding="utf-8").splitlines()

    def test_drops_line_where_env_marker_is_false(self):
        self.assertEqual(
            self._run("3.9", self.MARKERS), ["numpy>=1.23", "tomli; python_version < '3.11'"]
        )

    def test_true_env_marker_leaves_output_identical(self):
        for version in ("3.10", "3.13"):
            with self.subTest(version=version):
                self.assertEqual(self._run(version, self.MARKERS), self._run(version, None))

    def test_line_text_never_carries_the_env_marker(self):
        self.assertTrue(all("3.10" not in line for line in self._run("3.12", self.MARKERS)))


class TestCommittedPolicy(unittest.TestCase):
    def test_policy_loads(self):
        markers = load_env_markers(str(POLICY))
        self.assertIn("mcp", markers)

    @unittest.skipUnless(HAVE_PACKAGING, "needs packaging")
    def test_cli_accepts_flag_and_rejects_bad_usage(self):
        req = REPOSITORY / "requirements"
        with tempfile.TemporaryDirectory() as tmp:
            base = [sys.executable, str(SCRIPT), str(req / "default.txt"), str(req / "all.txt")]
            outs = [str(Path(tmp) / "r.txt"), str(Path(tmp) / "d.txt")]
            ok = subprocess.run(
                [*base, *outs, "3.9", "--env-markers", str(POLICY)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)
            dev = (Path(tmp) / "d.txt").read_text(encoding="utf-8").splitlines()
            self.assertFalse(any(line.startswith("mcp") for line in dev))
            for extra in (["--env-markers"], ["--bogus", str(POLICY)]):
                with self.subTest(extra=extra):
                    bad = subprocess.run(
                        [*base, *outs, "3.9", *extra],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(bad.returncode, 1)
            missing = subprocess.run(
                [*base, *outs, "3.9", "--env-markers", str(Path(tmp) / "none.json")],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(missing.returncode, 1)
            self.assertIn("--env-markers", missing.stderr)


if __name__ == "__main__":
    unittest.main()
