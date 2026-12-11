# SPDX-License-Identifier: BSD-3-Clause
"""
Tests for tools/maint_tools/check_cpu_isa.py.

No build is needed: recipes are written to temporary directories, objdump
and the emulator are replaced by small scripts where a test needs exact
output, and the one test that compiles real code is skipped without a C
compiler and objdump. ``test_repository_recipes_pass`` is the gate: a
host-only CPU flag added to a build recipe fails here.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "check_cpu_isa.py"
SPEC = importlib.util.spec_from_file_location("check_cpu_isa", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

REPO = Path(__file__).resolve().parents[3]
POSIX = os.name == "posix"

#: An x86-64 ELF header: magic, 64-bit, little endian, e_machine 62.
ELF_X86_64 = b"\x7fELF\x02\x01\x01" + b"\x00" * 11 + (62).to_bytes(2, "little")
ELF_AARCH64 = b"\x7fELF\x02\x01\x01" + b"\x00" * 11 + (183).to_bytes(2, "little")

OBJDUMP_OUTPUT = textwrap.dedent(
    """\

    x.so:     file format elf64-x86-64


    Disassembly of section .text:

    0000000000001000 <plain(int)>:
        1000:\t48 8b 05 b1 bf 09 00 \tmov    0x9bfb1(%rip),%rax
        1007:\tf3 0f bc c0          \ttzcnt  %eax,%eax
        100b:\tf3 0f b8 c0          \tpopcnt %eax,%eax
        100f:\t62 f1 ff 08 7b c0    \tvcvtusi2sd %rax,%xmm0,%xmm0

    0000000000001020 <Annoy::f32_to_f16_hw(float)>:
        1020:\tc4 e3 79 1d c0 04    \tvcvtps2ph $0x4,%xmm0,%xmm0
        1026:\tc3                   \tret

    0000000000001030 <other>:
        1030:\tc5 f8 77             \tvzeroupper
        1033:\t0f 38 f0 07          \tmovbe  (%rdi),%eax
    """
)


def _policy():
    return MODULE.load_policy()


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _fake_objdump(directory: Path, output: str) -> str:
    """An executable that prints ``output`` whatever its arguments."""
    data = directory / "objdump_output.txt"
    data.write_text(output, encoding="utf-8")
    exe = directory / "objdump"
    exe.write_text(
        f"#!{sys.executable}\nimport sys\n"
        f"sys.stdout.write(open({str(data)!r}, encoding='utf-8').read())\n",
        encoding="utf-8",
    )
    exe.chmod(0o755)
    return str(exe)


class TestPolicy(unittest.TestCase):
    def test_shipped_policy_loads(self):
        policy = _policy()
        self.assertEqual(policy["schema"], 1)
        self.assertTrue(all("regex" in r for r in policy["source"]["refused"]))

    def test_malformed_policies_are_refused(self):
        good = json.loads(MODULE.DEFAULT_POLICY.read_text(encoding="utf-8"))
        cases = {
            "schema": {**good, "schema": 2},
            "reason": {**good, "source": {**good["source"],
                                          "exclude": [{"path": "x", "reason": " "}]}},
            "regex": {**good, "source": {**good["source"],
                                         "refused": [{"pattern": "(", "reason": "r"}]}},
            "missing": {k: v for k, v in good.items() if k != "binary"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, data in cases.items():
                path = _write(Path(tmp) / f"{name}.json", json.dumps(data))
                with self.subTest(name), self.assertRaises(MODULE.CheckError):
                    MODULE.load_policy(path)
            with self.assertRaises(MODULE.CheckError):
                MODULE.load_policy(Path(tmp) / "absent.json")


class TestLexers(unittest.TestCase):
    def meson(self, text):
        return list(MODULE._LEXERS["meson"](text))

    def test_meson_comments_are_not_inputs(self):
        text = "# '-march=native' in a comment\nx = ['-O3'] # '-mavx2'\n"
        self.assertEqual(self.meson(text), [(2, "'-O3'")])

    def test_meson_hash_inside_a_string_is_not_a_comment(self):
        self.assertEqual(self.meson("x = '#' + '-march=native'\n"),
                         [(1, "'#'"), (1, "'-march=native'")])

    def test_meson_multiline_and_escapes_keep_line_numbers(self):
        text = "a = '''one\n'two'\n'''\nb = 'it\\'s'\nc = '-mcpu=native'\n"
        self.assertEqual(self.meson(text),
                         [(1, "'''one\n'two'\n'''"), (4, "'it\\'s'"),
                          (5, "'-mcpu=native'")])

    def test_unterminated_string_is_an_error(self):
        for text in ("x = 'open\n", "x = '''never closed"):
            with self.subTest(text=text), self.assertRaises(MODULE.CheckError):
                self.meson(text)

    def test_toml_strings(self):
        text = ('a = "x # y"  # "-march=native"\n'
                "b = ['-mavx2', \"\"\"m\n\"\"\"]\nc = '''\nz'''\n")
        got = list(MODULE._LEXERS["toml"](text))
        self.assertEqual([s for _, s in got],
                         ['"x # y"', "'-mavx2'", '"""m\n"""', "'''\nz'''"])
        self.assertEqual([n for n, _ in got], [1, 2, 2, 4])

    def test_python_strings_ignore_comments(self):
        text = "# '-march=native'\nflags = ['-O3', \"-mavx2\"]  # '-mfma'\n"
        self.assertEqual(list(MODULE._LEXERS["python"](text)),
                         [(2, "'-O3'"), (2, '"-mavx2"')])


OPTIONS_MIN = (
    "option('cpu-baseline', type: 'string', value: 'min',\n  description: 'x')\n"
    "option('cpu-baseline-detect', type: 'feature', value: 'enabled',\n  description: 'y')\n"
)


class TestSource(unittest.TestCase):
    def run_source(self, files):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {"meson.options": OPTIONS_MIN, **files}
            for rel, text in files.items():
                if text is not None:
                    _write(root / rel, text)
            return MODULE.check_source(root, _policy())

    def test_refused_flags_are_found(self):
        report = self.run_source({
            "a/meson.build": "x = ['-march=native']\n",
            "b/setup.py": "args = ['-mavx2']\n",
            "c/pyproject.toml": 'setup-args = ["-Dc_args=-xHost"]\n',
            "d/meson.options": "y = '/arch:AVX2'\n",
            "e/meson.build": "z = ['-mtune=generic', '-O3', '-msse4.2']\n",
        })
        self.assertFalse(report["ok"])
        self.assertEqual(sorted(v["path"] for v in report["violations"]),
                         ["a/meson.build", "b/setup.py", "c/pyproject.toml",
                          "d/meson.options"])
        self.assertEqual(report["scanned"], 6)

    def test_a_published_baseline_other_than_min_is_refused(self):
        report = self.run_source({
            "a/pyproject.toml": 'setup-args = ["-Dcpu-baseline=native"]\n',
            "b/pyproject.toml": 'setup-args = ["-Dcpu-baseline=min+avx2"]\n',
            "c/pyproject.toml": 'setup-args = ["-Dcpu-baseline=min", "-Dcpu-baseline-detect=auto"]\n',
        })
        self.assertEqual(sorted(v["path"] for v in report["violations"]),
                         ["a/pyproject.toml", "b/pyproject.toml"])

    def test_the_option_default_is_min(self):
        native = "# value: 'min'\noption('cpu-baseline', type: 'string', value: 'native')\n"
        report = self.run_source({"meson.options": native})
        self.assertEqual([(v["path"], v["line"]) for v in report["violations"]],
                         [("meson.options", 2)])
        missing = self.run_source({"meson.options": None, "x/meson.build": "a = '-O3'\n"})
        self.assertIn("meson.options", missing["errors"][0])
        twice = self.run_source({"meson.options": OPTIONS_MIN * 2})
        self.assertIn("no single option", twice["errors"][0])

    def test_baseline_detection_stays_enabled(self):
        auto = OPTIONS_MIN.replace("value: 'enabled'", "value: 'auto'")
        report = self.run_source({"meson.options": auto})
        self.assertEqual([(v["path"], v["literal"]) for v in report["violations"]],
                         [("meson.options", "cpu-baseline-detect default 'auto'")])
        self.assertTrue(self.run_source({})["ok"])

    def test_option_default_reads_code_not_comments(self):
        text = ("# option('cpu-baseline', value: 'native')\n"
                "option('cpu-baseline', type: 'string', value: 'min', description: 'a # b')\n")
        self.assertEqual(MODULE.option_default(text, "cpu-baseline"), "min")
        self.assertIsNone(MODULE.option_default(text, "cpu-dispatch"))

    def test_owners_pruned_dirs_and_comments_pass(self):
        report = self.run_source({
            "meson_cpu/x86/meson.build": "a = ['-march=x86-64-v3']\n",
            "build/meson.build": "a = ['-march=native']\n",
            "maintenances/x/_backup/setup.py": "a = ['-march=native']\n",
            "scikitplot/meson.build": "# -march=native\na = '-O3'\n",
        })
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["scanned"], 2)

    def test_unreadable_recipe_and_empty_tree_are_errors(self):
        self.assertEqual(self.run_source({"meson.build": "x = 'open\n"})["errors"][0][:11],
                         "meson.build")
        self.assertTrue(self.run_source({"meson.options": None, "README.md": "x"})["errors"])

    def test_repository_recipes_pass(self):
        report = MODULE.check_source(REPO, _policy())
        self.assertEqual(report["violations"], [])
        self.assertEqual(report["errors"], [])
        self.assertGreater(report["scanned"], 10)


class TestWithinBaseline(unittest.TestCase):
    CASES = [
        ("vex", "vaddps %ymm0,%ymm1,%ymm2", {"X86_V2": False, "X86_V3": True, "X86_V4": True}),
        ("evex", "vmovups (%rax),%zmm0", {"X86_V2": False, "X86_V3": False, "X86_V4": True}),
        ("xop", "vpcmov %xmm0,%xmm1,%xmm2,%xmm3", {"X86_V2": False, "X86_V3": False, "X86_V4": False}),
        ("ext", "movbe  (%rdi),%eax", {"X86_V2": False, "X86_V3": True, "X86_V4": True}),
        ("ext", "lzcnt  %eax,%eax", {"X86_V2": False, "X86_V3": True, "X86_V4": True}),
        ("ext", "lock movbe (%rdi),%eax", {"X86_V2": False, "X86_V3": True, "X86_V4": True}),
        ("ext", "aesenc %xmm1,%xmm0", {"X86_V2": False, "X86_V3": False, "X86_V4": False}),
        ("ext", "sha256rnds2 %xmm0,%xmm1", {"X86_V2": False, "X86_V3": False, "X86_V4": False}),
        ("ext", "", {"X86_V2": False, "X86_V3": False, "X86_V4": False}),
    ]

    def test_cases(self):
        for kind, text, expected in self.CASES:
            for level, allowed in expected.items():
                with self.subTest(kind=kind, text=text, level=level):
                    self.assertIs(MODULE.within_baseline(kind, text, level), allowed)

    def test_every_level_is_known_and_an_unknown_one_refused(self):
        self.assertEqual(sorted(MODULE.BASELINE_ALLOWS), ["X86_V2", "X86_V3", "X86_V4"])
        with self.assertRaisesRegex(MODULE.CheckError, "unknown baseline 'native'"):
            MODULE.within_baseline("vex", "x", "native")


class TestClassify(unittest.TestCase):
    CASES = [
        ("62 f1 ff 08 7b c0", "vcvtusi2sd %rax,%xmm0,%xmm0", "evex"),
        ("67 62 f1 7c 48 10 00", "vmovups (%eax),%zmm0", "evex"),
        ("c5 f8 77", "vzeroupper", "vex"),
        ("c4 e2 7d 18 05 00 00 00 00", "vbroadcastss 0x0(%rip),%ymm0", "vex"),
        ("8f e9 78 81 c0", "vfrczps %xmm0,%xmm0", "xop"),
        ("8f 00", "pop (%rax)", None),
        ("0f 38 f0 07", "movbe (%rdi),%eax", "ext"),
        ("f3 0f bd c0", "lzcnt %eax,%eax", "ext"),
        ("66 0f 38 dc c1", "aesenc %xmm1,%xmm0", "ext"),
        ("f3 0f bc c0", "tzcnt %eax,%eax", None),
        ("f3 0f b8 c0", "popcnt %eax,%eax", None),
        ("66 0f 38 17 c1", "ptest %xmm1,%xmm0", None),
        ("0f 01 d0", "xgetbv", None),
        ("48 8b 05 b1 bf 09 00", "mov 0x9bfb1(%rip),%rax", None),
        ("f0 48 0f c7 0f", "lock cmpxchg16b (%rdi)", None),
    ]

    def test_cases(self):
        for raw, text, want in self.CASES:
            with self.subTest(text=text):
                self.assertEqual(MODULE.classify(bytes.fromhex(raw.replace(" ", "")),
                                                 text), want)


@unittest.skipUnless(POSIX, "uses an executable script in place of objdump")
class TestBinary(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        fake = _fake_objdump(self.root, OBJDUMP_OUTPUT)
        patcher = mock.patch.object(MODULE, "_objdump", return_value=fake)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

    def test_scan_counts_classes_and_allows_dispatched_symbols(self):
        result = MODULE.scan_object(Path("x.so"), _policy(), MODULE._objdump())
        self.assertEqual(result["counts"], {"evex": 1, "vex": 1, "ext": 1})
        self.assertEqual(result["dispatched"], {"vex": 1})
        self.assertEqual([s["symbol"] for s in result["samples"]],
                         ["plain(int)", "other", "other"])
        self.assertFalse(result["ok"])

    def test_multi_targets_functions_are_dispatched_the_baseline_is_not(self):
        output = textwrap.dedent(
            """\
            0000000000001000 <annoy_simd_dot_f32_X86_V4>:
                1000:\t62 f1 7c 48 10 00    \tvmovups (%rax),%zmm0
            0000000000001010 <annoy_simd_dot_f32_X86_V3.part.0>:
                1010:\tc5 f8 77             \tvzeroupper
            0000000000001020 <annoy_simd_dot_f32>:
                1020:\tc5 f8 77             \tvzeroupper
            """
        )
        sub = self.root / "sub"
        sub.mkdir()
        exe = _fake_objdump(sub, output)
        result = MODULE.scan_object(Path("x.so"), _policy(), exe)
        self.assertEqual(result["dispatched"], {"evex": 1, "vex": 1})
        self.assertEqual(result["counts"], {"vex": 1})
        self.assertEqual(result["samples"][0]["symbol"], "annoy_simd_dot_f32")

    def test_a_declared_baseline_allows_its_own_instructions(self):
        exe = MODULE._objdump()
        v3 = MODULE.scan_object(Path("x.so"), _policy(), exe, "X86_V3")
        self.assertEqual(v3["counts"], {"evex": 1})
        self.assertEqual(v3["within_baseline"], {"vex": 1, "ext": 1})
        self.assertFalse(v3["ok"])
        v4 = MODULE.scan_object(Path("x.so"), _policy(), exe, "X86_V4")
        self.assertEqual((v4["counts"], v4["ok"]), ({}, True))
        self.assertEqual(v4["within_baseline"], {"evex": 1, "vex": 1, "ext": 1})
        # The default is the wheels' x86-64-v2, and its report has no extra key.
        v2 = MODULE.scan_object(Path("x.so"), _policy(), exe)
        self.assertNotIn("within_baseline", v2)

    def test_check_binary_reports_the_declared_baseline(self):
        so = self.root / "pkg" / "m.so"
        so.parent.mkdir()
        so.write_bytes(ELF_X86_64)
        report = MODULE.check_binary([so.parent], _policy(), "X86_V4")
        self.assertTrue(report["ok"])
        self.assertEqual(report["declared_baseline"], "X86_V4")
        self.assertNotIn("declared_baseline", MODULE.check_binary([so.parent], _policy()))
        with self.assertRaisesRegex(MODULE.CheckError, "unknown baseline"):
            MODULE.check_binary([so.parent], _policy(), "X86_V9")

    def test_an_objdump_failure_is_an_error_not_a_pass(self):
        exe = self.root / "objdump_fails"
        exe.write_text(f"#!{sys.executable}\nimport sys\n"
                       "sys.stderr.write('not recognised')\nsys.exit(1)\n", encoding="utf-8")
        exe.chmod(0o755)
        with self.assertRaisesRegex(MODULE.CheckError, "not recognised"):
            MODULE.scan_object(Path("x.so"), _policy(), str(exe))

    def test_elf_machine(self):
        self.assertEqual(MODULE.elf_machine(_write_bytes(self.root / "a.so", ELF_X86_64)), 62)
        self.assertEqual(MODULE.elf_machine(_write_bytes(self.root / "b.so", ELF_AARCH64)), 183)
        self.assertIsNone(MODULE.elf_machine(_write_bytes(self.root / "c.so", b"MZ")))
        self.assertIsNone(MODULE.elf_machine(self.root / "absent.so"))

    def test_wheel_skips_bundled_and_foreign_objects(self):
        whl = self.root / "pkg-1-cp313-cp313-linux_x86_64.whl"
        with zipfile.ZipFile(whl, "w") as zf:
            zf.writestr("pkg/_ext.cpython-313-x86_64-linux-gnu.so", ELF_X86_64)
            zf.writestr("pkg.libs/libopenblas.so.0", ELF_X86_64)
            zf.writestr("pkg/_arm.so", ELF_AARCH64)
            zf.writestr("pkg/__init__.py", "")
        report = MODULE.check_binary([whl], _policy())
        status = {f["path"].split(":", 1)[1]: f["status"] for f in report["files"]}
        self.assertEqual(status, {"pkg.libs/libopenblas.so.0": "skipped",
                                  "pkg/_arm.so": "skipped",
                                  "pkg/_ext.cpython-313-x86_64-linux-gnu.so": "fail"})
        self.assertEqual(report["scanned"], 1)
        self.assertFalse(report["ok"])

    def test_nothing_scanned_never_passes(self):
        _write_bytes(self.root / "pkg" / "_arm.so", ELF_AARCH64)
        with self.assertRaises(MODULE.CheckError):
            MODULE.check_binary([self.root / "pkg"], _policy())
        with self.assertRaises(MODULE.CheckError):
            MODULE.check_binary([self.root / "absent"], _policy())

    def test_extension_module_names(self):
        pkg = self.root / "pkg"
        _write_bytes(pkg / "a" / "b" / "c.cpython-313-x86_64-linux-gnu.so", ELF_X86_64)
        _write_bytes(pkg / "d.abi3.so", ELF_X86_64)
        _write_bytes(pkg / "x.libs" / "dep.so", ELF_X86_64)
        _write_bytes(pkg / "notelf.so", b"text")
        self.assertEqual(MODULE.extension_modules(pkg, _policy()), ["pkg.a.b.c", "pkg.d"])


def _write_bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@unittest.skipUnless(POSIX, "signals and executable scripts")
class TestSmoke(unittest.TestCase):
    EMULATOR = textwrap.dedent(
        """\
        import os, signal, sys
        module = sys.argv[-1]
        if module == "sigill_mod":
            os.kill(os.getpid(), signal.SIGILL)
        if module == "regress_mod":
            sys.exit(3)
        if module == "control_mod" and os.environ.get("EMU_OK") != "1":
            sys.exit(4)
        os.execv(sys.argv[1], sys.argv[1:])
        """
    )

    def test_verdicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("ok_mod", "sigill_mod", "regress_mod"):
                _write(root / f"{name}.py", "")
            emu = _write(root / "emu.py", self.EMULATOR)
            env = {**os.environ, "PYTHONPATH": str(root)}
            with mock.patch.dict(os.environ, env):
                report = MODULE.check_smoke(
                    ["ok_mod", "sigill_mod", "regress_mod", "absent_mod"],
                    [sys.executable, str(emu)], sys.executable, 60.0)
        verdicts = {m["module"]: m["verdict"] for m in report["modules"]}
        self.assertEqual(verdicts, {"ok_mod": "ok", "sigill_mod": "sigill",
                                    "regress_mod": "regression", "absent_mod": "broken"})
        self.assertFalse(report["ok"])

    def test_broken_fails_unless_allowed_and_all_broken_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            emu_py = _write(Path(tmp) / "emu.py", self.EMULATOR)
            emu = [sys.executable, str(emu_py)]
            strict = MODULE.check_smoke(["json", "absent_mod"], emu, sys.executable, 60.0)
            lenient = MODULE.check_smoke(["json", "absent_mod"], emu, sys.executable, 60.0,
                                         allow_broken=True)
            with self.assertRaisesRegex(MODULE.CheckError, "nothing was checked"):
                MODULE.check_smoke(["absent_mod"], emu, sys.executable, 60.0,
                                   allow_broken=True)
        self.assertFalse(strict["ok"])
        self.assertTrue(lenient["ok"])

    def test_the_working_directory_never_shadows_the_package(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as cwd:
            emu = [sys.executable, str(_write(Path(tmp) / "emu.py", self.EMULATOR))]
            _write(Path(cwd) / "shadow_mod.py", "")
            here = os.getcwd()
            os.chdir(cwd)
            try:
                report = MODULE.check_smoke(["shadow_mod", "json"], emu, sys.executable,
                                            60.0, allow_broken=True)
            finally:
                os.chdir(here)
        self.assertEqual(report["modules"][0]["verdict"], "broken")

    def test_controls_must_import_under_the_emulator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "control_mod.py", "")
            emu = [sys.executable, str(_write(root / "emu.py", self.EMULATOR))]
            with mock.patch.dict(os.environ, {"PYTHONPATH": str(root)}):
                with self.assertRaisesRegex(MODULE.CheckError, "control 'control_mod'"):
                    MODULE.check_smoke(["json"], emu, sys.executable, 60.0,
                                       controls=["control_mod"])
                report = MODULE.check_smoke(["json"], emu, sys.executable, 60.0,
                                            controls=["control_mod"],
                                            emulator_env={"EMU_OK": "1"})
        self.assertTrue(report["ok"])
        self.assertEqual(report["emulator_env"], {"EMU_OK": "1"})

    def test_bad_emulator_env_is_an_error(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = MODULE.main(["smoke", "--package", "json", "--emulator", "x",
                                "--emulator-env", "NOEQUALS"])
        self.assertEqual(code, 2)
        self.assertIn("KEY=VALUE", err.getvalue())

    def test_refuses_to_check_nothing(self):
        with self.assertRaises(MODULE.CheckError):
            MODULE.check_smoke([], [sys.executable], sys.executable, 1.0)
        with self.assertRaises(MODULE.CheckError):
            MODULE.check_smoke(["json"], ["no-such-emulator-xyz"], sys.executable, 1.0)

    def test_sigill_return_codes(self):
        self.assertEqual(MODULE._SIGILL_CODES, {-signal.SIGILL, 128 + signal.SIGILL})


class TestMain(unittest.TestCase):
    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = MODULE.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_source_json_on_the_repository(self):
        code, out, _ = self.run_main(["source", "--root", str(REPO), "--json"])
        self.assertEqual(code, 0, out)
        data = json.loads(out)
        self.assertEqual((data["version"], data["command"], data["ok"]), (1, "source", True))

    def test_source_violation_and_error_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write(Path(tmp) / "meson.options", OPTIONS_MIN)
            _write(Path(tmp) / "meson.build", "x = '-march=native'\n")
            self.assertEqual(self.run_main(["source", "--root", tmp])[0], 1)
            _write(Path(tmp) / "meson.build", "x = 'open\n")
            self.assertEqual(self.run_main(["source", "--root", tmp])[0], 2)

    def test_binary_needs_a_target(self):
        code, _, err = self.run_main(["binary"])
        self.assertEqual(code, 2)
        self.assertIn("give a PATH", err)

    def test_package_dir_asks_the_given_interpreter(self):
        here = MODULE.package_dir("json")
        self.assertEqual(MODULE.package_dir("json", sys.executable), here)
        with self.assertRaisesRegex(MODULE.CheckError, "not installed for"):
            MODULE.package_dir("no_such_pkg_xyz", sys.executable)

    def test_missing_package_is_an_error(self):
        code, _, err = self.run_main(["binary", "--package", "no_such_pkg_xyz"])
        self.assertEqual(code, 2)
        self.assertIn("not installed", err)


@unittest.skipUnless(
    POSIX and shutil.which("cc") and shutil.which("objdump")
    and os.uname().machine == "x86_64",
    "needs a C compiler and objdump on x86-64",
)
class TestRealCompiler(unittest.TestCase):
    """Compile one loop twice: only the -mavx2 build is refused."""

    SOURCE = ("void add(float *a, const float *b, int n)"
              "{ for (int i = 0; i < n; ++i) a[i] += b[i]; }\n")

    def build(self, tmp: Path, name: str, *flags: str) -> Path:
        src = _write(tmp / "k.c", self.SOURCE)
        out = tmp / f"{name}.so"
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", *flags, str(src), "-o", str(out)],
                       check=True)
        return out

    def test_baseline_passes_and_avx2_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base = self.build(tmp_path, "base", "-march=x86-64-v2")
            avx2 = self.build(tmp_path, "avx2", "-march=x86-64-v2", "-mavx2")
            report = MODULE.check_binary([base, avx2], _policy())
        status = {Path(f["path"]).name: f["status"] for f in report["files"]}
        self.assertEqual(status, {"base.so": "pass", "avx2.so": "fail"})


if __name__ == "__main__":
    unittest.main()
