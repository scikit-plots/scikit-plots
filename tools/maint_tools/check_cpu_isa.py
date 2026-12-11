#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""
Keep every compiled extension inside the CPU baseline, at three levels.

Why this exists
---------------
A wheel says which operating system and Python it needs, never which CPU
instructions. The extensions were once compiled with an unconditional
``-march=native``: the compiler then used the build machine's newest
instructions anywhere, even for plain scalar code (an unsigned-to-double
conversion in Annoy became the AVX-512 ``vcvtusi2sd``), and importing the
wheel on a CPU without them ended the process with SIGILL ("Illegal
instruction", return code -4, a dead notebook kernel). The baseline now
belongs to ``meson_cpu`` (``-Dcpu-baseline``, default ``min``, x86-64-v2 on
x86_64, as for NumPy's own wheels), and faster code is chosen at run time.
This helper keeps it so:

``source``
    Reads the build recipes (``meson.build``, ``meson.options``,
    ``setup.py``, ``pyproject.toml``) and refuses a flag that raises the
    instruction set of a whole target (``-march=``, ``-mcpu=``, ``-mavx2``,
    ``-xHost``, ``/arch:AVX2``, ``-Dcpu-baseline=native`` ...) outside the
    files that own the baseline, and a default of ``cpu-baseline`` other
    than ``min`` in ``meson.options``. Needs nothing installed; runs in a
    second.
``binary``
    Disassembles built x86-64 ELF extensions (``.so`` files, a directory or
    a ``.whl``) with ``objdump`` and refuses an instruction above the
    baseline, except in functions the policy names as dispatched at run
    time.
``smoke``
    Imports every extension module of an installed package natively and
    then under an emulator that models a baseline CPU (``qemu-x86_64 -cpu
    Nehalem``); a module that imports natively and dies under emulation
    fails.

The policy is ``cpu_isa_policy.json`` next to this file.

Usage
-----
::

    python tools/maint_tools/check_cpu_isa.py source [--json]
    python tools/maint_tools/check_cpu_isa.py binary PATH... [--json]
    python tools/maint_tools/check_cpu_isa.py binary --package scikitplot
    python tools/maint_tools/check_cpu_isa.py smoke --package scikitplot \\
        --emulator "qemu-x86_64 -cpu Nehalem" --control numpy \\
        --emulator-env OPENBLAS_CORETYPE=Nehalem [--json]

Exit status: 0 pass, 1 a violation, 2 the check could not run (unreadable
policy or file, ``objdump`` or the emulator missing, nothing to scan). A
gate that scanned nothing never passes.

Notes
-----
**User notes.** A source build is compiled for the baseline too. For the
fastest code on the machine that runs it, build with
``pip install . -Csetup-args=-Dcpu-baseline=native``; such a build must
not be copied to another CPU (a Docker image built on one machine and run
on another is the usual way this goes wrong).

**What ``binary`` counts as above x86-64-v2**, by the instruction bytes
(exact in 64-bit mode, where ``0xC4``/``0xC5`` can only start a VEX prefix
and ``0x62`` only an EVEX prefix):

* ``vex``: any VEX-encoded instruction (AVX, AVX2, FMA, F16C, BMI1/2, and
  the VEX forms of later extensions); needs at least AVX.
* ``evex``: any EVEX-encoded instruction; needs at least AVX-512F.
* ``xop``: AMD XOP/FMA4/TBM (``0x8F`` with a map number of 8 or more).
* ``ext``: these legacy-encoded mnemonics, listed explicitly:
  ``EXT_MNEMONICS`` (MOVBE, LZCNT, ADX, AES-NI, PCLMULQDQ, SHA, RDRAND,
  RDSEED, GFNI, CLFLUSHOPT, CLWB, AMD SSE4a and CLZERO, MOVDIRI,
  MOVDIR64B, RDPID, SERIALIZE).

**A declared baseline above x86-64-v2.** ``binary --baseline X86_V3``
(or ``X86_V4``) checks a build against the baseline it declares
(``scikitplot.show_runtime(mode="dict")["baseline"]``), not against the
wheels' x86-64-v2: a source build on a toolchain whose compiler defaults to
x86-64-v3 (GCC 15 on Ubuntu 26.04, configured ``--with-arch-64=x86-64-v3``)
declares X86_V3 with ``meson.options``' ``cpu-baseline-detect=enabled``.
:data:`BASELINE_ALLOWS` lists what each level adds. The classes are by
encoding, so the check is coarser above x86-64-v2: at X86_V3 any VEX
instruction passes, also the VEX form of a later extension (VAES, AVX-VNNI);
at X86_V4 any EVEX instruction, also AVX512_ICL's. Wheels are always checked
at X86_V2, the default.

``tzcnt`` is not counted: GCC emits ``rep bsf`` for generic x86-64 on
purpose (equal to ``bsf`` for a non-zero input on older CPUs), and objdump
prints those bytes as ``tzcnt``. ``xgetbv`` and ``cpuid`` are not counted:
they are how run-time detection asks the CPU.

**What ``source`` reads.** Only string literals, found by each format's
own lexical rules: Python by :mod:`tokenize`; Meson (single quotes with
escapes, triple single quotes without) and TOML (basic and literal
strings, single-line and multi-line) by a small scanner. A flag in a comment is
documentation, not a build input. Workflow YAML and shell scripts are not
read (no exact parser without a dependency); a ``CFLAGS`` set there still
reaches the binary, which ``binary`` and ``smoke`` check.

**Developer notes.** A function compiled for more than the baseline on
purpose (``__attribute__((target(...)))`` behind a CPUID check, NumPy's
``multi_targets``) is added to ``binary.dispatched_symbols`` with the
reason; its instructions are then reported as ``dispatched`` and allowed.
A recipe that must set a CPU flag is added to ``source.exclude`` with the
reason. The module imports nothing from the package at import time and
runs on Python 3.8.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import tokenize
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

REPORT_VERSION = 1
HERE = Path(__file__).resolve().parent
DEFAULT_POLICY = HERE / "cpu_isa_policy.json"
DEFAULT_ROOT = HERE.parents[1]

#: Recipe file names read by ``source`` and the lexer each one uses.
RECIPES = {
    "meson.build": "meson",
    "meson.options": "meson",
    "meson_options.txt": "meson",
    "setup.py": "python",
    "pyproject.toml": "toml",
}

#: Legacy-encoded mnemonics above x86-64-v2 (see the module Notes).
EXT_MNEMONICS = frozenset(
    {
        "movbe",
        "lzcnt",
        "adcx",
        "adox",
        "aesenc",
        "aesenclast",
        "aesdec",
        "aesdeclast",
        "aesimc",
        "aeskeygenassist",
        "pclmulqdq",
        "sha1rnds4",
        "sha1nexte",
        "sha1msg1",
        "sha1msg2",
        "sha256rnds2",
        "sha256msg1",
        "sha256msg2",
        "rdrand",
        "rdseed",
        "gf2p8mulb",
        "gf2p8affineqb",
        "gf2p8affineinvqb",
        "clflushopt",
        "clwb",
        "clzero",
        "extrq",
        "insertq",
        "movntsd",
        "movntss",
        "movdiri",
        "movdir64b",
        "rdpid",
        "serialize",
    }
)

#: What a declared baseline (meson_cpu's group names) allows above
#: x86-64-v2: instruction classes, and ``ext`` mnemonics of that level.
#: XOP is AMD-only and in no level.
BASELINE_ALLOWS: Dict[str, Dict[str, frozenset]] = {
    "X86_V2": {"classes": frozenset(), "ext": frozenset()},
    "X86_V3": {"classes": frozenset({"vex"}), "ext": frozenset({"movbe", "lzcnt"})},
    "X86_V4": {"classes": frozenset({"vex", "evex"}),
               "ext": frozenset({"movbe", "lzcnt"})},
}


def within_baseline(kind: str, text: str, baseline: str = "X86_V2") -> bool:
    """
    Return whether an instruction above x86-64-v2 is part of ``baseline``.

    Parameters
    ----------
    kind : str
        :func:`classify`'s class.
    text : str
        Mnemonic and operands, as objdump prints them.
    baseline : str, optional
        A key of :data:`BASELINE_ALLOWS`.

    Returns
    -------
    bool

    Raises
    ------
    CheckError
        ``baseline`` is not a key of :data:`BASELINE_ALLOWS`.
    """
    if baseline not in BASELINE_ALLOWS:
        raise CheckError(f"unknown baseline {baseline!r}; one of "
                         f"{', '.join(sorted(BASELINE_ALLOWS))}")
    allows = BASELINE_ALLOWS[baseline]
    if kind == "ext":
        words = [w for w in text.split() if w not in _MNEMONIC_PREFIXES]
        return bool(words) and words[0].split(".")[0] in allows["ext"]
    return kind in allows["classes"]


#: Bytes that may come before the opcode or the VEX/EVEX/XOP prefix.
_LEGACY_PREFIXES = frozenset(
    {0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x66, 0x67, 0xF0, 0xF2, 0xF3}
)
#: Words objdump prints before a mnemonic.
_MNEMONIC_PREFIXES = frozenset(
    {"lock", "rep", "repz", "repe", "repnz", "repne", "bnd", "notrack",
     "data16", "data32", "addr16", "addr32", "cs", "ds", "es", "fs", "gs",
     "ss", "rex", "rex.w", "{vex}", "{vex3}", "{evex}", "xacquire", "xrelease"}
)
_INSN_RE = re.compile(r"^\s*([0-9a-f]+):\t([0-9a-f]{2}(?: [0-9a-f]{2})*)\s*\t(.*?)\s*$")
_SYMBOL_RE = re.compile(r"^[0-9a-f]+ <(.*)>:\s*$")
_EM_X86_64 = 62
_SIGILL_CODES = frozenset({-signal.SIGILL, 128 + signal.SIGILL})
SAMPLES_PER_FILE = 5


class CheckError(Exception):
    """The check could not run (exit status 2)."""


# --------------------------------------------------------------------------
# policy
# --------------------------------------------------------------------------


def load_policy(path: Path = DEFAULT_POLICY) -> Dict[str, Any]:
    """
    Read and validate the policy file.

    Parameters
    ----------
    path : pathlib.Path, default=DEFAULT_POLICY
        ``cpu_isa_policy.json``.

    Returns
    -------
    dict
        The policy, with every ``pattern`` compiled into ``regex``.

    Raises
    ------
    CheckError
        The file is unreadable, not schema 1, or a pattern does not compile.
    """
    try:
        policy = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CheckError(f"cannot read policy {path}: {exc}") from exc
    if not isinstance(policy, dict) or policy.get("schema") != 1:
        raise CheckError(f"{path}: expected an object with \"schema\": 1")
    try:
        source, binary = policy["source"], policy["binary"]
        groups = (source["exclude"], source["refused"], source["options"],
                  binary["dispatched_symbols"])
        for group in groups:
            for entry in group:
                if not str(entry.get("reason", "")).strip():
                    raise CheckError(f"{path}: every entry needs a reason: {entry}")
        for entry in source["refused"] + binary["dispatched_symbols"]:
            entry["regex"] = re.compile(entry["pattern"])
        for key in ("prune_dirs",):
            if not all(isinstance(x, str) for x in source[key]):
                raise CheckError(f"{path}: source.{key} must be a list of names")
        for rule in source["options"]:
            if not (isinstance(rule["file"], str) and isinstance(rule["name"], str)
                    and rule["allowed"] and all(isinstance(x, str) for x in rule["allowed"])):
                raise CheckError(f"{path}: malformed source.options entry {rule}")
        if not all(isinstance(x, str) for x in binary["skip_dir_suffixes"]):
            raise CheckError(f"{path}: binary.skip_dir_suffixes must be strings")
    except (KeyError, TypeError, AttributeError) as exc:
        raise CheckError(f"{path}: malformed policy ({exc!r})") from exc
    except re.error as exc:
        raise CheckError(f"{path}: a pattern does not compile: {exc}") from exc
    return policy


# --------------------------------------------------------------------------
# source
# --------------------------------------------------------------------------


def _python_strings(text: str) -> Iterator[Tuple[int, str]]:
    """Yield ``(line, literal)`` for every string token of Python source."""
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.STRING:
                yield tok.start[0], tok.string
    except (tokenize.TokenError, IndentationError, SyntaxError) as exc:
        raise CheckError(f"cannot tokenize: {exc}") from exc


def _scan(
    text: str, quotes: Sequence[Tuple[str, bool]]
) -> Iterator[Tuple[str, int, int, int]]:
    """
    Yield ``(kind, line, start, end)`` for each string literal and comment.

    ``kind`` is ``"string"`` or ``"comment"``; ``text[start:end]`` is the
    token. ``quotes`` lists each delimiter with whether a backslash escapes
    inside it, longest first. ``#`` outside a string starts a comment to the
    end of the line (Meson and TOML). An unterminated string is an error,
    never a silent pass.
    """
    i, line, n = 0, 1, len(text)
    while i < n:
        ch = text[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch == "#":
            end = text.find("\n", i)
            end = n if end < 0 else end
            yield "comment", line, i, end
            i = end
            continue
        for delim, escapes in quotes:
            if text.startswith(delim, i):
                start_line, j = line, i + len(delim)
                while True:
                    if j >= n or (len(delim) == 1 and text[j] == "\n"):
                        raise CheckError(f"line {start_line}: unterminated string")
                    if escapes and text[j] == "\\":
                        j += 2
                        continue
                    if text.startswith(delim, j):
                        break
                    j += 1
                end = j + len(delim)
                yield "string", start_line, i, end
                line += text.count("\n", i, end)
                i = end
                break
        else:
            i += 1


def _quoted_strings(
    text: str, quotes: Sequence[Tuple[str, bool]]
) -> Iterator[Tuple[int, str]]:
    """Yield ``(line, literal)`` for the string literals of Meson or TOML text."""
    for kind, line, start, end in _scan(text, quotes):
        if kind == "string":
            yield line, text[start:end]


_MESON_QUOTES = (("'''", False), ("'", True))


def meson_code(text: str) -> str:
    """
    Return Meson source with every comment blanked out, strings kept.

    Parameters
    ----------
    text : str
        Meson source.

    Returns
    -------
    str
        Same length and line structure; comment characters become spaces.
    """
    out = list(text)
    for kind, _, start, end in _scan(text, _MESON_QUOTES):
        if kind == "comment":
            out[start:end] = " " * (end - start)
    return "".join(out)


def option_default(text: str, name: str) -> Optional[str]:
    """
    Return the ``value:`` of ``option('NAME', ...)`` in Meson options text.

    Parameters
    ----------
    text : str
        A ``meson.options`` file.
    name : str
        The option name.

    Returns
    -------
    str or None
        The default, or ``None`` when the option or a plain string ``value``
        is not found (the caller reports that; it is never a pass).
    """
    pattern = re.compile(
        r"\boption\(\s*'" + re.escape(name) + r"'\s*,[^()]*?\bvalue\s*:\s*'([^'\\]*)'"
    )
    found = pattern.findall(meson_code(text))
    return found[0] if len(found) == 1 else None


_LEXERS = {
    "python": _python_strings,
    "meson": lambda t: _quoted_strings(t, _MESON_QUOTES),
    "toml": lambda t: _quoted_strings(
        t, (('"""', True), ("'''", False), ('"', True), ("'", False))
    ),
}


def _recipes(root: Path, policy: Dict[str, Any]) -> Iterator[Tuple[Path, str]]:
    """Yield ``(path, lexer)`` for every recipe under ``root``, sorted."""
    prune = set(policy["source"]["prune_dirs"])
    excluded = [root / e["path"] for e in policy["source"]["exclude"]]
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        dirnames[:] = sorted(
            d for d in dirnames if d not in prune and here / d not in excluded
        )
        for name in filenames:
            if name in RECIPES and here / name not in excluded:
                found.append((here / name, RECIPES[name]))
    return iter(sorted(found))


def check_source(root: Path, policy: Dict[str, Any]) -> Dict[str, Any]:
    """
    Find refused CPU flags in the string literals of the build recipes.

    Parameters
    ----------
    root : pathlib.Path
        Repository root.
    policy : dict
        From :func:`load_policy`.

    Returns
    -------
    dict
        ``ok``, ``scanned`` (count), ``violations`` (``path``, ``line``,
        ``literal``, ``reason``) and ``errors`` (unreadable recipes).
    """
    violations: List[Dict[str, Any]] = []
    errors: List[str] = []
    scanned = 0
    for path, lexer in _recipes(root, policy):
        rel = path.relative_to(root).as_posix()
        try:
            literals = list(_LEXERS[lexer](path.read_text(encoding="utf-8")))
        except (OSError, UnicodeDecodeError, CheckError) as exc:
            errors.append(f"{rel}: {exc}")
            continue
        scanned += 1
        for line, literal in literals:
            for rule in policy["source"]["refused"]:
                if rule["regex"].search(literal):
                    violations.append(
                        {"path": rel, "line": line, "literal": literal[:200],
                         "reason": rule["reason"]}
                    )
                    break
    if scanned == 0 and not errors:
        errors.append(f"no build recipe found under {root}")
    for rule in policy["source"]["options"]:
        path = root / rule["file"]
        try:
            text = path.read_text(encoding="utf-8")
            value = option_default(text, rule["name"])
        except (OSError, UnicodeDecodeError, CheckError) as exc:
            errors.append(f"{rule['file']}: {exc}")
            continue
        if value is None:
            errors.append(f"{rule['file']}: no single option({rule['name']!r}, ..., "
                          "value: '...') found")
        elif value not in rule["allowed"]:
            line = meson_code(text).count("\n", 0, meson_code(text).find(
                "'" + rule["name"] + "'")) + 1
            violations.append({"path": rule["file"], "line": line,
                               "literal": f"{rule['name']} default {value!r}",
                               "reason": rule["reason"]})
    return {"ok": not violations and not errors, "scanned": scanned,
            "violations": violations, "errors": errors}


# --------------------------------------------------------------------------
# binary
# --------------------------------------------------------------------------


def elf_machine(path: Path) -> Optional[int]:
    """
    Return the ``e_machine`` of a 64-bit ELF file, or ``None``.

    Parameters
    ----------
    path : pathlib.Path
        Any file.

    Returns
    -------
    int or None
        ``62`` for x86-64; ``None`` when the file is not 64-bit ELF.
    """
    try:
        with open(path, "rb") as fh:
            head = fh.read(20)
    except OSError:
        return None
    if len(head) < 20 or head[:4] != b"\x7fELF" or head[4] != 2:
        return None
    order = "little" if head[5] == 1 else "big"
    return int.from_bytes(head[18:20], order)


def classify(raw: bytes, text: str) -> Optional[str]:
    """
    Name the class of one instruction above x86-64-v2, or ``None``.

    Parameters
    ----------
    raw : bytes
        The instruction bytes, as objdump prints them.
    text : str
        Mnemonic and operands, as objdump prints them.

    Returns
    -------
    str or None
        ``"evex"``, ``"vex"``, ``"xop"``, ``"ext"`` or ``None``.
    """
    i = 0
    while i < len(raw) and (raw[i] in _LEGACY_PREFIXES or 0x40 <= raw[i] <= 0x4F):
        i += 1
    if i < len(raw):
        lead = raw[i]
        if lead == 0x62:
            return "evex"
        if lead in (0xC4, 0xC5):
            return "vex"
        if lead == 0x8F and i + 1 < len(raw) and (raw[i + 1] & 0x1F) >= 8:
            return "xop"
    words = [w for w in text.split() if w not in _MNEMONIC_PREFIXES]
    if words and words[0].split(".")[0] in EXT_MNEMONICS:
        return "ext"
    return None


def _objdump() -> str:
    exe = shutil.which("objdump")
    if exe is None:
        raise CheckError("objdump not found (install binutils)")
    return exe


def scan_object(
    path: Path, policy: Dict[str, Any], objdump: str, baseline: str = "X86_V2"
) -> Dict[str, Any]:
    """
    Count the instructions above the baseline in one x86-64 ELF file.

    Parameters
    ----------
    path : pathlib.Path
        A shared object.
    policy : dict
        From :func:`load_policy`.
    objdump : str
        The objdump executable.

    Returns
    -------
    dict
        ``counts`` and ``dispatched`` (class to number), ``samples`` (the
        first offending instructions) and ``ok``.

    Raises
    ------
    CheckError
        objdump failed on the file.
    """
    rules = policy["binary"]["dispatched_symbols"]
    counts: Dict[str, int] = {}
    dispatched: Dict[str, int] = {}
    within: Dict[str, int] = {}
    samples: List[Dict[str, str]] = []
    symbol, allowed = "", False
    # Streamed line by line: the disassembly of a large extension is hundreds
    # of megabytes of text, never held in memory. stderr goes to a file, so a
    # chatty objdump cannot fill a pipe and stall.
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(
            [objdump, "-d", "-w", "-C", str(path)],
            stdout=subprocess.PIPE, stderr=err, text=True, errors="replace",
        )
        assert proc.stdout is not None
        with proc.stdout:
            for line in proc.stdout:
                sym = _SYMBOL_RE.match(line)
                if sym:
                    symbol = sym.group(1)
                    allowed = any(rule["regex"].search(symbol) for rule in rules)
                    continue
                insn = _INSN_RE.match(line)
                if not insn:
                    continue
                raw = bytes.fromhex(insn.group(2).replace(" ", ""))
                kind = classify(raw, insn.group(3))
                if kind is None:
                    continue
                if not allowed and within_baseline(kind, insn.group(3), baseline):
                    within[kind] = within.get(kind, 0) + 1
                    continue
                bucket = dispatched if allowed else counts
                bucket[kind] = bucket.get(kind, 0) + 1
                if not allowed and len(samples) < SAMPLES_PER_FILE:
                    samples.append({"symbol": symbol, "address": insn.group(1),
                                    "bytes": insn.group(2),
                                    "text": insn.group(3).strip()})
        if proc.wait() != 0:
            err.seek(0)
            detail = err.read().decode("utf-8", "replace").strip()[:300]
            raise CheckError(f"objdump failed on {path}: {detail}")
    result = {"ok": not counts, "counts": counts, "dispatched": dispatched,
              "samples": samples}
    if baseline != "X86_V2":
        result["within_baseline"] = within
    return result


def _skipped_dir(rel: Path, policy: Dict[str, Any]) -> bool:
    suffixes = tuple(policy["binary"]["skip_dir_suffixes"])
    return any(part.endswith(suffixes) for part in rel.parts[:-1])


def _shared_objects(root: Path) -> List[Path]:
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob("*") if p.is_file() and ".so" in p.name)


def check_binary(
    paths: Sequence[Path], policy: Dict[str, Any], baseline: str = "X86_V2"
) -> Dict[str, Any]:
    """
    Scan files, directories and wheels for instructions above the baseline.

    Parameters
    ----------
    paths : sequence of pathlib.Path
        ``.so`` files, directories (searched recursively) or ``.whl`` files.
    policy : dict
        From :func:`load_policy`.
    baseline : str, optional
        The build's declared baseline (:data:`BASELINE_ALLOWS`); wheels are
        checked at the default, X86_V2.

    Returns
    -------
    dict
        ``ok``, ``files`` (one entry per candidate: ``status`` ``pass``,
        ``fail`` or ``skipped`` with a ``reason``), ``scanned``, and
        ``declared_baseline`` when it is not X86_V2.

    Raises
    ------
    CheckError
        objdump is missing or failed, a path does not exist, or no x86-64
        ELF file was found at all.
    """
    within_baseline("vex", "", baseline)  # refuse an unknown level before any work
    objdump = _objdump()
    files: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="cpu_isa_") as tmp:
        for index, given in enumerate(paths):
            if not given.exists():
                raise CheckError(f"no such path: {given}")
            base = given
            if given.is_file() and given.suffix == ".whl":
                base = Path(tmp) / f"w{index}"
                with zipfile.ZipFile(given) as zf:
                    zf.extractall(base)
            for path in _shared_objects(base):
                rel = path.relative_to(base) if base.is_dir() else Path(path.name)
                shown = f"{given.name}:{rel.as_posix()}" if base != given else str(path)
                if base.is_dir() and _skipped_dir(rel, policy):
                    files.append({"path": shown, "status": "skipped",
                                  "reason": "bundled library directory"})
                    continue
                machine = elf_machine(path)
                if machine != _EM_X86_64:
                    files.append({"path": shown, "status": "skipped",
                                  "reason": "not an x86-64 ELF object"})
                    continue
                result = scan_object(path, policy, objdump, baseline)
                files.append({"path": shown,
                              "status": "pass" if result["ok"] else "fail", **result})
    scanned = sum(1 for f in files if f["status"] != "skipped")
    if scanned == 0:
        raise CheckError("no x86-64 ELF extension found; nothing was checked")
    report = {"ok": all(f["status"] != "fail" for f in files),
              "baseline": policy["baseline"], "scanned": scanned, "files": files}
    if baseline != "X86_V2":
        report["declared_baseline"] = baseline
    return report


# --------------------------------------------------------------------------
# smoke
# --------------------------------------------------------------------------


_FIND_SPEC = (
    "import importlib.util, sys; s = importlib.util.find_spec(sys.argv[1]); "
    "print(list(s.submodule_search_locations)[0] "
    "if s is not None and s.submodule_search_locations else '')"
)


def package_dir(name: str, python: Optional[str] = None) -> Path:
    """
    Locate an installed package without importing it.

    Parameters
    ----------
    name : str
        Top-level package name.
    python : str, optional
        Ask this interpreter (from an empty working directory) instead of
        the running one. ``smoke`` imports with ``--python``, so its module
        list must come from the same installation.

    Returns
    -------
    pathlib.Path

    Raises
    ------
    CheckError
        The package is not installed (for that interpreter).
    """
    if python is None:
        spec = importlib.util.find_spec(name)
        found = list(spec.submodule_search_locations or []) if spec else []
        location = found[0] if found else ""
    else:
        with tempfile.TemporaryDirectory(prefix="cpu_isa_spec_") as cwd:
            proc = subprocess.run(
                [python, "-c", _FIND_SPEC, name], stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, cwd=cwd, check=False,
            )
        if proc.returncode != 0:
            raise CheckError(f"{python} could not look up {name!r}: "
                             f"{proc.stderr.strip()[-300:]}")
        location = proc.stdout.strip()
    if not location:
        where = f" for {python}" if python else ""
        raise CheckError(f"package {name!r} is not installed{where}")
    return Path(location)


def extension_modules(pkg: Path, policy: Dict[str, Any]) -> List[str]:
    """
    Name every extension module under a package directory, sorted.

    Parameters
    ----------
    pkg : pathlib.Path
        The package directory; its name is the top-level module name.
    policy : dict
        From :func:`load_policy`.

    Returns
    -------
    list of str
        Dotted module names (``a/b/c.cpython-313-x86_64-linux-gnu.so`` is
        ``pkg.a.b.c``).
    """
    names = []
    for path in _shared_objects(pkg):
        rel = path.relative_to(pkg)
        if _skipped_dir(rel, policy) or elf_machine(path) is None:
            continue
        stem = rel.name.split(".", 1)[0]
        names.append(".".join((pkg.name, *rel.parts[:-1], stem)))
    return sorted(names)


def _import(
    prefix: Sequence[str], python: str, module: str, timeout: float,
    env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    # ``python -c`` puts the working directory first on sys.path: run from an
    # empty directory, so a source checkout never shadows the installed package.
    code = "import importlib, sys; importlib.import_module(sys.argv[1])"
    with tempfile.TemporaryDirectory(prefix="cpu_isa_smoke_") as cwd:
        try:
            proc = subprocess.run(
                [*prefix, python, "-c", code, module], stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, timeout=timeout, check=False,
                env=None if env is None else {**os.environ, **env}, cwd=cwd,
            )
        except subprocess.TimeoutExpired:
            return {"rc": None, "error": f"timed out after {timeout:g} s"}
    out = {"rc": proc.returncode}
    if proc.returncode != 0:
        out["error"] = proc.stderr.strip()[-600:]
    return out


def check_smoke(
    modules: Sequence[str], emulator: Sequence[str], python: str, timeout: float,
    controls: Sequence[str] = (), emulator_env: Optional[Dict[str, str]] = None,
    allow_broken: bool = False,
) -> Dict[str, Any]:
    """
    Import each module natively, then under the emulator.

    Parameters
    ----------
    modules : sequence of str
        Dotted module names.
    emulator : sequence of str
        The command prefix, e.g. ``["qemu-x86_64", "-cpu", "Nehalem"]``.
    python : str
        The interpreter that has the package installed.
    timeout : float
        Seconds per import.
    controls : sequence of str, default=()
        Modules of other projects (``numpy``) that must import under the
        emulator first. When one does not, the emulated CPU cannot run the
        dependencies, and no verdict about this package is possible.
    emulator_env : dict of str, optional
        Extra environment for the emulated imports only. Example: QEMU's
        ``Nehalem`` model makes OpenBLAS's own CPU detection pick an AVX
        kernel, so the NumPy wheel dies there unless ``OPENBLAS_CORETYPE``
        names the emulated core; a real Nehalem is detected correctly.
    allow_broken : bool, default=False
        Do not fail on a module that does not import natively either.

    Returns
    -------
    dict
        ``ok`` and ``modules``, each with a ``verdict``: ``ok``; ``sigill``
        (the emulated import died with SIGILL); ``regression`` (imports
        natively, fails another way under emulation); ``broken`` (fails
        natively too: not a CPU question, but a failure unless
        ``allow_broken``).

    Raises
    ------
    CheckError
        No module given, the emulator is not found, a control module does
        not import under it, or no module imported natively (nothing was
        checked).
    """
    if not modules:
        raise CheckError("no extension module found; nothing was checked")
    if not emulator or shutil.which(emulator[0]) is None:
        raise CheckError(f"emulator not found: {' '.join(emulator) or '(empty)'}")
    env = dict(emulator_env or {})
    for control in controls:
        result = _import(emulator, python, control, timeout, env)
        if result["rc"] != 0:
            raise CheckError(
                f"control {control!r} does not import under {' '.join(emulator)} "
                f"(rc={result['rc']}): {result.get('error', '')[-300:]}"
            )
    results = []
    for module in modules:
        native = _import((), python, module, timeout)
        if native["rc"] != 0:
            results.append({"module": module, "verdict": "broken", "native": native})
            continue
        emulated = _import(emulator, python, module, timeout, env)
        if emulated["rc"] == 0:
            verdict = "ok"
        elif emulated["rc"] in _SIGILL_CODES:
            verdict = "sigill"
        else:
            verdict = "regression"
        results.append({"module": module, "verdict": verdict, "emulated": emulated})
    if all(r["verdict"] == "broken" for r in results):
        raise CheckError("no extension module imports natively; nothing was checked: "
                         + results[0]["native"].get("error", "")[-300:])
    bad = {"sigill", "regression"} | (set() if allow_broken else {"broken"})
    return {"ok": not any(r["verdict"] in bad for r in results),
            "emulator": list(emulator), "controls": list(controls),
            "emulator_env": env, "allow_broken": allow_broken, "modules": results}


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="check_cpu_isa.py",
        description="Keep compiled extensions inside the CPU baseline.",
    )
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY,
                        help="policy file (default: %(default)s)")
    sub = parser.add_subparsers(dest="command", required=True)
    src = sub.add_parser("source", help="refuse host-only CPU flags in build recipes")
    src.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    src.add_argument("--json", action="store_true")
    binp = sub.add_parser("binary", help="refuse instructions above the baseline")
    binp.add_argument("paths", nargs="*", type=Path)
    binp.add_argument("--package", action="append", default=[],
                      help="also scan an installed package (not imported)")
    binp.add_argument(
        "--baseline", choices=sorted(BASELINE_ALLOWS), default="X86_V2",
        help="the build's declared baseline (show_runtime's 'baseline'); "
             "wheels: X86_V2, the default",
    )
    binp.add_argument("--json", action="store_true")
    smk = sub.add_parser("smoke", help="import every extension under an emulated CPU")
    smk.add_argument("--package", action="append", default=[], required=True)
    smk.add_argument("--emulator", required=True,
                     help='command prefix, e.g. "qemu-x86_64 -cpu Nehalem"')
    smk.add_argument("--python", default=sys.executable)
    smk.add_argument("--timeout", type=float, default=900.0)
    smk.add_argument("--control", action="append", default=[],
                     help="a dependency that must import under the emulator first")
    smk.add_argument("--allow-broken", action="store_true",
                     help="do not fail on a module that fails natively too")
    smk.add_argument("--emulator-env", action="append", default=[], metavar="KEY=VALUE",
                     help="environment for the emulated imports only")
    smk.add_argument("--json", action="store_true")
    return parser


def _print_text(command: str, report: Dict[str, Any]) -> None:
    if command == "source":
        for v in report["violations"]:
            print(f"FAIL {v['path']}:{v['line']}: {v['literal']}  ({v['reason']})")  # noqa: T201
        for e in report["errors"]:
            print(f"ERROR {e}")  # noqa: T201
        print(f"recipes scanned: {report['scanned']}")  # noqa: T201
    elif command == "binary":
        for f in report["files"]:
            if f["status"] == "skipped":
                continue
            extra = f" dispatched={f['dispatched']}" if f["dispatched"] else ""
            print(f"{f['status'].upper()} {f['path']} {f['counts'] or ''}{extra}")  # noqa: T201
            for s in f["samples"]:
                print(f"    {s['symbol']} @{s['address']}: {s['bytes']}  {s['text']}")  # noqa: T201
        shown = report.get("declared_baseline", report["baseline"])
        print(f"baseline {shown}; objects scanned: {report['scanned']}")  # noqa: T201
    else:
        for m in report["modules"]:
            detail = m.get("emulated", m.get("native", {})).get("error", "")
            tail = f"  {detail.splitlines()[-1]}" if detail else ""
            print(f"{m['verdict'].upper()} {m['module']}{tail}")  # noqa: T201
    print(f"check_cpu_isa {command}=" + ("PASS" if report["ok"] else "FAIL"))  # noqa: T201


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command line; return the exit status."""
    args = _parser().parse_args(argv)
    try:
        policy = load_policy(args.policy)
        if args.command == "source":
            report = check_source(args.root.resolve(), policy)
        elif args.command == "binary":
            paths = list(args.paths) + [package_dir(p) for p in args.package]
            if not paths:
                raise CheckError("give a PATH or --package")
            report = check_binary(paths, policy, args.baseline)
        else:
            modules = [m for p in args.package
                       for m in extension_modules(package_dir(p, args.python), policy)]
            env = {}
            for item in args.emulator_env:
                key, sep, value = item.partition("=")
                if not sep or not key:
                    raise CheckError(f"--emulator-env expects KEY=VALUE, got {item!r}")
                env[key] = value
            report = check_smoke(modules, shlex.split(args.emulator), args.python,
                                 args.timeout, args.control, env, args.allow_broken)
    except CheckError as exc:
        print(f"check_cpu_isa.py: error: {exc}", file=sys.stderr)  # noqa: T201
        return 2
    if args.json:
        print(json.dumps({"version": REPORT_VERSION, "command": args.command,  # noqa: T201
                          **report}, indent=2, sort_keys=True))
    else:
        _print_text(args.command, report)
    if args.command == "source" and report["errors"]:
        return 2
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
