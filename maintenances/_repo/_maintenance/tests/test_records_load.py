# SPDX-License-Identifier: BSD-3-Clause
"""Tests of ``records_load.py``, each on a small repository of its own."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "records_load.py"
SPEC = importlib.util.spec_from_file_location("records_load", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

SKILL = """---
name: scikitplot-demo-dev
metadata:
  scikitplot-mirror: "demo"
---

# Demo

Look at `maintenances/demo/_maintenance/LATER.md`.

## Read first

1. `maintenances/demo/_maintenance/START.md`, then again `maintenances/demo/_maintenance/START.md`
2. [`maintenances/demo/_maintenance/LATER.md`](../../../../maintenances/demo/_maintenance/LINKED.md#part)
3. `maintenances/demo/_maintenance/check.py`, `maintenances/demo/`, `maintenances/gone.md`, `python -B x`

## Then

`maintenances/demo/_maintenance/LATER.md`
"""


def _git(root: Path, *args: str) -> str:
    command = ["git", "-c", "user.name=John Doe", "-c", "user.email=john.doe@example.invalid",
               "-c", "commit.gpgsign=false", *args]  # fmt: skip
    return subprocess.run(command, cwd=str(root), check=True, capture_output=True, text=True).stdout.strip()


def _write(root: Path, files: dict[str, int | str]) -> None:
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((content if isinstance(content, str) else "x" * content).encode("utf-8"))


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q", "-b", "main")
    base = "maintenances/demo/_maintenance"
    _write(tmp_path, {
        f"{base}/START.md": 1000, f"{base}/LINKED.md": 2000, f"{base}/LATER.md": 4000, f"{base}/check.py": 8000,
        f"{base}/history/old.md": 16000, f"{base}/evidence/a.log": 32000,
        "maintenances/demo/inner/todo/é.md": 64000, "maintenances/README.md": 500,
        "maintenances/quiet/MAINTAINING.md": 700, "scikitplot/a.py": 9,
        "plugins/scikitplot-dev/skills/scikitplot-demo-dev/SKILL.md": SKILL,
        "plugins/scikitplot-dev/skills/scikitplot-free/SKILL.md": "# no area\n\n## Read first\n\n`maintenances/README.md`\n",
    })  # fmt: skip
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "one")
    return tmp_path


def _rows(result: dict) -> dict:
    return {row["area"]: row for row in result["areas"]}


def test_sizes_by_area_and_kind(repo: Path) -> None:
    rows = _rows(MODULE.measure(repo))
    assert {name: (row["live"], row["kept"]) for name, row in rows.items()} == {
        "demo": (15000, 48000), "demo/inner": (64000, 0), "quiet": (700, 0), "(shared)": (500, 0),
    }  # fmt: skip
    assert all(row["grown"] is None for row in rows.values())


def test_the_reading_list_is_what_the_section_names(repo: Path) -> None:
    result = MODULE.measure(repo)
    first = result["areas"][0]  # the largest list comes first
    assert (first["area"], first["read"]) == ("demo", 3000)
    assert [name.rsplit("/", 1)[1] for name, _ in first["files"]] == ["START.md", "LINKED.md"]
    assert _rows(result)["quiet"]["read"] is None


def test_growth_counts_live_records_only(repo: Path) -> None:
    base = _git(repo, "rev-parse", "HEAD")
    place = "maintenances/demo/_maintenance"
    _write(repo, {f"{place}/START.md": 1500, f"{place}/history/more.md": 9000, "maintenances/new/todo/todo.md": 300})
    (repo / "maintenances/quiet/MAINTAINING.md").unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "two")
    _write(repo, {f"{place}/START.md": 99999})  # not committed: not counted
    grown = {name: row["grown"] for name, row in _rows(MODULE.measure(repo, base=base)).items()}
    assert grown == {"demo": 500, "demo/inner": 0, "new": 300, "quiet": -700, "(shared)": 0}
    assert _rows(MODULE.measure(repo, head=base))["demo"]["live"] == 15000


def test_an_older_commit_is_measured_with_its_own_skill(repo: Path) -> None:
    base = _git(repo, "rev-parse", "HEAD")
    _write(repo, {"plugins/scikitplot-dev/skills/scikitplot-demo-dev/SKILL.md": SKILL.replace("## Read first", "## Other")})
    _git(repo, "commit", "-q", "-a", "-m", "two")
    assert _rows(MODULE.measure(repo))["demo"]["read"] is None
    assert _rows(MODULE.measure(repo, head=base))["demo"]["read"] == 3000


def test_the_command_line(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    where = ["--repo", str(repo)]
    assert MODULE.main(where) == 0
    out = capsys.readouterr().out
    assert "what costs the chats most" in out
    assert out.index("LINKED.md") < out.index("START.md")
    assert MODULE.main([*where, "--top", "1"]) == 0
    assert "START.md" not in capsys.readouterr().out
    assert MODULE.main([*where, "demo/"]) == 0
    out = capsys.readouterr().out
    assert "START.md" in out
    assert "quiet" not in out
    assert MODULE.main([*where, "--json", "quiet"]) == 0
    assert [row["area"] for row in json.loads(capsys.readouterr().out)["areas"]] == ["quiet"]


@pytest.mark.parametrize(
    ("args", "reason"),
    [
        (["nowhere"], "no area of maintenances/: nowhere"),
        (["--base", "nowhere"], "no such commit: nowhere"),
        (["--base=--all"], "no such commit: --all"),
        (["--top", "-1"], "--top must be 0 or more"),
    ],
)
def test_a_wrong_request_exits_2(repo: Path, capsys: pytest.CaptureFixture[str], args: list[str], reason: str) -> None:
    assert MODULE.main(["--repo", str(repo), *args]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert reason in captured.err


def test_the_real_records_have_reading_lists() -> None:
    """The form of the skills is still understood: most areas have a list."""
    root = SCRIPT.parents[4]
    skills = [path.read_text(encoding="utf-8") for path in sorted((root / MODULE.SKILLS).glob("*/SKILL.md"))]
    with_list = [text for text in skills if MODULE._MIRROR.search(text) and MODULE._READ.search(text)]
    assert len(with_list) > 15
