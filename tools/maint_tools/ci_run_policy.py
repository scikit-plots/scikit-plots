#!/usr/bin/env python3
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Decide in one place which GitHub Actions runs are stopped when they are overtaken.

``.github/ci/run_policy.json`` gives every workflow that GitHub starts by
itself (a pull request, a push, a schedule, an issue) one kind of rule; a
workflow it does not name gets the default. ``write`` puts the rule into the
workflow's ``concurrency`` block, ``check`` fails when a workflow says
something else.

Usage::

    python tools/maint_tools/ci_run_policy.py list
    python tools/maint_tools/ci_run_policy.py check [--json]
    python tools/maint_tools/ci_run_policy.py write

Notes
-----
**User note** -- A new workflow needs no entry: run ``write`` once.

**Developer note** -- Stopping is left to GitHub: a new run cancels the older
one of its group when it is *created*, before it has a runner. A job that
cancels others by script waits in the queue behind them. For the same reason a
pull request that is merged or closed starts its workflows once more (event
type ``closed``): the run only takes over the group. All its jobs are skipped,
so every first job has to refuse that event; ``check`` looks for it.

The files are read as text with the standard library alone (the test
environment has no YAML reader) and in the layout they have: two spaces for
each level, the triggers as a mapping under ``on:``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = Path(".github/workflows")
POLICY = Path(".github/ci/run_policy.json")
CONTRACT = "ci.run-policy.v1"
#: Started by a person or by another workflow's call: no rule is needed.
BY_HAND = frozenset({"workflow_dispatch", "workflow_call", "repository_dispatch"})
#: What GitHub listens to when a pull-request trigger names no types.
DEFAULT_TYPES = ("opened", "synchronize", "reopened")
NOT_CLOSED = "github.event.action != 'closed'"


class PolicyError(Exception):
    """The policy or a workflow cannot be read; the message says which and why."""


def load_policy(root):
    """
    Return the policy of a checkout.

    Raises
    ------
    PolicyError
        For a missing key, an unknown kind or an exception without a reason.
    """
    path = Path(root) / POLICY
    try:
        policy = json.loads(path.read_text(encoding="utf-8"))
        kinds, rows, default = policy["kinds"], policy["workflows"], policy["default"]
    except (OSError, ValueError, KeyError) as exc:
        raise PolicyError(f"{POLICY}: {type(exc).__name__}: {exc}") from exc
    if policy.get("contract") != CONTRACT:
        raise PolicyError(f"{POLICY}: contract must be {CONTRACT!r}")
    for name, row in rows.items():
        if row.get("kind") not in kinds:
            raise PolicyError(f"{POLICY}: {name}: kind is one of {', '.join(kinds)}")
        if row["kind"] not in (default, "quick") and not row.get("why"):
            raise PolicyError(f"{POLICY}: {name}: an exception needs a 'why'")
        if not (Path(root) / WORKFLOWS / name).is_file():
            raise PolicyError(f"{POLICY}: {name}: there is no such workflow; remove the entry")
    if default not in kinds or "group" not in kinds[default]:
        raise PolicyError(f"{POLICY}: the default must be a kind with a group")
    return policy


def _block(lines, key):
    """Return the first and the last+1 line of a top-level key, or None."""
    start = next((i for i, line in enumerate(lines) if re.match(rf"['\"]?{key}['\"]?:", line)), None)
    if start is None:
        return None
    end = start + 1
    last = end
    while end < len(lines) and not re.match(r"[^\s#]", lines[end]):
        end += 1
        # Comments at the margin belong to what follows them.
        if lines[end - 1].startswith((" ", "\t")):
            last = end
    return start, last


def triggers(lines):
    """
    Return ``{event: its lines}`` of a workflow.

    Raises
    ------
    PolicyError
        If the triggers are not written as a mapping.
    """
    found = _block(lines, "on")
    if found is None or lines[found[0]].split("#")[0].split(":", 1)[1].strip():
        raise PolicyError("write the triggers as a mapping under 'on:'")
    out, event = {}, None
    for line in lines[found[0] + 1:found[1]]:
        head = re.match(r"  (\w+):", line)
        if head:
            event = head[1]
            out[event] = []
        elif event:
            out[event].append(line)
    return out


def jobs(lines):
    """Return ``{job: its text}`` of a workflow."""
    found = _block(lines, "jobs")
    out, name = {}, None
    for line in lines[found[0] + 1:found[1]] if found else ():
        head = re.match(r"  ([\w-]+):\s*(#.*)?$", line)
        if head:
            name = head[1]
            out[name] = []
        elif name:
            out[name].append(line)
    return {key: "\n".join(value) for key, value in out.items()}


def _field(text, key):
    """Return a job's field with its continuation lines, comments removed."""
    match = re.search(rf"(?m)^    {key}:(.*(?:\n(?:      .*|\s*))*)", text)
    return " ".join(re.sub(r"\s#.*", "", part).strip() for part in match[1].split("\n")).strip() if match else ""


def kind_of(policy, name, lines):
    """Return the kind of a workflow, or None when only people start it."""
    if name in policy["workflows"]:
        return policy["workflows"][name]["kind"]
    return policy["default"] if set(triggers(lines)) - BY_HAND else None


def concurrency(rule):
    """Return the block a kind asks for."""
    return [
        "# Which runs are stopped: .github/ci/run_policy.json, written by tools/maint_tools/ci_run_policy.py.",
        "concurrency:",
        f"  group: {rule['group']}",
        f"  cancel-in-progress: {rule['cancel']}",
    ]


def pull_request_types(lines):
    """Return the event types of the pull-request trigger."""
    text = "\n".join(line.split(" #")[0] for line in triggers(lines).get("pull_request", ()))
    named = re.search(r"(?m)^    types:((?:\s*\[[^\]]*\])|(?:\n      - .*)+)", text)
    return re.findall(r"[a-z_]+", named[1]) if named else list(DEFAULT_TYPES)


def problems(policy, name, text):
    """Return what a workflow does differently from the policy, one sentence each."""
    lines = text.split("\n")
    kind = kind_of(policy, name, lines)
    if kind is None:
        return []
    rule = policy["kinds"][kind]
    if "group" not in rule:
        return [] if "concurrency:" in text else [f"{name}: kind 'own', but it has no concurrency block"]
    out = []
    found = _block(lines, "concurrency")
    have = lines[max(found[0] - 1, 0):found[1]] if found else []
    if have != concurrency(rule):
        out.append(f"{name}: the concurrency block is not the one of kind {kind!r}")
    if "pull_request" not in triggers(lines):
        return out
    closed = "closed" in pull_request_types(lines)
    if closed != rule["closed"]:
        out.append(f"{name}: kind {kind!r} {'needs' if rule['closed'] else 'must not have'} "
                   "the pull-request type 'closed'")
    if rule["closed"]:
        out += [
            f"{name}: job {job!r} would run when the pull request is closed; add to its if: {NOT_CLOSED}"
            for job, body in jobs(lines).items()
            if (not _field(body, "needs") or re.search(r"always\(\)|cancelled\(\)|failure\(\)", _field(body, "if")))
            and NOT_CLOSED not in _field(body, "if")
            and not re.fullmatch(r"github\.event_name == '(?!pull_request)\w+'", _field(body, "if"))
        ]
    return out


def rewrite(policy, name, text):
    """Return the workflow with the block and the trigger types its kind asks for."""
    lines = text.split("\n")
    kind = kind_of(policy, name, lines)
    if kind is None or "group" not in policy["kinds"][kind]:
        return text
    rule = policy["kinds"][kind]
    wanted = concurrency(rule)
    found = _block(lines, "concurrency")
    if found:
        start = found[0] - (found[0] > 0 and lines[found[0] - 1] == wanted[0])
        lines[start:found[1]] = wanted
    else:
        at = _block(lines, "on")[1]
        lines[at:at] = ["", *wanted]
    if "pull_request" in triggers(lines) and rule["closed"] and "closed" not in pull_request_types(lines):
        at = next(i for i, line in enumerate(lines) if re.match(r"  pull_request:", line))
        named = next((i for i in range(at + 1, len(lines)) if re.match(r"    types: *\[", lines[i])), None)
        if named and not any(re.match(r"  \w", line) for line in lines[at + 1:named]):
            lines[named] = lines[named].replace("]", ", closed]", 1)
        else:
            lines.insert(at + 1, f"    types: [{', '.join(DEFAULT_TYPES)}, closed]  # closed: stops the older run")
    return "\n".join(lines)


def workflows(root):
    """Yield the path of every workflow file, sorted."""
    folder = Path(root) / WORKFLOWS
    yield from sorted(path for path in folder.iterdir() if path.suffix in (".yml", ".yaml"))


def main(argv=None):
    """Run the command line; return 0 (ok), 1 (a workflow differs) or 2 (cannot be read)."""
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("command", choices=("list", "check", "write"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args(argv)
    rows = {}
    try:
        policy = load_policy(args.root)
        for path in workflows(args.root):
            text = path.read_text(encoding="utf-8")
            try:
                if args.command == "write":
                    new = rewrite(policy, path.name, text)
                    if new != text:
                        path.write_text(new, encoding="utf-8")
                        text = new
                rows[path.name] = {
                    "kind": kind_of(policy, path.name, text.split("\n")),
                    "problems": problems(policy, path.name, text),
                }
            except PolicyError as exc:
                raise PolicyError(f"{path.name}: {exc}") from exc
    except PolicyError as exc:
        print(f"ci_run_policy: {exc}", file=sys.stderr)
        return 2
    wrong = [line for row in rows.values() for line in row["problems"]]
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    elif args.command == "list":
        for name, row in rows.items():
            print(f"{row['kind'] or 'by hand':10} {name}")
    else:
        for line in wrong:
            print(line)
        count = sum(1 for row in rows.values() if row["kind"])
        print(f"run policy: {count} workflows, {len(wrong)} problem(s)" + (
            "; repair with: python tools/maint_tools/ci_run_policy.py write" if wrong else ""))
    return 1 if wrong and args.command != "list" else 0


if __name__ == "__main__":
    raise SystemExit(main())
