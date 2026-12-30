#!/usr/bin/env python3
"""
Time the file of a long-term memory, and kill the processes that write it.

The guide of ``scikitplot.agent`` and its pull requests quote these numbers:
what one change costs, since each writes the whole file again, and that no
record is lost when a writer is killed after ``remember`` returned.

Usage
-----
::

    python long_term_memory_benchmark.py time [--records 1000 10000] [--repeat 5] [--json]
    python long_term_memory_benchmark.py kill [--rounds 40] [--writers 2] [--seed 1] [--json]

``kill`` ends with 1 when a confirmed record is lost, or when a half-written
file is still there after the next change; else with 0.

Notes
-----
**Developer.** The package is imported in the functions, never at import time.
Without a build, make a stand-in with ``tools/maint_tools/submodule_check.py
standin agent FOLDER`` and set ``PYTHONPATH`` to it. All files are written in a
temporary folder.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import random
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

HAPPENED = datetime(2026, 1, 1, tzinfo=timezone.utc)
FACT = {"kind": "semantic", "source": "benchmark", "happened": HAPPENED}
#: Seconds that a writer may take to store its first record.
START = 60.0


def _milliseconds(call: Callable[[], Any], repeat: int) -> float:
    """Return the median time of ``call``."""
    taken = []
    for _ in range(repeat):
        start = time.perf_counter()
        call()
        taken.append((time.perf_counter() - start) * 1000)
    # To a microsecond: a small file takes less than a tenth of a millisecond.
    return round(statistics.median(taken), 3)


def measure(records: int, repeat: int) -> dict[str, Any]:
    """Return the milliseconds of each call on a file with ``records`` records."""
    from scikitplot.agent import FileLongTermMemory, LongTermRecord  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as folder:

        def opened() -> Any:
            return FileLongTermMemory(
                folder, namespace="benchmark", max_records=records + repeat
            )

        memory = opened()
        # One change for all of them: one call each would write the file as often.
        with memory._changing() as stored:
            for number in range(records):
                text = f"the user prefers short answers, number {number} " * 4
                record = LongTermRecord(text=text, written=HAPPENED, **FACT)
                stored[record.id] = record
        numbers = iter(range(repeat))
        return {
            "records": records,
            "file_mb": round(memory.path.stat().st_size / 1e6, 1),
            "first_read_ms": _milliseconds(lambda: opened().items(), repeat),
            "recall_ms": _milliseconds(lambda: memory.recall("short answers"), repeat),
            "remember_ms": _milliseconds(
                lambda: memory.remember(f"new {next(numbers)}", **FACT), repeat
            ),
        }


def _write_until_killed(folder: str, name: str, confirmed: str) -> None:
    from scikitplot.agent import FileLongTermMemory  # noqa: PLC0415

    memory = FileLongTermMemory(folder, namespace="benchmark", lock_timeout=START)
    number = 0
    with open(confirmed, "a", encoding="ascii") as out:
        while True:
            record = memory.remember(f"{name} {number} " + "x" * 3000, **FACT)
            out.write(record.id + "\n")
            out.flush()
            number += 1


def kill(rounds: int, writers: int, seed: int) -> dict[str, int]:
    """Kill ``writers`` processes at a random moment, ``rounds`` times."""
    from scikitplot.agent import FileLongTermMemory  # noqa: PLC0415

    spawn, rng = multiprocessing.get_context("spawn"), random.Random(seed)  # noqa: S311
    result = {"writers_killed": 0, "confirmed": 0, "lost": 0, "left_by_a_kill": 0}
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch, "facts")
        for turn in range(rounds):
            lists = [Path(scratch, f"{turn}-{n}.txt") for n in range(writers)]
            processes = []
            for path in lists:
                path.touch()
                args = (str(folder), path.stem, str(path))
                processes.append(spawn.Process(target=_write_until_killed, args=args))
                processes[-1].start()
            end = time.monotonic() + START
            while not all(path.stat().st_size for path in lists):
                if time.monotonic() > end or not all(p.is_alive() for p in processes):
                    break
                time.sleep(0.01)
            time.sleep(rng.random() * 0.2)
            for process in processes:
                result["writers_killed"] += process.is_alive()
                process.kill()
            for process in processes:
                process.join()
            result["left_by_a_kill"] += len(list(folder.glob("*.tmp")))
            memory = FileLongTermMemory(folder, namespace="benchmark")
            stored = {record.id for record in memory.items()}
            # The last line may be cut: that record was not confirmed.
            lines = "".join(path.read_text("ascii") for path in lists).split("\n")
            confirmed = {line for line in lines if len(line) == 64}  # noqa: PLR2004
            result["confirmed"] += len(confirmed)
            result["lost"] += len(confirmed - stored)
            if stored:
                memory.forget(*stored)
        memory.remember("the next change", **FACT)
        result["left_after_the_next_change"] = len(list(folder.glob("*.tmp")))
    return result


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    """Command line; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    commands = parser.add_subparsers(dest="command", required=True)
    timing = commands.add_parser("time", help="milliseconds of each call")
    timing.add_argument("--records", type=_positive, nargs="+", default=[1000, 10_000])
    timing.add_argument("--repeat", type=_positive, default=5)
    killing = commands.add_parser("kill", help="kill processes that write")
    killing.add_argument("--rounds", type=_positive, default=40)
    killing.add_argument("--writers", type=_positive, default=2)
    killing.add_argument("--seed", type=int, default=1)
    for command in (timing, killing):
        command.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "time":
        rows, status = [measure(n, args.repeat) for n in args.records], 0
    else:
        result = kill(args.rounds, args.writers, args.seed)
        whole = result["confirmed"] and not result["lost"]
        rows = [result]
        status = 0 if whole and not result["left_after_the_next_change"] else 1
    if args.json:
        print(json.dumps(rows, indent=1, sort_keys=True))  # noqa: T201
    else:
        for row in rows:
            print(", ".join(f"{name} {value}" for name, value in row.items()))  # noqa: T201
    return status


if __name__ == "__main__":
    sys.exit(main())
