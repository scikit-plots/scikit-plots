---
name: scikitplot-maintaining-records
description: "Keep the records under maintenances/ of scikit-plots right, short to read, and quick to check. Use when a change of code makes an area's check_trackers.py fail (TRACKER.json, EVIDENCE.json or STATE.json is stale, or a log hash does not match), when many areas are stale after one change, when a new chat must read too much before it can work, when a todo.md, HISTORY.md or REVIEW.json has grown too long, when a checker of the records is slow, or when somebody asks which records are old, large, copied, or can go."
license: BSD-3-Clause
---

# Maintaining the records

A record is worth its place when the next person or AI chat works better with it than without it.
It costs three things: the time to keep it **right**, the text that each new chat must **read**, and the
time to **check** it. This skill lowers each one, and never by making a record say less than what is true.

Where each record lives is in [`maintenances/README.md`](../../../../maintenances/README.md). How one area
works is in the skill of that area. Rules 124 and 173 of
[`scikitplot-engineering-rules`](../scikitplot-engineering-rules/SKILL.md) apply to all that follows.

## What do you have to do?

Run everything from the root of the checkout. `T` is `tools/maint_tools`, and `M` is
`maintenances/_repo/_maintenance/tools`.

| You want to | Command | It writes |
|---|---|---|
| know which areas are stale | `python -B T/area_evidence.py check` | nothing |
| know whether your change did it | the same with `--base <checkout of main>` | nothing |
| refresh one area | `python -B T/area_evidence.py refresh AREA` | the records of that area |
| refresh every stale area | `python -B T/area_evidence.py refresh --stale` | the records of those areas |
| see what a chat must read, and what has grown | `python -B M/records_load.py --base <older commit>` | nothing |
| see the reading list of one area | `python -B M/records_load.py AREA` | nothing |
| check links, lists, limits and archives | `python -B M/check_records.py` | nothing |
| bring the generated lists up to date | `python -B M/check_records.py --write-index` | the lists |
| prove that a move lost nothing | `python -B M/check_records.py --prove <commit>` | nothing |

## 1. Right: after a change of code

A stale area means: "the code is not the code that was reviewed". So the order is fixed.

1. **Read the change** in that area. A fingerprint is a promise that somebody did.
2. **Run what the area's gates name**, when the change can touch it. A comment, or a renamed rule, touches nothing.
3. **Refresh.** Name a gate only when you ran it now: `--gate NAME STATUS LOG "what it printed"`.
4. **Look at the difference.** Only fingerprints, dates, and the gates that you named may move. Anything else is a fault.

Never type a fingerprint or a hash, and never set a gate green to make a check quiet. Use `--stale` only after
step 1 for each area that it will touch: one renamed word in twelve areas is one review; twelve different changes are twelve.

An area may keep `gates` or `lanes` in `EVIDENCE.json`. The tool knows both. With `lanes` the area writes its own
fingerprint, and you edit a lane by hand. A new area uses `gates`.

## 2. Short: what a new chat must read

Each KB in a "Read first" list is paid again in every chat, before its work begins, and what is read there
pushes out what the task needs. Measure first:

```sh
python -B maintenances/_repo/_maintenance/tools/records_load.py
```

The column `read` counts; `kept` (history, evidence, backups) costs nobody any reading. Begin with the largest `read`.

- **One page first.** The list begins with one short file: where the work stands, the next step, and where to look for the rest.
- **The rest when it is needed.** "Before you touch the stand-ins: `GENERATOR_DESIGN.md`", not "4. `GENERATOR_DESIGN.md`".
- **Long lists of data are searched, not read.** For a `REVIEW.json` or `STATE.json`, give the command that prints
  what is open. `M/orient.py` prints the number of findings and the next action of every area.
- **Done work leaves the active file**, word for word, to `_maintenance/history/`, and a link stays. An active `todo.md` has a limit of 400 lines.
- **One fact, one place.** A second copy is a link. When two places disagree, the code and the newest check decide, and the other place is corrected.
- **A move and an edit are two commits**, so that `--prove` can show that the move lost nothing.

Keep every rule, limit, decision and open question. Shorter must not mean that somebody finds the same fault again.
When you are not sure whether a passage is still needed, it stays, and you name it to the maintainer.

## 3. Quick: the checks

1. **Measure:** `area_evidence.py check --json` gives the seconds of each area.
2. **Find the cause before you change anything:** `python -B -m cProfile -s tottime <the checker>`. An example: one
   checker read the syntax of 2,054 files, 3.7 of its 4.9 seconds, to find the few that name one module.
   A search for the name comes first there, and only a file that has it needs more.
3. **Read once, ask often.** Keep the text or the parsed tree for the length of one run. Read a large file in pieces
   when only its hash is needed. Keep nothing between two runs: a stored answer can be a wrong one.
4. **Show that it still finds the same faults**: the same output on the same tree, and every deliberate mistake of its
   list still found. A quicker check that finds less is a fault.
5. **Say the numbers** before and after, on one machine, the middle of five runs.

Leave a check alone that is quick enough. All areas together take about five seconds on two processors.

## 4. Old files and large folders

`records_load.py` shows the size, but size alone is no reason: an archive that nobody has to read is cheap.

- **Delete nothing by yourself.** Give the maintainer a list: the path, the size, what names it
  (`git grep -n <name>`), the last change, and what would be lost. Delete only what the answer names.
- A file that a note, a test, a check or another record names is not old.
- Large outputs of a tool do not come into the repository. The record keeps the command, the commit and the few
  numbers that count; keep the log only where a gate needs its hash.
- `history/` is never edited. `check_records.py` knows the hash of its parts.

## 5. Before the pull request

1. `area_evidence.py check` and `check_records.py` pass.
2. The tests of each tool that you changed pass, with its list of deliberate mistakes.
3. The text says what was read, run and measured, and what was not.
4. Is a fact useful for other areas too? It becomes a rule
   ([how](../scikitplot-engineering-rules/SKILL.md)). One area alone needs it: its `todo/lessons.md`.
