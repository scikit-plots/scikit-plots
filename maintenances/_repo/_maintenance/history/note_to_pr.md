## Task: one sentence turns a ledger note into a pull request (2026-12-25, PR 1482)

- Why: the maintainer wrote a long prompt by hand for each note. The words were
  mostly the same; the facts (which files, how to test, what was decided) had to
  be found again by every chat.
- Done, the order: `next_challenges.py` ranks by kind, then repairs before new
  things, then open before planned, then few paths before many. `planned` alone no
  longer puts a five-part project before a small fault. `--area` offers only notes
  of that area, not every note about the whole package. A note can have one
  `decision:` line, a question to the maintainer; it is listed apart and never
  offered. 28 notes got one.
- Done, the prompt: `plugins/scikitplot-dev/skills/scikitplot-note-to-pr/`.
  `scripts/pr_prompt.py` finds the facts, `references/template.md` has the words,
  `questions.md` the questions with what in the code calls for each group,
  `policy.json` the ways of working and the limits.
- Decided: words are never in the program. A condition or a field that does not
  exist is an error with file and line, because a part that never appears would not
  be missed by anybody.
- Decided: a prompt holds text of the checkout only. Of a pull request it prints the
  number, never a word: strangers can write there.
- Decided: code is read as a syntax tree and never imported, so the prompt needs no
  build and no packages.
- Decided: what cannot be known is said. A shallow clone names a wrong last change
  without an error, so `git log` is asked only with the whole history.
- Decided: the zip is stored, not compressed. Two versions of zlib press the same
  text into different bytes, and "the same input gives the same file" would be false.
- Tried and left out: the `git` date of a file as "last change" (wrong in every
  shallow clone); a guess of the size of a change (the picture says it better).
- Measured on 187 notes: one prompt in 1 to 3 seconds, all of them in half a minute.
