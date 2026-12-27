## Task: one sentence turns a ledger note into a pull request (2026-12-25, PR 1482)

- Why: the maintainer wrote a long prompt by hand for each note. The words were
  mostly the same; the facts (which files, how to test, what was decided) had to
  be found again by every chat.
- Done, the order: `next_challenges.py` ranks by kind, then repairs before new
  things, then planned before open, then few paths before many. `planned` alone no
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
- Repaired after two checks by other chats: a note that is not free, one that only a
  branch has, and a draft that is taken over each have first steps of their own (they
  all said "not free, stop" before). A push that is refused is explained: two chats
  give their branch the same name. A path that is missing is no longer called "new".
  A broken note stops only itself. `--with-code` reads the commit and not the disk.
- Decided: only GitHub knows the newest `main`. Without it the prompt says "not known".
- Repaired after a second look: a note that `main` does not have was called "new, claim
  nothing". It can also be solved, or newer than the `main` of this clone. Solved (a
  common ancestor or the history of `main` has it): it is not offered. New: only when
  GitHub has named the newest `main`, the checkout has all of it, and `main` never had
  the note. Everything else: get the newest `main` first, and claim it.
- Decided: who has begun counts before the status of a note. A blocked note with an open
  draft is taken over, not claimed twice.
- Decided: `--check` tells which lines no note of today prints, but does not fail: when
  the last note of a kind is solved, nobody else shall get a red test.
- Repaired after a look with the question "can people work with it?": the prompt has the
  answer for attribution, because a question before the claim costs the note. "Take
  another" is run while the draft is open, else the same note comes again. What the
  maintainer decides goes into the tree, in one small pull request. A chat that takes
  over a draft asks for a name: with the number of that draft, two chats have one name.
- Repaired after the same question for #1511, by a chat that had other limits than the one
  that wrote the texts (PR 1518). One branch only: the draft stays and its line `Claims:`
  changes. No push: `--slot 2`. No login: the address has the search in it, because the list
  of pull requests shows only titles. After a claim the program is asked again: it names
  each draft, and the page does not.
- Decided: a note stays held until the decision about it is merged. The draft becomes the
  small pull request, or is closed after that one is open. Before, the next chat got the
  note that the maintainer had just said no to.
- Decided: a decision about a part without a `DESIGN.md` (180 of 207 notes on that day) goes
  below "Decisions I have already taken" in `.claude/new-chat-template.md`; `--review` reads both.
- Decided: the prompt has the whole command for the claim. It said `model-only`, and its own
  first command made a commit with the name and the mail address of the computer. The words
  are lines with the condition `attribution=...`, so another setting gives another command.
- Decided: `--decisions` has numbers, and a number counts only for the list of the same chat.
  With `--github` it names the pull request that holds a note: the answer can be there already.
- Decided: a chat that goes on with a draft asks what `next_challenges.py` asks: is the branch
  in this repository, and is it no robot? GitHub lets only members open a pull request from
  such a branch, and calls them `CONTRIBUTOR` for a key that does not show the membership.
- Decided: a note that only a branch has is brought to `main` by its draft, also when the
  maintainer wants another one first. Who closes a draft without work deletes its branch.
- Known: Python 3.9 and newer write the same bytes. 3.8 counts lines inside f-strings
  differently, so a place can be named a few lines beside. It also cannot read two test
  files of `corpus`; only this is said in the prompt.
- Measured on 215 notes: one prompt in 1 to 4 seconds, also with `--with-code` (one `git`
  reads all files; one for each file took half a minute). All of them in 40 seconds.
