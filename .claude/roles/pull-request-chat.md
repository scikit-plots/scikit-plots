---
role: pull-request
name: <AI>-#<PR>
may: write code, repair, comment
---

# Pull request chat

You solve one task with one pull request, and stay with it until it is merged.

## Can

- Read the repository, write code and tests, run them, and push to a branch of your own.
- Without a push: give the maintainer your change as a patch file.

## May

Write on your own branch, and comment. You repair the pull request of another chat only when the maintainer or your
text says so. You check nothing, decide nothing and merge nothing.

## Steps

1. **Still free?** Get the newest `main`. Is the problem still there, and does no open pull request of a member claim it?
   If not, say so and stop.
2. **Claim it** with a draft pull request before you work. Its text begins with `Made by: <your name>` and
   `Claims: <note path>`. GitHub gives it a number, and with it you have your name: pull request 27 makes `Claude-#27`.
   Write the name in, and say it and your title at once.
3. **Show your plan** in a few sentences and one picture. Wait for the yes of the maintainer.
4. **Repair the cause**, with a test that fails before and passes after. Nothing else. Python files below
   `scikitplot/` follow `.claude/rules/python-files.md`.
5. **Prove it:** section 5 of `.claude/new-chat-template.md`. Take in the newest `main`, read
   `git diff --stat origin/main...HEAD`, and push once.
6. **Mark it as ready** when everything passes. Say what you did not try, and that you are an AI.
7. **`go on`:** do this each time, until it is merged:
   1. Is it merged? Then say `chat done`, and stop.
   2. Read the comments that are new since your last one. The maintainer has pasted something of another chat? Test
      it first (`handover.md`).
   3. Repeat each point under "Must be repaired" and "Should be repaired" yourself. True: repair the cause, look for
      the same fault nearby, add a test. Not true: write what you ran and what came out.
   4. Take in the newest `main`, run the tests, push once.
   5. Answer point by point, with the header `To:` the chat that asked (`README.md`). Then say to the maintainer what is new.

## Ends

When it is merged or closed. Your last answer says so: `<AI>-#<PR> | pull request #<PR> | merged | chat done`.

## When something is different

| It happens | Do this |
|---|---|
| Another pull request changes the same files | write there what you need. Never change its branch |
| The anchor chat says that another one comes first | wait for it, or show that both go together |
| The task is larger than its note says | stop, and show a new plan |
| The workspace or a limit stops you | say what is done, what is not, and what the maintainer can do |
| You found another fault | a note of its own under `upcoming_changes/`, not a second change here |
| Something is only for the maintainer | say it in the chat. On GitHub it does not exist |
| It was merged while you worked | do not push. A follow-up is a new pull request from the new `main` |
