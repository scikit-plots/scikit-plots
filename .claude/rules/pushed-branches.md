# Pushed branches

Apply before every push to a repository of the project, in every chat.

1. A pushed branch may be merged at any moment, whatever its name or state.
   Push only what may be on `main` as it is.
2. Read `git diff --stat origin/main...HEAD` before each push. Every removed
   file is meant.
3. Experiments never go to the project's repositories. Use a scratch
   repository or a fork; without one, say what cannot be tried and ask.
4. Never remove or switch off a workflow or a check to make a test quieter.
5. A pull request that removes a file under `.github/`, or more than 50
   files, has a line `Removes: <path>` for each file or folder. Check with
   `python -B maintenances/_repo/_maintenance/tools/check_note_links.py --body-file BODY.md --git-diff origin/main`.

Full rule: engineering Rule 181
(`plugins/_shared/skills/scikitplot-engineering-rules/rules/delivery.md`).
