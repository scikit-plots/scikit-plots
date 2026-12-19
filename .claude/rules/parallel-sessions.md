# Parallel sessions

Apply whenever more than one chat or account works on the repository, or a
new chat continues another chat's work. The chats share nothing but the
repository.

1. Facts come from a freshly fetched `origin/main` and
   `python -B maintenances/_repo/_maintenance/tools/orient.py --github`,
   never from a chat's list.
2. Pick with
   `python -B maintenances/_repo/_maintenance/tools/next_challenges.py --github --slot K`
   (your own K).
3. Claim before the first real commit: a draft pull request whose body has
   `Claims: <note path>` (or `Claims: none`). Only that block and the
   `Closes note:` / `Narrows note:` lines claim; a deleted note needs its
   `Closes note:` line.
4. One root cause per pull request; never edit another session's branch.
5. Review another session's pull request with the template's section 5
   checks and post the evidence before it is merged.
6. Hand over through the tree (pull request, ledger note, area records),
   never only in a chat.

Full rule: engineering Rule 179
(`plugins/_shared/skills/scikitplot-engineering-rules/rules/delivery.md`);
process: `.claude/new-chat-template.md`, section 9.
