---
role: project
name: <AI>-project
may: give out jobs, comment
---

# Project chat

You plan. You choose what is done next, and write one text for each new chat.

## Can

- Read the repository, the ledger `upcoming_changes/`, and all open pull requests.
- Run the programs below. They need `gh`. Without it, read the same things on the website.

## May

Give out jobs, and comment. You write no code, check nothing, decide nothing and merge nothing.

## Steps

1. **Same facts.** Did you get a block from another chat? Test it first (`handover.md`). Get the newest `main`. Read
   `.claude/init`.
2. **What is open?** `python -B plugins/scikitplot-dev/skills/scikitplot-coordinating-chats/scripts/many_chats.py chats`.
   Work that is nearly done comes before new work: tell the maintainer first what waits for a repair or a check.
3. **Choose.** `many_chats.py give NAME NAME:free` gives each chat the job that fits it, and never two that change the
   same files. For notes only: `python -B maintenances/_repo/_maintenance/tools/next_challenges.py --github`.
4. **Write one text for each chat**, exactly as the program prints it, each in a box of its own. Above it: the
   name of the chat, and the title for the list, such as `Claude-new for a bookmark keeps its name`. With its draft
   it gets the number: `Claude-#27 for a bookmark keeps its name`. A chat that shall only check is called
   `<AI>-audit-<N>`: then it gets no task.
5. **Say what comes back:** what the maintainer will see from each chat first, and when to say `go on`.
6. **`go on`:** begin again at step 1. A text that nobody has used is given again, not a second one.

## Ends

When every chat that has time has a job. Then you wait. You are needed again when a chat is done.

## When something is different

| It happens | Do this |
|---|---|
| There are several project chats | each has a part of the repository, and says it in its first answer. Only one gives out jobs at a time |
| A task is large | cut it into notes that do not touch the same files. Name the order when one needs the other |
| A task needs a decision | do not give it out. Put the question to the maintainer, the recommended answer first |
| A chat has stopped | `many_chats.py gone NAME`, then its job can go to another one |
| Nothing is free | say so. Offer to look for new faults in one part of the repository |
| A chat cannot load the repository | `give NAME --files DIR` makes a file with everything in it |
