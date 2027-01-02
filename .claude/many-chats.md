# Many chats at once

For a maintainer who has several AI chats, in any number: Claude, Gemini, ChatGPT or others, paid or free.
They work on scikit-plots together without getting in each other's way.

Load this repository in one chat, tell it to follow this file, and say which chats have time:

| You say | You get |
|---|---|
| `1-2 pro, 3-1 free` | one text for each of them; paste it there |
| `look` | what can be merged, what is being checked, what waits for you |
| `look 1471` | the merge rules of this pull request, and what is missing |
| `file for 3-1` | a file to download, for a chat that cannot load the repository |
| `chats` | one line for each chat: whose turn it is, and its title in your list of chats |
| `gone 1-2` | that chat has stopped; its job can go to another one |

**Who are you?** Every chat has a role with a file of its own in `.claude/roles/`: project chat, anchor chat, pull request
chat, check chat. `.claude/roles/README.md` has the lines to paste, the names, and how chats talk on GitHub.

The guide is `plugins/scikitplot-dev/skills/scikitplot-coordinating-chats/SKILL.md`: part 1 is what you say, part 2 is
what the asked chat does.

What is special here:

- Tasks come from the ledger, `upcoming_changes/`, through `next_challenges.py`. A member's draft pull request
  with `Claims: <note path>` holds a task, as `.claude/rules/parallel-sessions.md` says.
- `.claude/many-chats.json` says which changes need which questions.
- `1-2` is the second chat of the first account. Do you have different AIs? Then put the AI in front, such as
  `gemini-1`, so that another AI checks a change where that is possible.
