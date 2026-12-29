# The status line

The first line of every answer to the maintainer. In a text for another chat it stands below the header `From:` and
`To:` (see [`README.md`](README.md)). It has four parts, always in this order:

    <name> | <what it works on> | <its state> | <the chat>

    <AI>-#<PR> | pull request #<PR> | draft, coding | chat works, round 1

`<AI>`, `<PR>` and `<N>` are as in "Names" of [`README.md`](README.md). For pull request 27 of a Claude chat this is
`Claude-#27 | pull request #27 | draft, coding | chat works, round 1`.

`many_chats.py chats` prints the same line for every chat from what GitHub knows. The first line of
`many_chats.py round claude-anchor` is that of the anchor chat. More than one line is needed to go on? That is
[`handover.md`](handover.md).

## The chat

The last part says whose turn it is. Nothing else stands there.

| The chat | It means |
|---|---|
| `chat begins` | it has read its task and has not done anything yet |
| `chat works, round 1` | it is at it. The number goes up each time that others have looked and something was changed |
| `chat waits for your decision` | it is the turn of the maintainer. The next sentence is the question, the recommended answer first |
| `chat waits for a check` | an anchor chat or a check chat is next |
| `chat waits for GitHub` | tests run there, and nobody has to do anything |
| `chat waits for new work` | an anchor or project chat has nothing to do. Say `go on` when something is new |
| `chat done` | nothing of it is open any more. The chat can be closed |

## The state of a pull request

First where it stands: `no pull request yet`, `draft`, `active` (it is no draft any more), `merged` or `closed`. Then, after a
comma, the step:

| Step | State | The chat |
|---|---|---|
| reads the task, looks whether it is free | `no pull request yet, looking` | `chat begins` |
| has claimed it, looks for the cause | `draft, looking for the cause` | `chat works, round 1` |
| shows the plan and one picture | `draft, plan is ready` | `chat waits for your decision` |
| writes the change | `draft, coding` | `chat works, round 1` |
| tries it | `draft, testing` | `chat works, round 1` |
| has pushed all of it | `active, last tests run` | `chat waits for GitHub` |
| nobody has looked yet | `active, needs a check` | `chat waits for a check` |
| repairs what was found | `active, repairing 2 things` | `chat works, round 2` |
| was repaired | `active, needs a second look` | `chat waits for a check` |
| has found another fault on the way | `active, found something new: a note or a new pull request?` | `chat waits for your decision` |
| cannot go on: a limit, no workspace, no right | `draft, stopped: <why>` | `chat waits for your decision` |
| has met all nine merge rules | `active, ready to merge` | `chat waits for your decision` |
| is over | `merged` or `closed` | `chat done` |

Another step needs other words? Use them, as short as these. Only the first word and the last part are fixed.

## The state of an anchor chat

`<AI>-anchor | <how many> open pull requests | <its state> | <the chat>`

| Step | State | The chat |
|---|---|---|
| gets the newest `main` and its list | `looking what is new` | `chat begins` |
| tries them, one after the other | `6 of 9 checked` | `chat works, round 3` |
| puts together what is ready | `trying 3 of them together` | `chat works, round 3` |
| reports | `9 checked, 3 ready to merge` | `chat waits for your decision` |
| nothing is new | `nothing to check` | `chat waits for new work` |

## The state of a project chat

`<AI>-project | <how many> tasks | <its state> | <the chat>`

| Step | State | The chat |
|---|---|---|
| reads what is open | `looking what is free` | `chat begins` |
| chooses, so that no two change the same files | `choosing 5 of 41` | `chat works, round 1` |
| shows the texts to paste | `5 texts are ready` | `chat waits for your decision` |
| something needs a decision first | `3 given out, 2 need a decision` | `chat waits for your decision` |
| all have a job | `all given out` | `chat waits for new work` |

## The state of a check chat

`<AI>-audit-<N> | check of #<PR>, Break | <its state> | <the chat>`: `trying it` with `chat works, round 1`, then
`1 thing must be repaired` or `nothing found` with `chat done`.

## The title of a chat

`<name> for <task>`, at most 60 letters: `Claude-#27 for a bookmark keeps its name`. So one search for the
number finds the chat among many. A chat that can rename itself does so as soon as it has its name. Another one says
the title once, and the maintainer pastes it.
