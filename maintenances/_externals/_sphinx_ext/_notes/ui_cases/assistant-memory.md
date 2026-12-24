# What is tested: assistant-memory

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/assistant-memory.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>chats.go-on-with</code> (normal) A new chat keeps the one before, and one press goes on with it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Start a new chat**
7. → `#ai-assistant-panel-body` does not say `of the test model.`
8. → `.ai-assistant-panel-earlier` says `Go on with`
9. → `.ai-assistant-panel-earlier` says `Kept until you close this tab.`
10. Press `.ai-assistant-panel-earlier .ai-assistant-panel-chip >> nth=0`
11. → `#ai-assistant-panel-body` says `of the test model.`
12. → the keyboard is in the field **Your question**
13. → there are 1 of `.ai-assistant-panel-bubble--user`
14. Reload the page
15. Press the button **Open AI Assistant** if it is shown
16. → `#ai-assistant-panel-body` says `of the test model.`

</details>

<details><summary><code>chats.list</code> (normal) All chats in a list: rename, open, delete</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Start a new chat**
7. Type into the field **Your question**: `Show me a quick usage example.`
8. Press the key `Enter`
9. → `#ai-assistant-panel-body` says `of the test model.`
10. Press the button **Open menu**
11. Press the menuitem **Chats, shortcut H**
12. → there are 2 of `.ai-assistant-panel-chat-row`
13. → `.ai-assistant-panel-chat-row >> nth=0` says `Open now`
14. Press the button **Rename: What does this page cover?**
15. Type into the field **Name of this chat**: `The overview`
16. Press the key `Enter`
17. → `#ai-assistant-panel-chats-sheet` says `The overview`
18. Press the button **Delete: Show me a quick usage example.**
19. → `#ai-assistant-panel-chats-sheet` says `Delete “Show me a quick usage example.”?`
20. → the keyboard is in the button **Cancel**
21. Press the key `Escape`
22. → the button **Delete: Show me a quick usage example.** is visible
23. Press the button **Delete: Show me a quick usage example.**
24. Press the button **Delete**
25. → there are 1 of `.ai-assistant-panel-chat-row`
26. Press `.ai-assistant-panel-chat-open >> nth=0`
27. → `#ai-assistant-panel-chats-sheet` is not visible
28. → `.ai-assistant-panel-bubble--user` says `What does this page cover?`

</details>

<details><summary><code>chats.on-this-device</code> (normal) Kept on this device, a chat is there after its tab was closed</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Start a new chat**
7. Press the button **Keep them on this device**
8. → `.ai-assistant-panel-earlier` says `Kept on this device for 90 days`
9. Type into the field **Your question**: `Why is my curve flat?`
10. Press the key `Enter`
11. → `#ai-assistant-panel-body` says `of the test model.`
12. Open guide in another tab and go on there
13. Go to the tab that was in front before
14. Close this tab
15. Press the button **Open AI Assistant**
16. → `.ai-assistant-panel-earlier` says `Why is my curve flat?`
17. → `.ai-assistant-panel-earlier` says `What does this page cover?`
18. Press `.ai-assistant-panel-earlier .ai-assistant-panel-chip >> nth=0`
19. → `#ai-assistant-panel-body` says `of the test model.`
20. → `.ai-assistant-panel-chat-privacy` says `Your chats are kept on this device for 90 days.`

</details>

<details><summary><code>chats.asked-once</code> (normal) After the first answer the panel asks once whether to keep the chat, and Keep it does that</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. → `.ai-assistant-panel-keep-ask` says `This chat ends with this tab.`
7. Press the button **Keep it**
8. → `.ai-assistant-panel-keep-ask` is not visible
9. Open guide in another tab and go on there
10. Go to the tab that was in front before
11. Close this tab
12. Press the button **Open AI Assistant**
13. → `.ai-assistant-panel-earlier` says `What does this page cover?`
14. → `.ai-assistant-panel-earlier` says `Kept on this device for 90 days`

</details>

<details><summary><code>chats.speak-hint-stays-small</code> (normal) After a new chat, a deleted one and the next page the hint about speaking stays small</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. → `.ai-assistant-panel-speak-row[data-collapsed=true]` is visible
7. Press the button **Start a new chat**
8. → `.ai-assistant-panel-speak-row[data-collapsed=true]` is visible
9. Press `.ai-assistant-panel-earlier .ai-assistant-panel-chip >> nth=0`
10. → `#ai-assistant-panel-body` says `of the test model.`
11. Press the button **Open menu**
12. Press the menuitem **Chats, shortcut H**
13. Press the button **Delete: What does this page cover?**
14. Press `.ai-assistant-panel-chat-ask button >> nth=0`
15. → there are 0 of `.ai-assistant-panel-chat-row`
16. Press the button **Close Chats**
17. → `.ai-assistant-panel-speak-row[data-collapsed=true]` is visible
18. Reload the page
19. Press the button **Open AI Assistant** if it is shown
20. → `.ai-assistant-panel-speak-row[data-collapsed=true]` is visible
21. Press the button **Show the speak hint**
22. → `.ai-assistant-panel-speak-row[data-collapsed=false]` is visible

</details>

<details><summary><code>chats.undo-is-in-view</code> (edge) After a press by mistake the chat before is in view, also on a phone</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `Why is my curve flat?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Start a new chat**
7. Wait 0.5 s
8. → `.ai-assistant-panel-earlier .ai-assistant-panel-chip >> nth=0` is inside the window and nothing covers it

</details>

<details><summary><code>chats.typed-text-stays</code> (edge) What is typed and not sent survives a new chat</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Type into the field **Your question**: `A question for a new chat`
7. Press the button **Start a new chat**
8. → the field **Your question** holds `A question for a new chat`

</details>

<details><summary><code>chats.nothing-to-keep</code> (edge) A new chat without a question leaves no entry</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Start a new chat**
4. Press the button **Start a new chat**
5. Wait 0.4 s
6. → `.ai-assistant-panel-earlier` is not visible
7. Press the button **Open menu**
8. Press the menuitem **Chats, shortcut H**
9. → `#ai-assistant-panel-chats-sheet` is visible
10. → there are 0 of `.ai-assistant-panel-chat-row`

</details>

<details><summary><code>chats.search</code> (edge) From eight chats on, a field finds what was said</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `Question number 1 about curves`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Start a new chat**
7. Type into the field **Your question**: `Question number 2 about curves`
8. Press the key `Enter`
9. → `#ai-assistant-panel-body` says `of the test model.`
10. Press the button **Start a new chat**
11. Type into the field **Your question**: `Question number 3 about calibration`
12. Press the key `Enter`
13. → `#ai-assistant-panel-body` says `of the test model.`
14. Press the button **Start a new chat**
15. Type into the field **Your question**: `Question number 4 about curves`
16. Press the key `Enter`
17. → `#ai-assistant-panel-body` says `of the test model.`
18. Press the button **Start a new chat**
19. Type into the field **Your question**: `Question number 5 about curves`
20. Press the key `Enter`
21. → `#ai-assistant-panel-body` says `of the test model.`
22. Press the button **Start a new chat**
23. Type into the field **Your question**: `Question number 6 about curves`
24. Press the key `Enter`
25. → `#ai-assistant-panel-body` says `of the test model.`
26. Press the button **Start a new chat**
27. Type into the field **Your question**: `Question number 7 about curves`
28. Press the key `Enter`
29. → `#ai-assistant-panel-body` says `of the test model.`
30. Press the button **Start a new chat**
31. Type into the field **Your question**: `Question number 8 about curves`
32. Press the key `Enter`
33. → `#ai-assistant-panel-body` says `of the test model.`
34. Press the button **Start a new chat**
35. Press the button **Open menu**
36. Press the menuitem **Chats, shortcut H**
37. → there are 8 of `.ai-assistant-panel-chat-row`
38. Type into the field **Search chats**: `CALIBRÀTION`
39. → there are 1 of `.ai-assistant-panel-chat-row`
40. → `#ai-assistant-panel-chats-sheet` says `1 of 8 chats`
41. Type into the field **Search chats**: `nothing like this`
42. → there are 0 of `.ai-assistant-panel-chat-row`
43. → `#ai-assistant-panel-chats-sheet` says `0 of 8 chats`

</details>

<details><summary><code>chats.other-tab</code> (edge) In this tab means in no other tab</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Start a new chat**
7. Open guide in another tab and go on there
8. Press the button **Open AI Assistant**
9. Wait 0.5 s
10. → `.ai-assistant-panel-earlier` is not visible

</details>

<details><summary><code>chats.two-tabs</code> (edge) A chat that goes on in one tab is up to date in the other</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Open menu**
7. Press the menuitem **Chats, shortcut H**
8. Press the radio **On this device**
9. Wait 0.5 s
10. Open guide in another tab and go on there
11. Press the button **Open AI Assistant**
12. Press `.ai-assistant-panel-earlier .ai-assistant-panel-chip >> nth=0`
13. Type into the field **Your question**: `And in one line?`
14. Press the key `Enter`
15. → `#ai-assistant-panel-body` says `of the test model.`
16. → there are 2 of `.ai-assistant-panel-bubble--user`
17. Go to the tab that was in front before
18. → there are 2 of `.ai-assistant-panel-bubble--user`

</details>

<details><summary><code>chats.deleted-is-deleted</code> (edge) A chat that is deleted in one tab goes from the other</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Open menu**
7. Press the menuitem **Chats, shortcut H**
8. Press the radio **On this device**
9. Wait 0.5 s
10. Open guide in another tab and go on there
11. Press the button **Open AI Assistant**
12. Press the button **Open menu**
13. Press the menuitem **Chats, shortcut H**
14. Press the button **Delete: What does this page cover?**
15. Press the button **Delete**
16. → there are 0 of `.ai-assistant-panel-chat-row`
17. Go to the tab that was in front before
18. → `#ai-assistant-panel-body` does not say `of the test model.`
19. → `.ai-assistant-notifications` says `This chat was deleted in another tab.`

</details>

<details><summary><code>chats.back-to-the-tab</code> (edge) To leave the device asks before it deletes, and then nothing is left there</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Start a new chat**
7. Press the button **Keep them on this device**
8. Type into the field **Your question**: `Why is my curve flat?`
9. Press the key `Enter`
10. → `#ai-assistant-panel-body` says `of the test model.`
11. Press the button **Open menu**
12. Press the menuitem **Chats, shortcut H**
13. Press the radio **In this tab**
14. → `#ai-assistant-panel-chats-sheet` says `This deletes the other chat from this device.`
15. Press the button **Cancel**
16. → there are 2 of `.ai-assistant-panel-chat-row`
17. Press the radio **In this tab**
18. Press the button **Delete it**
19. → there are 1 of `.ai-assistant-panel-chat-row`
20. → `#ai-assistant-panel-chats-sheet` says `Kept until you close this tab.`
21. Open guide in another tab and go on there
22. Press the button **Open AI Assistant**
23. Wait 0.5 s
24. → `.ai-assistant-panel-earlier` is not visible

</details>

<details><summary><code>chats.delete-all</code> (edge) Delete all leaves nothing, here and in other tabs</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Start a new chat**
7. Press the button **Keep them on this device**
8. Type into the field **Your question**: `Why is my curve flat?`
9. Press the key `Enter`
10. → `#ai-assistant-panel-body` says `of the test model.`
11. Press the button **Open menu**
12. Press the menuitem **Chats, shortcut H**
13. Press the button **Delete all**
14. → `#ai-assistant-panel-chats-sheet` says `Delete all 2 chats, also the open one?`
15. Press the button **Delete all**
16. → there are 0 of `.ai-assistant-panel-chat-row`
17. Reload the page
18. Press the button **Open AI Assistant** if it is shown
19. Wait 0.5 s
20. → `.ai-assistant-panel-earlier` is not visible
21. → `#ai-assistant-panel-body` does not say `of the test model.`
22. Open guide in another tab and go on there
23. Press the button **Open AI Assistant** if it is shown
24. Wait 0.5 s
25. → `.ai-assistant-panel-earlier` is not visible

</details>

<details><summary><code>chats.nowhere</code> (edge) Nowhere means gone with the page</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Open menu**
4. Press the menuitem **Chats, shortcut H**
5. Press the radio **Nowhere**
6. → `#ai-assistant-panel-chats-sheet` says `There until you leave or reload this page.`
7. Press the button **Close Chats**
8. Type into the field **Your question**: `What does this page cover?`
9. Press the key `Enter`
10. → `#ai-assistant-panel-body` says `of the test model.`
11. Press the button **Start a new chat**
12. → `.ai-assistant-panel-earlier` says `What does this page cover?`
13. Reload the page
14. Press the button **Open AI Assistant** if it is shown
15. Wait 0.5 s
16. → `.ai-assistant-panel-earlier` is not visible
17. Press the button **Open menu**
18. Press the menuitem **Chats, shortcut H**
19. → `#ai-assistant-panel-chats-sheet` says `There until you leave or reload this page.`

</details>

<details><summary><code>chats.keyboard</code> (edge) The list with the keyboard alone</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Start a new chat**
7. Type into the field **Your question**: `Why is my curve flat?`
8. Press the key `Enter`
9. → `#ai-assistant-panel-body` says `of the test model.`
10. Press the button **Open menu**
11. Press the key `h`
12. Wait 0.5 s
13. → the keyboard is in `.ai-assistant-panel-chat-open >> nth=0`
14. Press the key `Tab`
15. Press the key `Tab`
16. → the keyboard is in the button **Delete: Why is my curve flat?**
17. Press the key `Enter`
18. → the keyboard is in the button **Cancel**
19. Press the key `Shift+Tab`
20. Press the key `Enter`
21. Wait 0.5 s
22. → the keyboard is in `.ai-assistant-panel-chat-open >> nth=0`
23. Press the key `Escape`
24. → `#ai-assistant-panel-chats-sheet` is not visible

</details>

<details><summary><code>chats.long-answer</code> (edge) A chat with a very long answer is there after a reload, and after a new chat</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Type into the field **Your question**: `Write the module sample:whole`
7. Press the key `Enter`
8. → `#ai-assistant-panel-body` says `The end of the file.`
9. Reload the page
10. Press the button **Open AI Assistant** if it is shown
11. → `#ai-assistant-panel-body` says `The end of the file.`
12. → there are 2 of `.ai-assistant-panel-bubble--user`
13. Press the button **Start a new chat**
14. Press `.ai-assistant-panel-earlier .ai-assistant-panel-chip >> nth=0`
15. → `#ai-assistant-panel-body` says `The end of the file.`
16. → there are 2 of `.ai-assistant-panel-bubble--user`

</details>

<details><summary><code>chats.long-answer-on-this-device</code> (edge) Kept on this device, a chat with a very long answer opens in another tab</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Keep it**
7. Type into the field **Your question**: `Write the module sample:whole`
8. Press the key `Enter`
9. → `#ai-assistant-panel-body` says `The end of the file.`
10. Reload the page
11. Press the button **Open AI Assistant** if it is shown
12. → `#ai-assistant-panel-body` says `The end of the file.`
13. → there are 2 of `.ai-assistant-panel-bubble--user`
14. Open guide in another tab and go on there
15. Go to the tab that was in front before
16. Close this tab
17. Press the button **Open AI Assistant**
18. Press `.ai-assistant-panel-earlier .ai-assistant-panel-chip >> nth=0`
19. → `#ai-assistant-panel-body` says `The end of the file.`

</details>

<details><summary><code>chats.asked-and-no</code> (edge) No is an answer: nobody is asked again</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press `.ai-assistant-panel-keep-ask button >> nth=1`
7. → `.ai-assistant-panel-keep-ask` is not visible
8. Press the button **Start a new chat**
9. Type into the field **Your question**: `Why is my curve flat?`
10. Press the key `Enter`
11. → `#ai-assistant-panel-body` says `of the test model.`
12. → `.ai-assistant-panel-keep-ask` is not visible

</details>

<details><summary><code>chats.versions-stay</code> (edge) Another version of a question is still there after a new chat</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Ask this question again…**
7. → `.ai-assistant-panel-versions` says `2 / 2`
8. Press the button **Start a new chat**
9. Press `.ai-assistant-panel-earlier .ai-assistant-panel-chip >> nth=0`
10. → `.ai-assistant-panel-versions` says `2 / 2`
11. Press `[data-version-step='-1']`
12. → `.ai-assistant-panel-versions` says `1 / 2`
13. → `#ai-assistant-panel-body` says `of the test model.`

</details>

<details><summary><code>chats.refused</code> (failure) A browser that keeps nothing says so, and the chat stays in the tab</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Let the browser refuse its database from now on, as some private windows do
3. Reload the page
4. Press the button **Open AI Assistant**
5. Type into the field **Your question**: `What does this page cover?`
6. Press the key `Enter`
7. → `#ai-assistant-panel-body` says `of the test model.`
8. Press the button **Start a new chat**
9. Press the button **Keep them on this device**
10. → `.ai-assistant-notifications` says `This browser keeps nothing for this site.`
11. → `.ai-assistant-panel-earlier` says `What does this page cover?`
12. → `.ai-assistant-panel-earlier` says `Kept until you close this tab.`

</details>

<details><summary><code>chats.full-tab</code> (failure) When the tab is full, the chat that the device keeps goes on whole</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → there are 1 of `.ai-assistant-panel-bubble--user`
6. → there are 1 of `.ai-assistant-panel-bubble--assistant`
7. Press the button **Keep it**
8. Let the browser refuse to store entries that begin with `ai-assistant-transcript` from the next page on, as when it is full
9. Wait 0.8 s
10. Reload the page
11. Press the button **Open AI Assistant** if it is shown
12. → there are 1 of `.ai-assistant-panel-bubble--user`
13. Type into the field **Your question**: `Which options are there?`
14. Press the key `Enter`
15. → there are 2 of `.ai-assistant-panel-bubble--user`
16. → there are 2 of `.ai-assistant-panel-bubble--assistant`
17. Wait 0.8 s
18. Reload the page
19. Press the button **Open AI Assistant** if it is shown
20. → there are 2 of `.ai-assistant-panel-bubble--user`
21. Type into the field **Your question**: `And in colour?`
22. Press the key `Enter`
23. → there are 3 of `.ai-assistant-panel-bubble--user`
24. → there are 3 of `.ai-assistant-panel-bubble--assistant`
25. Wait 0.8 s
26. Reload the page
27. Press the button **Open AI Assistant** if it is shown
28. → there are 3 of `.ai-assistant-panel-bubble--user`
29. → `#ai-assistant-panel-body` says `Which options are there?`

</details>

<details><summary><code>chats.hostile-title</code> (hostile) A question that holds a script is only text in the list</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `<img src=x onerror=window.__canary=1>`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Start a new chat**
7. → `.ai-assistant-panel-earlier` says `<img src=x onerror=window.__canary=1>`
8. Press the button **Open menu**
9. Press the menuitem **Chats, shortcut H**
10. → `#ai-assistant-panel-chats-sheet` says `<img src=x onerror=window.__canary=1>`

</details>

<details><summary><code>chats.damaged-in-the-tab</code> (hostile) A damaged open chat says so instead of leaving an empty panel without a word</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Put `[{"role":"system","text":"<script>window.__canary=1</script>"}]` into the browser storage entry `ai-assistant-transcript…` (`name…`: into every entry that begins so; there must be one)
7. Reload the page
8. Press the button **Open AI Assistant** if it is shown
9. → `.ai-assistant-notifications` says `The chat of this tab was damaged and could not be opened.`

</details>

<details><summary><code>chats.damaged</code> (hostile) A damaged chat says so, and the list still works</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Start a new chat**
7. Put `{"messages":[{"role":"system","text":"<script>window.__canary=1</script>"}]}` into the browser storage entry `ai-assistant-chats-v1:…` (`name…`: into every entry that begins so; there must be one)
8. Press `.ai-assistant-panel-earlier .ai-assistant-panel-chip >> nth=0`
9. → `.ai-assistant-notifications` says `This chat is damaged and cannot be opened.`
10. Press the button **Open menu**
11. Press the menuitem **Chats, shortcut H**
12. Press the button **Delete: What does this page cover?**
13. Press the button **Delete**
14. → there are 0 of `.ai-assistant-panel-chat-row`

</details>
