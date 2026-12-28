# What is tested: assistant-panel

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/assistant-panel.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>panel.draft-other-page</code> (normal) It is there on another page too</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: browser

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `Why does the curve`
4. Open the page *home*
5. Open the page *hostile*
6. Press the button **Open AI Assistant** if it is shown
7. → the field **Your question** holds `Why does the curve`

</details>

<details><summary><code>panel.long-question-attached</code> (normal) A long text goes along as an attached text</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `first line @LONG@ @LONG@ last line`
4. Press the button **Attach it as text**
5. → the button **Preview pasted-text.txt…** is visible
6. Type into the field **Your question**: `Which line is wrong?`
7. Press the key `Enter`
8. → what went to the chat service contains `Which line is wrong?`
9. → what went to the chat service contains `first line`
10. → what went to the chat service contains `last line`

</details>

<details><summary><code>panel.stays-open-on-the-next-page</code> (normal) An open panel is open on the next page, with its conversation, and the keyboard belongs to the page</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Type into the textbox **Your question**: `half a question`
8. Open the page *contact*
9. Wait 0.6 s
10. → `.ai-assistant-panel--open` is visible
11. → `.ai-assistant-panel-bubble--assistant` is visible
12. → the textbox **Your question** holds `half a question`
13. → the page fetched 0 address(es) with `:8901/` since it was opened
14. Press the key `Tab`
15. → the keyboard is in the link **Skip to main content**

</details>

<details><summary><code>panel.closed-stays-closed</code> (normal) A panel that was closed or made small stays so on the next page</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: browser

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the key `Escape`
5. Wait 0.6 s
6. → `.ai-assistant-panel--open` is not visible
7. Open the page *contact*
8. Wait 0.6 s
9. → `.ai-assistant-panel--open` is not visible
10. Press the button **Open AI Assistant**
11. Wait 0.8 s
12. Open the page *guide*
13. Wait 0.6 s
14. → `.ai-assistant-panel--open` is visible
15. Press `.ai-assistant-panel [aria-label^='Minimize panel']`
16. Wait 0.6 s
17. Open the page *contact*
18. Wait 0.6 s
19. → `.ai-assistant-panel--open` is not visible
20. → the button **Open AI Assistant** is visible

</details>

<details><summary><code>panel.moved-by-its-head</code> (normal) Drag the panel away from what it covers; it stays there on the next page</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. → `#ai-assistant-panel` stands at the right edge of the window (left, right, top or bottom)
5. Drag `.ai-assistant-panel-header-brand` by -5000 px to the right and 0 px down (less than 0: left, up)
6. → `#ai-assistant-panel` stands at the left edge of the window (left, right, top or bottom)
7. → the field **Your question** is visible
8. Reload the page
9. Press the button **Open AI Assistant** if it is shown
10. Wait 0.8 s
11. → `#ai-assistant-panel` stands at the left edge of the window (left, right, top or bottom)
12. Press `.ai-assistant-panel-header-brand` twice, quickly
13. Wait 0.5 s
14. → `#ai-assistant-panel` stands at the right edge of the window (left, right, top or bottom)
15. → `#ai-assistant-panel` stands at the bottom edge of the window (left, right, top or bottom)

</details>

<details><summary><code>panel.tab-through-the-page</code> (normal) With the panel open, each stop of the keyboard on the page can be seen</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Make the window 1200 px wide and 900 px high
5. Wait 0.6 s
6. → `Tab`, pressed until the keyboard has been everywhere, stops at 30 places or more, and each can be seen
7. Open the page *guide*
8. Press the button **Open AI Assistant** if it is shown
9. Wait 0.8 s
10. → `Shift+Tab`, pressed until the keyboard has been everywhere, stops at 30 places or more, and each can be seen
11. Make the window 768 px wide and 1024 px high
12. Open the page *guide*
13. Press the button **Open AI Assistant** if it is shown
14. Wait 0.8 s
15. → `Tab`, pressed until the keyboard has been everywhere, stops at 30 places or more, and each can be seen

</details>

<details><summary><code>panel.ask-about-marked-text</code> (normal) Marked text goes with the next question, and only with that one</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Mark the text of `article p >> nth=0` with the mouse
3. Press the button **Ask about this**
4. Wait 0.8 s
5. → there are 2 of `#ai-assistant-panel-pages .ai-assistant-panel-page-chip`
6. → the button **Ask about this** is not visible
7. → the keyboard is in the textbox **Your question**
8. → 0 request(s) went to the chat service since the page was opened
9. Type into the textbox **Your question**: `What does it mean?`
10. Press the key `Enter`
11. Wait 2 s
12. → what went to the chat service contains `asks about it:\n\nplot_roc draws one line per class.`
13. → there are 1 of `#ai-assistant-panel-pages .ai-assistant-panel-page-chip`
14. → `.ai-assistant-panel-bubble--user` says `“plot_roc draws one line per class”`

</details>

<details><summary><code>panel.ask-about-marked-code</code> (normal) Marked code keeps its lines, and can be taken away before it is sent</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: browser

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Mark the text of `article pre >> nth=0` with the mouse
5. Press the button **Ask about this**
6. Wait 0.5 s
7. → there are 2 of `#ai-assistant-panel-pages .ai-assistant-panel-page-chip`
8. Press `#ai-assistant-panel-pages .ai-assistant-panel-page-chip >> nth=1 >> css=.ai-assistant-panel-page-chip-name`
9. Wait 0.6 s
10. → `.ai-assistant-panel-attachment-preview-dialog, [role=dialog]` is visible
11. Press the key `Escape`
12. Wait 0.4 s
13. Press `#ai-assistant-panel-pages .ai-assistant-panel-page-chip >> nth=1 >> css=.ai-assistant-panel-page-chip-leave`
14. Wait 0.3 s
15. → there are 1 of `#ai-assistant-panel-pages .ai-assistant-panel-page-chip`

</details>

<details><summary><code>panel.model-name</code> (normal) The name of the model can be read</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

It was cut although the row had room (until 23 December 2026).

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. → the text of `.ai-assistant-panel-inline-picker-label` is not cut off

</details>

<details><summary><code>panel.dark-mode</code> (normal) In dark mode the texts on coloured grounds can be read</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Color mode**
3. Press the button **Dark**
4. → every text in the button **Open AI Assistant** stands out from its ground (contrast 4.5, large text 3)
5. Press the button **Open AI Assistant**
6. Type into the field **Your question**: `What draws a ROC curve?`
7. Press the key `Enter`
8. → `.ai-assistant-panel-bubble--assistant` is visible
9. → every text in `.ai-assistant-panel-bubble--user` stands out from its ground (contrast 4.5, large text 3)
10. Press the button **Contribute conversation content to dataset review**
11. → every text in `.ai-assistant-conv-share-format-switcher` stands out from its ground (contrast 4.5, large text 3)
12. Press the button **Close Feedback & contribution**
13. Press the button **Maximize panel**
14. Wait 0.8 s
15. Press the button **Endpoint Configuration…**
16. → every text in `[data-ep-key=default] .ai-assistant-panel-ep-caps` stands out from its ground (contrast 4.5, large text 3)

</details>

<details><summary><code>panel.pressed-with-a-finger</code> (normal) The small buttons have room for a finger</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. → a finger hits each `#ai-assistant-panel > .ai-assistant-panel-header .ai-assistant-panel-icon-btn` on an area of at least 29x43 px, and never the button beside it
5. → a finger hits each `.ai-assistant-panel-contribute-link` on an area of at least 73x43 px, and never the button beside it
6. → a finger hits each `.ai-assistant-panel-site-btn` on an area of at least 32x43 px, and never the button beside it
7. → a finger hits each `.ai-assistant-panel-speak-banner` on an area of at least 40x43 px, and never the button beside it
8. Type into the field **Your question**: `What draws a ROC curve?`
9. Press the key `Enter`
10. → `.ai-assistant-panel-bubble-action--more-toggle` is visible
11. Wait 0.6 s
12. → a finger hits each `.ai-assistant-panel-bubble-actions--user button` on an area of at least 29x41 px, and never the button beside it
13. → a finger hits each `.ai-assistant-panel-activity-toggle` on an area of at least 200x43 px, and never the button beside it
14. → a finger hits each `.ai-assistant-panel-bubble-action--more-toggle` on an area of at least 44x43 px, and never the button beside it
15. → a finger hits each `.ai-assistant-fbk-quick-btn` on an area of at least 29x43 px, and never the button beside it
16. Press the button **Open menu**
17. Wait 0.4 s
18. Press the menuitem **More, shortcut O**
19. Wait 0.4 s
20. Press the menuitem **Privacy…**
21. Wait 0.6 s
22. → a finger hits each `#ai-assistant-panel .ai-assistant-panel-privacy[data-open=true] .ai-assistant-panel-icon-btn` on an area of at least 28x43 px, and never the button beside it

</details>

<details><summary><code>panel.pressed-with-a-mouse</code> (normal) No control is too small for the mouse</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. → a finger hits each `.ai-assistant-panel-mover` on an area of at least 23x23 px, and never the button beside it
5. → a finger hits each `.ai-assistant-panel-header-menu` on an area of at least 23x23 px, and never the button beside it
6. → a finger hits each `.ai-assistant-panel-contribute-link` on an area of at least 60x23 px, and never the button beside it
7. → a finger hits each `.ai-assistant-panel-site-btn` on an area of at least 23x23 px, and never the button beside it
8. Type into the field **Your question**: `What draws a ROC curve?`
9. Press the key `Enter`
10. → `.ai-assistant-panel-bubble-action--more-toggle` is visible
11. Wait 0.6 s
12. → a finger hits each `.ai-assistant-panel-bubble-actions--user button` on an area of at least 23x23 px, and never the button beside it
13. → a finger hits each `.ai-assistant-panel-bubble-action--more-toggle` on an area of at least 23x23 px, and never the button beside it
14. → a finger hits each `.ai-assistant-panel-chat-privacy-more` on an area of at least 60x23 px, and never the button beside it
15. Press the button **Open menu**
16. Wait 0.4 s
17. Press the menuitem **More, shortcut O**
18. Wait 0.4 s
19. Press the menuitem **Endpoint Configuration…**
20. Wait 0.6 s
21. → a finger hits each `.ai-assistant-panel-ep-card-detail-toggle` on an area of at least 60x23 px, and never the button beside it
22. → a finger hits each `.ai-assistant-panel-ep-ext-pill` on an area of at least 30x23 px, and never the button beside it
23. Press `#ai-assistant-panel-ep-sheet .ai-assistant-panel-ep-mode-btn:text-is('Advanced') >> nth=0`
24. Press `#ai-assistant-panel-ep-sheet [aria-label='Maximize panel']`
25. Wait 0.6 s
26. → a finger hits each `.ai-assistant-panel-ep-body a.ai-assistant-panel-ep-route-url >> nth=0` on an area of at least 100x23 px, and never the button beside it
27. Press the button **Close Endpoint Configuration**
28. Wait 0.4 s
29. Press the button **Contribute conversation content to dataset review**
30. Wait 0.6 s
31. → a finger hits each `.ai-assistant-panel label:has(> input[type=checkbox])` on an area of at least 100x23 px, and never the button beside it
32. → a finger hits each `.ai-assistant-panel-contribution-recovery > summary` on an area of at least 100x23 px, and never the button beside it

</details>

<details><summary><code>panel.write-during-an-answer</code> (normal) The next question can be written while an answer comes</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

The field was locked. The keyboard then stood on another button, and what was typed pressed it.

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:long`
5. Press the key `Enter`
6. → the button **Stop this answer** is visible
7. → the textbox **Your question** can be used
8. Type into the textbox **Your question**: `And how do I save it?`
9. → the button **Stop this answer** is visible
10. Wait 9 s
11. → `.ai-assistant-panel-bubble--assistant[data-raw$='The end of the long answer.']` is visible
12. Wait 1 s
13. → the button **Send question** is visible
14. → the textbox **Your question** holds `And how do I save it?`
15. → there are 1 of `.ai-assistant-panel-bubble--user`

</details>

<details><summary><code>panel.reopen-at-once</code> (edge) Closing and opening again at once leaves the panel open</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Close AI Assistant** and at once the button **Open AI Assistant**
4. Wait 1 s
5. → the field **Your question** is visible

</details>

<details><summary><code>panel.minimize-reopen-at-once</code> (edge) Minimizing and opening again at once leaves the panel open</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press `#ai-assistant-panel-minimize` and at once the button **Open AI Assistant**
4. Wait 1 s
5. → the field **Your question** is visible

</details>

<details><summary><code>panel.input-method</code> (edge) Enter confirms a word of an input method and sends nothing</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type `にほん` into the field **Your question** with an input method and do not confirm it yet
4. Press the key `Enter`
5. Wait 1 s
6. → 0 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>panel.input-method-search</code> (edge) The same in the search field of the side bar</summary>

`_sphinx_ai_assistant` · sites: main · windows: desktop · effect: model

1. Open the page *guide*
2. Type `にほん` into the searchbox **Ask AI about these docs…** with an input method and do not confirm it yet
3. Press the key `Enter`
4. Wait 1 s
5. → 0 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>panel.shortcut-mac</code> (edge) The shortcut opens the panel on a Mac</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the keys `Alt+Shift+A` on a keyboard that types `Å` with them
3. → the field **Your question** is visible

</details>

<details><summary><code>panel.handle-is-free</code> (edge) Every part of the handle moves the panel; no edge and no button lies over it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: browser

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. → a finger hits each `.ai-assistant-panel-mover` on an area of at least 13x26 px, and never the button beside it

</details>

<details><summary><code>panel.shortcut-cyrillic</code> (edge) The shortcut opens the panel on a Cyrillic keyboard</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the keys `Alt+Shift+A` on a keyboard that types `Ф` with them
3. → the field **Your question** is visible

</details>

<details><summary><code>panel.draft-survives</code> (edge) A question being written is still there after a reload</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: browser

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `Why does the curve`
4. Reload the page
5. Press the button **Open AI Assistant** if it is shown
6. → the field **Your question** holds `Why does the curve`

</details>

<details><summary><code>panel.draft-sent</code> (edge) A question that was sent does not come back</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What is an axis?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Reload the page
7. Press the button **Open AI Assistant** if it is shown
8. → the field **Your question** is visible
9. → there are 1 of `#ai-assistant-panel-input:placeholder-shown`

</details>

<details><summary><code>panel.long-question</code> (edge) A long question is not cut in silence</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `@LONG@ @LONG@ Which line is wrong?`
4. Press the key `Enter`
5. → 0 request(s) went to the chat service since the page was opened
6. → the field **Your question** holds `Which line is wrong?`
7. → `#ai-assistant-panel-question-limit` says `Too long to send`

</details>

<details><summary><code>panel.focus-after-close</code> (edge) The keyboard returns to the button that opened the panel</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the key `Escape`
4. Wait 1 s
5. → the keyboard is in the button **Open AI Assistant**

</details>

<details><summary><code>panel.escape-after-maximize</code> (edge) Escape still closes the panel after Maximize</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Maximize panel**
4. Press the key `Escape`
5. Wait 1 s
6. → the field **Your question** is not visible

</details>

<details><summary><code>panel.low-window</code> (edge) A low window, or a page at 200 % and 400 %</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

In a low window two lines of the conversation were left, and at 400 % Send was outside (until 23 December 2026).

1. Open the page *guide*
2. Have a microphone at the computer: `works`
3. Make the window 1280 px wide and 900 px high
4. Press the button **Open AI Assistant**
5. Type into the field **Your question**: `What draws a ROC curve?`
6. Press the key `Enter`
7. → `.ai-assistant-panel-bubble--assistant` is visible
8. Wait 0.5 s
9. → every button in `.ai-assistant-panel-footer-actions` is inside the window, big enough, in one row and covered by nothing
10. → at least 400 px of `#ai-assistant-panel-body` are visible from top to bottom
11. Make the window 640 px wide and 400 px high
12. Wait 0.5 s
13. → every button in `.ai-assistant-panel-footer-actions` is inside the window, big enough, in one row and covered by nothing
14. → at least 180 px of `#ai-assistant-panel-body` are visible from top to bottom
15. Make the window 640 px wide and 360 px high
16. Wait 0.5 s
17. → every button in `.ai-assistant-panel-footer-actions` is inside the window, big enough, in one row and covered by nothing
18. → at least 140 px of `#ai-assistant-panel-body` are visible from top to bottom
19. Make the window 320 px wide and 256 px high
20. Wait 0.5 s
21. → every button in `.ai-assistant-panel-footer-actions` is inside the window, big enough, in one row and covered by nothing
22. → at least 110 px of `#ai-assistant-panel-body` are visible from top to bottom

</details>

<details><summary><code>panel.phone-on-its-side</code> (edge) Phones upright and on their side</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: phone · effect: model

The buttons stood in two or three rows, and on its side a phone showed two lines of the conversation (until 23 December 2026).

1. Open the page *guide*
2. Have a microphone at the computer: `works`
3. Make the window 390 px wide and 844 px high
4. Press the button **Open AI Assistant**
5. Type into the field **Your question**: `What draws a ROC curve?`
6. Press the key `Enter`
7. → `.ai-assistant-panel-bubble--assistant` is visible
8. Wait 0.5 s
9. → every button in `.ai-assistant-panel-footer-actions` is inside the window, big enough, in one row and covered by nothing
10. → at least 290 px of `#ai-assistant-panel-body` are visible from top to bottom
11. Make the window 360 px wide and 640 px high
12. Wait 0.5 s
13. → every button in `.ai-assistant-panel-footer-actions` is inside the window, big enough, in one row and covered by nothing
14. → `.ai-assistant-panel-inline-picker-more` is inside the window and nothing covers it
15. → at least 250 px of `#ai-assistant-panel-body` are visible from top to bottom
16. Make the window 320 px wide and 568 px high
17. Wait 0.5 s
18. → every button in `.ai-assistant-panel-footer-actions` is inside the window, big enough, in one row and covered by nothing
19. → at least 300 px of `#ai-assistant-panel-body` are visible from top to bottom
20. Make the window 844 px wide and 390 px high
21. Wait 0.5 s
22. → every button in `.ai-assistant-panel-footer-actions` is inside the window, big enough, in one row and covered by nothing
23. → at least 160 px of `#ai-assistant-panel-body` are visible from top to bottom
24. Make the window 667 px wide and 375 px high
25. Wait 0.5 s
26. → every button in `.ai-assistant-panel-footer-actions` is inside the window, big enough, in one row and covered by nothing
27. → at least 140 px of `#ai-assistant-panel-body` are visible from top to bottom

</details>

<details><summary><code>panel.dragged-small</code> (edge) Drag the panel as small as it gets</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Have a microphone at the computer: `works`
3. Press the button **Open AI Assistant**
4. Wait 0.8 s
5. Drag `.ai-assistant-panel-resizer` by 900 px to the right and 900 px down (less than 0: left, up)
6. → every button in `.ai-assistant-panel-footer-actions` is inside the window, big enough, in one row and covered by nothing
7. → at least 110 px of `#ai-assistant-panel-body` are visible from top to bottom
8. Reload the page
9. Press the button **Open AI Assistant** if it is shown
10. Wait 0.8 s
11. → every button in `.ai-assistant-panel-footer-actions` is inside the window, big enough, in one row and covered by nothing
12. → at least 110 px of `#ai-assistant-panel-body` are visible from top to bottom
13. Type into the field **Your question**: `One line after the other, as somebody writes who has a lot to say and does not stop before the field is full of it.`
14. → every button in `.ai-assistant-panel-footer-actions` is inside the window, big enough, in one row and covered by nothing
15. → at least 80 px of `#ai-assistant-panel-body` are visible from top to bottom

</details>

<details><summary><code>panel.closed-on-the-next-page-of-a-phone</code> (edge) On a phone the next page is not covered by the panel</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: phone · effect: browser

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. → `.ai-assistant-panel--open` is visible
5. Open the page *contact*
6. Wait 0.6 s
7. → `.ai-assistant-panel--open` is not visible
8. → the button **Open AI Assistant** is visible

</details>

<details><summary><code>panel.moved-without-dragging</code> (edge) Move the panel with the menu and with the arrow keys</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Open menu**
5. Wait 0.3 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.3 s
8. Press the menuitem **Move to the other side, shortcut V**
9. Wait 0.6 s
10. → `#ai-assistant-panel` stands at the left edge of the window (left, right, top or bottom)
11. → the keyboard is in `#ai-assistant-panel-hamburger`
12. Press the key `Shift+Tab`
13. → the keyboard is in `.ai-assistant-panel-mover`
14. Press the key `Home`
15. Wait 0.6 s
16. → `#ai-assistant-panel` stands at the right edge of the window (left, right, top or bottom)
17. Press the key `Enter`
18. Wait 0.6 s
19. → `#ai-assistant-panel` stands at the left edge of the window (left, right, top or bottom)

</details>

<details><summary><code>panel.moved-out-of-the-window</code> (edge) The panel cannot be dragged out of the window, and a smaller window does not cut it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Drag `.ai-assistant-panel-header-brand` by -5000 px to the right and -5000 px down (less than 0: left, up)
5. → `#ai-assistant-panel` stands at the left edge of the window (left, right, top or bottom)
6. → `#ai-assistant-panel` stands at the top edge of the window (left, right, top or bottom)
7. → the button **Send question** is inside the window and nothing covers it
8. Drag `.ai-assistant-panel-header-brand` by 5000 px to the right and 5000 px down (less than 0: left, up)
9. → `#ai-assistant-panel` stands at the right edge of the window (left, right, top or bottom)
10. → `#ai-assistant-panel` stands at the bottom edge of the window (left, right, top or bottom)
11. Drag `.ai-assistant-panel-header-brand` by -5000 px to the right and 0 px down (less than 0: left, up)
12. Make the window 700 px wide and 500 px high
13. Wait 0.5 s
14. → `#ai-assistant-panel` stands at the left edge of the window (left, right, top or bottom)
15. → `#ai-assistant-panel` stands at the bottom edge of the window (left, right, top or bottom)
16. → the button **Send question** is inside the window and nothing covers it

</details>

<details><summary><code>panel.steps-aside-for-the-keyboard</code> (edge) The panel steps aside from what has the keyboard, and comes back to its place with it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. → `#ai-assistant-panel` stands at the right edge of the window (left, right, top or bottom)
5. Press the button **Open menu**
6. Wait 0.4 s
7. Press the key `Escape`
8. Press the key `Shift+Tab`
9. → the keyboard is in `.ai-assistant-panel-mover`
10. Press the key `Shift+Tab`
11. Wait 0.8 s
12. → the keyboard is in `.bd-footer`
13. → `#ai-assistant-panel` stands at the left edge of the window (left, right, top or bottom)
14. Press the key `Tab`
15. Wait 0.6 s
16. → the keyboard is in `.ai-assistant-panel-mover`
17. → `#ai-assistant-panel` stands at the right edge of the window (left, right, top or bottom)

</details>

<details><summary><code>panel.tab-stays-without-room</code> (edge) Where the panel leaves no room beside it, Tab goes round in the panel, and Escape closes it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. → `Tab`, pressed until the keyboard has been everywhere, stops at 10 places or more, and each can be seen
5. → the keyboard is in `#ai-assistant-panel`
6. Press the button **Maximize panel**
7. Wait 0.6 s
8. → `Tab`, pressed until the keyboard has been everywhere, stops at 10 places or more, and each can be seen
9. → the keyboard is in `#ai-assistant-panel`
10. → `Shift+Tab`, pressed until the keyboard has been everywhere, stops at 10 places or more, and each can be seen
11. → the keyboard is in `#ai-assistant-panel`
12. Press the key `Escape`
13. Wait 0.6 s
14. → `#ai-assistant-panel` is not visible

</details>

<details><summary><code>panel.tab-stays-in-a-maximized-panel</code> (edge) In a panel that fills the window Tab goes round, and Escape closes it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Maximize panel**
5. Wait 0.6 s
6. → `Tab`, pressed until the keyboard has been everywhere, stops at 10 places or more, and each can be seen
7. → the keyboard is in `#ai-assistant-panel`
8. Press the key `Escape`
9. Wait 0.6 s
10. → `#ai-assistant-panel` is not visible

</details>

<details><summary><code>panel.shortcut-takes-marked-text</code> (edge) Opening the panel with the keyboard takes the marked text along</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: browser

1. Open the page *guide*
2. Mark the text of `article p >> nth=0` with the mouse
3. → the button **Ask about this** is visible
4. Press the key `Escape`
5. → the button **Ask about this** is not visible
6. Press the key `Alt+Shift+A`
7. Wait 0.8 s
8. → there are 2 of `#ai-assistant-panel-pages .ai-assistant-panel-page-chip`

</details>

<details><summary><code>panel.marked-outside-the-content</code> (edge) Text that is marked in the menu of the site is not offered</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: browser

1. Open the page *guide*
2. Mark the text of `.bd-header .navbar-nav a >> nth=1` with the mouse
3. → the button **Ask about this** is not visible

</details>

<details><summary><code>panel.row-while-listening</code> (edge) The buttons keep their place while the microphone listens</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

The bars pushed the name of the model under the microphone (until 23 December 2026).

1. Open the page *guide*
2. Have a microphone at the computer: `works`
3. Press the button **Open AI Assistant**
4. Wait 0.8 s
5. → every button in `.ai-assistant-panel-footer-actions` is inside the window, big enough, in one row and covered by nothing
6. Press the button **Speak your question…**
7. Wait 0.8 s
8. → every button in `.ai-assistant-panel-footer-actions` is inside the window, big enough, in one row and covered by nothing
9. → the text of `.ai-assistant-panel-footer-note` is not cut off

</details>

<details><summary><code>panel.lowest-lines-can-be-pressed</code> (edge) A button in the lowest lines of the conversation can be pressed</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:listing`
5. Press the key `Enter`
6. Wait 2.5 s
7. Turn the wheel over `#ai-assistant-panel-body` by 90000 px (less than 0: up)
8. Wait 0.6 s
9. Turn the wheel over `#ai-assistant-panel-body` by -140 px (less than 0: up)
10. Wait 0.6 s
11. → the button **Copy this answer** is inside the window and nothing covers it

</details>

<details><summary><code>panel.detailed-feedback-above-the-hint</code> (edge) Detailed feedback opens above the hint for speaking, not under it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2.5 s
7. Press `.ai-assistant-panel-speak-toggle`
8. → `.ai-assistant-panel-speak-row[data-collapsed=false]` is visible
9. Press the button **Feedback options**
10. Press the button **Show detailed feedback form**
11. Wait 1.2 s
12. → `.ai-assistant-panel-feedback-submit` is inside the window and nothing covers it

</details>

<details><summary><code>panel.detailed-feedback-above-the-hint-on-a-phone</code> (edge) Detailed feedback on a phone opens as far as its text field, above the hint for speaking</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2.5 s
7. Press `.ai-assistant-panel-speak-toggle`
8. → `.ai-assistant-panel-speak-row[data-collapsed=false]` is visible
9. Press the button **Feedback options**
10. Press the button **Show detailed feedback form**
11. Wait 1.2 s
12. → `.ai-assistant-panel-feedback-text` is inside the window and nothing covers it

</details>

<details><summary><code>panel.keyboard-icon</code> (edge) The keyboard icon opens the list of the shortcuts, with the mouse and with the keyboard</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Keyboard shortcuts**
5. Wait 0.6 s
6. → `#ai-assistant-panel-shortcuts-sheet` says `Minimize panel`
7. Press the key `Escape`
8. → `#ai-assistant-panel-shortcuts-sheet` is not visible
9. → the keyboard is in the button **Keyboard shortcuts**
10. Press the key `Enter`
11. Wait 0.6 s
12. Press the button **Close Keyboard shortcuts**
13. → `#ai-assistant-panel-shortcuts-sheet` is not visible
14. → the keyboard is in the button **Keyboard shortcuts**
15. → the field **Your question** is visible

</details>

<details><summary><code>panel.keyboard-icon-only-with-a-keyboard</code> (edge) A phone has no keyboard icon; the list is still in the menu</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. → `.ai-assistant-panel-contribute-link` is visible
5. → `.ai-assistant-panel-kbd-hint` is not visible
6. Press the button **Open menu**
7. Wait 0.4 s
8. Press the menuitem **More, shortcut O**
9. Wait 0.4 s
10. Press the menuitem **Keyboard shortcuts…**
11. Wait 0.6 s
12. → `#ai-assistant-panel-shortcuts-sheet` is visible

</details>

<details><summary><code>panel.keys-in-the-menu</code> (edge) The row with the keys at the end of the menu opens the list of the shortcuts</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **Keyboard shortcuts**
7. Wait 0.6 s
8. → `#ai-assistant-panel-shortcuts-sheet` is visible
9. Press the key `Escape`
10. → `#ai-assistant-panel-shortcuts-sheet` is not visible
11. → the keyboard is in the button **Open menu**
12. → the field **Your question** is visible

</details>

<details><summary><code>panel.right-to-left</code> (edge) An Arabic question runs from right to left, in the field and in the conversation</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

Every text was laid out from left to right (until 27 December 2026).

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `كيف أرسم المنحنى (ROC)؟`
5. → `#ai-assistant-panel-input:dir(rtl)` is visible
6. Press the key `Enter`
7. Wait 2 s
8. → `.ai-assistant-panel-user-turn-question:dir(rtl)` is visible
9. → `.ai-assistant-panel-bubble--assistant .ai-md-p:dir(ltr)` is visible
10. Press the button **Edit this question**
11. → `.ai-assistant-panel-question-edit-text:dir(rtl)` is visible

</details>

<details><summary><code>panel.arabic-word-in-english</code> (edge) An English question with one Arabic word stays from left to right</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What does المنحنى mean?`
5. → `#ai-assistant-panel-input:dir(ltr)` is visible
6. Press the key `Enter`
7. Wait 2 s
8. → `.ai-assistant-panel-user-turn-question:dir(ltr)` is visible

</details>

<details><summary><code>panel.right-to-left-notes</code> (edge) A comment and the name of a chat follow their first letter too</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `كيف أرسم المنحنى (ROC)؟`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Feedback options**
8. Press the button **Show detailed feedback form**
9. Wait 0.8 s
10. Type into the textbox **Feedback details**: `الإجابة ناقصة.`
11. → `.ai-assistant-panel-feedback-text:dir(rtl)` is visible
12. Press the button **Start a new chat**
13. Wait 0.5 s
14. → `.ai-assistant-panel-earlier .ai-assistant-panel-chip:dir(rtl)` is visible
15. Press the button **Open menu**
16. Press the menuitem **Chats, shortcut H**
17. Press the button **Rename: …**
18. → `.ai-assistant-panel-chat-ask input:dir(rtl)` is visible

</details>

<details><summary><code>panel.arrow-keys-in-the-menu</code> (edge) The arrow keys move through the main menu, Escape closes only the menu</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Open menu**
5. Wait 0.3 s
6. Press the key `ArrowDown`
7. → the keyboard is in the menuitem **Endpoint Configuration, shortcut E**
8. Press the key `Home`
9. → the keyboard is in the menuitem **Model Configuration, shortcut M**
10. Press the key `Escape`
11. → the keyboard is in `#ai-assistant-panel-hamburger`
12. → the field **Your question** is visible

</details>

<details><summary><code>panel.question-waits</code> (edge) Enter during an answer does not end it: the question goes when the answer is complete</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:long`
5. Press the key `Enter`
6. → the button **Stop this answer** is visible
7. → the keyboard is in the textbox **Your question**
8. Type into the textbox **Your question**: `What next?`
9. Press the key `Enter`
10. → `#ai-assistant-panel-wait-note` says `Goes after this answer`
11. → there are 1 of `.ai-assistant-panel-bubble--user`
12. Wait 9 s
13. → `.ai-assistant-panel-bubble--assistant[data-raw$='The end of the long answer.']` is visible
14. → `.ai-assistant-panel-bubble--assistant >> nth=1` says `of the test model.`
15. → `#ai-assistant-panel-wait-note` is not visible
16. → there are 2 of `.ai-assistant-panel-bubble--user`
17. → `.ai-assistant-panel-answer-end` is not visible

</details>

<details><summary><code>panel.stop-sends-the-waiting-question</code> (edge) Stop ends the answer, and the question that waits goes at once</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:long`
5. Press the key `Enter`
6. → the button **Stop this answer** is visible
7. Type into the textbox **Your question**: `What next?`
8. Press the key `Enter`
9. → `#ai-assistant-panel-wait-note` is visible
10. Wait 0.6 s
11. Press the button **Stop this answer**
12. → `.ai-assistant-panel-bubble--assistant >> nth=1` says `of the test model.`
13. → `.ai-assistant-panel-bubble--assistant >> nth=0` says `Step 1`
14. → `.ai-assistant-panel-bubble--assistant >> nth=0` does not say `The end of the long answer.`

</details>

<details><summary><code>panel.waiting-question-is-taken-back</code> (edge) A question that waits can be taken back, or changed</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:long`
5. Press the key `Enter`
6. → the button **Stop this answer** is visible
7. Type into the textbox **Your question**: `What next?`
8. Press the key `Enter`
9. Press the button **Do not send**
10. → `#ai-assistant-panel-wait-note` is not visible
11. → the keyboard is in the textbox **Your question**
12. Press the key `Enter`
13. → `#ai-assistant-panel-wait-note` is visible
14. Type into the textbox **Your question**: `What next, please?`
15. → `#ai-assistant-panel-wait-note` is not visible
16. Wait 9 s
17. → the button **Send question** is visible
18. → the textbox **Your question** holds `What next, please?`
19. → there are 1 of `.ai-assistant-panel-bubble--user`

</details>

<details><summary><code>panel.send-pressed-twice</code> (edge) Two quick presses on Send send once, and stop nothing</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:long`
5. Press the button **Send question** twice, quickly
6. Wait 9 s
7. → 1 request(s) went to the chat service since the page was opened
8. → `.ai-assistant-panel-bubble--assistant[data-raw$='The end of the long answer.']` is visible

</details>

<details><summary><code>panel.space-can-be-read</code> (edge) The key in the hint for speaking stands out from its ground</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. → every text in `.ai-assistant-mic-shortcut-kbd` stands out from its ground (contrast 4.5, large text 3)

</details>

<details><summary><code>panel.space-can-be-read-in-dark</code> (edge) The key in the hint for speaking stands out from its ground, in dark mode</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Color mode**
3. Press the button **Dark**
4. Wait 0.6 s
5. Press the button **Open AI Assistant**
6. Wait 0.8 s
7. → every text in `.ai-assistant-mic-shortcut-kbd` stands out from its ground (contrast 4.5, large text 3)

</details>

<details><summary><code>panel.space-only-with-a-keyboard</code> (edge) A phone is not told to hold a key for speaking</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. → the button **Speak with your assistant.** is visible
5. → `.ai-assistant-mic-shortcut-kbd` is not visible

</details>

<details><summary><code>panel.leave-while-answering</code> (failure) Leaving the page during an answer is not reported as a network failure</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Try a different model**
4. Press the menuitem **Stub · slow…**
5. Type into the field **Your question**: `Take your time`
6. Press the key `Enter`
7. → the button **Stop this answer** is visible
8. Reload the page
9. Press the button **Open AI Assistant** if it is shown
10. → `#ai-assistant-panel-body` says `Take your time`
11. → `#ai-assistant-panel-body` does not say `The AI service does not answer`
12. → `.ai-assistant-panel-answer-end` says `The page was left before the answer began.`
13. → the button **Ask again** is visible

</details>

<details><summary><code>panel.waiting-question-after-a-failure</code> (failure) When the answer fails, the question that waits stays in the field</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Let the chat service answer `silent`
5. Type into the textbox **Your question**: `First?`
6. Press the key `Enter`
7. → the button **Stop this answer** is visible
8. Type into the textbox **Your question**: `Second?`
9. Press the key `Enter`
10. → `#ai-assistant-panel-wait-note` is visible
11. Let every service answer normally again
12. Wait 1.5 s
13. → `.ai-assistant-panel-failure` is visible
14. → `#ai-assistant-panel-wait-note` is not visible
15. → the textbox **Your question** holds `Second?`
16. → 1 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>panel.draft-secret</code> (hostile) A question with a key is not kept in the browser</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: browser

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `my token is @TOKEN@`
4. Reload the page
5. Press the button **Open AI Assistant** if it is shown
6. → there are 1 of `#ai-assistant-panel-input:placeholder-shown`

</details>
