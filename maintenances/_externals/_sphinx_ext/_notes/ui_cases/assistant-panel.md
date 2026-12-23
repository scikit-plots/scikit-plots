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

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/shortcut-depends-on-the-typed-letter.md`

1. Open the page *guide*
2. Press the keys `Alt+Shift+A` on a keyboard that types `Å` with them
3. → the field **Your question** is visible

</details>

<details><summary><code>panel.shortcut-cyrillic</code> (edge) The shortcut opens the panel on a Cyrillic keyboard</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/shortcut-depends-on-the-typed-letter.md`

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

<details><summary><code>panel.low-window</code> (edge) Send can be reached in a low window</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/send-is-outside-a-low-panel.md`

1. Open the page *guide*
2. Make the window 640 px wide and 360 px high
3. Press the button **Open AI Assistant**
4. Wait 1 s
5. → the button **Send question** is inside the window and nothing covers it

</details>

<details><summary><code>panel.phone-on-its-side</code> (edge) Send can be reached on a small phone held sideways</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: phone · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/send-is-outside-a-low-panel.md`

1. Open the page *guide*
2. Make the window 667 px wide and 375 px high
3. Press the button **Open AI Assistant**
4. Wait 1 s
5. → the button **Send question** is inside the window and nothing covers it

</details>

<details><summary><code>panel.keyboard-icon</code> (edge) The keyboard icon explains the shortcut and does not hide the panel</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/keyboard-icon-hides-the-panel.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press `.ai-assistant-panel-kbd-hint`
4. Wait 1 s
5. → the field **Your question** is visible

</details>

<details><summary><code>panel.right-to-left</code> (edge) An Arabic question is laid out from right to left</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/text-direction-is-always-left-to-right.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `كيف أرسم المنحنى`
4. → `#ai-assistant-panel-input:dir(rtl)` is visible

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

<details><summary><code>panel.leave-while-answering</code> (failure) Leaving the page during an answer is not reported as a network failure</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Try a different model**
4. Press the menuitem **Stub · slow…**
5. Type into the field **Your question**: `Take your time`
6. Press the key `Enter`
7. → the button **Stop current assistant response** is visible
8. Reload the page
9. Press the button **Open AI Assistant** if it is shown
10. → `#ai-assistant-panel-body` says `Take your time`
11. → `#ai-assistant-panel-body` does not say `could not reach the AI endpoint`
12. → `.ai-assistant-panel-answer-end` says `The page was left before the answer began.`
13. → the button **Ask again** is visible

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
