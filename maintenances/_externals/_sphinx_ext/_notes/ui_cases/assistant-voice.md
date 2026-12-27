# What is tested: assistant-voice

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/assistant-voice.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>voice.press</code> (normal) Speak a question and send it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Have a microphone at the computer: `works`
3. Press the button **Open AI Assistant**
4. Press the button **Speak your question…**
5. → `#ai-assistant-panel-mic.recording` is visible
6. Wait 0.3 s
7. Say `what draws`, and the sentence goes on
8. → `#ai-assistant-panel-input` holds `what draws`
9. Say `what draws a ROC curve`
10. Press the button **Stop recording**
11. → `#ai-assistant-panel-mic:not(.recording)` is visible
12. Wait 0.6 s
13. Press the button **Send question**
14. → what went to the chat service contains `what draws a ROC curve`
15. → `.ai-assistant-panel-bubble--assistant` is visible
16. → `#ai-assistant-panel-input:placeholder-shown` is visible

</details>

<details><summary><code>voice.under-the-pointer</code> (normal) Move the mouse to the microphone and press</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

The options slid in beside the microphone when the mouse reached it and pushed it away. The press opened the options (until 23 December 2026).

1. Open the page *guide*
2. Have a microphone at the computer: `works`
3. Press the button **Open AI Assistant**
4. Put the mouse pointer on the button **Speak your question…** and leave it there
5. Press the mouse button without moving the pointer
6. → `#ai-assistant-panel-mic.recording` is visible

</details>

<details><summary><code>voice.hold</code> (normal) Hold the microphone while speaking</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Have a microphone at the computer: `works`
3. Press the button **Open AI Assistant**
4. Put the mouse pointer on the button **Speak your question…** and leave it there
5. Press the button **Microphone options**
6. → `#ai-assistant-mic-popup[data-pinned=true]` is visible
7. Press the button **Hold-to-record mode**
8. Press the key `Escape`
9. → `#ai-assistant-mic-popup[data-pinned=true]` is not visible
10. → `#ai-assistant-panel` is visible
11. Hold the button **Press and hold to record…** down for 1 s, then let go
12. → `#ai-assistant-panel-mic:not(.recording)` is visible
13. → `#ai-assistant-panel-input` holds ``

</details>

<details><summary><code>voice.choose-microphone</code> (normal) Choose another microphone while speaking</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

The choice changed nothing in any browser, because the check whether it can was always false (until 23 December 2026).

1. Open the page *guide*
2. Have a microphone at the computer: `two`
3. Press the button **Open AI Assistant**
4. Put the mouse pointer on the button **Speak your question…** and leave it there
5. Press the mouse button without moving the pointer
6. Wait 0.3 s
7. Say `with the first`
8. → `#ai-assistant-panel-input` holds `with the first`
9. Press the button **Microphone options**
10. Press the radio **Microphone headset…**
11. → `.ai-assistant-mic-device-item[aria-checked=true]:has-text('headset')` is visible
12. Wait 1 s
13. → `#ai-assistant-panel-mic.recording` is visible
14. Say `with the second`
15. → `#ai-assistant-panel-input` holds `with the first with the second (headset)`
16. → `#ai-assistant-mic-popup` says `This microphone is used when you speak.`

</details>

<details><summary><code>voice.correct-meanwhile</code> (edge) Correct a word while speaking on</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

The text was rebuilt from what was heard, so every correction was lost with the next words (until 23 December 2026).

1. Open the page *guide*
2. Have a microphone at the computer: `works`
3. Press the button **Open AI Assistant**
4. Press the button **Speak your question…**
5. Wait 0.3 s
6. Say `what is a rock curve`
7. Type into the field **Your question**: `What is a ROC curve`
8. Say `and how do I draw it`
9. → `#ai-assistant-panel-input` holds `What is a ROC curve and how do I draw it`

</details>

<details><summary><code>voice.sent-while-listening</code> (edge) Send while the microphone still listens</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

The last words came after the question was gone and stood in the field again (until 23 December 2026).

1. Open the page *guide*
2. Have a microphone at the computer: `works`
3. Press the button **Open AI Assistant**
4. Press the button **Speak your question…**
5. Wait 0.3 s
6. Say `what is a ROC curve`, and the sentence goes on
7. Press the button **Send question**
8. → `.ai-assistant-panel-bubble--assistant` is visible
9. Wait 0.6 s
10. → `#ai-assistant-panel-mic:not(.recording)` is visible
11. → there are 1 of `.ai-assistant-panel-bubble--user`
12. → `#ai-assistant-panel-input:placeholder-shown` is visible

</details>

<details><summary><code>voice.escape</code> (edge) Escape closes one thing at a time</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

Escape in the options closed the whole assistant (until 23 December 2026).

1. Open the page *guide*
2. Have a microphone at the computer: `works`
3. Press the button **Open AI Assistant**
4. Put the mouse pointer on the button **Speak your question…** and leave it there
5. Press the mouse button without moving the pointer
6. → `#ai-assistant-panel-mic.recording` is visible
7. Press the button **Microphone options**
8. → `#ai-assistant-mic-popup[data-pinned=true]` is visible
9. Press the key `Escape`
10. → `#ai-assistant-mic-popup[data-pinned=true]` is not visible
11. → `#ai-assistant-panel-mic.recording` is visible
12. Press the key `Escape`
13. → `#ai-assistant-panel-mic:not(.recording)` is visible
14. → `#ai-assistant-panel` is visible
15. Press the key `Escape`
16. → `#ai-assistant-panel` is not visible

</details>

<details><summary><code>voice.help-can-be-pressed</code> (edge) The help for a blocked microphone can be pressed</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Have a microphone at the computer: `blocked`
3. Press the button **Open AI Assistant**
4. Press the button **Speak your question…**
5. → `#ai-assistant-mic-popup[data-pinned=true]` is visible
6. Wait 0.4 s
7. → a finger hits each `.ai-assistant-mic-perm-settings-copy` on an area of at least 23x23 px, and never the button beside it
8. → a finger hits each `.ai-assistant-mic-perm-settings-legacy-toggle` on an area of at least 60x23 px, and never the button beside it
9. → a finger hits each `.ai-assistant-mic-popup-toggle` on an area of at least 23x23 px, and never the button beside it

</details>

<details><summary><code>voice.minimised</code> (edge) Minimise the assistant while the microphone listens</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

The microphone went on behind the closed assistant (until 23 December 2026).

1. Open the page *guide*
2. Have a microphone at the computer: `works`
3. Press the button **Open AI Assistant**
4. Press the button **Speak your question…**
5. Wait 0.3 s
6. Say `what is a ROC curve`
7. Press the button **Minimize panel…**
8. Wait 1 s
9. Press the button **Open AI Assistant**
10. → `#ai-assistant-panel-mic:not(.recording)` is visible
11. → `#ai-assistant-panel-input` holds `what is a ROC curve`

</details>

<details><summary><code>voice.blocked</code> (failure) The browser blocks the microphone</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

The message named no reason, and the help was in options that nobody opens then (until 23 December 2026).

1. Open the page *guide*
2. Have a microphone at the computer: `blocked`
3. Press the button **Open AI Assistant**
4. Press the button **Speak your question…**
5. → `.ai-assistant-notification` says `The microphone is blocked for this page.`
6. → `#ai-assistant-panel-mic:not(.recording)` is visible
7. → `#ai-assistant-mic-popup[data-pinned=true]` is visible
8. → `#ai-assistant-mic-popup` says `How to allow microphone`

</details>
