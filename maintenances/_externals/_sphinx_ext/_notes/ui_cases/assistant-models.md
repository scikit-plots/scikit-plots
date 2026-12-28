# What is tested: assistant-models

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/assistant-models.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>models.search</code> (normal) The search finds a model and says so when there is none</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Type into the searchbox **Search models**: `short`
7. Wait 0.4 s
8. → `.ai-assistant-panel-model-row[data-id='demo--short']` is visible
9. → `.ai-assistant-panel-model-row[data-id='demo--thinker']` is not visible
10. Type into the searchbox **Search models**: `zzzz`
11. Wait 0.4 s
12. → `#ai-assistant-panel-model-sheet` says `No models match`

</details>

<details><summary><code>models.provider</code> (normal) A provider shows only its models</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press `#ai-assistant-panel-model-sheet .ai-assistant-panel-filter-chip:text-is('Empty AI')`
7. Wait 0.4 s
8. → `.ai-assistant-panel-model-row[data-id='demo--broke']` is visible
9. → `.ai-assistant-panel-model-row[data-id='demo--short']` is not visible

</details>

<details><summary><code>models.effort-is-sent</code> (normal) The chosen effort is in the request</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press `.ai-assistant-panel-custom-new-btn`
7. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(1) input`: `mine`
8. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(4) input`: `demo/writer`
9. Choose `Supported` in `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(7) select`
10. Press `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-add-btn`
11. Wait 0.4 s
12. Type into the searchbox **Search models**: `mine`
13. Wait 0.4 s
14. Press `.ai-assistant-panel-model-row[data-id='mine'] input`
15. Wait 0.5 s
16. Press the button **Model Configuration…**
17. Wait 0.5 s
18. Press `.ai-assistant-panel-effort-btn:has-text('Max')`
19. Press the button **Close model picker**
20. Wait 0.4 s
21. Type into the textbox **Your question**: `Hello?`
22. Press the key `Enter`
23. Wait 2 s
24. → what went to the chat service contains `"effort":"max"`

</details>

<details><summary><code>models.own-key-answers</code> (normal) A model answers with the reader's own key</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use your own API key**
7. Choose `Mistral` in `#ai-assistant-own-key-provider`
8. Type into `#ai-assistant-own-key-key`: `test-key-of-a-reader`
9. Press the button **Show my models**
10. Wait 1 s
11. → `.ai-assistant-panel-own-key-status` says `models. Choose one`
12. Type into `#ai-assistant-own-key-model`: `own/small`
13. Press `.ai-assistant-panel-own-key button[type=submit]`
14. Wait 0.5 s
15. Type into the textbox **Your question**: `Hello?`
16. Press the key `Enter`
17. Wait 2 s
18. → `.ai-assistant-panel-bubble--assistant` says `Answer of own/small for mistral`

</details>

<details><summary><code>models.own-key-makes-an-image</code> (normal) A description becomes an image, and the next one changes it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use your own API key**
7. Choose `Google Gemini` in `#ai-assistant-own-key-provider`
8. Type into `#ai-assistant-own-key-key`: `test-key-of-a-reader`
9. Choose `An image` in `#ai-assistant-own-key-answers`
10. Type into `#ai-assistant-own-key-model`: `own/picture-image`
11. Press `.ai-assistant-panel-own-key button[type=submit]`
12. Wait 0.5 s
13. → `#ai-assistant-panel-pages .ai-assistant-panel-page-chip` is not visible
14. Type into the textbox **Your question**: `A red fox`
15. Press the key `Enter`
16. Wait 2 s
17. → `.ai-assistant-panel-answer-file img` is visible
18. → the link **Download** is visible
19. → `.ai-assistant-panel-user-turn-attachments` is not visible
20. Press the button **Use this image**
21. → `#ai-assistant-panel-image-note` says `Changing your image`
22. Type into the textbox **Your question**: `At night`
23. Press the key `Enter`
24. Wait 2 s
25. → `.ai-assistant-panel-answer-file >> nth=1` is visible
26. → `#ai-assistant-panel-image-note` is not visible

</details>

<details><summary><code>models.own-key-speaks-a-text</code> (normal) A text becomes an audio file</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use your own API key**
7. Choose `Google Gemini` in `#ai-assistant-own-key-provider`
8. Type into `#ai-assistant-own-key-key`: `test-key-of-a-reader`
9. Choose `Speech (an audio file)` in `#ai-assistant-own-key-answers`
10. Type into `#ai-assistant-own-key-model`: `own/voice-tts`
11. Type into `#ai-assistant-own-key-voice`: `Puck`
12. Press `.ai-assistant-panel-own-key button[type=submit]`
13. Wait 0.5 s
14. → `#ai-assistant-panel-pages .ai-assistant-panel-page-chip` is not visible
15. Type into the textbox **Your question**: `Hello there`
16. Press the key `Enter`
17. Wait 2 s
18. → `.ai-assistant-panel-answer-file audio` is visible
19. → `.ai-assistant-panel-answer-file` says `AI voice Puck`
20. → the link **Download** is visible
21. → the button **Use this image** is not visible
22. → `.ai-assistant-panel-user-turn-attachments` is not visible

</details>

<details><summary><code>models.own-key-makes-a-video</code> (normal) A description becomes a video, and the reader can go on meanwhile</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use your own API key**
7. Choose `Google Gemini` in `#ai-assistant-own-key-provider`
8. Type into `#ai-assistant-own-key-key`: `test-key-of-a-reader`
9. Choose `A video` in `#ai-assistant-own-key-answers`
10. Type into `#ai-assistant-own-key-model`: `own/film-video`
11. Press `.ai-assistant-panel-own-key-keep input`
12. Press `.ai-assistant-panel-own-key button[type=submit]`
13. Wait 0.5 s
14. → `#ai-assistant-panel-pages .ai-assistant-panel-page-chip` is not visible
15. Type into the textbox **Your question**: `A red fox runs`
16. Press the key `Enter`
17. Wait 1 s
18. → `.ai-assistant-panel-answer-file` says `is making the video`
19. → the textbox **Your question** can be used
20. Wait 11 s
21. → `.ai-assistant-panel-answer-file video` is visible
22. → `.ai-assistant-panel-answer-file` says `AI video`
23. → the link **Download** is visible
24. → `.ai-assistant-panel-answer-file progress` is not visible

</details>

<details><summary><code>models.local-answers</code> (normal) A model on this computer answers, and remembers the conversation</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use a model on this computer**
7. Choose `Another server` in `#ai-assistant-local-server`
8. Type into `#ai-assistant-local-address`: `127.0.0.1:9201`
9. Press the button **Show its models**
10. Wait 1 s
11. → `.ai-assistant-panel-local-model .ai-assistant-panel-own-key-status` says `models. Choose one`
12. Type into `#ai-assistant-local-model`: `demo/writer`
13. Press `.ai-assistant-panel-local-model button[type=submit]`
14. Wait 0.5 s
15. Type into the textbox **Your question**: `Hello?`
16. Press the key `Enter`
17. Wait 1 s
18. → `.ai-assistant-panel-bubble--assistant` says `Thinking`
19. Wait 2.5 s
20. → `.ai-assistant-panel-bubble--assistant` says `on this computer to 2 messages`
21. Type into the textbox **Your question**: `And now?`
22. Press the key `Enter`
23. Wait 3.5 s
24. → `.ai-assistant-panel-bubble--assistant >> nth=-1` says `on this computer to 4 messages`

</details>

<details><summary><code>models.local-nothing-to-set</code> (normal) Ollama allows a page of this computer, so the form gives no command, and says when a long page is cut</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use a model on this computer**
7. → `.ai-assistant-panel-local-model .ai-assistant-panel-own-key-note` says `There is nothing to set`
8. → `.ai-assistant-panel-local-command` is not visible
9. → `.ai-assistant-panel-local-model .ai-assistant-panel-own-key-note summary` is not visible
10. → `.ai-assistant-panel-local-model .ai-assistant-panel-own-key-note` says `reads only a part of a longer page`
11. → every text in `.ai-assistant-panel-local-model .ai-assistant-panel-own-key-note > p` stands out from its ground (contrast 4.5, large text 3)
12. Choose `llama.cpp` in `#ai-assistant-local-server`
13. → `.ai-assistant-panel-local-command` says `--cors-origins http://127.0.0.1:8900`
14. → `.ai-assistant-panel-local-model .ai-assistant-panel-own-key-note` does not say `nothing to set`
15. Choose `Jan` in `#ai-assistant-local-server`
16. → `.ai-assistant-panel-local-model .ai-assistant-panel-own-key-note` says `with CORS switched on`
17. → `.ai-assistant-panel-local-command` is not visible
18. → `.ai-assistant-panel-local-model .ai-assistant-panel-own-key-note` does not say `longer page`

</details>

<details><summary><code>models.settings-only-where-they-work</code> (normal) A model without Effort and Thinking has one line instead of dead buttons</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

Most of the sheet below the list could not be used, and four lines said “Soon” (until 23 December 2026).

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. → `.ai-assistant-panel-reasoning-missing` says `Effort and Thinking are not set up for this model.`
7. → `.ai-assistant-panel-effort-btn >> nth=0` is not visible
8. → `.ai-assistant-panel-thinking-toggle` is not visible
9. Press `.ai-assistant-panel-model-menu-btn >> nth=0` if it is shown
10. Press the button **Edit configuration for…**
11. → the field **Effort support** can be used

</details>

<details><summary><code>models.pressed-with-a-mouse</code> (edge) No control of the model list is too small for the mouse</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. → a finger hits each `.ai-assistant-panel-model-remove-btn` on an area of at least 23x23 px, and never the button beside it
7. Press the button **Use your own API key**
8. → a finger hits each `.ai-assistant-panel-own-key-row > a` on an area of at least 60x23 px, and never the button beside it
9. → a finger hits each `.ai-assistant-panel-own-key-keep` on an area of at least 60x23 px, and never the button beside it
10. Type into the searchbox **Search models**: `short`
11. Wait 0.4 s
12. → a finger hits each `.ai-assistant-panel-filter-clear` on an area of at least 23x23 px, and never the button beside it

</details>

<details><summary><code>models.delete-can-be-undone</code> (edge) A deleted model can be brought back with its place, by keyboard too</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press `.ai-assistant-panel-custom-new-btn`
7. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(1) input`: `mine`
8. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(4) input`: `demo/writer`
9. Press `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-add-btn`
10. Wait 0.4 s
11. Type into the searchbox **Search models**: `mine`
12. Wait 0.4 s
13. Press `.ai-assistant-panel-model-row[data-id='mine'] .ai-assistant-panel-model-remove-btn`
14. Wait 0.4 s
15. → `.ai-assistant-panel-undo` says `mine is deleted`
16. → `.ai-assistant-panel-model-row[data-id='mine']` is not visible
17. Press the key `Enter`
18. Wait 0.3 s
19. → `.ai-assistant-panel-model-row[data-id='mine']` is visible
20. → `.ai-assistant-panel-undo` is not visible

</details>

<details><summary><code>models.hidden-site-model-can-be-shown</code> (edge) A model of the site is hidden, not deleted, and comes back without Revert</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Hide demo/writer**
7. Wait 0.4 s
8. → `.ai-assistant-panel-undo` says `is hidden in this browser`
9. Press the button **Show the hidden model**
10. Wait 0.4 s
11. → `.ai-assistant-panel-model-row[data-id='demo--writer']` is visible
12. → `.ai-assistant-panel-undo` is not visible

</details>

<details><summary><code>models.revert-can-be-undone</code> (edge) Revert says what it deleted, and Undo brings it back</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press `.ai-assistant-panel-custom-new-btn`
7. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(1) input`: `mine`
8. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(4) input`: `demo/writer`
9. Press `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-add-btn`
10. Wait 0.4 s
11. Press `.ai-assistant-panel-custom-revert-btn`
12. Wait 0.4 s
13. → `.ai-assistant-panel-undo` says `Gone: your own model`
14. Press the button **Undo**
15. Wait 0.4 s
16. Type into the searchbox **Search models**: `mine`
17. Wait 0.4 s
18. → `.ai-assistant-panel-model-row[data-id='mine']` is visible

</details>

<details><summary><code>models.delete-active-keeps-a-real-model</code> (edge) Deleting the model in use does not select a test model</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press `.ai-assistant-panel-model-row[data-id='demo--writer'] .ai-assistant-panel-model-remove-btn`
7. Wait 0.4 s
8. → `.ai-assistant-panel-inline-model-picker` does not say `Stub`
9. Press `.ai-assistant-panel-custom-revert-btn`
10. Wait 0.4 s
11. → `.ai-assistant-panel-inline-model-picker` says `demo/writer`

</details>

<details><summary><code>models.own-model-survives-reload</code> (edge) A model of the reader is still chosen after a reload</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press `.ai-assistant-panel-custom-new-btn`
7. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(1) input`: `mine`
8. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(4) input`: `demo/writer`
9. Press `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-add-btn`
10. Wait 0.4 s
11. Type into the searchbox **Search models**: `mine`
12. Wait 0.4 s
13. Press `.ai-assistant-panel-model-row[data-id='mine'] input`
14. Wait 0.5 s
15. → `.ai-assistant-panel-inline-model-picker` says `mine`
16. Reload the page
17. Press the button **Open AI Assistant** if it is shown
18. Wait 1 s
19. → `.ai-assistant-panel-inline-model-picker` says `mine`

</details>

<details><summary><code>models.failed-answer-offers-a-choice</code> (edge) A failed answer offers one thing to do, and another model answers the same question</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Try a different model**
5. Press the menuitem **Stub · error 503…**
6. Type into the textbox **Your question**: `Hello?`
7. Press the key `Enter`
8. Wait 2.5 s
9. → there are 1 of `.ai-assistant-panel-failure button`
10. → `.ai-assistant-panel-bubble-action--more-toggle` is not visible
11. Press the button **Try a different model**
12. Press the menuitem **demo/short…**
13. → `.ai-assistant-panel-inline-model-picker` says `demo/short`
14. → 1 request(s) went to the chat service since the page was opened
15. Press the button **Try again**
16. Wait 2 s
17. → `.ai-assistant-panel-failure` is not visible
18. → there are 1 of `.ai-assistant-panel-bubble--user`
19. → `.ai-assistant-panel-bubble--assistant` says `of the test model.`

</details>

<details><summary><code>models.arrow-keys-keep-the-list</code> (edge) The arrow keys move through the models and the list stays open</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. → the keyboard is in `.ai-assistant-panel-model-row[data-id='demo--writer']`
7. Press the key `ArrowDown`
8. Wait 0.3 s
9. Press the key `ArrowDown`
10. Wait 0.3 s
11. → the keyboard is in `.ai-assistant-panel-model-row:has(input:checked)`
12. → `.ai-assistant-panel-model-row[data-id='demo--writer'] input:checked` is not visible
13. Press the key `Enter`
14. Wait 0.4 s
15. → the searchbox **Search models** is not visible

</details>

<details><summary><code>models.long-name</code> (edge) A long name of a model without a space stays in its row</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

The name ran out of the sheet and over the buttons of its row (until 23 December 2026).

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press `.ai-assistant-panel-custom-new-btn`
7. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(1) input`: `mine`
8. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(2) input`: `qwen3_coder_480b_a35b_instruct_gguf_ud_q4kxl_imatrix_128k_context_merged_shard_00001_of_00012`
9. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(5) input`: `qwen3_coder_480b_a35b_instruct_gguf_ud_q4kxl_imatrix_128k_context_merged_shard_00001_of_00012`
10. Press `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-add-btn`
11. Wait 0.4 s
12. Type into the searchbox **Search models**: `mine`
13. Wait 0.4 s
14. → `.ai-assistant-panel-model-row[data-id='mine']` is visible
15. → the text of `.ai-assistant-panel-sheet-scroll` is not cut off

</details>

<details><summary><code>models.form-has-names</code> (edge) The fields of a new model have names</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press `.ai-assistant-panel-custom-new-btn`
7. Type into the field **Model string**: `demo/writer`
8. → `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(4) input` holds `demo/writer`
9. Choose `Supported: on or off` in the field **Thinking support**

</details>

<details><summary><code>models.form-keeps-its-draft</code> (edge) What was typed into the model form comes back with it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

A second press on Add model, or Edit at another model, emptied up to eight fields (until 23 December 2026).

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press `.ai-assistant-panel-custom-new-btn`
7. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(1) input`: `mine`
8. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(4) input`: `demo/writer`
9. Press `.ai-assistant-panel-custom-new-btn`
10. → `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(1) input` holds `mine`
11. Press `.ai-assistant-panel-model-menu-btn >> nth=0` if it is shown
12. Press the button **Edit configuration for…**
13. → `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(1) input` does not say `mine`
14. Press `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-cancel-btn`
15. Press `.ai-assistant-panel-custom-new-btn`
16. → `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(1) input` holds `mine`
17. Press the key `Escape`
18. Press the button **Model Configuration…**
19. Wait 0.6 s
20. Press `.ai-assistant-panel-custom-new-btn`
21. → `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(1) input` holds `mine`

</details>

<details><summary><code>models.thinking-supported-can-be-used</code> (edge) Thinking can be switched on for a model that supports it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

“Supported” had no effect, and nothing said why (until 23 December 2026).

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press `.ai-assistant-panel-custom-new-btn`
7. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(1) input`: `mine`
8. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(4) input`: `demo/writer`
9. Choose `Supported: the model decides how much` in `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(8) select`
10. Press `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-add-btn`
11. Wait 0.4 s
12. Type into the searchbox **Search models**: `mine`
13. Wait 0.4 s
14. Press `.ai-assistant-panel-model-row[data-id='mine'] input`
15. Wait 0.5 s
16. Press the button **Model Configuration…**
17. Wait 0.5 s
18. → `.ai-assistant-panel-thinking-toggle` can be used
19. Press `.ai-assistant-panel-thinking-toggle`
20. Press the button **Close model picker**
21. Wait 0.4 s
22. Type into the textbox **Your question**: `Hello?`
23. Press the key `Enter`
24. Wait 2 s
25. → what went to the chat service contains `"thinking":true`

</details>

<details><summary><code>models.own-key-is-forgotten</code> (edge) After a reload the key is gone, and one press leads to its field</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use your own API key**
7. Choose `Mistral` in `#ai-assistant-own-key-provider`
8. Type into `#ai-assistant-own-key-key`: `test-key-of-a-reader`
9. Type into `#ai-assistant-own-key-model`: `own/small`
10. Press `.ai-assistant-panel-own-key button[type=submit]`
11. Wait 0.5 s
12. Reload the page
13. Press the button **Open AI Assistant** if it is shown
14. Wait 1 s
15. Type into the textbox **Your question**: `Hello?`
16. Press the key `Enter`
17. Wait 2 s
18. → `.ai-assistant-panel-failure` says `needs your own key`
19. Press the button **Enter your key**
20. Wait 0.6 s
21. → the keyboard is in `#ai-assistant-own-key-key`
22. → `#ai-assistant-own-key-model` holds `own/small`

</details>

<details><summary><code>models.own-key-image-survives-the-next-page</code> (edge) A paid image is still there after a reload</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use your own API key**
7. Choose `Google Gemini` in `#ai-assistant-own-key-provider`
8. Type into `#ai-assistant-own-key-key`: `test-key-of-a-reader`
9. Choose `An image` in `#ai-assistant-own-key-answers`
10. Type into `#ai-assistant-own-key-model`: `own/picture-image`
11. Press `.ai-assistant-panel-own-key button[type=submit]`
12. Wait 0.5 s
13. → `#ai-assistant-panel-pages .ai-assistant-panel-page-chip` is not visible
14. Type into the textbox **Your question**: `A red fox`
15. Press the key `Enter`
16. Wait 2 s
17. Reload the page
18. Press the button **Open AI Assistant** if it is shown
19. Wait 1 s
20. → `.ai-assistant-panel-answer-file img` is visible
21. → `.ai-assistant-panel-answer-file` says `640 × 400`

</details>

<details><summary><code>models.own-key-speech-survives-the-next-page</code> (edge) Paid speech, and the model with its voice, are still there after a reload</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use your own API key**
7. Choose `OpenRouter` in `#ai-assistant-own-key-provider`
8. Type into `#ai-assistant-own-key-key`: `test-key-of-a-reader`
9. Choose `Speech (an audio file)` in `#ai-assistant-own-key-answers`
10. Type into `#ai-assistant-own-key-model`: `own/voice-tts`
11. Type into `#ai-assistant-own-key-voice`: `alloy`
12. Press `.ai-assistant-panel-own-key button[type=submit]`
13. Wait 0.5 s
14. → `#ai-assistant-panel-pages .ai-assistant-panel-page-chip` is not visible
15. Type into the textbox **Your question**: `Hello there`
16. Press the key `Enter`
17. Wait 2 s
18. Reload the page
19. Press the button **Open AI Assistant** if it is shown
20. Wait 1 s
21. → `.ai-assistant-panel-answer-file audio` is visible
22. → `.ai-assistant-panel-answer-file` says `AI voice alloy`
23. → `#ai-assistant-panel-input[placeholder^="Text to speak"]` is visible

</details>

<details><summary><code>models.own-key-video-follows-to-the-next-page</code> (edge) A paid video arrives on another page, where the panel is closed</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use your own API key**
7. Choose `OpenRouter` in `#ai-assistant-own-key-provider`
8. Type into `#ai-assistant-own-key-key`: `test-key-of-a-reader`
9. Choose `A video` in `#ai-assistant-own-key-answers`
10. Type into `#ai-assistant-own-key-model`: `own/film-video`
11. Press `.ai-assistant-panel-own-key-keep input`
12. Press `.ai-assistant-panel-own-key button[type=submit]`
13. Wait 0.5 s
14. → `#ai-assistant-panel-pages .ai-assistant-panel-page-chip` is not visible
15. Type into the textbox **Your question**: `A red fox runs`
16. Press the key `Enter`
17. Wait 4 s
18. Press the key `Escape`
19. Wait 0.5 s
20. Open the page *home*
21. Wait 2 s
22. → `.ai-assistant-notification` says `Your video is ready`
23. Press the button **Open AI Assistant** if it is shown
24. Wait 1 s
25. → `.ai-assistant-panel-answer-file video` is visible

</details>

<details><summary><code>models.own-key-video-can-be-stopped</code> (edge) Stop ends the job, or says that the provider cannot</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use your own API key**
7. Choose `OpenRouter` in `#ai-assistant-own-key-provider`
8. Type into `#ai-assistant-own-key-key`: `test-key-of-a-reader`
9. Choose `A video` in `#ai-assistant-own-key-answers`
10. Type into `#ai-assistant-own-key-model`: `own/film-video`
11. Press `.ai-assistant-panel-own-key-keep input`
12. Press `.ai-assistant-panel-own-key button[type=submit]`
13. Wait 0.5 s
14. → `#ai-assistant-panel-pages .ai-assistant-panel-page-chip` is not visible
15. Type into the textbox **Your question**: `sample:slow`
16. Press the key `Enter`
17. Wait 1 s
18. Press the button **Stop**
19. Wait 0.5 s
20. → `.ai-assistant-notification.is-error, .ai-assistant-notification >> nth=-1` says `It goes on, and is billed`
21. → the button **Stop** is not visible

</details>

<details><summary><code>models.local-server-stopped</code> (edge) After a failed question one press leads to the server's form</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use a model on this computer**
7. Type into `#ai-assistant-local-address`: `localhost:9`
8. Type into `#ai-assistant-local-model`: `demo/writer`
9. Press `.ai-assistant-panel-local-model button[type=submit]`
10. Wait 0.5 s
11. Type into the textbox **Your question**: `Hello?`
12. Press the key `Enter`
13. Wait 1.5 s
14. → `.ai-assistant-panel-failure` says `No answer from the server on this computer`
15. Press the button **Check the server**
16. Wait 0.6 s
17. → the keyboard is in `#ai-assistant-local-address`
18. → `#ai-assistant-local-model` holds `demo/writer`

</details>

<details><summary><code>models.small-words-can-be-read</code> (edge) Every word of the model list stands out from its ground</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. → every text in `.ai-assistant-panel-filter-bar` stands out from its ground (contrast 4.5, large text 3)
7. → every text in `.ai-assistant-panel-model-row:not(.ai-assistant-panel-model-row--disabled)` stands out from its ground (contrast 4.5, large text 3)
8. → every text in `.ai-assistant-panel-filter-pagination` stands out from its ground (contrast 4.5, large text 3)
9. → every text in `.ai-assistant-panel-own-key-toggle` stands out from its ground (contrast 4.5, large text 3)
10. → every text in `.ai-assistant-panel-custom-header` stands out from its ground (contrast 4.5, large text 3)
11. Put the mouse pointer on `.ai-assistant-panel-filter-chip--active >> nth=0` and leave it there
12. Wait 0.4 s
13. → every text in `.ai-assistant-panel-filter-chip--active` stands out from its ground (contrast 4.5, large text 3)

</details>

<details><summary><code>models.small-words-can-be-read-in-dark</code> (edge) Every word of the model list stands out from its ground, in dark mode</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Color mode**
3. Press the button **Dark**
4. Wait 0.6 s
5. Press the button **Open AI Assistant**
6. Wait 0.8 s
7. Press the button **Model Configuration…**
8. Wait 0.6 s
9. → every text in `.ai-assistant-panel-filter-bar` stands out from its ground (contrast 4.5, large text 3)
10. → every text in `.ai-assistant-panel-model-row:not(.ai-assistant-panel-model-row--disabled)` stands out from its ground (contrast 4.5, large text 3)
11. → every text in `.ai-assistant-panel-filter-pagination` stands out from its ground (contrast 4.5, large text 3)
12. → every text in `.ai-assistant-panel-own-key-toggle` stands out from its ground (contrast 4.5, large text 3)
13. → every text in `.ai-assistant-panel-custom-header` stands out from its ground (contrast 4.5, large text 3)
14. Put the mouse pointer on `.ai-assistant-panel-filter-chip--active >> nth=0` and leave it there
15. Wait 0.4 s
16. → every text in `.ai-assistant-panel-filter-chip--active` stands out from its ground (contrast 4.5, large text 3)

</details>

<details><summary><code>models.not-stored-is-said</code> (failure) A browser that keeps nothing: the model works, and the reader knows it will be gone</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

Nothing was said, and after a reload the model was gone (until 23 December 2026).

1. Open the page *guide*
2. Let the browser refuse to store entries that begin with `ai-assistant` from the next page on, as when it is full
3. Open the page *guide*
4. Press the button **Open AI Assistant** if it is shown
5. Wait 1 s
6. Press the button **Model Configuration…**
7. Wait 0.6 s
8. → `.ai-assistant-panel-store-note` is not visible
9. Press `.ai-assistant-panel-custom-new-btn`
10. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(1) input`: `mine`
11. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(4) input`: `demo/writer`
12. Press `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-add-btn`
13. Wait 0.4 s
14. → `.ai-assistant-panel-store-note` says `your changes are gone after a reload`
15. Type into the searchbox **Search models**: `mine`
16. Wait 0.4 s
17. Press `.ai-assistant-panel-model-row[data-id='mine'] input`
18. Wait 0.5 s
19. Type into the textbox **Your question**: `Hello?`
20. Press the key `Enter`
21. Wait 1.5 s
22. → `.ai-assistant-panel-bubble--assistant` says `of the test model.`

</details>

<details><summary><code>models.own-key-refused</code> (failure) A wrong key is said at the form, before a question is asked</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use your own API key**
7. Choose `Mistral` in `#ai-assistant-own-key-provider`
8. Type into `#ai-assistant-own-key-key`: `test-key-that-is-wrong`
9. Press the button **Show my models**
10. Wait 1 s
11. → `.ai-assistant-panel-own-key-status` says `did not accept your key`

</details>

<details><summary><code>models.own-key-without-credit</code> (failure) An empty account is named as the reader's, not the site's</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use your own API key**
7. Choose `Mistral` in `#ai-assistant-own-key-provider`
8. Type into `#ai-assistant-own-key-key`: `test-key-without-credit`
9. Type into `#ai-assistant-own-key-model`: `own/small`
10. Press `.ai-assistant-panel-own-key button[type=submit]`
11. Wait 0.5 s
12. Type into the textbox **Your question**: `Hello?`
13. Press the key `Enter`
14. Wait 2 s
15. → `.ai-assistant-panel-failure` says `Your account at the provider has no credit left`
16. → the text of the button **Change model** is not cut off
17. Press the button **Change model**
18. → the menuitem **demo/short…** is visible

</details>

<details><summary><code>models.own-key-no-image-quota</code> (failure) A key without billing is told so, not to try again</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use your own API key**
7. Choose `Google Gemini` in `#ai-assistant-own-key-provider`
8. Type into `#ai-assistant-own-key-key`: `test-key-of-a-reader`
9. Choose `An image` in `#ai-assistant-own-key-answers`
10. Type into `#ai-assistant-own-key-model`: `own/picture-image`
11. Press `.ai-assistant-panel-own-key button[type=submit]`
12. Wait 0.5 s
13. → `#ai-assistant-panel-pages .ai-assistant-panel-page-chip` is not visible
14. Type into the textbox **Your question**: `sample:quota`
15. Press the key `Enter`
16. Wait 2 s
17. → `.ai-assistant-panel-failure` says `Waiting does not help`

</details>

<details><summary><code>models.own-key-long-text-is-not-billed</code> (failure) A text that takes too long to say is not sent</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use your own API key**
7. Choose `Google Gemini` in `#ai-assistant-own-key-provider`
8. Type into `#ai-assistant-own-key-key`: `test-key-of-a-reader`
9. Choose `Speech (an audio file)` in `#ai-assistant-own-key-answers`
10. Type into `#ai-assistant-own-key-model`: `own/voice-tts`
11. Press `.ai-assistant-panel-own-key button[type=submit]`
12. Wait 0.5 s
13. → `#ai-assistant-panel-pages .ai-assistant-panel-page-chip` is not visible
14. Type into the textbox **Your question**: `語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語語`
15. Press the key `Enter`
16. Wait 1 s
17. → `.ai-assistant-panel-failure` says `takes too long to say`
18. → `.ai-assistant-panel-answer-file` is not visible

</details>

<details><summary><code>models.own-key-video-waits-for-its-key</code> (failure) Without the key the video waits, and is not made twice</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use your own API key**
7. Choose `Google Gemini` in `#ai-assistant-own-key-provider`
8. Type into `#ai-assistant-own-key-key`: `test-key-of-a-reader`
9. Choose `A video` in `#ai-assistant-own-key-answers`
10. Type into `#ai-assistant-own-key-model`: `own/film-video`
11. Press `.ai-assistant-panel-own-key button[type=submit]`
12. Wait 0.5 s
13. → `#ai-assistant-panel-pages .ai-assistant-panel-page-chip` is not visible
14. Type into the textbox **Your question**: `A red fox runs`
15. Press the key `Enter`
16. Wait 4 s
17. Reload the page
18. Press the button **Open AI Assistant** if it is shown
19. Wait 1 s
20. → `.ai-assistant-panel-answer-file` says `Enter it again to get the video`
21. Press the button **Enter the key**
22. Wait 0.6 s
23. → `#ai-assistant-own-key-model` holds `own/film-video`
24. Type into `#ai-assistant-own-key-key`: `test-key-of-a-reader`
25. Press `.ai-assistant-panel-own-key button[type=submit]`
26. Wait 2 s
27. → `.ai-assistant-panel-answer-file video` is visible

</details>

<details><summary><code>models.local-server-is-off</code> (failure) A server that does not run is said at the form, with what to do</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use a model on this computer**
7. Type into `#ai-assistant-local-address`: `localhost:9`
8. Press the button **Show its models**
9. Wait 1 s
10. → `.ai-assistant-panel-local-model .ai-assistant-panel-own-key-status` says `It may not be running`

</details>

<details><summary><code>models.own-key-image-is-no-script</code> (hostile) An SVG in place of the image is refused</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use your own API key**
7. Choose `Google Gemini` in `#ai-assistant-own-key-provider`
8. Type into `#ai-assistant-own-key-key`: `test-key-of-a-reader`
9. Choose `An image` in `#ai-assistant-own-key-answers`
10. Type into `#ai-assistant-own-key-model`: `own/picture-image`
11. Press `.ai-assistant-panel-own-key button[type=submit]`
12. Wait 0.5 s
13. → `#ai-assistant-panel-pages .ai-assistant-panel-page-chip` is not visible
14. Type into the textbox **Your question**: `sample:svg`
15. Press the key `Enter`
16. Wait 2 s
17. → `.ai-assistant-panel-failure` says `could not be read`
18. → `.ai-assistant-panel-answer-file` is not visible

</details>

<details><summary><code>models.own-key-speech-is-no-script</code> (hostile) A script in place of the audio is refused</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use your own API key**
7. Choose `OpenRouter` in `#ai-assistant-own-key-provider`
8. Type into `#ai-assistant-own-key-key`: `test-key-of-a-reader`
9. Choose `Speech (an audio file)` in `#ai-assistant-own-key-answers`
10. Type into `#ai-assistant-own-key-model`: `own/voice-tts`
11. Press `.ai-assistant-panel-own-key button[type=submit]`
12. Wait 0.5 s
13. → `#ai-assistant-panel-pages .ai-assistant-panel-page-chip` is not visible
14. Type into the textbox **Your question**: `sample:svg`
15. Press the key `Enter`
16. Wait 2 s
17. → `.ai-assistant-panel-failure` says `could not be read`
18. → `.ai-assistant-panel-answer-file` is not visible

</details>

<details><summary><code>models.own-key-video-is-no-script</code> (hostile) A script in place of the video is refused, and the job is kept</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use your own API key**
7. Choose `Google Gemini` in `#ai-assistant-own-key-provider`
8. Type into `#ai-assistant-own-key-key`: `test-key-of-a-reader`
9. Choose `A video` in `#ai-assistant-own-key-answers`
10. Type into `#ai-assistant-own-key-model`: `own/film-video`
11. Press `.ai-assistant-panel-own-key-keep input`
12. Press `.ai-assistant-panel-own-key button[type=submit]`
13. Wait 0.5 s
14. → `#ai-assistant-panel-pages .ai-assistant-panel-page-chip` is not visible
15. Type into the textbox **Your question**: `sample:svg`
16. Press the key `Enter`
17. Wait 12 s
18. → `.ai-assistant-panel-answer-file` says `could not be read`
19. → `.ai-assistant-panel-answer-file video` is not visible
20. → the button **Check again** is visible

</details>

<details><summary><code>models.local-is-only-this-computer</code> (hostile) An address that is not this computer is refused before anything is sent</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use a model on this computer**
7. Type into `#ai-assistant-local-address`: `https://evil.example`
8. Press the button **Show its models**
9. → `.ai-assistant-panel-local-model .ai-assistant-panel-own-key-status` says `Only this computer`
10. Type into `#ai-assistant-local-address`: `localhost.evil.example:11434`
11. Press the button **Show its models**
12. → `.ai-assistant-panel-local-model .ai-assistant-panel-own-key-status` says `Only this computer`
13. Type into `#ai-assistant-local-address`: `192.168.1.5:11434`
14. Press the button **Show its models**
15. → `.ai-assistant-panel-local-model .ai-assistant-panel-own-key-status` says `Only this computer`

</details>
