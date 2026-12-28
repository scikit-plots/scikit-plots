# What is tested: assistant-contribute

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/assistant-contribute.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>contribute.nothing-attached</code> (normal) Without an attached file the sheet does not speak of one</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Contribute conversation…**
8. Wait 0.5 s
9. → `.ai-assistant-panel-contribution-attached` is not visible

</details>

<details><summary><code>contribute.says-public</code> (normal) The sheet says that a contribution becomes public</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/the-contribution-sheet-does-not-say-public.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Contribute conversation…**
8. Wait 0.5 s
9. → `.ai-assistant-panel-contribution-consent` says `public`

</details>

<details><summary><code>contribute.withdraw-from-an-earlier-chat</code> (normal) What was given in an earlier chat can be withdrawn, and takes nothing of the chat that is open</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Contribute conversation…**
8. Wait 0.5 s
9. Press `.ai-assistant-panel-contribution-consent input`
10. Press `.ai-assistant-panel-contribution-submit`
11. Wait 1.5 s
12. Press the key `Escape`
13. Wait 0.5 s
14. Press the button **Start a new chat**
15. Wait 0.8 s
16. Type into the textbox **Your question**: `What is a legend?`
17. Press the key `Enter`
18. Wait 2 s
19. Press the button **Contribute conversation…**
20. Wait 0.5 s
21. Press the tab **Activity**
22. Press the button **Manage**
23. Wait 0.5 s
24. → `.ai-assistant-panel-contribution-submit` says `Submit for review`
25. → `.ai-assistant-panel-contribution-result` says `not for what is selected above`
26. → `.ai-assistant-panel-contribution-result >> css=strong >> nth=0` is inside the window and nothing covers it
27. Press the button **Delete pending / withdraw training use**
28. Wait 1.5 s
29. → the button **Pending data deleted** is visible

</details>

<details><summary><code>contribute.sheet-is-readable</code> (normal) The texts of the sheet stand out from their ground</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/the-contribution-sheet-is-hard-to-read-and-to-reach.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Contribute conversation…**
8. Wait 0.5 s
9. → every text in `#ai-assistant-panel-contribution-sheet` stands out from its ground (contrast 4.5, large text 3)

</details>

<details><summary><code>contribute.minimal-is-sent</code> (normal) What the setting Minimal leaves out is not sent, and nothing goes before the consent</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Contribute conversation…**
8. Wait 0.5 s
9. Press `#ai-assistant-panel-feedback-workspace-pane-contribution .ai-assistant-conv-share-preset >> nth=1`
10. → `.ai-assistant-panel-contribution-submit` cannot be used
11. → 0 request(s) went to the contribution service since the page was opened
12. Press `.ai-assistant-panel-contribution-consent input`
13. Press `.ai-assistant-panel-contribution-submit`
14. Wait 1.2 s
15. → 1 request(s) went to the contribution service since the page was opened
16. → what went to the contribution service contains `What is an axis?`
17. → what went to the contribution service does not contain `demo/writer`
18. → what went to the contribution service does not contain `guide.html`

</details>

<details><summary><code>contribute.redact-before-sending</code> (normal) A contribution with a mail address asks first, and Redact takes it out</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Contribute conversation…**
8. Wait 0.5 s
9. Type into `.ai-assistant-panel-contribution-note textarea >> nth=0`: `Write to jane.roe@example.net`
10. Press `.ai-assistant-panel-contribution-consent input`
11. Press `.ai-assistant-panel-contribution-submit`
12. Wait 0.6 s
13. → 0 request(s) went to the contribution service since the page was opened
14. → the button **Redact & continue** is inside the window and nothing covers it
15. Press the button **Redact & continue**
16. Wait 1.2 s
17. → 1 request(s) went to the contribution service since the page was opened
18. → what went to the contribution service does not contain `jane.roe`

</details>

<details><summary><code>contribute.label-of-the-form</code> (normal) The button of the form does not say "Send" when it only saves</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/send-feedback-sends-nothing.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Feedback options**
8. Press the button **Show detailed feedback form**
9. Wait 0.8 s
10. → the textbox **Feedback details** is visible
11. → the button **Send feedback** is not visible

</details>

<details><summary><code>contribute.question-in-maximized-panel</code> (edge) The privacy question can be answered in the maximized panel</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Maximize panel**
5. Wait 0.5 s
6. Type into the textbox **Your question**: `Write to jane.roe@example.net`
7. Press the key `Enter`
8. Wait 1 s
9. → the button **Send unchanged** is inside the window and nothing covers it
10. → the button **Edit message** is inside the window and nothing covers it
11. → the keyboard is in the button **Edit message**
12. Press the button **Redact & continue**
13. Wait 1.5 s
14. → 1 request(s) went to the chat service since the page was opened
15. → what went to the chat service does not contain `jane.roe`

</details>

<details><summary><code>contribute.asks-in-maximized-panel</code> (edge) A contribution from the maximized panel asks above the panel, and Escape sends nothing</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Maximize panel**
5. Wait 0.5 s
6. Type into the textbox **Your question**: `What is an axis?`
7. Press the key `Enter`
8. Wait 2 s
9. Press the button **Contribute conversation…**
10. Wait 0.5 s
11. Type into `.ai-assistant-panel-contribution-note textarea >> nth=0`: `Write to jane.roe@example.net`
12. Press `.ai-assistant-panel-contribution-consent input`
13. Press `.ai-assistant-panel-contribution-submit`
14. Wait 0.6 s
15. → the button **Submit reviewed JSON** is inside the window and nothing covers it
16. Press the key `Escape`
17. Wait 0.5 s
18. → the button **Submit reviewed JSON** is not visible
19. → 0 request(s) went to the contribution service since the page was opened

</details>

<details><summary><code>contribute.no-attached-text</code> (edge) A contribution never holds the text of an attached file, and the sheet says so</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Add a file to the question: `text`
5. Type into the textbox **Your question**: `What color is it?`
6. Press the key `Enter`
7. Wait 2 s
8. Press the button **Contribute conversation…**
9. Wait 0.5 s
10. Wait 0.3 s
11. → `#ai-assistant-panel-contribution-preview-json` says `What color is it?`
12. → `#ai-assistant-panel-contribution-preview-json` does not say `The whale in this file is blue.`
13. → “What was attached to a question, such as a file, is not sent.” is visible

</details>

<details><summary><code>contribute.rating-asks-about-an-address</code> (edge) A rating whose comment holds a mail address is not sent before the reader was asked</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Feedback options**
8. Press the button **Show detailed feedback form**
9. Wait 0.8 s
10. Type into the textbox **Feedback details**: `Write to jane.roe@example.net`
11. Press `.ai-assistant-panel-feedback-btn >> nth=0`
12. Press the button **Send feedback**
13. Wait 0.5 s
14. Press the button **Send to the maintainers**
15. Wait 1 s
16. → 0 request(s) went to the feedback service since the page was opened
17. → the button **Do not send** is inside the window and nothing covers it
18. Press the button **Do not send**
19. Wait 0.5 s
20. → 0 request(s) went to the feedback service since the page was opened
21. Press the button **Send to the maintainers**
22. Wait 0.5 s
23. Press the button **Redact & continue**
24. Wait 1 s
25. → 1 request(s) went to the feedback service since the page was opened
26. → what went to the feedback service does not contain `jane.roe`
27. → what went to the feedback service contains `What is an axis?`

</details>

<details><summary><code>contribute.kept-rating-after-reload</code> (edge) A rating that the reader did not send is offered after a reload, also with the switch for all ratings</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Feedback options**
8. Press the button **Open feedback center…**
9. Wait 0.6 s
10. Press `[data-feedback-review-toggle] >> nth=0`
11. Press the key `Escape`
12. Wait 0.5 s
13. Press the button **Feedback options**
14. Press the button **Show detailed feedback form**
15. Wait 0.8 s
16. Type into the textbox **Feedback details**: `Write to jane.roe@example.net`
17. Press `.ai-assistant-panel-feedback-btn >> nth=0`
18. Press the button **Send feedback**
19. Wait 0.8 s
20. Press the button **Do not send**
21. Wait 0.5 s
22. → the button **Send to the maintainers** is visible
23. Reload the page
24. Wait 1.5 s
25. Press the button **Feedback options**
26. Press the button **Show detailed feedback form**
27. Wait 0.8 s
28. → the button **Send to the maintainers** is visible
29. → 0 request(s) went to the feedback service since the page was opened
30. Press the button **Send to the maintainers**
31. Wait 0.5 s
32. Press the button **Redact & continue**
33. Wait 1 s
34. → 1 request(s) went to the feedback service since the page was opened
35. → what went to the feedback service does not contain `jane.roe`

</details>

<details><summary><code>contribute.agreement-for-the-options</code> (edge) Who has agreed to Minimal has not agreed to Complete</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Contribute conversation…**
8. Wait 0.5 s
9. Press `#ai-assistant-panel-feedback-workspace-pane-contribution .ai-assistant-conv-share-preset >> nth=1`
10. Press `.ai-assistant-panel-contribution-consent input`
11. → `.ai-assistant-panel-contribution-submit` can be used
12. Press `#ai-assistant-panel-feedback-workspace-pane-contribution .ai-assistant-conv-share-preset >> nth=2`
13. → `.ai-assistant-panel-contribution-submit` cannot be used
14. → 0 request(s) went to the contribution service since the page was opened

</details>

<details><summary><code>contribute.each-choice-has-its-card</code> (edge) The card of one choice is not shown below another one</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Contribute conversation…**
8. Wait 0.5 s
9. Press `.ai-assistant-panel-contribution-consent input`
10. Press `.ai-assistant-panel-contribution-submit`
11. Wait 1.5 s
12. → `.ai-assistant-panel-contribution-result` says `Submitted for review`
13. Press the key `Escape`
14. Wait 0.5 s
15. Press the button **Feedback options**
16. Press the button **Contribute this question and answer to dataset review**
17. Wait 0.5 s
18. → `.ai-assistant-panel-contribution-submit` says `Submit for review`
19. → the button **Check contribution status** is not visible
20. Press `[data-scope=conversation]`
21. → `.ai-assistant-panel-contribution-submit` says `Update existing review`
22. → the button **Check contribution status** is visible

</details>

<details><summary><code>contribute.model-of-each-answer</code> (edge) Each contributed answer names the model that wrote it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press `.ai-assistant-fbk-quick-btn[data-value='1'] >> nth=0`
8. Wait 0.5 s
9. Press the button **Try a different model**
10. Press the menuitem **demo/short…**
11. Wait 2 s
12. Type into the textbox **Your question**: `And a tick?`
13. Press the key `Enter`
14. Wait 2 s
15. Press the button **Contribute conversation…**
16. Wait 0.5 s
17. → `#ai-assistant-panel-contribution-preview-json` says `"model": "demo/writer"`
18. Press the radio **Rated answers…**
19. Wait 0.3 s
20. → `#ai-assistant-panel-contribution-preview-json` says `"model": "demo/writer"`

</details>

<details><summary><code>contribute.two-models-two-names</code> (edge) Rated answers of two models are sent with two names</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press `.ai-assistant-fbk-quick-btn[data-value='1'] >> nth=0`
8. Wait 0.5 s
9. Press the button **Try a different model**
10. Press the menuitem **demo/short…**
11. Type into the textbox **Your question**: `And a tick?`
12. Press the key `Enter`
13. Wait 2 s
14. Press `.ai-assistant-fbk-quick-btn[data-value='1'] >> nth=-1`
15. Wait 0.5 s
16. Press the button **Contribute conversation…**
17. Wait 0.5 s
18. Press the radio **Rated answers…**
19. Wait 0.3 s
20. → `#ai-assistant-panel-contribution-preview-json` says `"model": "demo/writer"`
21. → `#ai-assistant-panel-contribution-preview-json` says `"model": "demo/short"`
22. → `.ai-assistant-panel-contribution-included` says `the name of the model`
23. Press `.ai-assistant-panel-contribution-consent input`
24. Press `.ai-assistant-panel-contribution-submit`
25. Wait 1.5 s
26. → `.ai-assistant-panel-contribution-result` says `Submitted for review`
27. → what went to the contribution service contains `"model":"demo/writer"`
28. → what went to the contribution service contains `"model":"demo/short"`

</details>

<details><summary><code>contribute.model-is-switched-while-it-writes</code> (edge) An answer keeps its model when the reader switches while it is written</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:long`
5. Press the key `Enter`
6. Wait 1.5 s
7. Press the button **Try a different model**
8. Press the menuitem **demo/short…**
9. Wait 12 s
10. → `.ai-assistant-panel-bubble--streaming` is not visible
11. Press the button **Contribute conversation…**
12. Wait 0.5 s
13. → `#ai-assistant-panel-contribution-preview-json` says `"model": "demo/writer"`
14. → `#ai-assistant-panel-contribution-preview-json` does not say `"model": "demo/short"`

</details>

<details><summary><code>contribute.two-models-one-answer</code> (edge) An answer that two models wrote names none, and can be contributed</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:long`
5. Press the key `Enter`
6. Wait 2.5 s
7. Press the button **Stop this answer**
8. Wait 0.5 s
9. Press the button **Try a different model**
10. Press the menuitem **demo/short…**
11. Press the button **Continue**
12. Wait 5 s
13. → `.ai-assistant-panel-bubble--assistant` says `The end of the long answer.`
14. Press the button **Contribute conversation…**
15. Wait 0.5 s
16. → `#ai-assistant-panel-contribution-preview-json` says `The end of the long answer.`
17. → `#ai-assistant-panel-contribution-preview-json` does not say `demo/`
18. → `.ai-assistant-panel-contribution-included` does not say `the name of the model`
19. Press `.ai-assistant-panel-contribution-consent input`
20. Press `.ai-assistant-panel-contribution-submit`
21. Wait 1.5 s
22. → `.ai-assistant-panel-contribution-result` says `Submitted for review`
23. → what went to the contribution service does not contain `demo/`

</details>

<details><summary><code>contribute.model-of-an-earlier-version</code> (edge) An earlier version of an answer has its own model</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Try a different model**
8. Press the menuitem **demo/short…**
9. Press the button **Ask this question again…**
10. Wait 2 s
11. Press the button **Contribute conversation…**
12. Wait 0.5 s
13. → `#ai-assistant-panel-contribution-preview-json` says `"model": "demo/short"`
14. → `#ai-assistant-panel-contribution-preview-json` does not say `"model": "demo/writer"`
15. Press the key `Escape`
16. Wait 0.5 s
17. Press the button **Earlier version, now 2 of 2**
18. Wait 0.5 s
19. Press the button **Contribute conversation…**
20. Wait 0.5 s
21. → `#ai-assistant-panel-contribution-preview-json` says `"model": "demo/writer"`
22. → `#ai-assistant-panel-contribution-preview-json` does not say `"model": "demo/short"`

</details>

<details><summary><code>contribute.center-note-after-reload</code> (edge) A note that is written from the feedback center is there after a reload, and a thumb stays a thumb</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press `.ai-assistant-fbk-quick-btn[data-value='1'] >> nth=0`
8. Wait 0.5 s
9. Press the button **Feedback options**
10. Press the button **Open feedback center…**
11. Wait 0.6 s
12. → `.ai-assistant-panel-feedback-current-card` says `No written note.`
13. → `#ai-assistant-panel-feedback-workspace-pane-feedback textarea` is not visible
14. Press the button **Edit rating or note**
15. Wait 0.6 s
16. → the keyboard is in `.ai-assistant-panel-feedback-text`
17. Type into the textbox **Feedback details**: `It misses the units.`
18. Reload the page
19. Press the button **Open AI Assistant** if it is shown
20. Wait 1.5 s
21. Press the button **Feedback options**
22. Press the button **Open feedback center…**
23. Wait 0.6 s
24. → `.ai-assistant-panel-feedback-current-card` says `Note, not saved yet: It misses the units.`
25. Press the button **Edit rating or note**
26. Wait 0.6 s
27. → there are 1 of `.ai-assistant-panel-feedback-text`
28. → `.ai-assistant-panel-feedback-text` holds `It misses the units.`
29. Press the button **Send feedback**
30. Wait 0.5 s
31. Reload the page
32. Press the button **Open AI Assistant** if it is shown
33. Wait 1.5 s
34. Press the button **Feedback options**
35. Press the button **Open feedback center…**
36. Wait 0.6 s
37. → `.ai-assistant-panel-feedback-current-card` says `Note: It misses the units.`
38. → `.ai-assistant-panel-feedback-current-card` says `quality 100%`

</details>

<details><summary><code>contribute.center-note-to-a-sent-rating</code> (edge) A note to a rating that was sent before: one press sends the change</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press `.ai-assistant-fbk-quick-btn[data-value='1'] >> nth=0`
8. Wait 0.5 s
9. Press the button **Send to the maintainers**
10. Wait 1 s
11. → 1 request(s) went to the feedback service since the page was opened
12. Press the button **Feedback options**
13. Press the button **Open feedback center…**
14. Wait 0.6 s
15. Press the button **Edit rating or note**
16. Wait 0.6 s
17. Type into the textbox **Feedback details**: `It misses the units.`
18. Press the button **Send feedback**
19. Wait 0.5 s
20. → `.ai-assistant-panel-feedback` says `The change is only in this browser.`
21. → 1 request(s) went to the feedback service since the page was opened
22. Press the button **Send the change**
23. Wait 1 s
24. → 2 request(s) went to the feedback service since the page was opened
25. → what went to the feedback service contains `It misses the units.`

</details>

<details><summary><code>contribute.description-follows-options</code> (edge) What the sheet says is sent follows the options</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Contribute conversation…**
8. Wait 0.5 s
9. → `.ai-assistant-panel-contribution-included` says `the name of the model`
10. → `#ai-assistant-panel-contribution-preview-json` does not say `guide.html`
11. → `.ai-assistant-panel-contribution-included` does not say `the address`
12. Press `#ai-assistant-panel-feedback-workspace-pane-contribution .ai-assistant-conv-share-preset >> nth=2`
13. → `#ai-assistant-panel-contribution-preview-json` says `guide.html`
14. → `.ai-assistant-panel-contribution-included` says `the address of this page`
15. Press `#ai-assistant-panel-feedback-workspace-pane-contribution .ai-assistant-conv-share-preset >> nth=1`
16. → `#ai-assistant-panel-contribution-preview-json` does not say `demo/writer`
17. → `.ai-assistant-panel-contribution-included` says `Nothing else.`
18. → `.ai-assistant-panel-contribution-note textarea >> nth=0` is not visible

</details>

<details><summary><code>contribute.rating-setting-after-reload</code> (edge) What is left out of ratings stays left out after a reload</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press `.ai-assistant-fbk-quick-btn[data-value='1']`
8. Wait 0.5 s
9. Press the button **Edit your feedback submission**
10. Type into the textbox **Feedback details**: `It misses the units.`
11. Press the button **Send feedback**
12. Wait 0.5 s
13. Press the button **Feedback options**
14. Press the button **Open feedback center…**
15. Wait 0.6 s
16. Press `#ai-assistant-panel-feedback-workspace-pane-feedback .ai-assistant-conv-share-preset >> nth=1`
17. Reload the page
18. Wait 1.5 s
19. Press the button **Feedback options**
20. Press the button **Show detailed feedback form**
21. Wait 0.6 s
22. Press the button **Send to the maintainers**
23. Wait 1 s
24. → 1 request(s) went to the feedback service since the page was opened
25. → what went to the feedback service does not contain `It misses the units.`
26. → what went to the feedback service does not contain `guide.html`

</details>

<details><summary><code>contribute.redact-takes-out-links</code> (edge) Redact takes a mail address out of the target of a link too</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *contact*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:find security@`
5. Press the key `Enter`
6. Wait 2.5 s
7. Press the button **Contribute conversation…**
8. Wait 0.5 s
9. Press `.ai-assistant-panel-contribution-consent input`
10. Press `.ai-assistant-panel-contribution-submit`
11. Wait 0.6 s
12. → 0 request(s) went to the contribution service since the page was opened
13. Press the button **Redact & continue**
14. Wait 1.2 s
15. → 1 request(s) went to the contribution service since the page was opened
16. → what went to the contribution service contains `[redacted:email_address]`
17. → what went to the contribution service does not contain `security@example.org`
18. → what went to the contribution service does not contain `security%40example.org`

</details>

<details><summary><code>contribute.nothing-to-give</code> (edge) Without a conversation there is nothing to contribute</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Maximize panel**
5. Wait 0.5 s
6. Press the button **Contribute conversation…**
7. Wait 0.5 s
8. → `.ai-assistant-panel-contribution-summary` says `No conversation content`
9. → `.ai-assistant-panel-contribution-submit` cannot be used

</details>

<details><summary><code>contribute.lost-reply-once</code> (failure) After a lost reply, sending again does not make a second contribution</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Contribute conversation…**
8. Wait 0.5 s
9. Press `.ai-assistant-panel-contribution-consent input`
10. Let the contribution service answer `lost`
11. Press `.ai-assistant-panel-contribution-submit`
12. Wait 1.5 s
13. → `.ai-assistant-panel-contribution-result` says `Not confirmed`
14. → `.ai-assistant-panel-contribution-submit` says `Send again`
15. Let every service answer normally again
16. Press `.ai-assistant-panel-contribution-submit`
17. Wait 1.5 s
18. → `.ai-assistant-panel-contribution-result` says `Already in review`
19. → `.ai-assistant-panel-contribution-submit` says `Update existing review`

</details>

<details><summary><code>contribute.lost-reply-after-reload</code> (failure) A contribution with a lost reply is known after a reload, and sent again it is the same one</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Contribute conversation…**
8. Wait 0.5 s
9. Press `.ai-assistant-panel-contribution-consent input`
10. Let the contribution service answer `lost`
11. Press `.ai-assistant-panel-contribution-submit`
12. Wait 1.5 s
13. Let every service answer normally again
14. Reload the page
15. Wait 1.5 s
16. Press the button **Contribute conversation…**
17. Wait 0.5 s
18. → `.ai-assistant-panel-contribution-submit` says `Send again`
19. → `.ai-assistant-panel-contribution-result` says `Not confirmed`
20. Press `.ai-assistant-panel-contribution-consent input`
21. Press `.ai-assistant-panel-contribution-submit`
22. Wait 1.5 s
23. → `.ai-assistant-panel-contribution-result` says `Already in review`

</details>

<details><summary><code>contribute.never-arrived</code> (failure) A contribution that never arrived can be sent again</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Contribute conversation…**
8. Wait 0.5 s
9. Press `.ai-assistant-panel-contribution-consent input`
10. Let the contribution service answer `offline`
11. Press `.ai-assistant-panel-contribution-submit`
12. Wait 1.5 s
13. → `.ai-assistant-panel-contribution-result` says `Not confirmed`
14. Let every service answer normally again
15. Press the button **Check contribution status**
16. Wait 1 s
17. → `.ai-assistant-panel-contribution-result` says `The service did not have it`
18. → `.ai-assistant-panel-contribution-continuity` says `The service did not have it`
19. Press the tab **Activity**
20. → `.ai-assistant-panel-feedback-activity-card` says `The service did not have it`
21. Press the button **Manage**
22. Wait 0.5 s
23. → `.ai-assistant-panel-contribution-result` says `The service did not have it`
24. Press `.ai-assistant-panel-contribution-submit`
25. Wait 1.5 s
26. → `.ai-assistant-panel-contribution-result` says `Submitted for review`

</details>

<details><summary><code>contribute.message-leads-back</code> (failure) The message about a contribution without an answer names the way back to it, and does not lie on it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Contribute conversation…**
8. Wait 0.5 s
9. Press `.ai-assistant-panel-contribution-consent input`
10. Let the contribution service answer `silent`
11. Press `.ai-assistant-panel-contribution-submit`
12. Wait 0.5 s
13. Press the key `Escape`
14. Wait 0.5 s
15. Press the button **Start a new chat**
16. Wait 0.8 s
17. Let every service answer normally again
18. Wait 0.4 s
19. → `.ai-assistant-notifications` says `“Contribute” and then “Activity” leads back to it`
20. Press “Contribute”
21. Wait 0.5 s
22. Press the tab **Activity**
23. → `.ai-assistant-panel-feedback-activity-card` says `Not confirmed`

</details>

<details><summary><code>contribute.refusal-says-why</code> (failure) A refused contribution says why</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Contribute conversation…**
8. Wait 0.5 s
9. Press `.ai-assistant-panel-contribution-consent input`
10. Let the contribution service answer `429`
11. Press `.ai-assistant-panel-contribution-submit`
12. Wait 1 s
13. → `.ai-assistant-panel-contribution-result` says `Your contribution was not accepted: HTTP 429 from the test.`

</details>

<details><summary><code>contribute.refused-for-a-key</code> (failure) Who left a key in the text learns that, and that it should be replaced</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `Why does @TOKEN@ not work?`
5. Press the key `Enter`
6. Wait 1 s
7. Press the button **Send unchanged**
8. Wait 2 s
9. Press the button **Contribute conversation…**
10. Wait 0.5 s
11. Press `.ai-assistant-panel-contribution-consent input`
12. Press `.ai-assistant-panel-contribution-submit`
13. Wait 1 s
14. Press the button **Submit reviewed JSON**
15. Wait 1.5 s
16. → `.ai-assistant-panel-contribution-result` says `looks like it holds a GitHub token.`
17. → `.ai-assistant-panel-contribution-result` says `replace it where you got it.`
18. → `.ai-assistant-panel-contribution-submit` says `Submit for review`

</details>

<details><summary><code>contribute.unfinished-says-why</code> (failure) A contribution that the service could not finish says why, and goes on as the same one</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Contribute conversation…**
8. Wait 0.5 s
9. Press `.ai-assistant-panel-contribution-consent input`
10. Let the contribution service answer `503`
11. Press `.ai-assistant-panel-contribution-submit`
12. Wait 1.5 s
13. → `.ai-assistant-panel-contribution-result` says `The service answered: HTTP 503 from the test.`
14. → `.ai-assistant-panel-contribution-result` does not say `not known`
15. → `.ai-assistant-panel-contribution-continuity` says `could not finish it`
16. → `.ai-assistant-panel-contribution-submit` says `Send again`
17. → the button **Delete pending / withdraw training use** is visible
18. Let every service answer normally again
19. Press `.ai-assistant-panel-contribution-submit`
20. Wait 1.5 s
21. → `.ai-assistant-panel-contribution-result` says `Submitted for review`

</details>

<details><summary><code>contribute.refused-rating-says-why</code> (failure) A refused rating says why, and stays in the browser</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press `.ai-assistant-fbk-quick-btn[data-value='1']`
8. Let the feedback service answer `422`
9. Press the button **Send to the maintainers**
10. Wait 1 s
11. → `.ai-assistant-notifications` says `Your rating was not sent: HTTP 422 from the test. It is saved in this browser.`
12. → the button **Send to the maintainers** is inside the window and nothing covers it

</details>

<details><summary><code>contribute.refused-withdrawal-keeps-the-rating</code> (failure) A refused withdrawal says why, and the rating stays in the feedback center</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press `.ai-assistant-fbk-quick-btn[data-value='1']`
8. Press the button **Send to the maintainers**
9. Wait 1.2 s
10. Press the button **Feedback options**
11. Press the button **Open feedback center…**
12. Wait 0.6 s
13. Let the feedback service answer `503`
14. Press `.ai-assistant-panel-feedback-lifecycle >> css=button >> text=Withdraw feedback`
15. Wait 1 s
16. → `.ai-assistant-notifications` says `Withdrawing your rating is not finished: HTTP 503 from the test.`
17. → `.ai-assistant-panel-feedback-current-card` says `Helpful`
18. Let every service answer normally again
19. Press `.ai-assistant-panel-feedback-lifecycle >> css=button >> text=Withdraw feedback`
20. Wait 1.2 s
21. → `.ai-assistant-panel-feedback-current-card` says `No rating selected yet`

</details>

<details><summary><code>contribute.rating-that-did-not-arrive</code> (failure) A rating that did not arrive says so, and one press sends it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Feedback options**
8. Press the button **Open feedback center…**
9. Wait 0.6 s
10. Press `[data-feedback-review-toggle] >> nth=0`
11. Press the key `Escape`
12. Wait 0.5 s
13. Let the feedback service answer `offline`
14. Press `.ai-assistant-fbk-quick-btn[data-value='1']`
15. Wait 1.2 s
16. → `.ai-assistant-notifications` says `The service did not confirm your rating.`
17. → the button **Send to the maintainers** is inside the window and nothing covers it
18. Let every service answer normally again
19. Press the button **Send to the maintainers**
20. Wait 1.2 s
21. → what went to the feedback service contains `What is an axis?`

</details>

<details><summary><code>contribute.wrong-code</code> (failure) A wrong withdrawal code is refused and sends nothing</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Contribute conversation…**
8. Wait 0.5 s
9. Press “Recover withdrawal access”
10. Type into the field **Private contribution withdrawal code**: `nonsense`
11. Press the button **Load private code**
12. → `.ai-assistant-panel-contribution-result` says `invalid`
13. → 0 request(s) went to the contribution service since the page was opened

</details>
