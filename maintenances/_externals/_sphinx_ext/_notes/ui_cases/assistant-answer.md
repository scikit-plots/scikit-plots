# What is tested: assistant-answer

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/assistant-answer.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>answer.inline-code</code> (normal) Inline code is shown letter by letter</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:inline`
5. Press the key `Enter`
6. Wait 2 s
7. → `.ai-md-inline-code` says `f(*args, **kwargs)`
8. → `.ai-md-inline-code` says `x[i](n)`

</details>

<details><summary><code>answer.table</code> (normal) A table is shown as a table</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:table`
5. Press the key `Enter`
6. Wait 2 s
7. → `.ai-assistant-panel-bubble--assistant table` is visible
8. → `.ai-assistant-panel-bubble--assistant` does not say `:--`

</details>

<details><summary><code>answer.links-to-our-pages</code> (normal) A link to a page of the site opens that page in this tab</summary>

`_sphinx_ai_assistant` · sites: main · windows: desktop, phone · effect: model

1. Open the page *home*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:find Pictures`
5. Press the key `Enter`
6. Wait 2 s
7. → what went to the chat service contains `](/media.html)`
8. → `.ai-assistant-panel-bubble--assistant a[href$='/media.html']:not([target])` is visible
9. Press `.ai-assistant-panel-bubble--assistant a[href$='/media.html']`
10. Wait 1 s
11. → the address contains `/media.html`
12. → the heading **Pictures and videos** is visible
13. Press the button **Open AI Assistant** if it is shown
14. Wait 0.8 s
15. → `.ai-assistant-panel-bubble--assistant a[href$='/media.html']` is visible

</details>

<details><summary><code>answer.numbered-steps</code> (normal) Steps with code between them keep their numbers</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:steps`
5. Press the key `Enter`
6. Wait 2 s
7. → there are 1 of `.ai-md-ol[start='2'], .ai-md-ol > li:nth-child(2)`

</details>

<details><summary><code>answer.used-while-written</code> (normal) Read and copy the beginning while the rest is still written</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:long`
5. Press the key `Enter`
6. Wait 3 s
7. → `.ai-assistant-panel-bubble--streaming pre >> nth=-1` does not say `Keep the best one.`
8. Wait 0.3 s
9. → `.ai-assistant-panel-bubble--streaming pre >> nth=-1` does not say `Keep the best one.`
10. Wait 0.4 s
11. → `.ai-assistant-panel-bubble--streaming pre >> nth=-1` does not say `Keep the best one.`
12. Turn the wheel over `#ai-assistant-panel-body` by -9000 px (less than 0: up)
13. Press `.ai-assistant-panel-bubble--streaming button[aria-label='Copy code'] >> nth=0`
14. → the clipboard holds `rate = 1`
15. Wait 1 s
16. → `.ai-assistant-panel-bubble--streaming button[aria-label='Copy code'] >> nth=0` is inside the window and nothing covers it
17. → `.ai-assistant-panel-bubble--streaming` is visible
18. Turn the wheel over `#ai-assistant-panel-body` by 90000 px (less than 0: up)
19. Wait 14 s
20. → `.ai-assistant-panel-bubble--streaming` is not visible
21. → `.ai-assistant-panel-bubble--assistant` says `The end of the long answer.`

</details>

<details><summary><code>answer.long-answer-is-known</code> (normal) The next question can be about a long answer</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:fast`
5. Press the key `Enter`
6. Wait 9 s
7. → `.ai-assistant-panel-bubble--assistant` says `The end of the long answer.`
8. Type into the textbox **Your question**: `sample:recall`
9. Press the key `Enter`
10. Wait 3 s
11. → `.ai-assistant-panel-bubble--assistant >> nth=-1` says `I know how the long answer ends.`

</details>

<details><summary><code>answer.cut-and-continued</code> (normal) An answer that was cut in the middle of a file goes on, and is one file</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Try a different model**
5. Press the menuitem **demo/short…**
6. Type into the textbox **Your question**: `sample:script`
7. Press the key `Enter`
8. Wait 2 s
9. → `.ai-assistant-panel-answer-end` says `This answer reached the length limit.`
10. → `.ai-assistant-panel-bubble--assistant button[aria-label^='Download']` is not visible
11. Press the button **Continue**
12. Wait 3 s
13. → `.ai-assistant-panel-answer-end` is not visible
14. → there are 1 of `.ai-assistant-panel-bubble--assistant`
15. → `.ai-assistant-panel-bubble--assistant` says `Run it with`
16. Press `.ai-assistant-panel-bubble--assistant button[aria-label='Copy code']`
17. → the clipboard holds `import csv
import sys


def fit(points):
    """Return the slope`
18. Reload the page
19. Press the button **Open AI Assistant** if it is shown
20. Wait 1 s
21. → `.ai-assistant-panel-bubble--assistant` says `Run it with`
22. → `.ai-assistant-panel-answer-end` is not visible

</details>

<details><summary><code>answer.stopped-keeps-the-text</code> (normal) Stop keeps what is written, and Continue writes the rest</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:long`
5. Press the key `Enter`
6. Wait 2.5 s
7. Press the button **Stop this answer**
8. Wait 0.5 s
9. → `.ai-assistant-panel-answer-end` says `You stopped this answer.`
10. → `.ai-assistant-panel-bubble--assistant` says `Step 1`
11. → `.ai-assistant-panel-bubble--streaming` is not visible
12. Press the button **Continue**
13. Wait 5 s
14. → `.ai-assistant-panel-answer-end` is not visible
15. → there are 1 of `.ai-assistant-panel-bubble--assistant`
16. → `.ai-assistant-panel-bubble--assistant` says `The end of the long answer.`

</details>

<details><summary><code>answer.message-is-visible</code> (normal) A message of the panel is on top of the panel</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Copy this answer**
8. Wait 0.4 s
9. → `.ai-assistant-notification` is inside the window and nothing covers it

</details>

<details><summary><code>answer.copy-code-says-code</code> (normal) Copying code reports code</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:command`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Copy code**
8. → the clipboard holds `pip install scikit-plots`
9. → `.ai-assistant-notifications` says `Code copied`
10. → `.ai-assistant-notification` does not say `Markdown`

</details>

<details><summary><code>answer.changed-question-replaces-its-answer</code> (normal) A changed question takes the place of the old one, with its answer; the arrows lead back</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 1.5 s
7. → there are 1 of `.ai-assistant-panel-bubble--assistant`
8. Type into the textbox **Your question**: `And a legend?`
9. Press the key `Enter`
10. Wait 1.5 s
11. → there are 2 of `.ai-assistant-panel-bubble--assistant`
12. Type into the textbox **Your question**: `And a title?`
13. Press the key `Enter`
14. Wait 1.5 s
15. → there are 3 of `.ai-assistant-panel-bubble--assistant`
16. Press `.ai-assistant-panel-bubble-action--edit >> nth=1`
17. Type into the textbox **Changed question**: `And a colour bar?`
18. Press the button **Ask**
19. Wait 1.5 s
20. → there are 2 of `.ai-assistant-panel-bubble--user`
21. → there are 2 of `.ai-assistant-panel-bubble--assistant`
22. → `#ai-assistant-panel-body` says `And a colour bar?`
23. → `#ai-assistant-panel-body` does not say `And a legend?`
24. → `#ai-assistant-panel-body` does not say `And a title?`
25. → 4 request(s) went to the chat service since the page was opened
26. → `.ai-assistant-panel-versions` says `2 / 2`
27. Press the button **Earlier version, now 2 of 2**
28. → there are 3 of `.ai-assistant-panel-bubble--user`
29. → there are 3 of `.ai-assistant-panel-bubble--assistant`
30. → `#ai-assistant-panel-body` says `And a title?`
31. → `#ai-assistant-panel-body` does not say `And a colour bar?`
32. → `.ai-assistant-panel-versions` says `1 / 2`
33. → `.ai-assistant-panel-versions` is inside the window and nothing covers it
34. Press the button **Later version, now 1 of 2**
35. → there are 2 of `.ai-assistant-panel-bubble--user`
36. → `#ai-assistant-panel-body` says `And a colour bar?`
37. → 4 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>answer.ask-again-replaces-the-answer</code> (normal) Asking again puts the new answer where the old one was</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 1.5 s
7. → there are 1 of `.ai-assistant-panel-bubble--assistant`
8. Press the button **Ask this question again…**
9. Wait 1.5 s
10. → there are 1 of `.ai-assistant-panel-bubble--user`
11. → there are 1 of `.ai-assistant-panel-bubble--assistant`
12. → 2 request(s) went to the chat service since the page was opened
13. → what went to the chat service does not contain `of the test model.`
14. → `.ai-assistant-panel-versions` says `2 / 2`
15. Reload the page
16. Press the button **Open AI Assistant** if it is shown
17. Wait 0.8 s
18. → there are 1 of `.ai-assistant-panel-bubble--user`
19. → there are 1 of `.ai-assistant-panel-bubble--assistant`

</details>

<details><summary><code>answer.patch-formats</code> (normal) A change can be saved as a diff and as a commit</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:files`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **More options for src/app.py**
8. → the menuitem **Download diff…** is visible
9. → the menuitem **Download commit…** is visible

</details>

<details><summary><code>answer.file-card-name</code> (normal) The card of a file shows its name</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

The answer was as wide as its text and the name 0 px (until 24 December 2026).

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:files`
5. Press the key `Enter`
6. Wait 2 s
7. → there are 2 of `.ai-assistant-panel-changed-file-preview .ai-md-artifact-name`
8. → `[title^='Preview src/app.py'] .ai-md-artifact-file` is visible
9. → `[title^='Preview conf/app.yaml'] .ai-md-artifact-file` is visible
10. → the text of `.ai-md-artifact-file` is not cut off
11. → the text of `.ai-md-artifact-folder` is not cut off

</details>

<details><summary><code>answer.short-code-has-no-card</code> (normal) The buttons of a piece of code stand at the code, and there is no second card for it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:steps`
5. Press the key `Enter`
6. Wait 2 s
7. → there are 0 of `.ai-assistant-panel-bubble--assistant .ai-md-artifact-card`
8. → there are 6 of `.ai-assistant-panel-bubble--assistant .ai-md-code-toolbar button`
9. → `.ai-assistant-panel-bubble--assistant button[aria-label='Copy code'] >> nth=-1` is inside the window and nothing covers it
10. → a finger hits each `.ai-assistant-panel-bubble--assistant .ai-md-code-toolbar button` on an area of at least 26x26 px, and never the button beside it
11. Press `.ai-assistant-panel-bubble--assistant .ai-md-code-more-btn >> nth=-1`
12. Wait 0.4 s
13. → the keyboard is in `[role=menuitem]:has-text('Open in a sheet')`
14. Press the key `End`
15. → the keyboard is in `[role=menuitem]:has-text('Download all code')`
16. Press the key `Escape`
17. Wait 0.3 s
18. → the keyboard is in `.ai-assistant-panel-bubble--assistant .ai-md-code-more-btn >> nth=-1`
19. → `.ai-assistant-panel--open` is visible
20. Press `.ai-assistant-panel-bubble--assistant .ai-md-code-more-btn >> nth=-1`
21. Wait 0.3 s
22. Press `[role=menuitem]:has-text('Download all code')`
23. Wait 0.4 s
24. → a file named `snippets-*.zip` was saved

</details>

<details><summary><code>answer.long-code-has-a-card</code> (normal) Long code without a name gets a card, and both save it under one name</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:listing please`
5. Press the key `Enter`
6. Wait 2 s
7. → there are 1 of `.ai-assistant-panel-bubble--assistant .ai-md-artifact-card`
8. Press `.ai-assistant-panel-bubble--assistant button.ai-md-artifact-download-label`
9. Wait 0.3 s
10. → a file named `sample-listing-please-1.py` was saved
11. Press `.ai-assistant-panel-bubble--assistant button[aria-label='Download code'] >> nth=0`
12. Wait 0.3 s
13. → a file named `sample-listing-please-1.py` was saved
14. Press `.ai-assistant-panel-bubble--assistant .ai-md-artifact-card`
15. Wait 0.6 s
16. → `.ai-assistant-attachment-preview-layer, .ai-assistant-panel-attachment-preview-layer, [role=dialog] >> visible=true >> nth=-1` says `n16 = 16`

</details>

<details><summary><code>answer.line-numbers</code> (normal) Number 1 stands beside line 1, and the last number beside the last line</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

The numbers began beside the name of the language and were one too many (until 24 December 2026).

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:command`
5. Press the key `Enter`
6. Wait 2 s
7. → `.ai-md-file-gutter` says `1`
8. → `.ai-md-file-gutter` does not say `2`
9. → `.ai-md-file-gutter .ai-md-code-lang` stands beside css: pre .ai-md-code-lang, at the same height

</details>

<details><summary><code>answer.files-and-previews</code> (normal) Files of an answer can be opened and saved</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:files`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Preview src/app.py**
8. → the button **Close attachment preview** is visible
9. Press the key `Escape`
10. → the button **Close attachment preview** is not visible
11. Press the button **Download latest src/app.py under its own name**
12. → a file named `app.py` was saved
13. Press the button **Download all 2 files**
14. → a file named `changed-files-.*zip` was saved

</details>

<details><summary><code>answer.continue-file</code> (normal) A file of an answer goes along with the next question</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:files`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **More options for conf/app.yaml**
8. Press the menuitem **Continue editing…**
9. → the button **Preview app.yaml…** is visible
10. Type into the textbox **Your question**: `Make a 2`
11. Press the key `Enter`
12. Wait 2 s
13. → what went to the chat service contains `a: 1`

</details>

<details><summary><code>answer.menu-is-built-when-opened</code> (normal) The menu of an answer is in the page only while it is open, and knows the model that is used</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. → there are 0 of `.ai-assistant-panel-bubble-action-more-menu`
8. Press the button **More actions**
9. Wait 0.3 s
10. → there are 1 of `.ai-assistant-panel-bubble-action-more-menu`
11. → `.ai-assistant-panel-bubble-action-more-menu .ai-assistant-panel-bubble-action--retry` is not visible
12. Press the key `Enter`
13. Wait 0.3 s
14. Press the key `ArrowDown`
15. Press the key `Enter`
16. Wait 0.4 s
17. → there are 0 of `.ai-assistant-panel-bubble-action-more-menu`
18. → the keyboard is in the button **More actions**
19. Press the button **More actions**
20. Wait 0.3 s
21. Press the key `Enter`
22. Wait 0.3 s
23. → `.ai-assistant-panel-bubble-model-option[aria-checked='true']` says `demo/short`

</details>

<details><summary><code>answer.share-keeps-marked-words</code> (normal) Share below an answer has the marked words of the question</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Mark the text of `article p >> nth=0` with the mouse
3. Press the button **Ask about this**
4. Wait 0.8 s
5. Type into the textbox **Your question**: `Why is that so?`
6. Press the key `Enter`
7. Wait 2.5 s
8. Press the button **More actions**
9. Press the menuitem **Share this answer**
10. → the clipboard holds `Why is that so?`
11. → the clipboard holds `“plot_roc draws one line per class”`
12. → the clipboard holds something, and `The reader marked this on the page` is not in it

</details>

<details><summary><code>answer.rating-is-private-first</code> (edge) A thumb alone sends nothing, "Send" sends that one</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press `.ai-assistant-fbk-quick-btn[data-value='-1']`
8. Wait 1 s
9. → 0 request(s) went to the feedback service since the page was opened
10. Press the button **Send to the maintainers**
11. Wait 1.5 s
12. → 1 request(s) went to the feedback service since the page was opened

</details>

<details><summary><code>answer.question-after-reload</code> (edge) After a reload an answer is shared with its own question</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `Question ONE?`
5. Press the key `Enter`
6. Wait 2 s
7. Type into the textbox **Your question**: `Question TWO?`
8. Press the key `Enter`
9. Wait 2 s
10. Reload the page
11. Press the button **Open AI Assistant** if it is shown
12. Wait 0.8 s
13. Press the button **More actions**
14. Press the menuitem **Share this answer**
15. → the clipboard holds `Q: Question ONE?`

</details>

<details><summary><code>answer.bookmark-after-reload</code> (edge) A bookmark is there after a reload</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `Question ONE?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **More actions**
8. Press the menuitem **Bookmark this answer**
9. Press the key `Escape`
10. Wait 1 s
11. Press the button **Open AI Assistant** if it is shown
12. Wait 0.8 s
13. Type into the textbox **Your question**: `Question TWO?`
14. Press the key `Enter`
15. Wait 2 s
16. Reload the page
17. Press the button **Open AI Assistant** if it is shown
18. Wait 0.8 s
19. Press the button **More actions**
20. → the menuitem **Remove bookmark…** is visible

</details>

<details><summary><code>answer.ratings-after-reload</code> (edge) After a reload every answer can still be rated</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `Question ONE?`
5. Press the key `Enter`
6. Wait 2 s
7. Type into the textbox **Your question**: `Question TWO?`
8. Press the key `Enter`
9. Wait 2 s
10. Press `.ai-assistant-fbk-quick-btn[data-value='1']`
11. Wait 0.5 s
12. Reload the page
13. Press the button **Open AI Assistant** if it is shown
14. Wait 0.8 s
15. → there are 2 of `.ai-assistant-fbk-quick`

</details>

<details><summary><code>answer.links-in-a-folder</code> (edge) A link of a page that stands in a folder leads to the right page</summary>

`_sphinx_ai_assistant` · sites: learn · windows: desktop · effect: model

1. Open the page *learn home*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:find [Topics]`
5. Press the key `Enter`
6. Wait 2 s
7. Press `.ai-assistant-panel-bubble--assistant a[href$='/learn-ai/topics/index.html']`
8. Wait 1 s
9. → the address contains `/learn-ai/topics/index.html`

</details>

<details><summary><code>answer.links-to-a-section-on-a-phone</code> (edge) A link to a section of this page shows it, also where the panel covers the page</summary>

`_sphinx_ai_assistant` · sites: main · windows: phone · effect: model

1. Open the page *home*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:find Options`
5. Press the key `Enter`
6. Wait 2 s
7. Press `.ai-assistant-panel-bubble--assistant a[href$='/guide.html#options']`
8. Wait 1 s
9. → the address contains `/guide.html#options`
10. Press the button **Open AI Assistant**
11. Wait 0.8 s
12. Press `.ai-assistant-panel-bubble--assistant a[href$='/guide.html#options']`
13. Wait 0.8 s
14. → the heading **Options** is inside the window and nothing covers it
15. → the button **Open AI Assistant** is visible

</details>

<details><summary><code>answer.fast-and-long</code> (edge) A very long answer from a very fast model does not freeze the page</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:fast`
5. Press the key `Enter`
6. Wait 1 s
7. Type into the textbox **Your question**: `Already typing the next one`
8. Wait 9 s
9. → `.ai-assistant-panel-bubble--streaming` is not visible
10. → `.ai-assistant-panel-bubble--assistant` says `The end of the long answer.`
11. → the textbox **Your question** holds `Already typing the next one`

</details>

<details><summary><code>answer.continue-brings-nothing</code> (edge) A model that only repeats itself: the line says that nothing new came</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Try a different model**
5. Press the menuitem **demo/short…**
6. Type into the textbox **Your question**: `sample:stuck`
7. Press the key `Enter`
8. Wait 2 s
9. → `.ai-assistant-panel-answer-end` says `This answer reached the length limit.`
10. Press the button **Continue**
11. Wait 3 s
12. → `.ai-assistant-panel-answer-end` says `The model wrote nothing new.`
13. → the button **Continue** is visible
14. Reload the page
15. Press the button **Open AI Assistant** if it is shown
16. Wait 1 s
17. → `.ai-assistant-panel-answer-end` says `This answer reached the length limit.`

</details>

<details><summary><code>answer.only-the-last-goes-on</code> (edge) After the next question, only the last answer can go on</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Try a different model**
5. Press the menuitem **demo/short…**
6. Type into the textbox **Your question**: `sample:script`
7. Press the key `Enter`
8. Wait 2 s
9. → the button **Continue** is visible
10. Type into the textbox **Your question**: `And now?`
11. Press the key `Enter`
12. Wait 2 s
13. → there are 2 of `.ai-assistant-panel-answer-end`
14. → there are 1 of `.ai-assistant-panel-answer-more`

</details>

<details><summary><code>answer.copy-without-https</code> (edge) On an address without HTTPS the copy buttons copy, and the keyboard stays on the button</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:command`
5. Press the key `Enter`
6. Wait 2 s
7. Let the browser copy from now on, on this page: `without HTTPS`
8. Press the button **Copy code**
9. → `.ai-assistant-notifications` says `Code copied`
10. → the clipboard holds `pip install scikit-plots`
11. → the keyboard is in `.ai-md-code-copy-btn`
12. Press the button **Copy this question**
13. → `.ai-assistant-notifications` says `Question copied`
14. → the clipboard holds `sample:command`

</details>

<details><summary><code>answer.ask-again-keeps-draft</code> (edge) Asking again leaves the question that is being written</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Type into the textbox **Your question**: `my unsent draft`
8. Press the button **Ask this question again…**
9. Wait 2 s
10. → 2 request(s) went to the chat service since the page was opened
11. → the textbox **Your question** holds `my unsent draft`

</details>

<details><summary><code>answer.ask-again-twice</code> (edge) Asking again with a quick second press asks once</summary>

`_sphinx_ai_assistant` · sites: main · windows: desktop · effect: model

On learn the second press comes too late to be sent; the same code runs there.

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Ask this question again…** twice, quickly
8. Wait 2 s
9. → 2 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>answer.edit-leaves-the-draft</code> (edge) Changing an earlier question leaves the unsent text alone</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Type into the textbox **Your question**: `my unsent draft`
8. Press the button **Edit this question**
9. → the textbox **Changed question** holds `What is an axis?`
10. → the textbox **Your question** holds `my unsent draft`
11. Type into the textbox **Changed question**: `What is a legend?`
12. Press the key `Escape`
13. → the dialog **AI Assistant** is visible
14. → the textbox **Changed question** is not visible
15. Press the button **Edit this question**
16. → the textbox **Changed question** holds `What is a legend?`
17. Press the key `Enter`
18. Wait 2 s
19. → 2 request(s) went to the chat service since the page was opened
20. → `.ai-assistant-panel-bubble--user` says `What is a legend?`
21. → the textbox **Your question** holds `my unsent draft`

</details>

<details><summary><code>answer.change-while-it-is-answered</code> (edge) A question is changed while its answer is still being written</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Let the chat service answer `silent`
5. Type into the textbox **Your question**: `What is an axsi?`
6. Press the key `Enter`
7. Wait 1 s
8. Press the button **Edit this question**
9. Type into the textbox **Changed question**: `What is an axis?`
10. Let every service answer normally again
11. Press the key `Enter`
12. → `#ai-assistant-panel-body` says `of the test model.`
13. → there are 1 of `.ai-assistant-panel-bubble--user`
14. → `.ai-assistant-panel-bubble--user` says `What is an axis?`
15. → `.ai-assistant-panel-versions` is not visible

</details>

<details><summary><code>answer.thumb-keeps-comment</code> (edge) A thumb keeps the comment that is being written</summary>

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
10. Type into the textbox **Feedback details**: `It misses the units.`
11. Press `.ai-assistant-fbk-quick-btn[data-value='1']`
12. Wait 0.5 s
13. → the textbox **Feedback details** holds `It misses the units.`
14. → there are 1 of `.ai-assistant-panel-feedback-text`
15. Press the button **Send feedback**
16. → `.ai-assistant-panel-feedback` says `Thanks`
17. Press the button **Edit your feedback submission**
18. → the textbox **Feedback details** holds `It misses the units.`

</details>

<details><summary><code>answer.other-thumb-keeps-saved-comment</code> (edge) Another thumb changes the rating and keeps the saved comment, also in the feedback center</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Feedback options**
8. Press the button **Show detailed feedback form**
9. Wait 0.8 s
10. Type into the textbox **Feedback details**: `It misses the units.`
11. Press `.ai-assistant-fbk-quick-btn[data-value='1']`
12. Press the button **Send feedback**
13. → `.ai-assistant-panel-feedback` says `Thanks`
14. Press `.ai-assistant-fbk-quick-btn[data-value='-1']`
15. Wait 0.5 s
16. → `.ai-assistant-panel-feedback` says `Thanks`
17. Press the button **Feedback options**
18. Press the button **Open feedback center…**
19. Wait 0.6 s
20. Press the button **Edit detailed feedback**
21. Wait 0.6 s
22. → there are 1 of `.ai-assistant-panel-feedback-text`
23. → the textbox **Feedback details** holds `It misses the units.`

</details>

<details><summary><code>answer.comment-after-reload</code> (edge) A comment that was typed and not saved is there after a reload, and after another chat</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Feedback options**
8. Press the button **Show detailed feedback form**
9. Wait 0.8 s
10. Type into the textbox **Feedback details**: `It misses the units.`
11. Reload the page
12. Press the button **Open AI Assistant** if it is shown
13. Wait 0.8 s
14. Press the button **Feedback options**
15. Press the button **Show detailed feedback form**
16. Wait 0.8 s
17. → the textbox **Feedback details** holds `It misses the units.`
18. Press the button **Start a new chat**
19. Wait 0.5 s
20. Press `.ai-assistant-panel-earlier .ai-assistant-panel-chip >> nth=0`
21. Wait 0.8 s
22. Press the button **Feedback options**
23. Press the button **Show detailed feedback form**
24. Wait 0.8 s
25. → the textbox **Feedback details** holds `It misses the units.`

</details>

<details><summary><code>answer.file-card-long-path</code> (edge) A long path loses folders, not the name of the file, also in the smallest panel</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Make the window 300 px wide and 640 px high
3. Press the button **Open AI Assistant**
4. Wait 0.8 s
5. Type into the textbox **Your question**: `sample:paths`
6. Press the key `Enter`
7. Wait 2 s
8. → `[title^='Preview scikitplot/'] .ai-md-artifact-file` is visible
9. → `[title^='Preview scikitplot/'] .ai-md-artifact-file` says `/test_grid.py`
10. → the text of `[title^='Preview scikitplot/'] .ai-md-artifact-file` is not cut off
11. → `[title^='Preview docs/a_filename'] .ai-md-artifact-file` is visible
12. → `[title^='Preview a —'] .ai-md-artifact-file` is visible

</details>

<details><summary><code>answer.many-files</code> (edge) Twenty-four files: every card has its name</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:many`
5. Press the key `Enter`
6. Wait 3 s
7. → there are 24 of `.ai-assistant-panel-changed-file-preview .ai-md-artifact-file`
8. → the text of `.ai-md-artifact-file` is not cut off

</details>

<details><summary><code>answer.line-count</code> (edge) A file of 24 lines says 24 lines, folded, open and in its sheet</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:lines`
5. Press the key `Enter`
6. Wait 2 s
7. → there are 1 of `.ai-md-file-disclosure-head`
8. → `.ai-md-file-disclosure-meta` says `24 lines`
9. Press the button **Preview src/folded.py, 24 lines…**
10. → `.ai-md-file-disclosure-body .ai-md-file-gutter` says `24`
11. → `.ai-md-file-disclosure-body .ai-md-file-gutter` does not say `25`
12. → `.ai-md-file-disclosure-body .ai-md-file-gutter .ai-md-code-lang` stands beside css: .ai-md-file-disclosure-body pre .ai-md-code-lang, at the same height
13. Press `[title^='Preview src/open.py']`
14. Wait 0.5 s
15. → `.ai-assistant-panel-attachment-preview-sheet .ai-md-file-gutter` says `23`
16. → `.ai-assistant-panel-attachment-preview-sheet .ai-md-file-gutter` does not say `24`

</details>

<details><summary><code>answer.escape-in-more</code> (edge) Escape in More closes the menu, not the panel</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **More actions**
8. Press the key `Escape`
9. Wait 1 s
10. → the menuitem **Share this answer** is not visible
11. → the textbox **Your question** is visible

</details>

<details><summary><code>answer.escape-in-file-menu</code> (edge) Escape in the menu of a file closes the menu, not the panel</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:files`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **More options for src/app.py**
8. Press the key `Escape`
9. Wait 1 s
10. → the textbox **Your question** is visible

</details>

<details><summary><code>answer.hidden-entries</code> (edge) A closed menu has no entries for the keyboard</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. → the button **Show detailed feedback form** is not visible

</details>

<details><summary><code>answer.one-name-for-one-snippet</code> (edge) The same code has the same file name at the block and at its card</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:steps`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Download code**
8. Wait 0.5 s
9. → a file named `.*-1\.sh` was saved

</details>

<details><summary><code>answer.share-leaves-files-out</code> (edge) Share below an answer gives the question without the attached file</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Add a file to the question: `text`
5. Type into the textbox **Your question**: `What color is it?`
6. Press the key `Enter`
7. Wait 2.5 s
8. Press the button **More actions**
9. Press the menuitem **Share this answer**
10. → the clipboard holds `Q: What color is it?`
11. → the clipboard holds something, and `The whale in this file is blue.` is not in it
12. → the clipboard holds something, and `notes.txt` is not in it

</details>

<details><summary><code>answer.share-keeps-the-rating-private</code> (edge) Share below an answer does not give the private rating and comment along</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Feedback options**
8. Press the button **Show detailed feedback form**
9. Press `.ai-assistant-panel-feedback-btn >> nth=0`
10. Type into `.ai-assistant-panel-feedback-text`: `My boss will not like it`
11. Press the button **Send feedback**
12. Wait 0.5 s
13. Press the button **More actions**
14. Press the menuitem **Share this answer**
15. → the clipboard holds `Q: What is an axis?`
16. → the clipboard holds something, and `My boss will not like it` is not in it
17. → the clipboard holds something, and `Rating:` is not in it
18. → the clipboard holds something, and `Model:` is not in it

</details>

<details><summary><code>answer.arrow-keys-in-more</code> (edge) The arrow keys move through More, and Escape goes back to its button</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **More actions**
8. Wait 0.4 s
9. → the keyboard is in the menuitem **Change model for the next message**
10. Press the key `End`
11. → the keyboard is in the menuitem **Bookmark this answer**
12. Press the key `ArrowDown`
13. → the keyboard is in the menuitem **Change model for the next message**
14. Press the key `Escape`
15. → the keyboard is in the button **More actions**

</details>

<details><summary><code>answer.more-with-models-in-reach</code> (edge) With the list of models open, every entry of More can be pressed</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **More actions**
8. Wait 0.4 s
9. → the menuitem **Change model for the next message** is inside the window and nothing covers it
10. Press the key `End`
11. → the menuitem **Bookmark this answer** is inside the window and nothing covers it
12. Press the menuitem **Change model for the next message**
13. Wait 0.5 s
14. Turn the wheel over `.ai-assistant-panel-bubble-action-more-menu` by 2000 px (less than 0: up)
15. → the menuitem **Bookmark this answer** is inside the window and nothing covers it
16. Press the key `Home`
17. → the menuitem **Change model for the next message** is inside the window and nothing covers it
18. Press the key `End`
19. → the menuitem **Bookmark this answer** is inside the window and nothing covers it

</details>

<details><summary><code>answer.small-words-can-be-read</code> (edge) The time below a question and the words after a rating stand out from their ground</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press `.ai-assistant-fbk-quick-btn[data-value='1'] >> nth=0`
8. Wait 0.6 s
9. → every text in `.ai-assistant-panel-bubble-time` stands out from its ground (contrast 4.5, large text 3)
10. → every text in `.ai-assistant-fbk-quick-btn[aria-pressed=true] .ai-fbk-score` stands out from its ground (contrast 4.5, large text 3)
11. → every text in `.ai-assistant-panel-feedback-thanks` stands out from its ground (contrast 4.5, large text 3)
12. Press `.ai-assistant-fbk-quick-btn[data-value='-1'] >> nth=0`
13. Wait 0.6 s
14. → every text in `.ai-assistant-fbk-quick-btn[aria-pressed=true] .ai-fbk-score` stands out from its ground (contrast 4.5, large text 3)

</details>

<details><summary><code>answer.small-words-can-be-read-in-dark</code> (edge) The time below a question and the words after a rating stand out from their ground, in dark mode</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Color mode**
3. Press the button **Dark**
4. Wait 0.6 s
5. Press the button **Open AI Assistant**
6. Wait 0.8 s
7. Type into the textbox **Your question**: `What is an axis?`
8. Press the key `Enter`
9. Wait 2 s
10. Press `.ai-assistant-fbk-quick-btn[data-value='1'] >> nth=0`
11. Wait 0.6 s
12. → every text in `.ai-assistant-panel-bubble-time` stands out from its ground (contrast 4.5, large text 3)
13. → every text in `.ai-assistant-fbk-quick-btn[aria-pressed=true] .ai-fbk-score` stands out from its ground (contrast 4.5, large text 3)
14. → every text in `.ai-assistant-panel-feedback-thanks` stands out from its ground (contrast 4.5, large text 3)
15. Press `.ai-assistant-fbk-quick-btn[data-value='-1'] >> nth=0`
16. Wait 0.6 s
17. → every text in `.ai-assistant-fbk-quick-btn[aria-pressed=true] .ai-fbk-score` stands out from its ground (contrast 4.5, large text 3)

</details>

<details><summary><code>answer.number-beside-a-face-can-be-read</code> (edge) The number beside a chosen face stands out from the face's colour</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Feedback options**
8. Press the button **Show detailed feedback form**
9. Wait 0.8 s
10. Press `.ai-assistant-panel-feedback-btn[data-value='-1']`
11. Wait 0.3 s
12. → every text in `.ai-assistant-panel-feedback-btn[aria-pressed=true] .ai-fbk-score` stands out from its ground (contrast 4.5, large text 3)
13. Put the mouse pointer on the textbox **Your question** and leave it there
14. Wait 0.3 s
15. → every text in `.ai-assistant-panel-feedback-btn[aria-pressed=true] .ai-fbk-score` stands out from its ground (contrast 4.5, large text 3)
16. Press `.ai-assistant-panel-feedback-btn[data-value='3']`
17. Wait 0.3 s
18. → every text in `.ai-assistant-panel-feedback-btn[aria-pressed=true] .ai-fbk-score` stands out from its ground (contrast 4.5, large text 3)
19. Put the mouse pointer on the textbox **Your question** and leave it there
20. Wait 0.3 s
21. → every text in `.ai-assistant-panel-feedback-btn[aria-pressed=true] .ai-fbk-score` stands out from its ground (contrast 4.5, large text 3)
22. Press `.ai-assistant-panel-feedback-btn[data-value='4']`
23. Wait 0.3 s
24. → every text in `.ai-assistant-panel-feedback-btn[aria-pressed=true] .ai-fbk-score` stands out from its ground (contrast 4.5, large text 3)
25. Put the mouse pointer on the textbox **Your question** and leave it there
26. Wait 0.3 s
27. → every text in `.ai-assistant-panel-feedback-btn[aria-pressed=true] .ai-fbk-score` stands out from its ground (contrast 4.5, large text 3)

</details>

<details><summary><code>answer.number-beside-a-face-can-be-read-in-dark</code> (edge) The number beside a chosen face stands out from the face's colour, in dark mode</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Color mode**
3. Press the button **Dark**
4. Wait 0.6 s
5. Press the button **Open AI Assistant**
6. Wait 0.8 s
7. Type into the textbox **Your question**: `What is an axis?`
8. Press the key `Enter`
9. Wait 2 s
10. Press the button **Feedback options**
11. Press the button **Show detailed feedback form**
12. Wait 0.8 s
13. Press `.ai-assistant-panel-feedback-btn[data-value='-1']`
14. Wait 0.3 s
15. → every text in `.ai-assistant-panel-feedback-btn[aria-pressed=true] .ai-fbk-score` stands out from its ground (contrast 4.5, large text 3)
16. Put the mouse pointer on the textbox **Your question** and leave it there
17. Wait 0.3 s
18. → every text in `.ai-assistant-panel-feedback-btn[aria-pressed=true] .ai-fbk-score` stands out from its ground (contrast 4.5, large text 3)
19. Press `.ai-assistant-panel-feedback-btn[data-value='3']`
20. Wait 0.3 s
21. → every text in `.ai-assistant-panel-feedback-btn[aria-pressed=true] .ai-fbk-score` stands out from its ground (contrast 4.5, large text 3)
22. Put the mouse pointer on the textbox **Your question** and leave it there
23. Wait 0.3 s
24. → every text in `.ai-assistant-panel-feedback-btn[aria-pressed=true] .ai-fbk-score` stands out from its ground (contrast 4.5, large text 3)
25. Press `.ai-assistant-panel-feedback-btn[data-value='4']`
26. Wait 0.3 s
27. → every text in `.ai-assistant-panel-feedback-btn[aria-pressed=true] .ai-fbk-score` stands out from its ground (contrast 4.5, large text 3)
28. Put the mouse pointer on the textbox **Your question** and leave it there
29. Wait 0.3 s
30. → every text in `.ai-assistant-panel-feedback-btn[aria-pressed=true] .ai-fbk-score` stands out from its ground (contrast 4.5, large text 3)

</details>

<details><summary><code>answer.right-to-left</code> (edge) An Arabic answer runs from right to left, its code and its addresses do not</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

Every text was laid out from left to right (until 27 December 2026).

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:arabic`
5. Press the key `Enter`
6. Wait 2 s
7. → `.ai-assistant-panel-bubble--assistant .ai-md-h:dir(rtl)` is visible
8. → `.ai-assistant-panel-bubble--assistant .ai-md-p:dir(rtl)` is visible
9. → there are 4 of `.ai-assistant-panel-bubble--assistant li:dir(rtl)`
10. → `.ai-assistant-panel-bubble--assistant .ai-md-quote:dir(rtl)` is visible
11. → `.ai-assistant-panel-bubble--assistant td:dir(rtl)` is visible
12. → there are 0 of `.ai-assistant-panel-bubble--assistant :is(code, pre, .ai-md-file-sheet, .ai-md-p > a):dir(rtl)`
13. → `.ai-assistant-panel-bubble--assistant .ai-md-p:last-of-type:dir(ltr)` is visible
14. → `.ai-assistant-panel-user-turn-question:dir(ltr)` is visible

</details>

<details><summary><code>answer.breaks-off</code> (failure) An answer that breaks off says so and can go on</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:lost`
5. Press the key `Enter`
6. Wait 2 s
7. → `.ai-assistant-panel-answer-end` says `The connection was lost before this answer was complete.`
8. → `.ai-assistant-panel-bubble--assistant` says `Step 1`
9. Press the button **Continue**
10. Wait 5 s
11. → `.ai-assistant-panel-answer-end` is not visible
12. → `.ai-assistant-panel-bubble--assistant` says `The end of the long answer.`

</details>

<details><summary><code>answer.continue-fails-once</code> (failure) The rest cannot be had: the line says why, and the answer stays</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Try a different model**
5. Press the menuitem **demo/short…**
6. Type into the textbox **Your question**: `sample:script`
7. Press the key `Enter`
8. Wait 2 s
9. Let the chat service answer `503`
10. Press the button **Continue**
11. Wait 1.5 s
12. → `.ai-assistant-panel-answer-end` says `503`
13. → `.ai-assistant-panel-bubble--assistant` says `Save this as a file`
14. → there are 0 of `.ai-assistant-panel-failure`
15. Let every service answer normally again
16. Press the button **Continue**
17. Wait 3 s
18. → `.ai-assistant-panel-answer-end` is not visible
19. → `.ai-assistant-panel-bubble--assistant` says `Run it with`

</details>

<details><summary><code>answer.too-long-is-edited</code> (failure) A question that is too long for the service: the reader learns that, and can shorten it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Let the chat service answer `413`
5. Type into the textbox **Your question**: `What is an axis?`
6. Press the key `Enter`
7. Wait 1.5 s
8. → `.ai-assistant-panel-failure` says `This is too long for the AI service. Shorten it,`
9. → the button **Try again** is not visible
10. Press the button **Edit question**
11. Wait 0.5 s
12. → the keyboard is in `.ai-assistant-panel-question-edit`

</details>

<details><summary><code>answer.refused-offers-another-model</code> (failure) A service that refuses the question: the reader is told what helps, before the owner of the site is</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Let the chat service answer `403`
5. Type into the textbox **Your question**: `What is an axis?`
6. Press the key `Enter`
7. Wait 1.5 s
8. → `.ai-assistant-panel-failure` says `Choose another model, or try again later. Site owner:`
9. → the button **Try again** is not visible
10. Press the button **Change model**
11. Wait 0.5 s
12. → the menuitem **demo/short…** is visible

</details>

<details><summary><code>answer.left-in-the-middle</code> (failure) Leaving the page keeps the answer so far, and it can go on</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:long`
5. Press the key `Enter`
6. Wait 2.5 s
7. Reload the page
8. Press the button **Open AI Assistant** if it is shown
9. Wait 1 s
10. → `.ai-assistant-panel-answer-end` says `The page was left before this answer was complete.`
11. → `.ai-assistant-panel-bubble--assistant` says `Step 1`
12. Press the button **Continue**
13. Wait 5 s
14. → `.ai-assistant-panel-answer-end` is not visible
15. → `.ai-assistant-panel-bubble--assistant` says `The end of the long answer.`

</details>

<details><summary><code>answer.copy-refused</code> (failure) A browser that refuses to copy: every copy button says so, and shows no check mark</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:command`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Copy this question**
8. → `.ai-assistant-notifications` says `Question copied`
9. → the clipboard holds `sample:command`
10. Let the browser copy from now on, on this page: `refused`
11. Wait 6 s
12. Press the button **Copy code**
13. → `.ai-assistant-notifications` says `Not copied: your browser did not allow it.`
14. → the button **Copy code** is visible
15. → the keyboard is in the button **Copy code**
16. Press the button **Copy this answer**
17. Wait 0.5 s
18. → the button **Copy this answer** is visible
19. → the keyboard is in the button **Copy this answer**
20. → there are 1 of `.ai-assistant-notification`
21. Press the button **More actions**
22. Press the menuitem **Share this answer**
23. Wait 0.5 s
24. → `.ai-assistant-notifications` does not say `copied.`
25. → `.ai-assistant-notifications` does not say `answer copied`
26. → the clipboard holds `sample:command`

</details>

<details><summary><code>answer.ask-again-fails</code> (failure) Asking again fails: the old answer is one press away</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 1.5 s
7. → there are 1 of `.ai-assistant-panel-bubble--assistant`
8. Let the chat service answer `offline`
9. Press the button **Ask this question again…**
10. Wait 2 s
11. → `.ai-assistant-panel-failure` is visible
12. → there are 0 of `.ai-assistant-panel-bubble--assistant`
13. Press the button **Earlier version, now 2 of 2**
14. → `.ai-assistant-panel-bubble--assistant` says `of the test model.`
15. → `.ai-assistant-panel-failure` is not visible

</details>
