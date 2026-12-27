# What is tested: assistant-share-export

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/assistant-share-export.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>share.link-keeps-marked-words</code> (normal) A question about marked text has the marked words in the link too</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Mark the text of `article p >> nth=0` with the mouse
3. Press the button **Ask about this**
4. Wait 0.8 s
5. Type into the textbox **Your question**: `Why is that so?`
6. Press the key `Enter`
7. Wait 2.5 s
8. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
9. Press the menuitem **Share a link…**
10. Wait 0.5 s
11. Press `#ai-assistant-panel-conv-share-sheet [data-key=global]`
12. → `.ai-assistant-conv-share-attached` is not visible
13. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-generate-btn`
14. Wait 1.5 s
15. → what went to the share service contains `“plot_roc draws one line per class”\n\nWhy is that so?`
16. → what went to the share service does not contain `The reader marked this on the page`

</details>

<details><summary><code>share.nothing-attached</code> (normal) Without an attached file the sheet does not speak of one</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is a ROC curve?`
5. Press the key `Enter`
6. Wait 2.5 s
7. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
8. Press the menuitem **Share a link…**
9. Wait 0.5 s
10. → `#ai-assistant-panel-conv-share-sheet [data-key=global][aria-pressed=true]` is visible
11. → `.ai-assistant-conv-share-attached` is not visible

</details>

<details><summary><code>share.no-question-about-an-address-of-the-site</code> (normal) A link is made without a question about an address that the site prints itself</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/the-privacy-question-comes-when-nothing-private-goes-out.md`

1. Open the page *contact*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:find security@`
5. Press the key `Enter`
6. Wait 2.5 s
7. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
8. Press the menuitem **Share a link…**
9. Wait 0.5 s
10. Press `#ai-assistant-panel-conv-share-sheet [data-key=global]`
11. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-generate-btn`
12. Wait 1 s
13. → the button **Go back** is not visible
14. → `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-result` says `Public link ready`

</details>

<details><summary><code>share.no-question-about-a-file-on-this-device</code> (normal) A conversation is saved on the device without a question about private data</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/the-privacy-question-comes-when-nothing-private-goes-out.md`

1. Open the page *contact*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:find security@`
5. Press the key `Enter`
6. Wait 2.5 s
7. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
8. Press the menuitem **Save as HTML…**
9. Wait 1 s
10. → the button **Go back** is not visible
11. → a file named `.*html` was saved

</details>

<details><summary><code>share.preview-of-yaml-stays</code> (normal) The preview of a YAML copy stays open</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
8. Press the menuitem **Share a link…**
9. Wait 0.5 s
10. Press `#ai-assistant-panel-conv-share-sheet [data-key=local]`
11. Press `#ai-assistant-panel-conv-share-sheet button:has-text('YAML')`
12. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-generate-btn`
13. Wait 1.5 s
14. → a new tab opened at `blob:`

</details>

<details><summary><code>share.preview-of-toml-stays</code> (normal) The preview of a TOML copy stays open</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
8. Press the menuitem **Share a link…**
9. Wait 0.5 s
10. Press `#ai-assistant-panel-conv-share-sheet [data-key=local]`
11. Press `#ai-assistant-panel-conv-share-sheet button:has-text('TOML')`
12. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-generate-btn`
13. Wait 1.5 s
14. → a new tab opened at `blob:`

</details>

<details><summary><code>share.link-mode-chooses-a-link</code> (normal) Share a link… opens the sheet with a public link chosen</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is a ROC curve?`
5. Press the key `Enter`
6. Wait 2.5 s
7. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
8. Press the menuitem **Share a link…**
9. Wait 0.5 s
10. → `#ai-assistant-panel-conv-share-sheet [data-key=global][aria-pressed=true]` is visible

</details>

<details><summary><code>share.open-data-link</code> (normal) Open shows the content of a self-contained link</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is a ROC curve?`
5. Press the key `Enter`
6. Wait 2.5 s
7. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
8. Press the menuitem **Share a link…**
9. Wait 0.5 s
10. Press `#ai-assistant-panel-conv-share-sheet [data-key=self_contained]`
11. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-generate-btn`
12. Wait 1.5 s
13. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-result button:has-text('Open')`
14. → a new tab opened at `blob:`

</details>

<details><summary><code>share.publish-and-revoke</code> (normal) A link is published, read and deleted on request</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is a ROC curve?`
5. Press the key `Enter`
6. Wait 2.5 s
7. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
8. Press the menuitem **Share a link…**
9. Wait 0.5 s
10. → 0 request(s) went to the share service since the page was opened
11. Press `#ai-assistant-panel-conv-share-sheet [data-key=global]`
12. Wait 0.4 s
13. → 0 request(s) went to the share service since the page was opened
14. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-generate-btn`
15. Wait 1.5 s
16. → `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-result` says `Public link ready`
17. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-result button:has-text('Delete link')`
18. Wait 1 s
19. → `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-result` says `Public link deleted`

</details>

<details><summary><code>share.data-link-stays-here</code> (normal) A self-contained link is made without a request</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is a ROC curve?`
5. Press the key `Enter`
6. Wait 2.5 s
7. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
8. Press the menuitem **Share a link…**
9. Wait 0.5 s
10. Press `#ai-assistant-panel-conv-share-sheet [data-key=self_contained]`
11. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-generate-btn`
12. Wait 1.5 s
13. → `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-result` says `Link ready`
14. → 0 request(s) went to the share service since the page was opened
15. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-result button:has-text('Copy link')`
16. → the clipboard holds `data:text/html;charset=utf-8;base64,`
17. → `.ai-assistant-notifications` says `Link copied`

</details>

<details><summary><code>share.menu-saves-a-file</code> (normal) One press in the menu saves the conversation</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is a ROC curve?`
5. Press the key `Enter`
6. Wait 2.5 s
7. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
8. Press the menuitem **Save as JSON…**
9. → a file named `ai-conversation-local-save-json-*.json` was saved
10. → 0 request(s) went to the share service since the page was opened

</details>

<details><summary><code>share.minimal-hides-file-names</code> (edge) A link with the setting Minimal does not name the page</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is a ROC curve?`
5. Press the key `Enter`
6. Wait 2.5 s
7. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
8. Press the menuitem **Share a link…**
9. Wait 0.5 s
10. Press `#ai-assistant-panel-conv-share-sheet [data-key=global]`
11. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-collapse-toggle >> nth=0`
12. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-preset >> nth=1`
13. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-generate-btn`
14. Wait 1.5 s
15. → what went to the share service does not contain `"name":"Plotting a ROC curve"`

</details>

<details><summary><code>share.link-leaves-files-out</code> (edge) A public link never holds an attached file, and the sheet says so</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Add a file to the question: `text`
5. Type into the textbox **Your question**: `What color is it?`
6. Press the key `Enter`
7. Wait 2.5 s
8. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
9. Press the menuitem **Share a link…**
10. Wait 0.5 s
11. Press `#ai-assistant-panel-conv-share-sheet [data-key=global]`
12. → “What was attached to a question, such as a file, is not in the link.” is visible
13. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-generate-btn`
14. Wait 1.5 s
15. → what went to the share service contains `What color is it?`
16. → what went to the share service does not contain `The whale in this file is blue.`
17. → what went to the share service does not contain `notes.txt`
18. Press `#ai-assistant-panel-conv-share-sheet [data-key=download]`
19. → “What was attached to a question, such as a file, is in this copy.” is visible

</details>

<details><summary><code>share.shown-setting-is-used</code> (edge) The setting that is shown is the one that is used</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is a ROC curve?`
5. Press the key `Enter`
6. Wait 2.5 s
7. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
8. Press the menuitem **Share a link…**
9. Wait 0.5 s
10. Press `#ai-assistant-panel-conv-share-sheet [data-key=global]`
11. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-collapse-toggle >> nth=0`
12. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-preset >> nth=1`
13. Press `#ai-assistant-panel-conv-share-sheet [data-key=local]`
14. Press `#ai-assistant-panel-conv-share-sheet [data-key=global]`
15. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-generate-btn`
16. Wait 1.5 s
17. → what went to the share service does not contain `"page_title":"Plotting`

</details>

<details><summary><code>share.revoke-after-reload</code> (edge) With the key kept, a published link can be deleted after a reload</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is a ROC curve?`
5. Press the key `Enter`
6. Wait 2.5 s
7. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
8. Press the menuitem **Share a link…**
9. Wait 0.5 s
10. Press `#ai-assistant-panel-conv-share-sheet [data-key=global]`
11. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-keep input`
12. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-generate-btn`
13. Wait 1.5 s
14. Reload the page
15. Press the button **Open AI Assistant** if it is shown
16. Wait 0.8 s
17. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
18. Press the menuitem **Share a link…**
19. Wait 0.5 s
20. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-result button:has-text('Delete link')`
21. Wait 1 s
22. → `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-result` says `Public link deleted`

</details>

<details><summary><code>share.says-when-link-is-old</code> (edge) A link that lacks the newest answer says so</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is a ROC curve?`
5. Press the key `Enter`
6. Wait 2.5 s
7. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
8. Press the menuitem **Share a link…**
9. Wait 0.5 s
10. Press `#ai-assistant-panel-conv-share-sheet [data-key=global]`
11. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-generate-btn`
12. Wait 1.5 s
13. Press the button **Close Save or share conversation**
14. Type into the textbox **Your question**: `And its area?`
15. Press the key `Enter`
16. Wait 2.5 s
17. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
18. Press the menuitem **Share a link…**
19. Wait 0.5 s
20. → `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-result` says `holds 1 of 2 questions`

</details>

<details><summary><code>share.empty-conversation</code> (edge) Nothing can be shared before the first question</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
5. Press the menuitem **Share a link…**
6. Wait 0.5 s
7. → `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-summary` says `No conversation yet`
8. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-generate-btn`
9. Wait 0.5 s
10. → `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-artifacts` does not say `JSON`

</details>

<details><summary><code>share.small-words-can-be-read</code> (edge) Every word of the sheet for sharing stands out from its ground</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
8. Press the menuitem **Share a link…**
9. Wait 0.6 s
10. → every text in `#ai-assistant-panel-conv-share-sheet` stands out from its ground (contrast 4.5, large text 3)
11. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-format-btn:has-text('Text')`
12. Wait 0.4 s
13. → every text in `#ai-assistant-panel-conv-share-sheet` stands out from its ground (contrast 4.5, large text 3)

</details>

<details><summary><code>share.small-words-can-be-read-in-dark</code> (edge) Every word of the sheet for sharing stands out from its ground, in dark mode</summary>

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
10. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
11. Press the menuitem **Share a link…**
12. Wait 0.6 s
13. → every text in `#ai-assistant-panel-conv-share-sheet` stands out from its ground (contrast 4.5, large text 3)
14. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-format-btn:has-text('Text')`
15. Wait 0.4 s
16. → every text in `#ai-assistant-panel-conv-share-sheet` stands out from its ground (contrast 4.5, large text 3)

</details>

<details><summary><code>share.lost-reply-is-one-link</code> (failure) After a lost reply the retry gives the same link</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is a ROC curve?`
5. Press the key `Enter`
6. Wait 2.5 s
7. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
8. Press the menuitem **Share a link…**
9. Wait 0.5 s
10. Press `#ai-assistant-panel-conv-share-sheet [data-key=global]`
11. Let the share service answer `lost`
12. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-generate-btn`
13. Wait 1.5 s
14. → `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-result` says `Not known whether`
15. Let every service answer normally again
16. Press the button **Try again**
17. Wait 1.5 s
18. → `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-result` says `Public link ready`
19. → there are 1 of `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-artifact`

</details>

<details><summary><code>share.warning-shows-where</code> (hostile) The warning about hidden characters shows the message</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is​ a ROC curve?`
5. Press the key `Enter`
6. Wait 1 s
7. Press the button **Send unchanged** if it is shown
8. Wait 2.5 s
9. Press `.ai-assistant-panel-header .ai-assistant-export-trigger`
10. Press the menuitem **Share a link…**
11. Wait 0.5 s
12. Press `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-warning`
13. → `#ai-assistant-panel-conv-share-sheet .ai-assistant-conv-share-findings` says `Question 1: U+200B`

</details>
