# What is tested: assistant-files

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/assistant-files.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>pages.every-question-has-the-page</code> (normal) The page goes with every question, not with the first one only</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

The service keeps nothing between two questions. A page that went once is unknown the second time, and the model guesses.

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. → `#ai-assistant-panel-pages .ai-assistant-panel-page-chip` says `Plotting a ROC curve`
5. Type into the textbox **Your question**: `sample:find figure`
6. Press the key `Enter`
7. Wait 1.5 s
8. → `.ai-assistant-panel-bubble--assistant >> nth=0` says `to draw into an existing figure`
9. Type into the textbox **Your question**: `sample:find class`
10. Press the key `Enter`
11. Wait 1.5 s
12. → `.ai-assistant-panel-bubble--assistant >> nth=1` says `draws one line per class`
13. → there are 1 of `#ai-assistant-panel-pages .ai-assistant-panel-page-chip`
14. → there are 1 of `.ai-assistant-panel-bubble--user .ai-assistant-panel-page-chip`

</details>

<details><summary><code>pages.pinned-goes-along</code> (normal) A pinned page goes with the questions on other pages too</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Add files or context**
5. Press the menuitem **Pin this page**
6. → `.ai-assistant-notification` says `Pinned.`
7. → there are 1 of `#ai-assistant-panel-pages .ai-assistant-panel-page-chip`
8. Open the page *home*
9. Press the button **Open AI Assistant** if it is shown
10. Wait 1 s
11. → there are 2 of `#ai-assistant-panel-pages .ai-assistant-panel-page-chip`
12. Type into the textbox **Your question**: `sample:find figure`
13. Press the key `Enter`
14. Wait 1.5 s
15. → `.ai-assistant-panel-bubble--assistant >> nth=0` says `to draw into an existing figure`
16. Press the button **Unpin this page: Plotting a ROC curve**
17. → there are 1 of `#ai-assistant-panel-pages .ai-assistant-panel-page-chip`
18. Type into the textbox **Your question**: `sample:find figure`
19. Press the key `Enter`
20. Wait 1.5 s
21. → `.ai-assistant-panel-bubble--assistant >> nth=1` says `The page does not say.`

</details>

<details><summary><code>pages.menu</code> (normal) The + menu says what it does with the page, and does it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Add files or context**
5. Press the menuitem **Leave this page out**
6. → `#ai-assistant-panel-pages .ai-assistant-panel-page-chip` is not visible
7. Press the button **Add files or context**
8. → the menuitem **Add this page** is visible
9. → the menuitem **Pin this page** is visible
10. → the menuitem **Add files or photos…** is visible
11. Press the key `Escape`
12. → the menuitem **Add files or photos…** is not visible

</details>

<details><summary><code>pages.show-what-goes</code> (normal) The name of the page opens the text that goes along</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Preview Plotting a ROC curve**
5. → `.ai-assistant-panel-attachment-preview` says `This text of the page goes with your questions.`
6. → `.ai-assistant-panel-attachment-preview` says `draws one line per class`
7. Press the key `Escape`
8. → `.ai-assistant-panel-attachment-preview` is not visible
9. Press the button **Preview Plotting a ROC curve**
10. Press the button **Close attachment preview**
11. → `.ai-assistant-panel-attachment-preview` is not visible

</details>

<details><summary><code>pages.published-address-does-not-ask</code> (normal) An address that the site publishes stops no question, one of the reader does</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

A warning before every question on a contact page protects nobody and teaches readers to press it away.

1. Open the page *contact*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `Is maintainers@example.org right?`
5. Press the key `Enter`
6. Wait 1.5 s
7. → `.ai-assistant-privacy-preflight-dialog` is not visible
8. → `.ai-assistant-panel-bubble--assistant` says `of the test model.`
9. → what went to the chat service contains `security@example.org`
10. Type into the textbox **Your question**: `Can you write to maria@home.example?`
11. Press the key `Enter`
12. Wait 1.5 s
13. → `.ai-assistant-privacy-preflight-dialog` says `Email address`
14. → 1 request(s) went to the chat service since the page was opened
15. Press the button **Redact & continue**
16. Wait 1.5 s
17. → `.ai-assistant-panel-bubble--assistant >> nth=1` says `of the test model.`
18. → what went to the chat service does not contain `maria@home.example`

</details>

<details><summary><code>pages.text-file-goes</code> (normal) A text file goes with the question</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Add a file to the question: `text`
5. Type into the textbox **Your question**: `What colour is the whale?`
6. Press the key `Enter`
7. Wait 1.5 s
8. → `.ai-assistant-panel-bubble--assistant` says `of the test model.`
9. → what went to the chat service contains `The whale in this file is blue.`

</details>

<details><summary><code>pages.menu-has-only-what-works</code> (normal) The + menu offers only what works, and Escape goes back one step at a time</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

One entry only answered that it is off, and a phone was told to press Alt and U (until 23 December 2026).

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Add files or context**
5. → the menuitem **Add folder…** is visible
6. → `#ai-assistant-panel-attach-menu` does not say `Page attachment hook`
7. Press the menuitem **Skills…**
8. → the menuitem **Open Skill Generator…** is visible
9. Press the key `ArrowDown`
10. Press the key `Escape`
11. Press the key `Escape`
12. → `#ai-assistant-panel-attach-menu` is not visible
13. → the textbox **Your question** is visible

</details>

<details><summary><code>files.archive-is-read</code> (normal) A ZIP that can be read is good news</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Add a file to the question: `archive`
5. Press the button **Details files.zip**
6. Press the button **Inspect contents**
7. → `.ai-assistant-notification:not(.error)` says `ZIP inventory ready.`

</details>

<details><summary><code>files.results-are-no-cards</code> (normal) A table with results goes as it is, without a question</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

Every tenth number with many digits was taken for a payment card, and Redact broke the table.

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Add a file to the question: `results`
5. Type into the textbox **Your question**: `What is the mean?`
6. Press the key `Enter`
7. Wait 1.5 s
8. → `.ai-assistant-privacy-preflight-dialog` is not visible
9. → `.ai-assistant-panel-bubble--assistant` says `of the test model.`
10. → what went to the chat service contains `0,0.8414709848078965`
11. → what went to the chat service does not contain `redacted`

</details>

<details><summary><code>pages.left-out</code> (edge) A page that was left out is not sent, also after a reload, until it is added again</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Leave this page out: Plotting a ROC curve**
5. → `#ai-assistant-panel-pages .ai-assistant-panel-page-chip` is not visible
6. → the keyboard is in the textbox **Your question**
7. Type into the textbox **Your question**: `sample:find figure`
8. Press the key `Enter`
9. Wait 1.5 s
10. → `.ai-assistant-panel-bubble--assistant >> nth=0` says `The page does not say.`
11. → what went to the chat service does not contain `draws one line per class`
12. Reload the page
13. Press the button **Open AI Assistant** if it is shown
14. Wait 1 s
15. → `#ai-assistant-panel-pages .ai-assistant-panel-page-chip` is not visible
16. Press the button **Add files or context**
17. Press the menuitem **Add this page**
18. → `#ai-assistant-panel-pages .ai-assistant-panel-page-chip` is visible
19. Type into the textbox **Your question**: `sample:find figure`
20. Press the key `Enter`
21. Wait 1.5 s
22. → `.ai-assistant-panel-bubble--assistant >> nth=1` says `to draw into an existing figure`

</details>

<details><summary><code>pages.new-chat-brings-it-back</code> (edge) A new chat starts with the page that the reader is on</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Leave this page out: Plotting a ROC curve**
5. → `#ai-assistant-panel-pages .ai-assistant-panel-page-chip` is not visible
6. Press the button **Start a new chat**
7. Wait 0.8 s
8. → `#ai-assistant-panel-pages .ai-assistant-panel-page-chip` is visible

</details>

<details><summary><code>pages.asked-once</code> (edge) What the reader decides about an address that only this browser shows holds for the next questions</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

A draft of AI Learn is on the page, but the site did not publish it. Asked every time, readers learn to press the question away.

1. Open the page *own words*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `Who answers?`
5. Press the key `Enter`
6. Wait 1.5 s
7. → `.ai-assistant-privacy-preflight-dialog` says `Email address`
8. Press the button **Redact & continue**
9. Wait 1.5 s
10. → `.ai-assistant-panel-bubble--assistant` says `of the test model.`
11. Type into the textbox **Your question**: `sample:find office`
12. Press the key `Enter`
13. Wait 1.5 s
14. → `.ai-assistant-privacy-preflight-dialog` is not visible
15. → `.ai-assistant-panel-bubble--assistant >> nth=1` says `The office answers on weekdays.`
16. → what went to the chat service does not contain `maria@home.example`
17. Press the button **Start a new chat**
18. Wait 0.8 s
19. Type into the textbox **Your question**: `Who answers?`
20. Press the key `Enter`
21. Wait 1.5 s
22. → `.ai-assistant-privacy-preflight-dialog` says `Email address`

</details>

<details><summary><code>pages.menu-on-a-phone</code> (edge) The + menu on a phone names no keys</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Press the button **Add files or context**
5. → the menuitem **Add files or photos…** is visible
6. → `.ai-assistant-panel-attach-menu-shortcut` is not visible

</details>

<details><summary><code>pages.menu-page-events</code> (edge) The entry for scripts of the page is there when the reader allows it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Put `{"enabled":true,"version":"2.0.0","changedAt":1}` into the browser storage entry `ai-assistant-page-integration-consent` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. Press the button **Open AI Assistant**
5. Wait 0.8 s
6. Press the button **Add files or context**
7. → the menuitem **Page attachment hook…** is visible

</details>

<details><summary><code>files.settings-are-asked-about</code> (edge) The password in a file with settings is found, and Redact leaves nothing of it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Add a file to the question: `settings`
5. Type into the textbox **Your question**: `Why does it not connect?`
6. Press the key `Enter`
7. Wait 1 s
8. → `.ai-assistant-privacy-preflight-dialog` says `Credential-like assignment`
9. → 0 request(s) went to the chat service since the page was opened
10. Press the button **Redact & continue**
11. Wait 1.5 s
12. → 1 request(s) went to the chat service since the page was opened
13. → what went to the chat service contains `DB_PASSWORD=[redacted:credential_assignment]`
14. → what went to the chat service does not contain `geheim`

</details>

<details><summary><code>files.more-than-fit</code> (edge) Files that do not fit any more are told as a problem</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Add a file to the question: `260 files`
5. → `.ai-assistant-notification.error` says `Only the first 256 selected file(s) were added.`

</details>

<details><summary><code>pages.picture-the-model-cannot-read</code> (failure) A picture that the model cannot read: the reader learns why, and can ask without it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

It said only “Please retry”, and to try again never helps here (until 23 December 2026).

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Add a file to the question: `picture`
5. Type into the textbox **Your question**: `What is in the picture?`
6. Press the key `Enter`
7. Wait 1.5 s
8. → `#ai-assistant-panel-body` says `This model cannot be given files yet.`
9. → `#ai-assistant-panel-body` says `Nothing was sent.`
10. → 0 request(s) went to the chat service since the page was opened
11. Press the button **Edit this question**
12. → the textbox **Changed question** holds `What is in the picture?`
13. → `.ai-assistant-panel-question-edit` says `Its files do not go again.`
14. Press the key `Enter`
15. Wait 1.5 s
16. → `.ai-assistant-panel-bubble--assistant >> nth=-1` says `of the test model.`
17. → 1 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>files.archive-is-broken</code> (failure) A ZIP that cannot be opened is told in words, and is in the question once</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Add a file to the question: `broken archive`
5. Press the button **Details broken.zip**
6. Press the button **Inspect contents**
7. → `.ai-assistant-notification.error` says `This ZIP cannot be opened here. It stays in your question as it is.`
8. → `.ai-assistant-notification.error` does not say `ZIP_`
9. → there are 1 of the button **Details broken.zip**

</details>

<details><summary><code>pages.warned-once</code> (hostile) What is wrong with a page is told once, not with every question</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *hostile*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is this page?`
5. Press the key `Enter`
6. Wait 1.5 s
7. → there are 3 of `.ai-assistant-panel-redaction-notice[data-page]`
8. → `.ai-assistant-panel-redaction-notice` says `2 credentials removed from this page`
9. Type into the textbox **Your question**: `And what else?`
10. Press the key `Enter`
11. Wait 1.5 s
12. → `.ai-assistant-panel-bubble--assistant >> nth=1` says `of the test model.`
13. → there are 3 of `.ai-assistant-panel-redaction-notice[data-page]`
14. → what went to the chat service does not contain `sk-proj-`

</details>
