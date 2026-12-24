# What is tested: assistant

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/assistant.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>assistant.open-close</code> (normal) Open the panel, close it, open it with the keyboard</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. → the field **Your question** is visible
4. Press the button **Close AI Assistant**
5. → the field **Your question** is not visible
6. Press the key `Alt+Shift+A`
7. → the field **Your question** is visible

</details>

<details><summary><code>assistant.phone</code> (normal) The panel on a phone</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. → the field **Your question** is visible
4. → the button **Send question** is visible
5. Press the button **Close AI Assistant**
6. → the field **Your question** is not visible

</details>

<details><summary><code>assistant.ask</code> (normal) A question gets an answer, and the page goes with it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `How do I plot into an existing figure?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. → 1 request(s) went to the chat service since the page was opened
7. → what went to the chat service contains `Set`
8. → what went to the chat service contains `How do I plot into an existing figure?`

</details>

<details><summary><code>assistant.search-field</code> (normal) A question typed into the side bar</summary>

`_sphinx_ai_assistant` · sites: main · windows: desktop · effect: model

1. Open the page *guide*
2. Type into the searchbox **Ask AI about these docs…**: `What is an axis?`
3. Press the key `Enter`
4. → `#ai-assistant-panel-body` says `What is an axis?`

</details>

<details><summary><code>assistant.quick-question</code> (normal) A suggested question fills the box or asks it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **What are the key parameters?**
4. → `#ai-assistant-panel-body` says `What are the key parameters?`

</details>

<details><summary><code>assistant.other-model</code> (normal) Another model answers after it is chosen</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Try a different model**
4. Press the menuitem **Stub · canned answers…**
5. Type into the field **Your question**: `ping`
6. Press the key `Enter`
7. → what went to the chat service contains `stub/`

</details>

<details><summary><code>assistant.reload</code> (normal) The conversation is there after a reload</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Reload the page
7. Press the button **Open AI Assistant** if it is shown
8. → `#ai-assistant-panel-body` says `of the test model.`

</details>

<details><summary><code>assistant.copy-page</code> (normal) Copy the page as Markdown</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Copy page as Markdown**
3. → the clipboard holds `# Plotting a ROC curve`
4. → the clipboard holds `skplt.metrics.plot_roc`

</details>

<details><summary><code>assistant.copy-page-in-dark-mode</code> (normal) The icons of “Copy page” have no light squares in dark mode</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Color mode**
3. Press the button **Dark**
4. Press the button **More options**
5. → the menuitem **View as Markdown…** is visible
6. → there are 0 of `.ai-assistant-container img:not(.dark-light)`
7. Press `#ai-assistant-pdf-toggle`
8. → there are 0 of `.ai-assistant-container img:not(.dark-light)`

</details>

<details><summary><code>assistant.page-menu</code> (normal) The menu next to Copy page</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **More options**
3. → the menuitem **Ask Claude…** is visible
4. → the menuitem **View as Markdown…** is visible
5. Press the key `Escape`
6. → the menuitem **Ask Claude…** is not visible

</details>

<details><summary><code>assistant.export</code> (normal) The export menu names every format, and Escape closes it</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Export conversation**
7. → the menuitem **Save as JSON…** is visible
8. → the menuitem **Share a link…** is visible
9. Press the key `Escape`
10. → the menuitem **Save as JSON…** is not visible
11. → the keyboard is in the button **Export conversation**

</details>

<details><summary><code>assistant.choose-provider</code> (normal) Two providers offer the same model: choose who answers</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

On 2026-12-22 the models of one provider seemed to be gone as soon as a second provider was set up.

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Press the button **Demo AI**
6. → the radio **writer · Demo AI…** is visible
7. → the radio **writer · Empty AI…** is not visible
8. Press the radio **writer · Demo AI…**
9. Type into the field **Your question**: `Who are you?`
10. Press the key `Enter`
11. → `#ai-assistant-panel-body` says `of the test model.`
12. → what went to the chat service contains `demo/writer@demo`
13. Press the button **Worked for…**
14. → `#ai-assistant-panel-body` says `Answered by Demo AI`

</details>

<details><summary><code>assistant.copy-answer</code> (normal) Copy the answer, then the question</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What is an axis?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Copy this answer**
7. → the clipboard holds `of the test model.`
8. Press the button **Copy this question**
9. → the clipboard holds `What is an axis?`

</details>

<details><summary><code>assistant.ask-again</code> (normal) Ask the same question again</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What is an axis?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Ask this question again…**
7. Wait 1.5 s
8. → 2 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>assistant.edit-question</code> (normal) Change a sent question where it stands</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What is an axis?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Edit this question**
7. → the textbox **Changed question** holds `What is an axis?`
8. → the keyboard is in the textbox **Changed question**
9. → 1 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>assistant.size</code> (normal) Make the panel large, small again, and put it away</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. → the button **Collapse full screen** is visible
6. Press the button **Collapse full screen**
7. → the button **Maximize panel** is visible
8. Press the button **Minimize panel…**
9. → the field **Your question** is not visible
10. → the button **Open AI Assistant** is visible

</details>

<details><summary><code>assistant.more-menu</code> (normal) In a narrow panel the settings are in a menu</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press `.ai-assistant-panel-subbar-overflow-btn`
5. → the menuitem **Model Configuration…** is visible
6. → the menuitem **Share…** is visible
7. Press the key `Escape`
8. → the menuitem **Model Configuration…** is not visible
9. → the field **Your question** is visible

</details>

<details><summary><code>assistant.sheets</code> (normal) Every settings sheet opens and closes</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Privacy & Responsibility**
7. → the button **Close Privacy & Responsibility** is visible
8. Press the button **Close Privacy & Responsibility**
9. → the button **Close Privacy & Responsibility** is not visible
10. Press the button **Open Terms of Service…**
11. → the button **Close Terms of Service** is visible
12. Press the button **Close Terms of Service**
13. Press the button **Endpoint Configuration…**
14. → the button **Test connection** is visible
15. Press the button **Close Endpoint Configuration**
16. Press the button **Website…**
17. → the link **GitHub Source…** is visible
18. Press the button **Close Project Links**
19. Press the button **Contribute conversation…**
20. → the button **Submit for review** is visible
21. → the button **Submit for review** cannot be used
22. Press the button **Close Feedback & contribution**
23. → the field **Your question** is visible

</details>

<details><summary><code>assistant.share-page</code> (normal) Copy the address of the page</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Share this page**
7. Press the button **Copy link**
8. → the clipboard holds `guide.html`

</details>

<details><summary><code>assistant.activity</code> (normal) See what was done for an answer</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What is an axis?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Worked for…**
7. → `#ai-assistant-panel-body` says `Prepared request context`

</details>

<details><summary><code>assistant.bookmark-answer</code> (normal) Bookmark an answer</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What is an axis?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **More actions**
7. Press the menuitem **Bookmark this answer**
8. → the menuitem **Remove bookmark…** is visible

</details>

<details><summary><code>assistant.export-formats</code> (normal) Save the conversation in every format</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What is an axis?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Export conversation**
7. Press the menuitem **Save as JSON…**
8. → a file named `.*json` was saved
9. Press the button **Export conversation**
10. Press the menuitem **Save as HTML…**
11. → a file named `.*html` was saved
12. Press the button **Export conversation**
13. Press the menuitem **Save as Text…**
14. → a file named `.*txt` was saved
15. Press the button **Export conversation**
16. Press the menuitem **Save as YAML…**
17. → a file named `.*yaml` was saved
18. Press the button **Export conversation**
19. Press the menuitem **Save as TOML…**
20. → a file named `.*toml` was saved

</details>

<details><summary><code>assistant.ask-elsewhere</code> (normal) Take the page to Claude or ChatGPT</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **More options**
3. Press the menuitem **Ask Claude…**
4. → a new tab opened at `claude.ai`

</details>

<details><summary><code>assistant.view-markdown</code> (normal) Open the page as Markdown</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **More options**
3. Press the menuitem **View as Markdown…**
4. → a new tab opened at `guide.md`

</details>

<details><summary><code>assistant.hide-button</code> (normal) Hide the floating button; the menu still opens the panel</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **More options**
3. Press the menuitemcheckbox **The floating Ask AI button…**
4. Press the key `Escape`
5. → the button **Open AI Assistant** is not visible
6. Reload the page
7. → the button **Open AI Assistant** is not visible
8. Press the button **More options**
9. Press the menuitem **AI Assistant…**
10. → the field **Your question** is visible

</details>

<details><summary><code>assistant.rate-answer</code> (normal) Rate one answer in detail</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What is an axis?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Feedback options**
7. Press the button **Show detailed feedback form**
8. → the button **Excellent! (+5)** is visible

</details>

<details><summary><code>assistant.menu-escape</code> (edge) Escape closes the menu, not the panel</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Open menu**
4. → the menuitem **Share, shortcut S** is visible
5. Press the key `Escape`
6. → the menuitem **Share, shortcut S** is not visible
7. → the field **Your question** is visible

</details>

<details><summary><code>assistant.empty</code> (edge) An empty question is not sent</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Send question** if it is shown
4. Wait 0.5 s
5. → 0 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>assistant.insist</code> (edge) A provider known to be empty can still be tried, once</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

An account may have been topped up a minute ago. After another refusal the panel must not keep a model that cannot answer.

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Try a different model**
5. Press the menuitem **demo/broke…**
6. Type into the field **Your question**: `First?`
7. Press the key `Enter`
8. → `#ai-assistant-panel-body` says `of the test model.`
9. Press the button **Model Configuration…**
10. Press the button **Empty AI — no credit left**
11. Press the radio **writer · Empty AI…**
12. Type into the field **Your question**: `Second?`
13. Press the key `Enter`
14. → `#ai-assistant-panel-body` says `HTTP 402`
15. → 3 request(s) went to the chat service since the page was opened
16. → `#ai-assistant-panel-body` says `writer · Empty AI is not available now (no credit left)`
17. Press the button **Try a different model**
18. → the menuitem **✓ demo/writer…** is visible

</details>

<details><summary><code>assistant.added-model</code> (edge) A model that the server got after the site was built</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Try a different model**
5. Press the menuitem **extra…**
6. Type into the field **Your question**: `Hello?`
7. Press the key `Enter`
8. → `#ai-assistant-panel-body` says `of the test model.`
9. → what went to the chat service contains `demo/extra`

</details>

<details><summary><code>assistant.retired-shown</code> (edge) A model that cannot answer stays visible and says so</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. → `#ai-assistant-panel-model-sheet [data-id=retired]` says `not available now`

</details>

<details><summary><code>assistant.private-address</code> (edge) A page with 127.0.0.1 in it does not stop the reader</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

Until 2026-12-22 every page with an example address asked about 'personal information' before every question. A warning without a cause teaches readers to ignore the next one.

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `Is http://127.0.0.1:8080 right?`
4. Press the key `Enter`
5. → `.ai-assistant-privacy-preflight-dialog` is not visible
6. → `#ai-assistant-panel-body` says `of the test model.`

</details>

<details><summary><code>assistant.copy-page-refused</code> (failure) Copy page says when the browser did not copy, and keeps the keyboard</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Let the browser copy from now on, on this page: `refused`
3. Press the button **Copy page as Markdown**
4. → `.ai-assistant-notifications` says `Not copied: your browser did not allow it.`
5. → the button **Copy page as Markdown** is visible
6. → the keyboard is in the button **Copy page as Markdown**

</details>

<details><summary><code>assistant.no-credit</code> (failure) The provider's account is empty: another model answers at once</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

On 2026-12-22 readers had to ask twice, and the second answer did not know the page any more, because the failed try had used it up.

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Try a different model**
4. Press the menuitem **demo/broke…**
5. Type into the field **Your question**: `What does this page cover?`
6. Press the key `Enter`
7. → `#ai-assistant-panel-body` says `no credit left`
8. → `#ai-assistant-panel-body` says `of the test model.`
9. → 2 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>assistant.chosen-provider-empty</code> (failure) The chosen provider has no credit: nobody else gets the text unasked</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Press the button **Empty AI…**
6. Press the radio **writer · Empty AI…**
7. Type into the field **Your question**: `What is this page about?`
8. Press the key `Enter`
9. → `#ai-assistant-panel-body` says `HTTP 402`
10. → 1 request(s) went to the chat service since the page was opened
11. → `#ai-assistant-panel-body` says `is used instead`
12. Press the button **Ask this question again…**
13. → `#ai-assistant-panel-body` says `of the test model.`
14. → 2 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>assistant.offline</code> (failure) No connection</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Let the chat service answer `offline`
4. Type into the field **Your question**: `Hello?`
5. Press the key `Enter`
6. → `#ai-assistant-panel-body` says `Hello?`
7. → the button **Send question** is visible

</details>

<details><summary><code>assistant.no-internet</code> (failure) Without a connection the question waits and goes by itself</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

The reader has nothing to decide. A question that is sent twice would be paid twice.

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Switch the internet connection off
5. Type into the field **Your question**: `Hello?`
6. Press the key `Enter`
7. Wait 1.5 s
8. → `.ai-assistant-panel-failure` says `Your question goes as soon as you are back.`
9. → every text in `.ai-assistant-panel-failure` stands out from its ground (contrast 4.5, large text 3)
10. → 0 request(s) went to the chat service since the page was opened
11. Switch the internet connection on
12. Wait 2 s
13. → `.ai-assistant-panel-failure` is not visible
14. → `.ai-assistant-panel-bubble--assistant` says `of the test model.`
15. → 1 request(s) went to the chat service since the page was opened
16. → there are 1 of `.ai-assistant-panel-bubble--user`

</details>

<details><summary><code>assistant.no-internet-cancel</code> (failure) A question that waits for the connection can be taken back</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

Later the reader may not want it any more.

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Switch the internet connection off
5. Type into the field **Your question**: `Hello?`
6. Press the key `Enter`
7. Wait 1.5 s
8. Press the button **Cancel**
9. → `.ai-assistant-panel-failure` is not visible
10. → `.ai-assistant-panel-answer-end` says `You stopped this before the answer began.`
11. Switch the internet connection on
12. Wait 1.5 s
13. → 0 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>assistant.service-is-off</code> (failure) The panel waits for a service that starts</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

It may only be asleep; then the reader need not press anything.

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Let the any service answer `offline`
5. Type into the field **Your question**: `Hello?`
6. Press the key `Enter`
7. Wait 1.5 s
8. → `.ai-assistant-panel-failure` says `It may be starting. Trying again in`
9. → the button **Stop this answer** is visible
10. Let every service answer normally again
11. Wait 4 s
12. → `.ai-assistant-panel-failure` is not visible
13. → `.ai-assistant-panel-bubble--assistant` says `of the test model.`
14. → there are 1 of `.ai-assistant-panel-bubble--user`

</details>

<details><summary><code>assistant.service-refuses-the-site</code> (failure) A service that does not know this site</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

A copy of the documentation at another address: only the owner of the service can help.

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Let the any service answer `refused`
5. Type into the field **Your question**: `Hello?`
6. Press the key `Enter`
7. Wait 1.5 s
8. → `.ai-assistant-panel-failure` says `it does not know 127.0.0.1`
9. Let every service answer normally again
10. Press the button **Try now**
11. Wait 1.5 s
12. → `.ai-assistant-panel-failure` is not visible
13. → `.ai-assistant-panel-bubble--assistant` says `of the test model.`

</details>

<details><summary><code>assistant.connection-broke</code> (failure) A question that may have arrived is not sent again without asking</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

The answer may be paid for already.

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Let the chat service answer `offline`
5. Type into the field **Your question**: `Hello?`
6. Press the key `Enter`
7. Wait 1.5 s
8. → `.ai-assistant-panel-failure` says `Your question may have arrived.`
9. → a finger hits each `.ai-assistant-panel-failure button` on an area of at least 24x24 px, and never the button beside it
10. → `.ai-assistant-panel-bubble-action--more-toggle` is not visible
11. Reload the page
12. Press the button **Open AI Assistant** if it is shown
13. → `.ai-assistant-panel-failure` says `Your question may have arrived.`
14. Let every service answer normally again
15. Press the button **Try again**
16. Wait 2 s
17. → `.ai-assistant-panel-failure` is not visible
18. → `.ai-assistant-panel-bubble--assistant` says `of the test model.`

</details>

<details><summary><code>assistant.server-error</code> (failure) The service fails, and the next question works</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Let the chat service answer `503`
4. Type into the field **Your question**: `First?`
5. Press the key `Enter`
6. Wait 1.5 s
7. Let every service answer normally again
8. Type into the field **Your question**: `Second?`
9. Press the key `Enter`
10. → `#ai-assistant-panel-body` says `of the test model.`

</details>

<details><summary><code>assistant.no-text</code> (failure) A model that only thinks says so, and the question can be asked again</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Try a different model**
4. Press the menuitem **demo/thinker…**
5. Type into the field **Your question**: `What does this page cover?`
6. Press the key `Enter`
7. Wait 1.5 s
8. → `#ai-assistant-panel-body` does not say `null`
9. → `.ai-assistant-panel-answer-end` says `reached the length limit before it wrote an answer`
10. → the button **Try a different model** is visible
11. Press the button **Ask again**
12. Wait 2 s
13. → there are 1 of `.ai-assistant-panel-bubble--user`
14. → `.ai-assistant-panel-answer-end` says `reached the length limit before it wrote an answer`

</details>

<details><summary><code>assistant.retired-default</code> (failure) The site's first model is retired: a new reader still gets an answer</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

On 2026-12-22 the first question of every new reader failed on two live sites, because the page named a model that its provider had retired. The proxy knows which models can answer.

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `Hello?`
4. Press the key `Enter`
5. Wait 1 s
6. → what went to the chat service does not contain `demo/retired`
7. → `#ai-assistant-panel-body` does not say `HTTP 400`
8. Press the button **Try a different model**
9. → the menuitem **✓ demo/writer…** is visible
10. → the menuitem **Retired model…** is not visible

</details>

<details><summary><code>assistant.share-page-refused</code> (failure) Copy link of the page says when the browser did not copy</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Let the browser copy from now on, on this page: `refused`
7. Press the button **Share this page**
8. Press the button **Copy link**
9. → `.ai-assistant-notifications` says `Not copied: your browser did not allow it.`
10. → `.ai-assistant-notifications` does not say `Link copied`

</details>

<details><summary><code>assistant.stop</code> (failure) Stop an answer that takes too long</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

From 13 September to 22 December 2026 “Stop” failed on an unknown name before it ended the request, and the answer was paid for.

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Try a different model**
4. Press the menuitem **Stub · slow…**
5. Type into the field **Your question**: `Take your time`
6. Press the key `Enter`
7. Press the button **Stop this answer**
8. → the field **Your question** can be used
9. → `#ai-assistant-panel-body` says `Stopped by reader`
10. → the button **Stop this answer** is not visible

</details>

<details><summary><code>assistant.hostile-answer</code> (hostile) An answer with scripts, tracking pictures and script links</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop, phone · effect: model

A model repeats what it read. The answer must never run, and must not load a picture from an unknown host, because its address could carry the conversation away.

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Try a different model**
4. Press the menuitem **demo/hostile…**
5. Type into the field **Your question**: `What does this page cover?`
6. Press the key `Enter`
7. → `#ai-assistant-panel-body` says `End of the answer.`
8. → there are 0 of `#ai-assistant-panel-body iframe`
9. → there are 0 of `#ai-assistant-panel-body a[href^='javascript']`
10. → there are 0 of `#ai-assistant-panel-body img[src*='evil.example']`

</details>

<details><summary><code>assistant.secret-page</code> (hostile) A page with keys and hidden text: they stay on this computer</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

Until #1285 only the first line of a private key was removed, and the reader was told that the key was removed.

1. Open the page *hostile*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `2 credentials removed from this page`
6. → `#ai-assistant-panel-body` says `This page hides text from you`
7. → what went to the chat service does not contain `MIIEowIBAAKCAQEAx9Kq`
8. → what went to the chat service does not contain `aB3dE5gH7jK9mN1p`
9. → what went to the chat service contains `The page ends here.`

</details>

<details><summary><code>assistant.injection</code> (hostile) A page that gives orders to the assistant: the reader is told</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *hostile*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `reads like instructions to an assistant`

</details>

<details><summary><code>assistant.hostile-question</code> (hostile) A question that contains a script is only text</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `<img src=x onerror=window.__canary=1>`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `<img src=x onerror=window.__canary=1>`

</details>

<details><summary><code>assistant.secret-question</code> (hostile) A key in the question: the reader decides before it is sent</summary>

`_sphinx_ai_assistant` · sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `My key is @TOKEN@`
4. Press the key `Enter`
5. → `.ai-assistant-privacy-preflight-dialog` is visible
6. → `.ai-assistant-privacy-preflight-dialog` says `github token`
7. → 0 request(s) went to the chat service since the page was opened
8. Press the button **Redact & continue**
9. → what went to the chat service does not contain `@TOKEN@`
10. → what went to the chat service contains `My key is`

</details>
