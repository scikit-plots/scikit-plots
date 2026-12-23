# What is tested: learn

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/learn.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>learn.explore</code> (normal) Find a topic in the catalogue</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *topics*
2. Type into the searchbox **Search**: `gaussian`
3. Press the key `Enter`
4. → `section#topics` says `Showing 1 of 1 matching topic`
5. → `section#topics` says `Gaussian Processes`
6. → `section#topics` does not say `Bayesian linear regression`

</details>

<details><summary><code>learn.studio-status</code> (normal) A studio says who writes and where a draft goes</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *new topic*
2. → `[data-studio-status-line]` says `Drafts are written by demo/writer.`
3. → `[data-studio-status-line]` says `sphinx-ai-learn-template`

</details>

<details><summary><code>learn.status-of-one-provider</code> (normal) A model chosen from one provider is named with it, not called unknown</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic*
2. → `[data-studio-status-line]` says `Drafts are written by`
3. Press the button **Try a different model**
4. Press the menuitem **writer · Empty AI…**
5. → `[data-studio-status-line]` says `from Empty AI`
6. → `[data-studio-status-line]` does not say `does not list`

</details>

<details><summary><code>learn.generate-topic</code> (normal) Write a topic draft, copy it, download it, delete it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. → 1 request(s) went to the chat service since the page was opened
6. Press the button **Copy draft JSON**
7. → the clipboard holds `Gradient descent, draft`
8. Press the button **Download handoff**
9. → a file named `.*json` was saved
10. Press the button **Delete draft…**
11. → `[data-record-result]` is not visible

</details>

<details><summary><code>learn.generate-open-problem</code> (normal) Write an open problem draft, copy it, download it, delete it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new open problem*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. → 1 request(s) went to the chat service since the page was opened
6. Press the button **Copy draft JSON**
7. → the clipboard holds `Gradient descent, draft`
8. Press the button **Download handoff**
9. → a file named `.*json` was saved
10. Press the button **Delete draft…**
11. → `[data-record-result]` is not visible

</details>

<details><summary><code>learn.generate-skill</code> (normal) Write a skill draft, copy it, download it, delete it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new skill*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. → 1 request(s) went to the chat service since the page was opened
6. Press the button **Copy draft JSON**
7. → the clipboard holds `Gradient descent, draft`
8. Press the button **Download handoff**
9. → a file named `.*json` was saved
10. Press the button **Delete draft…**
11. → `[data-record-result]` is not visible

</details>

<details><summary><code>learn.generate-topic-prompt</code> (normal) Write a topic prompt draft, copy it, download it, delete it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic prompt*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. → 1 request(s) went to the chat service since the page was opened
6. Press the button **Copy draft JSON**
7. → the clipboard holds `Gradient descent, draft`
8. Press the button **Download handoff**
9. → a file named `.*json` was saved
10. Press the button **Delete draft…**
11. → `[data-record-result]` is not visible

</details>

<details><summary><code>learn.generate-source</code> (normal) A source needs an address and a note</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new source*
2. Type into the field **Original source URL…**: `https://example.org/paper`
3. Press the tab **Prompt…**
4. Type into `[data-generation-context-prompt]`: `The abstract of the paper.`
5. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
6. Press the button **Generate Now**
7. → `[data-record-result]` says `Gradient descent, draft`

</details>

<details><summary><code>learn.library-open</code> (normal) Open an older draft from the list, then delete the newer one</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. Type into the field **Creation brief…**: `Explain something else`
6. Press the button **Generate Now**
7. → `[data-generation-library-status]` says `2 topic drafts`
8. Press `[data-generation-library-id]:last-child button:has-text('Open')`
9. → `[data-record-result]` says `Gradient descent, draft`
10. Press `[data-generation-library-id]:first-child summary`
11. Press `[data-generation-library-id]:first-child .learn-generation-library-menu .learn-destructive`
12. → `[data-generation-library-status]` says `1 topic draft shown`
13. → `[data-record-result]` is visible
14. Reload the page
15. → `[data-generation-library-status]` says `1 topic draft shown`

</details>

<details><summary><code>learn.draft-after-reload</code> (normal) A draft survives a reload</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. Reload the page
6. → `[data-record-result]` says `Gradient descent, draft`

</details>

<details><summary><code>learn.whiteboard</code> (normal) Draw a whiteboard from a topic</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new whiteboard*
2. Press the radio **Bayesian Regression…**
3. Press the button **Generate Now**
4. → `[data-generation-status-message]` says `Whiteboard is ready for review.`
5. → `[data-whiteboard-result]` is visible
6. Press the link **Download PNG**
7. → a file named `.*png` was saved

</details>

<details><summary><code>learn.audio</code> (normal) Speak a topic</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new audio*
2. Press the radio **Bayesian Regression…**
3. Press the button **Generate Now**
4. Wait 3 s
5. → `audio` is visible

</details>

<details><summary><code>learn.document</code> (normal) Write a document from a topic</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new document*
2. Press the radio **Bayesian Regression…**
3. Press the button **Generate Now**
4. Wait 3 s
5. → the button **Copy…** is visible
6. → the button **Download…** is visible

</details>

<details><summary><code>learn.bookmark</code> (normal) Bookmark a topic and find it again</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *a topic*
2. Press the button **Bookmark**
3. Open the page *bookmarks*
4. → the link **Bayesian Regression…** is visible

</details>

<details><summary><code>learn.section-feedback</code> (normal) Rate a section</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: publish

1. Open the page *a topic*
2. Press the button **Helpful (+1)**
3. Wait 1.5 s
4. → 1 request(s) went to the publication service since the page was opened

</details>

<details><summary><code>learn.save-form</code> (normal) Save an unfinished form and find it again</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press `[data-generation-save-draft]`
4. → `[data-generation-status-message]` says `Draft saved in this browser only.`
5. Reload the page
6. → the field **Creation brief…** holds `Explain gradient descent`

</details>

<details><summary><code>learn.copy-request</code> (normal) Copy the request instead of sending it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press `[data-generation-copy-request]`
4. → the clipboard holds `Explain gradient descent to a beginner`
5. → 0 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.lenses</code> (normal) A chosen audience and role reach the model</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press `[data-record-audience=young-learner]`
4. Press `[data-record-role=skeptic]`
5. Press the button **Generate Now**
6. → `[data-record-result]` says `Gradient descent, draft`
7. → what went to the chat service contains `young`
8. → what went to the chat service contains `kept`

</details>

<details><summary><code>learn.library-archive</code> (normal) Archive a draft and find it in the archive</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. Press `[data-generation-library] summary`
6. Press the button **Archive**
7. Press `[role=group][aria-label^='Archive this'] button:not(:has-text('Cancel'))`
8. → `[data-generation-library-status]` says `Archived topic draft.`
9. Choose `Archived` in `[data-generation-library-filter]`
10. → `[data-generation-library]` says `Gradient descent, draft`

</details>

<details><summary><code>learn.studio-links</code> (normal) Go from one studio to the next</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic*
2. Press the link **Whiteboards**
3. → the address contains `learn-ai/whiteboards`

</details>

<details><summary><code>learn.sort</code> (normal) Sort the catalogue by title</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *topics*
2. Press the button **Sort by topic title**
3. → the address contains `sort=title`

</details>

<details><summary><code>learn.filter</code> (normal) More search options: a category, then reset</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *topics*
2. Press the button **More search options**
3. Choose `Machine Learning` in the field **Category…**
4. Press `[data-explorer-search]`
5. → the address contains `category=`
6. Press the button **Reset**
7. → `section#topics` says `Bayesian Regression`

</details>

<details><summary><code>learn.collapse</code> (normal) Fold a section and open it again</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *a topic*
2. Press the button **Hide content**
3. → the button **Show content** is visible
4. Press the button **Show content**
5. → the button **Show content** is not visible

</details>

<details><summary><code>learn.reading</code> (normal) Mark a topic as wanted, also after a reload</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *a topic*
2. Choose `Want to Read` in `[data-reading]`
3. Reload the page
4. → `[data-reading]` holds `Want to Read`

</details>

<details><summary><code>learn.section-draft</code> (normal) Write a new version of one section</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *a topic*
2. Press `[data-generate]`
3. Press `[data-section-ai-run]`
4. → `[data-section-ai-status]` says `AI draft ready`
5. → 1 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.section-lists</code> (normal) A list is a list: published, in a draft, and after going back to the published text</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *a topic*
2. → there are 5 of `[data-section=continue-learning] .learn-prose li`
3. Press `[data-section=continue-learning] [data-generate]`
4. Press `[data-section=continue-learning] [data-section-ai-run]`
5. → `[data-section=continue-learning] [data-section-ai-status]` says `AI draft ready`
6. Press `[data-section=continue-learning] [data-edit]`
7. Type into `[data-section=continue-learning] [name=body]`: `- one
- two

End`
8. Press `[data-section=continue-learning] [data-ai-edit] [type=submit]`
9. → there are 2 of `[data-section=continue-learning] .learn-prose li`
10. Choose `Published text` in `[data-section=continue-learning] .learn-drafts-shown select`
11. → there are 5 of `[data-section=continue-learning] .learn-prose li`

</details>

<details><summary><code>learn.overview-draft</code> (normal) Write an overview of the whole topic</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *a topic*
2. Press `[data-overview-generate]`
3. Press `[data-overview-run]`
4. → `[data-overview-status]` says `AI overview ready`
5. → 1 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.section-feedback-detail</code> (normal) Rate a section in detail</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: publish

1. Open the page *a topic*
2. Press `[data-learn-feedback-expand]`
3. → the button **Send feedback** cannot be used
4. Press the button **Good (+3)**
5. Type into the field **Optional details…**: `Clear.`
6. Press the button **Send feedback**
7. Wait 1.5 s
8. → 1 request(s) went to the publication service since the page was opened
9. → what went to the publication service contains `Clear.`

</details>

<details><summary><code>learn.prompt-toggle</code> (normal) Switch a community prompt off</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *a topic*
2. → the heading **Explain it Like I'm 14…** is visible
3. Press `label:has([data-prompt-toggle])`
4. → the heading **Explain it Like I'm 14…** is not visible

</details>

<details><summary><code>learn.explore-nothing</code> (edge) A search without a result says so</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *topics*
2. Type into the searchbox **Search**: `zzzzzz`
3. Press the key `Enter`
4. → `section#topics` says `Showing 0 of 0 matching topics`
5. → `section#topics` does not say `Gaussian Processes`

</details>

<details><summary><code>learn.empty-form</code> (edge) Generate without any input says what is missing</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic*
2. Press the button **Generate Now**
3. → 0 request(s) went to the chat service since the page was opened
4. → `[data-generation-status-message]` says `brief`

</details>

<details><summary><code>learn.double-click</code> (edge) Two quick presses ask the model once</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now** twice, quickly
4. → `[data-record-result]` says `Gradient descent, draft`
5. → 1 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.again</code> (edge) The same settings again: the reader is told before anything is sent</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. Press the button **Generate Now**
6. → “You already made this” is visible
7. → 1 request(s) went to the chat service since the page was opened
8. Press the button **Open it**
9. → the button **Open it** is not visible
10. → `[data-record-result]` says `Gradient descent, draft`
11. Press the button **Generate Now**
12. Press the button **Make another version**
13. → `[data-generation-library]` says `Version 2 with these settings`
14. → `[data-generation-library]` says `Version 1 with these settings`
15. → 2 request(s) went to the chat service since the page was opened
16. Reload the page
17. → `[data-generation-library]` says `Version 2 with these settings`
18. → `[data-generation-library]` says `Version 1 with these settings`

</details>

<details><summary><code>learn.old-draft</code> (edge) A draft kept by an earlier version of the site is still there</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic*
2. Put `{"contract":"learn.record-creation-draft.v1","kind":"topic","title":"From before","sections":[]}` into the browser storage entry `learn-record-result:v1:learn-hub:topic:old` (`name…`: into every entry that begins so; there must be one)
3. Put `{"contract":"learn.record-creation-draft.v1","kind":"topic","title":"From before","sections":[]}` into the browser storage entry `learn-record-result:v1:scikit-plots:topic:old` (`name…`: into every entry that begins so; there must be one)
4. Reload the page
5. → `[data-record-result]` says `From before`
6. → `[data-generation-library]` says `Made for an earlier build of this site`
7. Reload the page
8. → `[data-generation-library-status]` says `1 topic draft shown`

</details>

<details><summary><code>learn.whiteboard-needs-topic</code> (edge) The whiteboard studio says what it needs</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new whiteboard*
2. → `[data-studio-status]` says `Test renderer`
3. Press the button **Generate Now**
4. Wait 1 s
5. → `[data-generation-status-message]` says `Choose context`

</details>

<details><summary><code>learn.video-off</code> (edge) Video is off on this server, and the page says so before the reader starts</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new video*
2. → `[data-studio-status]` says `Disabled`
3. → the button **Copy request** is visible

</details>

<details><summary><code>learn.section-again</code> (edge) The same section again: the reader is asked, and both drafts stay</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *a topic*
2. Press `[data-generate]`
3. Press `[data-section-ai-run]`
4. → `[data-section-ai-status]` says `AI draft ready`
5. Press `[data-section-ai-run]`
6. → “You already made this” is visible
7. → 1 request(s) went to the chat service since the page was opened
8. Press the button **Make another version**
9. → `.learn-drafts-shown` says `Draft 2`
10. → `.learn-drafts-shown` says `Draft 1`
11. → 2 request(s) went to the chat service since the page was opened
12. Reload the page
13. → `.learn-drafts-shown` says `Draft 2`
14. → `.learn-drafts-shown` says `Draft 1`
15. → `.learn-section[data-state=ai-draft] [data-state-label]` says `AI draft`

</details>

<details><summary><code>learn.section-edit</code> (edge) An edit is not closed by another button, and it is saved</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *a topic*
2. Press `[data-generate]`
3. Press `[data-section-ai-run]`
4. → `[data-section-ai-status]` says `AI draft ready`
5. Press the button **Edit section**
6. Type into `.learn-section[data-state=ai-draft] [name=body]`: `My own words`
7. Press `[data-generate]`
8. → `.learn-message` says `Save or cancel your edit first`
9. Press the button **Save changes**
10. → `.learn-section[data-state=ai-draft] .learn-prose` says `My own words`
11. Reload the page
12. → `.learn-section[data-state=ai-draft] .learn-prose` says `My own words`
13. Press the button **Delete AI draft…**
14. → `.learn-message` says `The published text is shown`
15. → `.learn-section[data-state=ai-draft]` is not visible

</details>

<details><summary><code>learn.overview-again</code> (edge) The same overview again: the reader is asked, and both drafts stay</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *a topic*
2. Press `[data-overview-generate]`
3. Press `[data-overview-run]`
4. → `[data-overview-status]` says `AI overview ready`
5. Press `[data-overview-run]`
6. → “You already made this” is visible
7. → 1 request(s) went to the chat service since the page was opened
8. Press the button **Make another version**
9. → `[data-overview] .learn-drafts-shown` says `Draft 2`
10. Reload the page
11. Press `[data-overview-generate]`
12. → `[data-overview] .learn-drafts-shown` says `Draft 1`
13. → `[data-overview-result]` is visible

</details>

<details><summary><code>learn.publish-refused</code> (failure) GitHub refuses the publication: the draft stays and the button says why</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: publish

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. Press the button **Open pull request**
6. → `[data-record-publication-status]` says `Publication failed; this draft is still local.`
7. → the button **Open pull request** cannot be used
8. → `[data-studio-status]` says `Refused`
9. → `[data-record-result]` says `Gradient descent, draft`

</details>

<details><summary><code>learn.no-credit</code> (failure) The provider's account is empty: another model writes the draft</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Press the button **Try a different model**
3. Press the menuitem **demo/broke…**
4. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
5. Press the button **Generate Now**
6. → `[data-record-result]` says `Gradient descent, draft`
7. → `[data-generation-status-message]` says `could not answer`
8. → 2 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.chosen-provider-empty</code> (failure) The chosen provider has no credit: nobody else gets the text unasked</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Wait 1 s
3. Press the button **Try a different model**
4. Press the menuitem **writer · Empty AI…**
5. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
6. Press the button **Generate Now**
7. → `[data-generation-status-message]` says `credit`
8. → `[data-generation-status-message]` says `is selected now`
9. → 1 request(s) went to the chat service since the page was opened
10. Press the button **Generate Now**
11. → `[data-record-result]` says `Gradient descent, draft`

</details>

<details><summary><code>learn.cut-reply</code> (failure) The model stopped in the middle: the reader is told so</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Press the button **Try a different model**
3. Press the menuitem **demo/short…**
4. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
5. Press the button **Generate Now**
6. Wait 2 s
7. → `[data-generation-status-message]` says `The answer stopped at the length limit`

</details>

<details><summary><code>learn.no-text</code> (failure) The model used its whole budget for thinking</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Press the button **Try a different model**
3. Press the menuitem **demo/thinker…**
4. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
5. Press the button **Generate Now**
6. Wait 2 s
7. → `[data-generation-status-message]` says `used the whole length limit for thinking`

</details>

<details><summary><code>learn.offline</code> (failure) No connection: the text in the form stays</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic*
2. Let the chat service answer `offline`
3. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
4. Press the button **Generate Now**
5. Wait 1.5 s
6. → `[data-record-result]` is not visible
7. → the field **Creation brief…** holds `Explain gradient descent`

</details>

<details><summary><code>learn.section-cut</code> (failure) A section whose end is missing is not published until the reader completes it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: publish

1. Open the page *a topic*
2. Press `[data-generate]`
3. Press `[data-section-ai-panel]:not([hidden]) [aria-label='Try a different model']`
4. Press the menuitem **demo/short…**
5. Press `[data-section-ai-run]`
6. → `[data-section-ai-status]` says `its end is missing`
7. → `.learn-drafts-shown` says `the end is missing`
8. Press `[data-section-ai-publish]`
9. → `[data-section-ai-status]` says `This draft is not sent`
10. → 0 request(s) went to the publication service since the page was opened
11. Press the button **Edit section**
12. Type into `.learn-section[data-state=ai-draft] [name=body]`: `A complete text.`
13. Press the button **Save changes**
14. → `.learn-drafts-shown` does not say `the end is missing`

</details>

<details><summary><code>learn.hostile-draft</code> (hostile) A draft with scripts and tracking pictures is only text</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Press the button **Try a different model**
3. Press the menuitem **demo/hostile…**
4. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
5. Press the button **Generate Now**
6. → `[data-record-result]` says `End of the answer.`
7. → there are 0 of `[data-record-result] iframe`
8. → there are 0 of `[data-record-result] img`
9. → there are 0 of `[data-record-result] a[href^='javascript']`

</details>

<details><summary><code>learn.hostile-address</code> (hostile) A script address is no source</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new source*
2. Type into the field **Original source URL…**: `javascript:window.__canary=1`
3. Press the tab **Prompt…**
4. Type into `[data-generation-context-prompt]`: `Notes.`
5. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
6. Press the button **Generate Now**
7. Wait 1.5 s
8. → 0 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.tampered-storage</code> (hostile) A damaged draft in the browser storage does not break the studio</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic*
2. Put `{"title":"<img src=x onerror=window.__canary=1>","sections":"no list"}` into the browser storage entry `learn-record-result:v1:learn-hub:topic:old` (`name…`: into every entry that begins so; there must be one)
3. Put `{"title":"<img src=x onerror=window.__canary=1>","sections":"no list"}` into the browser storage entry `learn-record-result:v1:scikit-plots:topic:old` (`name…`: into every entry that begins so; there must be one)
4. Reload the page
5. → the button **Generate Now** can be used
6. → `[data-generation-library-status]` says `0 topic drafts`

</details>

<details><summary><code>learn.secret-in-draft</code> (hostile) A key in what would be published is refused; the draft stays</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: publish

Drafts become pull requests in a public repository.

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Type into `[data-publication-credit]`: `@TOKEN@`
4. Press the button **Generate Now**
5. → `[data-record-result]` says `Gradient descent, draft`
6. Press the button **Open pull request**
7. → `[data-record-publication-status]` says `looks like it holds a GitHub token`
8. → `[data-record-result]` says `Gradient descent, draft`

</details>

<details><summary><code>learn.secret-in-section-feedback</code> (hostile) A key in a comment on a section is refused</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: publish

1. Open the page *a topic*
2. Press `[data-learn-feedback-expand]`
3. Press the button **Good (+3)**
4. Type into the field **Optional details…**: `my key @TOKEN@`
5. Press the button **Send feedback**
6. Wait 1 s
7. → `[data-learn-generation-feedback]` says `looks like it holds a GitHub token`

</details>
