# What is tested: learn

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/learn.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>learn.explore</code> (normal) Find a topic in the catalogue</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *topics*
2. Type into the searchbox **Explore topics**: `gaussian`
3. Press the key `Enter`
4. → `section#topics` says `1 topic for “gaussian”`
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

<details><summary><code>learn.generate-topic</code> (normal) Write a topic draft, copy it, save it as a file, delete it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. → 1 request(s) went to the chat service since the page was opened
6. Press the button **Copy draft JSON**
7. → the clipboard holds `Gradient descent, draft`
8. Press the button **Save as file**
9. → a file named `.*json` was saved
10. Press the button **Delete draft…**
11. → `[data-record-result]` is not visible

</details>

<details><summary><code>learn.generate-open-problem</code> (normal) Write an open problem draft, copy it, save it as a file, delete it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new open problem*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. → 1 request(s) went to the chat service since the page was opened
6. Press the button **Copy draft JSON**
7. → the clipboard holds `Gradient descent, draft`
8. Press the button **Save as file**
9. → a file named `.*json` was saved
10. Press the button **Delete draft…**
11. → `[data-record-result]` is not visible

</details>

<details><summary><code>learn.generate-skill</code> (normal) Write a skill draft, copy it, save it as a file, delete it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new skill*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. → 1 request(s) went to the chat service since the page was opened
6. Press the button **Copy draft JSON**
7. → the clipboard holds `Gradient descent, draft`
8. Press the button **Save as file**
9. → a file named `.*json` was saved
10. Press the button **Delete draft…**
11. → `[data-record-result]` is not visible

</details>

<details><summary><code>learn.generate-topic-prompt</code> (normal) Write a topic prompt draft, copy it, save it as a file, delete it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic prompt*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. → 1 request(s) went to the chat service since the page was opened
6. Press the button **Copy draft JSON**
7. → the clipboard holds `Gradient descent, draft`
8. Press the button **Save as file**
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

<details><summary><code>learn.publish-accepted</code> (normal) Publish a draft: a pull request is on its way, and the page links the run</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: publish

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. Press the button **Open pull request**
6. → `[data-record-publication-status]` says `Publication queued`
7. → 1 request(s) went to the publication service since the page was opened
8. → the link **Review GitHub Actions run** is visible

</details>

<details><summary><code>learn.what-becomes-public</code> (normal) Before a text is sent, its author sees what becomes public; the wish for the model is not, until the author says so</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: publish

A wish can hold something private, and it went to the public pull request service without a word.

1. Open the page *a topic*
2. Press `[data-section=summary] [data-options]`
3. Type into `[data-section=summary] [data-section-ai-instructions]`: `For my sister Ada`
4. → `[data-section=summary] [data-publication-box]` is not visible
5. Press `[data-section=summary] [data-section-ai-run]`
6. → `[data-section=summary] [data-section-ai-status]` says `AI draft ready`
7. → `[data-section=summary] [data-publication-recipe]` says `Bayesian Regression`
8. → `[data-section=summary] [data-publication-recipe]` says `General readers, to understand · balanced`
9. → `[data-section=summary] [data-publication-instruction]` says `For my sister Ada`
10. → every text in `[data-section=summary] [data-publication-box]` stands out from its ground (contrast 4.5, large text 3)
11. Press `[data-section=summary] [data-section-ai-publish]`
12. → `[data-section=summary] [data-section-ai-publication-status]` says `Publication queued`
13. → what went to the publication service contains `context_ids`
14. → what went to the publication service does not contain `my sister`
15. → what went to the publication service does not contain `instruction`
16. Press `[data-section=summary] [data-publication-instruction] input`
17. Press `[data-section=summary] [data-section-ai-publish]`
18. → what went to the publication service contains `For my sister Ada`
19. → `[data-section=summary] [data-publication-instruction-edited]` is not visible
20. Press `[data-section=summary] [data-edit]`
21. Type into `[data-section=summary] [data-ai-edit] [name=instructions]`: `For a child`
22. Press `[data-section=summary] [data-ai-edit] [type=submit]`
23. Press `[data-section=summary] [data-options]`
24. → `[data-section=summary] [data-publication-instruction]` says `For a child`
25. → `[data-section=summary] [data-publication-instruction-edited]` is visible
26. → `[data-section=summary] [data-publication-recipe]` does not say `edited by you`

</details>

<details><summary><code>learn.what-becomes-public-of-a-record</code> (normal) The same box for a new topic: the brief stays in the browser</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: publish

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain it to my sister Ada`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. → `[data-publication-recipe]` says `General readers, to understand · balanced`
6. → `[data-publication-recipe]` says `evidence gaps`
7. → `[data-publication-instruction]` says `Explain it to my sister Ada`
8. → `[data-record-result-preview]` does not say `my sister`
9. Press the button **Open pull request**
10. → `[data-record-publication-status]` says `Publication queued`
11. → what went to the publication service contains `Gradient descent, draft`
12. → what went to the publication service does not contain `my sister`
13. → `[data-publication-instruction-late]` is visible
14. Press `[data-publication-instruction] input`
15. → `[data-record-result-preview]` says `my sister`

</details>

<details><summary><code>learn.whiteboard</code> (normal) Draw a whiteboard from a topic</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new whiteboard*
2. Press the radio **Bayesian Regression…**
3. Press the button **Generate Now**
4. → `[data-generation-status-message]` says `The whiteboard is ready. It is saved in this browser.`
5. → `[data-media-view] img` is visible
6. → `[data-media-result]` says `This is a sample picture, not a whiteboard.`
7. Press the button **Download**
8. → a file named `bayesian-regression.png` was saved

</details>

<details><summary><code>learn.audio</code> (normal) Speak a topic, and leave the page while the service works</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new audio*
2. Press the radio **Bayesian Regression…**
3. Press the button **Generate Now**
4. → `[data-generation-status-message]` says `You can leave this page and come back within an hour.`
5. Open the page *new document*
6. Open the page *new audio*
7. → `[data-media-result]` says `Bayesian Regression`
8. → `[data-media-view] audio` is visible
9. → `[data-generation-library-status]` says `1 audio shown`
10. Press the button **Download**
11. → a file named `bayesian-regression.wav` was saved

</details>

<details><summary><code>learn.document</code> (normal) Write a document, and find it again after a reload</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new document*
2. Press the radio **Bayesian Regression…**
3. Type into the field **Title**: `Notes for my class`
4. Press the button **Generate Now**
5. → `[data-generation-status-message]` says `The document is ready. It is saved in this browser.`
6. Reload the page
7. → `[data-media-result]` says `Notes for my class`
8. → `[data-media-view]` says `of the test model.`
9. → the field **Title** holds `Notes for my class`
10. Press the button **Copy text**
11. → the clipboard holds `of the test model.`
12. Press the button **Download**
13. → a file named `notes-for-my-class.md` was saved

</details>

<details><summary><code>learn.media-settings</code> (normal) Make a new one from the settings of an older one</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new document*
2. Press the radio **Bayesian Regression…**
3. Type into the field **Title**: `First`
4. Choose `Plain text (.txt)` in `[name=format]`
5. Press the button **Generate Now**
6. → `[data-media-result]` says `Plain text`
7. Type into the field **Title**: `Second`
8. Press the button **Generate Now**
9. → `[data-media-result]` says `Second`
10. Press the button **Open First**
11. → `[data-media-result]` says `First`
12. Press the button **Use these settings**
13. → the field **Title** holds `First`
14. → `[data-generation-status-message]` says `The form holds the settings of`

</details>

<details><summary><code>learn.media-delete</code> (normal) Delete a result: it is gone, also after a reload</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new document*
2. Press the radio **Bayesian Regression…**
3. Press the button **Generate Now**
4. → `[data-generation-library-status]` says `1 document shown`
5. Press `[data-media-delete]`
6. → `[data-media-result]` is not visible
7. → `[data-generation-library-status]` says `0 documents`
8. → the keyboard is in `[data-generation-library-filter]`
9. Reload the page
10. → `[data-generation-library-status]` says `0 documents`

</details>

<details><summary><code>learn.bookmark</code> (normal) Bookmark a topic and find it again</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *a topic*
2. Press the button **Bookmark**
3. Open the page *bookmarks*
4. → the link **Bayesian Regression…** is visible

</details>

<details><summary><code>learn.rating</code> (normal) Say with one press whether a text was helpful, then say why</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: publish

1. Open the page *a topic*
2. → `[data-section=summary] .learn-rating` says `Was This Helpful?`
3. → `[data-section=summary] .learn-rating-total` says `0 ratings`
4. → 0 request(s) went to the publication service since the page was opened
5. Press `[data-section=summary] [data-rate='-1']`
6. → `[data-section=summary] [data-rating-status]` says `Sent. Thank you.`
7. → 1 request(s) went to the publication service since the page was opened
8. → there are 1 of `[data-rate][aria-pressed=true]`
9. → `[data-section=summary] [data-rate='1']` cannot be used
10. Press the button **Say what was wrong…**
11. → the keyboard is in the field **What was wrong or missing?…**
12. Type into the field **What was wrong or missing?…**: `An example.`
13. → `[data-rating-place]` says `in`
14. → the button **Send feedback** is visible
15. Press the button **Send feedback**
16. → `[data-section=summary] [data-rating-status]` says `Sent. Thank you.`
17. → 2 request(s) went to the publication service since the page was opened
18. → what went to the publication service contains `An example.`
19. → `.learn-rating-form` is not visible
20. Reload the page
21. → there are 1 of `[data-rate][aria-pressed=true]`
22. Press the button **Say what was wrong…** if it is shown
23. → `.learn-rating-form` is not visible

</details>

<details><summary><code>learn.rating-form</code> (normal) Answer with a face, a text and a name</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: publish

1. Open the page *a topic*
2. Press `[data-section=summary] [data-rating-more]`
3. Press the button **Send feedback**
4. → `[data-section=summary] [data-rating-status]` says `Choose a face first.`
5. → the button **Excellent! (+5)** is inside the window and nothing covers it
6. Press the button **Very good (+4)**
7. Type into the field **Optional details…**: `The picture.`
8. Type into the field **Public credit…**: `Ada Demo`
9. → 0 request(s) went to the publication service since the page was opened
10. Press the button **Send feedback**
11. → `[data-section=summary] [data-rating-status]` says `Sent. Thank you.`
12. → 1 request(s) went to the publication service since the page was opened
13. → what went to the publication service contains `The picture.`
14. → what went to the publication service contains `Ada Demo`
15. → there are 1 of `[data-section=summary] [data-rate='1'][aria-pressed=true]`
16. → the keyboard is in `[data-section=summary] [data-rating-more]`

</details>

<details><summary><code>learn.save-form</code> (normal) Save an unfinished form and find it again</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Save form**
4. → `[data-generation-status-message]` says `The form is saved in this browser only.`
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

<details><summary><code>learn.filter</code> (normal) Filter and sort: a category, then reset</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *topics*
2. Press the button **Filter and sort**
3. Choose `Machine Learning` in the field **Category…**
4. Press the button **Explore →**
5. → the address contains `category=`
6. Press the button **Clear search and filters**
7. → `section#topics` says `Bayesian Regression`

</details>

<details><summary><code>learn.reading</code> (normal) Mark a topic as wanted, also after a reload</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *a topic*
2. Choose `Want to Read` in `[data-reading]`
3. Reload the page
4. → `[data-reading]` holds `Want to Read`

</details>

<details><summary><code>learn.topic-order</code> (normal) Every topic has the same parts in the same order, also those that nobody has written</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *a topic*
2. → `:nth-match(article h2, 1)` says `Overview`
3. → `:nth-match(article h2, 2)` says `What is Bayesian regression?`
4. → `:nth-match(article h2, 6)` says `Practical considerations`
5. → `:nth-match(article h2, 7)` says `Media`
6. → `:nth-match(article h2, 8)` says `Topic Prompts`
7. → `:nth-match(article h2, 9)` says `Skills`
8. → `:nth-match(article h2, 10)` says `Open Problems`
9. → `:nth-match(article h2, 11)` says `Continue Learning`
10. → `:nth-match(article h2, 12)` says `Tweets`
11. → `:nth-match(article h2, 13)` says `HackerNews`
12. → `:nth-match(section:has(> [data-media-controls], > span + [data-media-controls]) h3, 1)` says `Whiteboard`
13. → `:nth-match(section:has(> [data-media-controls], > span + [data-media-controls]) h3, 2)` says `Topic to Video (Beta)`
14. → `:nth-match(section:has(> [data-media-controls], > span + [data-media-controls]) h3, 3)` says `Topic to Audio (Beta)`
15. → `:nth-match(section:has(> [data-media-controls], > span + [data-media-controls]) h3, 4)` says `Topic to Document (Beta)`
16. → `:nth-match(section:has(> [data-prompt-controls], > span + [data-prompt-controls]) h3, 1)` says `Explain it Like I'm 14`
17. → `:nth-match(section:has(> [data-prompt-controls], > span + [data-prompt-controls]) h3, 2)` says `Knowledge Gaps`
18. → `:nth-match(section:has(> [data-prompt-controls], > span + [data-prompt-controls]) h3, 3)` says `Practical Applications`
19. → `:nth-match(section:has(> [data-prompt-controls], > span + [data-prompt-controls]) h3, 4)` says `Glossary`
20. → `:nth-match(section:has(> [data-prompt-controls], > span + [data-prompt-controls]) h3, 5)` says `Conceptual Simplification`

</details>

<details><summary><code>learn.topic-contents</code> (normal) The list of contents of a topic leads to every part</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *a topic*
2. → `.learn-contents > summary` says `Content`
3. → `.learn-contents [data-toc-section=glossary]` is not visible
4. Press `.learn-contents > summary`
5. → `.learn-contents li:nth-child(2)` says `What is Bayesian regression?`
6. → `.learn-contents [data-toc-section=feynman-explanation]` is not visible
7. Press `.learn-contents [data-toc-section=glossary]`
8. → the address contains `glossary`
9. → the heading **Glossary…** is inside the window and nothing covers it
10. Press `.learn-contents [data-toc-section=hackernews]`
11. → the heading **HackerNews…** is inside the window and nothing covers it

</details>

<details><summary><code>learn.card</code> (normal) A part is a card: its state, its text, what it rests on, who wrote it, and what can be done</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *a topic*
2. → `[data-section=summary] [data-state-label]` says `Published`
3. → `[data-section=summary] .learn-byline` says `Written by AI`
4. → `[data-section=summary] [data-review]` says `Evidence review pending · 1 reference attached.`
5. → `[data-section=summary] .learn-sources` is not visible
6. Press `[data-section=summary] .learn-evidence > summary`
7. → `[data-section=summary] .learn-sources` says `1.1.10. Bayesian Regression`
8. → `[data-section=what-is-bayesian-regression] [data-review]` says `check this text before you rely on it`
9. → `[data-section=conceptual-simplification] [data-state-label]` says `AI draft not generated`
10. → `[data-section=whiteboard] [data-state-label]` says `None yet`
11. Turn the wheel over `[data-section=summary] .learn-byline` by 400 px (less than 0: up)
12. → `[data-section=summary] [data-generate]` is inside the window and nothing covers it
13. → `[data-section=summary] [data-verify]` is inside the window and nothing covers it
14. → `[data-section=whiteboard] .learn-primary` is visible

</details>

<details><summary><code>learn.hide-content</code> (normal) Hide the text of a part and show it again</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *a topic*
2. Press `[data-section=summary] [data-collapse]`
3. → `[data-section=summary] .learn-prose` is not visible
4. → `[data-section=summary] [data-collapse]` says `Show content`
5. → `[data-section=summary] [data-generate]` is visible
6. Press `[data-section=summary] [data-collapse]`
7. → `[data-section=summary] .learn-prose` is visible
8. → `[data-section=summary] [data-collapse]` says `Hide content`

</details>

<details><summary><code>learn.earlier-version</code> (normal) Read the text that stood there before</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *a topic*
2. Press `[data-section=summary] .learn-generations > summary`
3. → `[data-section=summary] .learn-generations` says `Versions · 2`
4. → `[data-section=summary] .learn-generations li:first-child` says `published`
5. → `[data-section=summary] .learn-generations li p` is not visible
6. Press `[data-section=summary] .learn-generations li summary`
7. → `[data-section=summary] .learn-generations li:last-child` says `2026-09-19`
8. → `[data-section=summary] .learn-generations li p` says `Bayesian linear regression places probability`

</details>

<details><summary><code>learn.many-versions</code> (normal) A text with 120 versions: the page shows five, and a page of their own has all</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop, phone · effect: none

A text can be made again as often as somebody wants.

1. Open the page *a topic with 120 versions*
2. → `[data-section=summary] .learn-prose` says `Leaf 120 has five points.`
3. Press `[data-section=summary] .learn-generations > summary`
4. → there are 5 of `[data-section=summary] .learn-generations li`
5. → `[data-section=summary] .learn-generations li:first-child` says `published`
6. Press the link **All 120 versions**
7. → `h1` says `All versions of Summary`
8. → there are 50 of `.learn-versions li`
9. → the link **Newer versions** is not visible
10. Press `#text-text-71 > summary`
11. → `#text-text-71` says `Leaf 71 has five points.`
12. Press `#text-text-71 .learn-how > summary`
13. Press `#text-text-71 .learn-how a[href*='#text-text-70']`
14. → `.learn-versions > p` says `page 2 of 3`
15. → `#text-text-70[open]` says `Leaf 70 has five points.`
16. Press the link **Older versions**
17. → there are 20 of `.learn-versions li`
18. → the link **Older versions** is not visible
19. Press `.learn-versions > p a`
20. → `h1` says `Maple`

</details>

<details><summary><code>learn.topic-missing-written</code> (normal) Write a part that is missing: the draft stands in its place</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *a topic*
2. Press `[data-section=conceptual-simplification] [data-options]`
3. Press `[data-section=conceptual-simplification] [data-section-ai-run]`
4. → `[data-section=conceptual-simplification] .learn-prose` says `of the test model.`
5. → `[data-section=conceptual-simplification] [data-state-label]` says `AI draft`
6. → `[data-section=conceptual-simplification] [data-review]` says `Only in this browser. Nothing is published here yet.`
7. Reload the page
8. → `[data-section=conceptual-simplification] .learn-prose` says `of the test model.`
9. Press the button **Delete AI draft…**
10. → `[data-section=conceptual-simplification] .learn-empty` says `No one has generated a conceptual simplification`
11. → `[data-section=conceptual-simplification] [data-state-label]` says `AI draft not generated`
12. → the keyboard is in `[data-section=conceptual-simplification] [data-generate]`

</details>

<details><summary><code>learn.topic-switches</code> (normal) Switch a prompt off and another on: the topic page follows, also the next time</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *a topic*
2. → the heading **Feynman Explanation…** is not visible
3. → the heading **Explain it Like I'm 14…** is visible
4. Press `label:has([data-prompt-toggle=eli14])`
5. → the heading **Explain it Like I'm 14…** is not visible
6. Press `label:has([data-prompt-toggle=feynman-explanation])`
7. → the heading **Feynman Explanation…** is visible
8. → `[data-section=feynman-explanation] [data-state-label]` says `AI draft not generated`
9. Reload the page
10. → the heading **Feynman Explanation…** is visible
11. → the heading **Explain it Like I'm 14…** is not visible

</details>

<details><summary><code>learn.source</code> (normal) A source page leads to its source and has the same cards</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *a source*
2. → the link **Open original source…** is inside the window and nothing covers it
3. → there are 1 of `.learn-original a[href='https://scikit-learn.org/1.9/modules/gaussian_process.html'][target=_blank]`
4. → `:nth-match(article h2, 1)` says `Overview`
5. → `:nth-match(article h2, 2)` says `Scope`
6. → `:nth-match(article h2, 3)` says `Key Points`
7. → `:nth-match(article h2, 4)` says `Related Topics`
8. → `[data-section=overview] [data-state-label]` says `Published`
9. → `[data-section=scope] .learn-empty` says `No one has generated this part yet.`
10. → `[data-section=scope] [data-generate]` is visible

</details>

<details><summary><code>learn.problem</code> (normal) The page of an open problem has the same cards</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *an open problem*
2. → `:nth-match(article h2, 1)` says `Statement`
3. → `:nth-match(article h2, 2)` says `Background`
4. → `:nth-match(article h2, 3)` says `References`
5. → `:nth-match(article h2, 4)` says `Related Topics`
6. → `[data-section=statement] [data-state-label]` says `Published`
7. → `[data-section=related] .learn-empty` says `No related topics are linked yet.`
8. → `[data-section=related] [data-generate]` is not visible

</details>

<details><summary><code>learn.topic-video-on-youtube</code> (normal) Every video of a topic opens its own page on YouTube</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop, phone · effect: none

YouTube keeps the videos; the catalog holds their numbers.

1. Open the page *a topic with videos*
2. → `.learn-topic-media-list` says `Planting a tree`
3. → there are 1 of `.learn-topic-media-list a[href='https://www.youtube.com/watch?v=example-001']`
4. → there are 1 of `.learn-topic-media-list a[href='https://www.youtube.com/watch?v=example-002']`
5. → the link **Subscribe…** is not visible
6. Press `.learn-topic-media-list h4 a`
7. → `h1` says `Planting a tree`
8. → the link **YouTube…** is visible

</details>

<details><summary><code>learn.section-draft</code> (normal) Write a new version of one section</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *a topic*
2. Press `[data-options]`
3. Press `[data-section-ai-run]`
4. → `[data-section-ai-status]` says `AI draft ready`
5. → 1 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.section-table</code> (normal) A draft shows the table that the model wrote</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *a topic*
2. Press `[data-options]`
3. Type into `[data-section-ai-instructions]`: `sample:table`
4. Press `[data-section-ai-run]`
5. → `[data-section-ai-status]` says `AI draft ready`
6. → there are 2 of `.learn-section[data-state=ai-draft] .learn-table td`
7. → every text in `.learn-section[data-state=ai-draft] .learn-prose` stands out from its ground (contrast 4.5, large text 3)
8. → what went to the chat service contains `a table (cells between bars`
9. Reload the page
10. → there are 2 of `.learn-section[data-state=ai-draft] .learn-table td`
11. → 1 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.section-desk</code> (normal) A section gets its desk when it is opened, and two can be written side by side</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *a topic*
2. → there are 0 of `[data-section-ai-panel]`
3. Press `[data-section=summary] [data-options]`
4. → `[data-section=summary] h4` says `Generate Overview`
5. Press `[data-section=glossary] [data-options]`
6. → there are 2 of `[data-section-ai-panel]`
7. Press `[data-section=summary] [data-section-ai-run]`
8. Press `[data-section=glossary] [data-section-ai-run]`
9. → `[data-section=summary] [data-section-ai-status]` says `AI draft ready`
10. → `[data-section=glossary] [data-section-ai-status]` says `AI draft ready`
11. → 2 request(s) went to the chat service since the page was opened
12. Reload the page
13. → there are 0 of `[data-section-ai-panel]`
14. → `[data-section=summary] [data-state-label]` says `AI draft`
15. → `[data-section=glossary] [data-state-label]` says `AI draft`

</details>

<details><summary><code>learn.section-lists</code> (normal) A list is a list: published, in a draft, and after going back to the published text</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *a topic*
2. → there are 5 of `[data-section=continue-learning] .learn-prose li`
3. Press `[data-section=continue-learning] [data-options]`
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

<details><summary><code>learn.one-press-one-section</code> (normal) Generate Now makes this section and nothing else, and says before what the AI gets</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

Two buttons wrote the same overview from different requests, and one of them read the whole page.

1. Open the page *a topic*
2. → `[data-section=summary] [data-section-gets]` says `only this section`
3. Press `[data-section=summary] [data-generate]`
4. → `[data-section=summary] [data-section-ai-status]` says `AI draft ready`
5. → 1 request(s) went to the chat service since the page was opened
6. → what went to the chat service contains `Target section: Overview`
7. → what went to the chat service does not contain `Practical considerations`
8. → `[data-section=summary] [data-section-ai-settings]` is not visible
9. → `[data-section=glossary] [data-section-ai-panel]` is not visible

</details>

<details><summary><code>learn.all-sections-on-request</code> (normal) The other sections of a page are read only when the reader ticks them</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *a topic*
2. Press `[data-section=summary] [data-options]`
3. Press `[data-section=summary] [data-section-ai-parts]`
4. → `[data-section=summary] [data-section-gets]` says `other sections`
5. Press `[data-section=summary] [data-section-ai-run]`
6. → `[data-section=summary] [data-section-ai-status]` says `AI draft ready`
7. → what went to the chat service contains `Practical considerations`

</details>

<details><summary><code>learn.every-page-has-the-marks</code> (normal) A source and an open problem have the reading mark and the bookmark of a topic</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *a source*
2. Choose `Completed` in `[data-reading]`
3. Press the button **Bookmark**
4. Reload the page
5. → `[data-reading]` holds `Completed`
6. → the button **Bookmarked** is visible
7. Open the page *an open problem*
8. → `[data-reading]` holds `Unread`
9. Press the button **Bookmark**
10. Open the page *bookmarks*
11. → the link **scikit-learn: Gaussian Processes** is visible
12. → the link **Which regression uncertainty model matches the decision problem?** is visible

</details>

<details><summary><code>learn.media-switches</code> (normal) The media have one menu, and a switch holds for all pages</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *a topic*
2. → `[data-section=video]` is visible
3. Press `.learn-switch:has([data-media-toggle=video])`
4. → `[data-section=video]` is not visible
5. → `[data-section=whiteboard]` is visible
6. Reload the page
7. → `[data-section=video]` is not visible
8. → `[data-section=audio]` is visible
9. Open the page *media*
10. Press `.learn-switch:has([data-media-toggle=video])`
11. Open the page *a topic*
12. → `[data-section=video]` is visible

</details>

<details><summary><code>learn.source-without-media</code> (normal) The page of a source leads to the real work and to the topics that use it, and makes no media</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *a source*
2. → `.learn-page-facts` is visible
3. → `[data-section=related]` is visible
4. → there are 0 of `[data-media-controls], [data-section=video], [data-section=document]`

</details>

<details><summary><code>learn.media-page</code> (normal) One page has all media: what there is, how to make one, and the four lists</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *a topic*
2. Press the link **View All Media**
3. → `article h1` says `Media`
4. → `article` says `None yet`
5. Press the link **Create Audio**
6. → `article h1` says `Create an Audio`

</details>

<details><summary><code>learn.explore-question</code> (normal) Ask in ordinary words, read what is found, have the answer written, find it again</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *a topic*
2. Type into the field **Explore a topic**: `How do Gaussian processes give uncertainty?`
3. Press the button **Explore →**
4. → `[data-topic-search]` says `Gaussian Processes`
5. → `[data-topic-search]` says `records found.`
6. → 0 request(s) went to the chat service since the page was opened
7. Press the button **Research this question**
8. → `.learn-answer h1` is visible
9. → the address contains `#ask=`
10. → `.learn-answer` says `Records used`
11. → 1 request(s) went to the chat service since the page was opened
12. Reload the page
13. → `.learn-answer h1` is visible
14. → 1 request(s) went to the chat service since the page was opened
15. Open the page *a topic*
16. Press the field **Explore a topic**
17. → `[data-recent]` says `How do Gaussian processes give uncertainty?`
18. → `[data-recent]` says `Gaussian Processes`
19. → `[data-recent]` is inside the window and nothing covers it
20. Press `[data-recent] a`
21. → `.learn-answer h1` is visible
22. → 0 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.explore-research</code> (normal) Research goes to the best record at once</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *a topic*
2. Type into the field **Explore a topic**: `How do Gaussian processes give uncertainty?`
3. Choose `Research` in the field **Mode**
4. Press the button **Explore →**
5. → `.learn-answer h1` is visible
6. → `.learn-answer` says `Back to Gaussian Processes`
7. → 1 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.list-question</code> (normal) Ask a list in ordinary words, and go on to the list of another kind</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

A list is where a reader arrives with a question. Nothing but the search runs, and no model is asked.

1. Open the page *topics*
2. Type into the searchbox **Explore topics**: `How do Gaussian processes give uncertainty?`
3. Press the button **Explore →**
4. → `[data-explorer-status]` says `for “How do Gaussian processes give uncertainty?”`
5. → `.learn-topic-row` says `Gaussian Processes`
6. → `.learn-list-also` says `Also about this`
7. → 0 request(s) went to the chat service since the page was opened
8. Press `.learn-list-also a:has-text('source')`
9. → the searchbox **Explore sources** holds `How do Gaussian processes give uncertainty?`
10. → `.learn-topic-row` says `Gaussian Processes`
11. Go back in the browser
12. → the searchbox **Explore topics** holds `How do Gaussian processes give uncertainty?`
13. → `.learn-topic-row` says `Gaussian Processes`

</details>

<details><summary><code>learn.list-research</code> (normal) Research from a list, then back to what the list found</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *topics*
2. Type into the searchbox **Explore topics**: `How do Gaussian processes give uncertainty?`
3. Choose `Research` in the field **Mode**
4. → 0 request(s) went to the chat service since the page was opened
5. Press the button **Explore →**
6. → `.learn-answer h1` is visible
7. → `.learn-answer` says `Back to Gaussian Processes`
8. → 1 request(s) went to the chat service since the page was opened
9. Open the page *topics*
10. Press the searchbox **Explore topics**
11. → `[data-recent]` says `How do Gaussian processes give uncertainty?`
12. Press the key `Escape`
13. → `[data-recent]` is not visible

</details>

<details><summary><code>learn.home-question</code> (normal) Ask on the start page of AI Learn</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *learn home*
2. Type into the searchbox **Explore a topic**: `How do Gaussian processes give uncertainty?`
3. Press the button **Explore →**
4. → `[data-topic-search]` says `Gaussian Processes`
5. Press `[data-topic-search] .learn-explore-title`
6. → `h1` says `Gaussian Processes`

</details>

<details><summary><code>learn.answer</code> (normal) Press a question, read its answer, ask on, and come back</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *a topic*
2. → 0 request(s) went to the chat service since the page was opened
3. Press `[data-section=continue-learning] :nth-match(.learn-question, 2)`
4. → `.learn-answer h1` is visible
5. → `.learn-answer` says `Nobody has checked it.`
6. → the address contains `#ask=`
7. → 1 request(s) went to the chat service since the page was opened
8. → what went to the chat service contains `How is a prior distribution chosen`
9. → `[data-section=summary]` is not visible
10. Type into the field **Ask the next question**: `What changes with little data?`
11. Press `:nth-match(.learn-answer .learn-answer-ask button, 2)`
12. → there are 2 of `.learn-answer-turn`
13. → 2 request(s) went to the chat service since the page was opened
14. Reload the page
15. → there are 2 of `.learn-answer-turn`
16. → 2 request(s) went to the chat service since the page was opened
17. Press the link **← Back to Bayesian Regression**
18. → `[data-section=continue-learning] .learn-question` is visible
19. → `.learn-answer` is not visible

</details>

<details><summary><code>learn.answer-keep</code> (normal) Keep an answer: file, copy, bookmark, another version, delete</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *a topic*
2. Press `[data-section=continue-learning] :nth-match(.learn-question, 2)`
3. Press `.learn-answer >> text=Markdown`
4. → a file named `.*md` was saved
5. Press `.learn-answer >> text=Copy text`
6. → the clipboard holds `Nobody has checked it.`
7. Press `.learn-answer >> text=Write again`
8. → `.learn-answer-version` is visible
9. → 2 request(s) went to the chat service since the page was opened
10. Press `.learn-answer >> text=Bookmark`
11. → `.learn-answer-says` says `It is in your bookmarks`
12. Open the page *bookmarks*
13. Press the link **How is a prior distribution chosen…**
14. → there are 1 of `.learn-answer-turn`
15. Press `.learn-answer >> text=Delete…`
16. → there are 1 of `.learn-answer-turn`
17. Press `.learn-answer >> text=Delete…`
18. → the button **Write the answer** is visible
19. → 0 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.answer-own</code> (normal) Ask a question of your own</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *a topic*
2. Press `[data-section=continue-learning] .learn-answer-ask [type=submit]`
3. → 0 request(s) went to the chat service since the page was opened
4. Type into the field **Your own question, or a direction for new questions**: `sample:table`
5. Press the key `Enter`
6. → there are 2 of `.learn-answer .learn-table td`
7. → 1 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.questions</code> (normal) Have more questions written, press one, delete them</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *a topic*
2. Type into the field **How many (1 to 100)**: `7`
3. Press the button **Generate questions**
4. → `[data-section=continue-learning] .learn-questions-title` says `Your questions · 7`
5. → 2 request(s) went to the chat service since the page was opened
6. → what went to the chat service contains `Write exactly 2 questions.`
7. → there are 5 of `[data-section=continue-learning] .learn-prose .learn-question`
8. Reload the page
9. → `[data-section=continue-learning] .learn-questions-title` says `only on this device`
10. Press `[data-section=continue-learning] :nth-match(.learn-questions-mine .learn-question, 1)`
11. → `.learn-answer h1` is visible
12. Press the link **← Back to Bayesian Regression**
13. Press the button **Delete all…**
14. → `[data-section=continue-learning] .learn-questions-title` is not visible

</details>

<details><summary><code>learn.questions-direction</code> (normal) Questions in a direction of your own, and from a question of the list</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *a topic*
2. Type into the field **Your own question, or a direction for new questions**: `I work in medicine`
3. Press the button **Generate questions**
4. → `[data-section=continue-learning] .learn-questions-mine` says `Your idea: I work in medicine`
5. → what went to the chat service contains `Write questions that a reader of this page would ask next`
6. Type into the field **Your own question, or a direction for new questions**: ``
7. Choose `Question: How is a prior distribution chosen in a Bayesian regression?` in `[data-section=continue-learning] .learn-questions-make select >> nth=0`
8. Press the button **Generate questions**
9. → `[data-section=continue-learning] .learn-questions-mine` says `Based on: How is a prior distribution chosen`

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

<details><summary><code>learn.whiteboard-needs-topic</code> (edge) The whiteboard studio says what is missing and goes there</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *new whiteboard*
2. → `[data-studio-status-line]` says `you get a sample picture, not a whiteboard`
3. Press the button **Generate Now**
4. → `[data-generation-status-message]` says `Choose a topic.`
5. → the keyboard is in `[data-generation-context-filter=topic]`
6. Press the tab **Prompt**
7. Press the button **Generate Now**
8. → `[data-generation-status-message]` says `Write a prompt.`
9. → the keyboard is in `[data-generation-context-prompt]`
10. → 0 request(s) went to the pictures service since the page was opened

</details>

<details><summary><code>learn.video-off</code> (edge) Video is off on this server, and the page says so before the reader starts</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new video*
2. → `[data-studio-status-line]` says `This site does not make videos yet.`
3. Press the radio **Bayesian Regression…**
4. Press the button **Generate Now**
5. → `[data-generation-status-message]` says `Nothing was sent. You can save the form or copy the request.`
6. → 0 request(s) went to the videos service since the page was opened
7. Press the button **Copy request**
8. → the clipboard holds `learn.video-generation-request.v1`

</details>

<details><summary><code>learn.media-again</code> (edge) The same settings again: open the one that is there, or pay for another</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new whiteboard*
2. Press the radio **Bayesian Regression…**
3. Press the button **Generate Now**
4. → `[data-media-view] img` is visible
5. Press the button **Generate Now**
6. → `[data-generation-status-message]` says `You already made this with the same settings.`
7. → 1 request(s) went to the pictures service since the page was opened
8. Press the button **Open it**
9. → the keyboard is in `[data-media-title]`
10. Press the button **Generate Now**
11. Press the button **Make another version**
12. → `[data-media-result]` says `Version 2 with these settings`
13. → 2 request(s) went to the pictures service since the page was opened
14. → `[data-generation-library-status]` says `2 whiteboards`

</details>

<details><summary><code>learn.media-cancel</code> (edge) Stop waiting for a picture</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new whiteboard*
2. Press the radio **Bayesian Regression…**
3. Let the pictures service answer `silent`
4. Press the button **Generate Now**
5. → `[data-media-result]` says `Working`
6. Press the button **Cancel**
7. → `[data-generation-status-message]` says `It was cancelled. The form is unchanged.`
8. → `[data-media-result]` is not visible
9. → the keyboard is in the button **Generate Now**
10. Let every service answer normally again
11. Press the button **Generate Now**
12. → `[data-media-view] img` is visible

</details>

<details><summary><code>learn.media-menu</code> (edge) The studios stay inside a phone</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: phone · effect: none

1. Open the page *new audio*
2. → the link **Documents** is inside the window and nothing covers it
3. → the button **Copy request** is visible
4. → the text of `.learn-generation-action-bar button` is not cut off
5. Open the page *new whiteboard*
6. → the text of `.learn-generation-action-bar button` is not cut off

</details>

<details><summary><code>learn.rating-typed-text</code> (edge) A typed text survives a reload, and a press on a thumb does not throw it away</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: publish

1. Open the page *a topic*
2. Press `[data-section=summary] [data-rating-more]`
3. Type into the field **Optional details…**: `Half a thought`
4. Reload the page
5. → `.learn-rating-form` is not visible
6. Press `[data-section=summary] [data-rate='1']`
7. → `[data-section=summary] [data-rating-status]` says `You have typed a text.`
8. → the field **Optional details…** holds `Half a thought`
9. → 0 request(s) went to the publication service since the page was opened
10. Press the button **Send feedback**
11. → `[data-section=summary] [data-rating-status]` says `Sent. Thank you.`
12. → what went to the publication service contains `Half a thought`

</details>

<details><summary><code>learn.rating-no-service</code> (edge) A site without an AI service has the same bar, and says that nobody receives an answer</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop, phone · effect: none

The public template has no AI service.

1. Open the page *a topic*
2. → `[data-section=summary] .learn-rating` says `Was This Helpful?`
3. Press `[data-section=summary] [data-rate='1']`
4. → `[data-section=summary] [data-rating-status]` says `This site cannot receive answers at the moment. Nothing was sent.`
5. → there are 0 of `[data-rate][aria-pressed=true]`
6. Press `[data-section=summary] [data-rating-more]`
7. → the button **Very good (+4)** is visible
8. → `[data-section=summary] [data-rating-status]` says `Nothing was sent.`

</details>

<details><summary><code>learn.link-to-hidden-content</code> (edge) A link to a part whose text is hidden shows the text</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *a topic*
2. Press `[data-section=glossary] [data-collapse]`
3. → `[data-section=glossary] .learn-prose` is not visible
4. Press `.learn-contents > summary`
5. Press `.learn-contents [data-toc-section=glossary]`
6. → `[data-section=glossary] .learn-prose` is visible
7. → `[data-section=glossary] [data-collapse]` says `Hide content`

</details>

<details><summary><code>learn.link-to-a-version</code> (edge) A link to one of many versions opens it</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop, phone · effect: none

1. Open the page *an old version*
2. → `#text-text-40[open]` says `Leaf 40 has five points.`
3. → `#text-text-40 > summary` is inside the window and nothing covers it
4. → there are 1 of `.learn-versions details[open]`

</details>

<details><summary><code>learn.topic-link-to-hidden</code> (edge) A link to a part that the reader has switched off still shows it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *a part that is switched off*
2. → the heading **Feynman Explanation…** is inside the window and nothing covers it
3. Reload the page
4. → the heading **Feynman Explanation…** is inside the window and nothing covers it

</details>

<details><summary><code>learn.section-again</code> (edge) The same section again: the reader is asked, and both drafts stay</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *a topic*
2. Press `[data-options]`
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
2. Press `[data-options]`
3. Press `[data-section-ai-run]`
4. → `[data-section-ai-status]` says `AI draft ready`
5. Press the button **Edit section**
6. Type into `.learn-section[data-state=ai-draft] [name=body]`: `My own words`
7. Press `[data-options]`
8. → `.learn-message` says `Save or cancel your edit first`
9. Press the button **Save changes**
10. → `.learn-section[data-state=ai-draft] .learn-prose` says `My own words`
11. Reload the page
12. → `.learn-section[data-state=ai-draft] .learn-prose` says `My own words`
13. Press the button **Delete AI draft…**
14. → `.learn-message` says `The published text is shown`
15. → `.learn-section[data-state=ai-draft]` is not visible

</details>

<details><summary><code>learn.overview-again</code> (edge) The overview again with the same press: the reader is asked, both drafts stay, and one press leads to the way out</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *a topic*
2. Press `[data-section=summary] [data-generate]`
3. → `[data-section=summary] [data-section-ai-status]` says `AI draft ready`
4. Press `[data-section=summary] [data-generate]`
5. → “You already made this” is visible
6. → 1 request(s) went to the chat service since the page was opened
7. Press the button **Make another version**
8. → `[data-section=summary] .learn-drafts-shown` says `Draft 2`
9. Reload the page
10. → `[data-section=summary] .learn-drafts-shown` says `Draft 1`
11. Press `[data-section=summary] [data-publish-draft]`
12. → `[data-section=summary] [data-publication-box]` is visible
13. → `[data-section=summary] [data-section-ai-settings]` is not visible

</details>

<details><summary><code>learn.explore-nothing</code> (edge) Nothing is found: no answer is made up, and a new topic can be started</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *a topic*
2. Type into the field **Explore a topic**: `What is a volcano?`
3. Choose `Research` in the field **Mode**
4. Press the button **Explore →**
5. → `[data-topic-search]` says `AI Learn has nothing about this yet`
6. → `[data-topic-search]` says `No record has “volcano”`
7. → 0 request(s) went to the chat service since the page was opened
8. Press the link **Create a topic**
9. → `[data-record-brief]` holds `What is a volcano?`
10. → 0 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.address-of-a-form</code> (edge) A form takes a kind and a record from its address, and a source its web address</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic, by a link with more*
2. Type into the field **Creation brief…**: `Explain gradient descent`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. → 1 request(s) went to the chat service since the page was opened
6. → what went to the chat service contains `Explain gradient descent`
7. → what went to the chat service does not contain `kite`
8. Open the page *new source, by a link with its address*
9. → `[data-generation-context-url]` is visible
10. → `[data-generation-context-url]` holds `https://example.org/kite`

</details>

<details><summary><code>learn.explore-empty</code> (edge) An empty field is refused, and Escape closes the list of questions</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *a topic*
2. Press the button **Explore →**
3. → there are 0 of `[data-topic-search] .learn-explore-title`
4. Type into the field **Explore a topic**: `bayesian`
5. Press the key `Enter`
6. → `[data-topic-search]` says `Bayesian Regression`

</details>

<details><summary><code>learn.explore-no-service</code> (edge) Without an AI service there is only the search</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop, phone · effect: none

The public template has no AI service.

1. Open the page *a topic*
2. → the field **Mode** is not visible
3. Type into the field **Explore a topic**: `How do Gaussian processes give uncertainty?`
4. Press the button **Explore →**
5. → `[data-topic-search]` says `Gaussian Processes`
6. → the button **Research this question** is not visible

</details>

<details><summary><code>learn.list-nothing</code> (edge) Nothing is found in a list: the topic can be started with the question</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *topics*
2. Type into the searchbox **Explore topics**: `What is a volcano?`
3. → `[data-explorer-status]` says `No topic is about “What is a volcano?” yet.`
4. → there are 0 of `.learn-topic-row`
5. → the link **Create a topic** is inside the window and nothing covers it
6. Press the link **Create a topic**
7. → `[data-record-brief]` holds `What is a volcano?`

</details>

<details><summary><code>learn.list-address</code> (edge) The address of a source in another version, then one that is new</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

Nobody describes a source a second time because its address says stable instead of 1.9.

1. Open the page *sources*
2. Type into the searchbox **Explore sources**: `https://scikit-learn.org/stable/modules/linear_model.html`
3. → `[data-explorer-status]` says `One source is nearly the same`
4. → `.learn-topic-row` says `scikit-learn: Linear Models`
5. Type into the searchbox **Explore sources**: `https://trees.example/oak`
6. → `[data-explorer-status]` says `This address is not one of the sources yet.`
7. Press the link **Create a source**
8. → `[data-generation-context-url]` holds `https://trees.example/oak`

</details>

<details><summary><code>learn.answer-no-service</code> (edge) A site without an AI service: the question can be copied</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop, phone · effect: none

The public template has no AI service.

1. Open the page *a topic*
2. → `[data-section=continue-learning] .learn-answer-ask` is not visible
3. Press `:nth-match(.learn-question, 1)`
4. → `.learn-answer` says `This site has no AI service`
5. Press the button **Copy question**
6. → the clipboard holds `About this page:`

</details>

<details><summary><code>learn.publish-refused</code> (failure) GitHub refuses the publication: the draft stays and the button says why</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: publish

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. Type into `[data-publication-credit]`: `sample:refuse`
6. Press the button **Open pull request**
7. → `[data-record-publication-status]` says `Publication failed; this draft is still local.`
8. → the button **Open pull request** cannot be used
9. → the keyboard is in the button **Save as file**
10. → `[data-studio-status]` says `Refused`
11. → `[data-record-result]` says `Gradient descent, draft`

</details>

<details><summary><code>learn.the-box-is-not-in-a-copied-page</code> (failure) Copy page leaves out what the author has not published</summary>

`_sphinx_ai_learn` · sites: learn · windows: desktop · effect: model

Copy page, and a question about the page, took the private wish along.

1. Open the page *a topic*
2. Press `[data-section=summary] [data-options]`
3. Type into `[data-section=summary] [data-section-ai-instructions]`: `For my sister Ada`
4. Press `[data-section=summary] [data-section-ai-run]`
5. → `[data-section=summary] [data-section-ai-status]` says `AI draft ready`
6. → `[data-section=summary] [data-publication-instruction]` says `For my sister Ada`
7. Press the button **Copy page as Markdown**
8. → the clipboard holds `# Bayesian Regression`
9. → the clipboard holds something, and `my sister` is not in it
10. → the clipboard holds something, and `What is published with this` is not in it

</details>

<details><summary><code>learn.a-file-instead</code> (failure) GitHub refuses a text: the box says so, and the same text goes out as a file</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: publish

A person on a laptop and a team on an intranet had no way from a draft into their site.

1. Open the page *a topic*
2. Press `[data-section=summary] [data-options]`
3. Press `[data-section=summary] [data-section-ai-run]`
4. → `[data-section=summary] [data-section-ai-status]` says `AI draft ready`
5. → `[data-section=summary] [data-publication-target]` says `opens a`
6. Type into `[data-section=summary] [data-publication-credit]`: `sample:refuse`
7. Press `[data-section=summary] [data-section-ai-publish]`
8. → `[data-section=summary] [data-publication-target]` says `Save the file: the owner of the site`
9. → `[data-section=summary] [data-section-ai-publish]` cannot be used
10. Press `[data-section=summary] [data-publication-save]`
11. → a file named `.*-summary.json` was saved
12. → `[data-section=summary] [data-section-ai-publication-status]` says `Saved as`
13. → `[data-section=summary] [data-section-ai-publication-status]` is inside the window and nothing covers it
14. → `[data-section=summary] [data-publication-save].learn-primary` is visible
15. → `[data-section=summary] [data-section-ai-publish].learn-primary` is not visible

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

<details><summary><code>learn.offline-says-so</code> (failure) No connection: the studio says that, and not a message of the browser</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *new topic*
2. Let the chat service answer `offline`
3. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
4. Press the button **Generate Now**
5. → `[data-generation-status-message]` says `The connection broke before an answer came. Your request may have arrived.`
6. → `[data-generation-status-message]` does not say `Failed to fetch`
7. → `[data-studio-status]` says `Ready`
8. → the field **Creation brief…** holds `Explain gradient descent`
9. → the keyboard is in the button **Generate Now**

</details>

<details><summary><code>learn.service-goes-away</code> (failure) The AI service stops answering: the studio says that, its head too, and it comes back by itself</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *new topic*
2. → `[data-studio-status]` says `Ready`
3. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
4. Let the any service answer `offline`
5. Press the button **Generate Now**
6. → `[data-generation-status-message]` says `The AI service does not answer. It may still be starting.`
7. → `[data-studio-status]` says `Unreachable`
8. → `[data-studio-status]` does not say `Ready`
9. → the field **Creation brief…** holds `Explain gradient descent`
10. → the keyboard is in the button **Generate Now**
11. Let every service answer normally again
12. Switch the internet connection off
13. Switch the internet connection on
14. → `[data-studio-status]` says `Ready`
15. Press the button **Generate Now**
16. → `[data-record-result]` says `Gradient descent, draft`

</details>

<details><summary><code>learn.cancel</code> (failure) Cancel while the AI service is silent: it ends at once, and the form and the keyboard stay</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Let the any service answer `silent`
4. Press the button **Generate Now**
5. Press `[data-record-cancel]`
6. → `[data-generation-status-message]` says `Generation cancelled.`
7. → the field **Creation brief…** holds `Explain gradient descent`
8. → the keyboard is in the button **Generate Now**

</details>

<details><summary><code>learn.service-not-for-this-site</code> (failure) The AI service does not allow this site: the studio says who has to change that</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new document*
2. Let the any service answer `refused`
3. Reload the page
4. Press the radio **Bayesian Regression…**
5. Press the button **Generate Now**
6. → `[data-generation-status-message]` says `not open to this site. Nothing was sent.`
7. Open the page *new topic*
8. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
9. Press the button **Generate Now**
10. → `[data-generation-status-message]` says `its owner has to add 127.0.0.1`

</details>

<details><summary><code>learn.document-cut</code> (failure) The model stopped in the middle of a document: the reader is told so, also after a reload</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new document*
2. Press the button **Try a different model**
3. Press the menuitem **demo/short…**
4. Press the radio **Bayesian Regression…**
5. Press the button **Generate Now**
6. → `[data-generation-status-message]` says `The document stopped at the length limit, so its end is missing. It is saved in this browser.`
7. → `[data-media-view]` says `of the test model.`
8. Reload the page
9. → `[data-media-state]` says `Its end is missing`
10. → `[data-generation-library]` says `Its end is missing`

</details>

<details><summary><code>learn.document-no-text</code> (failure) The model used its whole budget for thinking and wrote no document</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new document*
2. Press the button **Try a different model**
3. Press the menuitem **demo/thinker…**
4. Press the radio **Bayesian Regression…**
5. Press the button **Generate Now**
6. → `[data-generation-status-message]` says `used the whole length limit for thinking and wrote no text. Choose another model.`
7. → `[data-media-result]` is not visible
8. → the keyboard is in the button **Generate Now**

</details>

<details><summary><code>learn.media-refused</code> (failure) The service refuses: the reader hears why and keeps the form and the last result</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new document*
2. Press the radio **Bayesian Regression…**
3. Press the button **Generate Now**
4. → `[data-media-result]` says `Bayesian Regression`
5. Type into the field **Title**: `Second try`
6. Let the documents service answer `503`
7. Press the button **Generate Now**
8. → `[data-generation-status-message]` says `The document was not made: HTTP 503 from the test.`
9. → `[data-media-result]` says `Bayesian Regression`
10. → the field **Title** holds `Second try`
11. Let every service answer normally again
12. Press the button **Generate Now**
13. → `[data-media-result]` says `Second try`

</details>

<details><summary><code>learn.audio-lost-answer</code> (failure) The answer to an accepted request gets lost: the second press finds the same job</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new audio*
2. Press the radio **Bayesian Regression…**
3. Let the speech service answer `lost`
4. Press the button **Generate Now**
5. → `[data-generation-status-message]` says `The audio was not made`
6. Let every service answer normally again
7. Press the button **Generate Now**
8. → `[data-media-view] audio` is visible
9. → `[data-generation-library-status]` says `1 audio shown`

</details>

<details><summary><code>learn.media-not-saved</code> (failure) The browser stores nothing: the reader is told while the result is still there</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new document*
2. Let the browser refuse its database from now on, as some private windows do
3. Reload the page
4. Press the radio **Bayesian Regression…**
5. Press the button **Generate Now**
6. → `[data-generation-status-message]` says `This browser did not save it. Copy or download it before you leave the page.`
7. → `[data-media-result]` says `Not saved: gone when you leave this page`
8. Press the button **Download**
9. → a file named `bayesian-regression.md` was saved

</details>

<details><summary><code>learn.rating-lost-reply</code> (failure) The reply is lost: the answer can be sent again and counts once</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: publish

1. Open the page *a topic*
2. Let the publication service answer `lost`
3. Press `[data-section=summary] [data-rate='1']`
4. → `[data-section=summary] [data-rating-status]` says `It is not certain that your answer arrived.`
5. Let every service answer normally again
6. Reload the page
7. → `[data-section=summary] [data-rating-status]` says `it counts once.`
8. → there are 1 of `[data-rate][aria-pressed=true]`
9. Press `[data-section=summary] [data-rate='1']`
10. → `[data-section=summary] [data-rating-status]` says `Sent. Thank you.`

</details>

<details><summary><code>learn.rating-refused</code> (failure) GitHub refuses the site's key: the reader is told, and no button pretends</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: publish

1. Open the page *a topic*
2. Press `[data-section=summary] [data-rating-more]`
3. Press the button **No (-2)**
4. Type into the field **Optional details…**: `sample:refuse`
5. Press the button **Send feedback**
6. → `[data-section=summary] [data-rating-status]` says `This site cannot receive answers at the moment. Nothing was sent.`
7. → `.learn-rating-form` is visible
8. → there are 0 of `[data-rate][aria-pressed=true]`

</details>

<details><summary><code>learn.section-cut</code> (failure) A section whose end is missing is not published until the reader completes it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: publish

1. Open the page *a topic*
2. Press `[data-options]`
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

<details><summary><code>learn.answer-fails</code> (failure) No model answers: the question stays and can be asked again</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *a topic*
2. Let the chat service answer `503`
3. Press `[data-section=continue-learning] :nth-match(.learn-question, 2)`
4. → `.learn-answer [role=alert]` is visible
5. Press `.learn-answer >> text=Copy question`
6. → the clipboard holds `How is a prior distribution chosen`
7. Let every service answer normally again
8. Press the button **Try again**
9. → `.learn-answer h1` is visible

</details>

<details><summary><code>learn.questions-fails</code> (failure) A wrong number asks nobody, and a failure is said</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *a topic*
2. Type into the field **How many (1 to 100)**: `101`
3. Press the button **Generate questions**
4. → `.learn-section-content > [role=status]` says `Enter a whole number from 1 to 100.`
5. → 0 request(s) went to the chat service since the page was opened
6. Type into the field **How many (1 to 100)**: `5`
7. Let the chat service answer `503`
8. Press the button **Generate questions**
9. → `.learn-section-content > [role=status]` says `Nothing was added. You can try again.`
10. → the button **Generate questions** can be used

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
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. Type into `[data-publication-credit]`: `@TOKEN@`
6. Press the button **Open pull request**
7. → `[data-record-publication-status]` says `looks like it holds a GitHub token`
8. → `[data-record-result]` says `Gradient descent, draft`

</details>

<details><summary><code>learn.secret-in-rating</code> (hostile) A key in the text of a rating is refused, and the text stays</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: publish

1. Open the page *a topic*
2. Press `[data-section=summary] [data-rating-more]`
3. Press the button **No (-2)**
4. Type into the field **Optional details…**: `my key @TOKEN@`
5. Press the button **Send feedback**
6. → `[data-section=summary] [data-rating-status]` says `looks like it holds a GitHub token`
7. → the field **Optional details…** holds `my key`

</details>

<details><summary><code>learn.answer-hostile</code> (hostile) What a model writes stays text</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *a topic*
2. Press `[data-section=continue-learning] [data-options]`
3. Press `[data-section-ai-panel]:not([hidden]) [aria-label='Try a different model']`
4. Press the menuitem **demo/hostile…**
5. Press `[data-section=continue-learning] :nth-match(.learn-question, 2)`
6. → `.learn-answer-turn` says `End of the answer.`
7. → there are 0 of `.learn-answer-turn img`
8. → there are 0 of `.learn-answer-turn a`

</details>
