# What is tested: learn

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/learn.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>learn.explore</code> (normal) Find a topic in the catalogue</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *topics*
2. Type into the searchbox **Search**: `gaussian`
3. Press the key `Enter`
4. → `section#topics` says `1 topic matches “gaussian”`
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

<details><summary><code>learn.rating</code> (normal) Say whether a text was helpful: the first press sends nothing, the second one does</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: publish

1. Open the page *a topic*
2. Press the button **Not helpful**
3. → 0 request(s) went to the publication service since the page was opened
4. Type into the field **What was missing or wrong?…**: `An example.`
5. → `[data-rating-place]` says `becomes public in`
6. → the button **Send to the maintainers (public)** is inside the window and nothing covers it
7. Press the button **Send to the maintainers (public)**
8. → `[data-rating-status]` says `Sent.`
9. → 1 request(s) went to the publication service since the page was opened
10. → what went to the publication service contains `An example.`
11. → `.learn-rating-form` is not visible
12. → the keyboard is in `[data-rate='-1']`
13. Reload the page
14. → there are 1 of `[data-rate][aria-pressed=true]`
15. → the button **Helpful** cannot be used
16. → the button **Not helpful** cannot be used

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

<details><summary><code>learn.filter</code> (normal) More search options: a category, then reset</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *topics*
2. Press the button **More search options**
3. Choose `Machine Learning` in the field **Category…**
4. Press `[data-explorer-search]`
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

<details><summary><code>learn.topic-order</code> (normal) Every topic has one order: its texts, its media, the prompts with their texts, and how to go on</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *a topic*
2. → `:nth-match(article h2, 1)` says `Summary`
3. → `:nth-match(article h2, 2)` says `What is Bayesian regression?`
4. → `:nth-match(article h2, 7)` says `Media`
5. → `:nth-match(article h2, 8)` says `Topic Prompts`
6. → `:nth-match(article h2, 9)` says `Skills`
7. → `:nth-match(article h2, 10)` says `Continue Learning`
8. → `:nth-match(.learn-group h3, 1)` says `Explain it Like I'm 14`
9. → `:nth-match(.learn-group h3, 4)` says `Glossary`
10. → the heading **Tweets…** is not visible
11. → the heading **Open Problems…** is not visible
12. → the button **Feynman Explanation** is not visible
13. Press `.learn-contents a:has-text('Topic Prompts')`
14. → the address contains `topic-prompts`
15. → `details[data-prompt-controls] summary` is inside the window and nothing covers it
16. Press `.learn-contents a:has-text('Glossary')`
17. → the address contains `glossary`
18. → the heading **Glossary…** is inside the window and nothing covers it

</details>

<details><summary><code>learn.below-a-text</code> (normal) Below a text: its sources, who wrote it, and nothing else in the way</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *a topic*
2. → `[data-section=summary] .learn-sources` says `1.1.10. Bayesian Regression`
3. → `[data-section=summary] .learn-byline` says `Written by AI`
4. → `[data-section=summary] .learn-byline` does not say `names no source`
5. → `[data-section=what-is-bayesian-regression] .learn-byline` says `It names no source`
6. → the button **Write a new version** is not visible
7. → “Contributed by” is not visible
8. Press `[data-section=summary] .learn-more > summary`
9. → `[data-section=summary] [data-generate]` is inside the window and nothing covers it

</details>

<details><summary><code>learn.earlier-version</code> (normal) Read the text that stood there before</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *a topic*
2. Press `[data-section=summary] .learn-more > summary`
3. → `[data-section=summary] .learn-version ol, [data-section=summary] .learn-version p` is not visible
4. Press `[data-section=summary] .learn-version > summary`
5. → `[data-section=summary] .learn-version` says `Earlier version of 2026-09-19`
6. → `[data-section=summary] .learn-version` says `Bayesian linear regression places probability`

</details>

<details><summary><code>learn.topic-missing-written</code> (normal) Press the name of a text that nobody has written: it is written where it will stand</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *a topic*
2. → there are 0 of `[data-section=conceptual-simplification]`
3. Press the button **Conceptual Simplification**
4. → the keyboard is in the heading **Conceptual Simplification…**
5. → `[data-section=conceptual-simplification] [data-section-ai-run]` is inside the window and nothing covers it
6. Press `[data-section=conceptual-simplification] [data-section-ai-run]`
7. → `[data-section=conceptual-simplification] .learn-prose` says `of the test model.`
8. → `[data-section=conceptual-simplification] [data-state-label]` says `AI draft`
9. → `:nth-match(.learn-group h3, 5)` says `Conceptual Simplification`
10. Reload the page
11. → `[data-section=conceptual-simplification] .learn-prose` says `of the test model.`
12. Press `.learn-parts button:has-text('your draft')`
13. → the keyboard is in the heading **Conceptual Simplification…**
14. Press the button **Delete AI draft…**
15. → there are 0 of `[data-section=conceptual-simplification]`
16. → the keyboard is in the button **Conceptual Simplification**

</details>

<details><summary><code>learn.topic-missing-given-up</code> (normal) Open the form of a missing text and close it again: the page is as before</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *a topic*
2. Press the button **Conceptual Simplification**
3. → `[data-section=conceptual-simplification] [data-section-ai-panel]` is visible
4. Press `[data-section=conceptual-simplification] [data-section-ai-close]`
5. → there are 0 of `[data-section=conceptual-simplification]`
6. → the keyboard is in the button **Conceptual Simplification**
7. → the button **Conceptual Simplification** is inside the window and nothing covers it

</details>

<details><summary><code>learn.topic-missing-medium</code> (normal) Press the name of a medium that nobody has made: its studio opens with this topic</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *a topic*
2. Press `.learn-parts a:has-text('Whiteboard')`
3. → the address contains `whiteboards/new.html?mode=topic`
4. → `main` says `Bayesian Regression`
5. Go back in the browser
6. → `.learn-parts a:has-text('Document')` is visible

</details>

<details><summary><code>learn.topic-switches</code> (normal) Switch a prompt off and another on: the topic page follows, also the next time</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *a topic*
2. → the button **Feynman Explanation** is not visible
3. → `[data-prompt-toggle=feynman-explanation]` is not visible
4. Press `details[data-prompt-controls] summary`
5. → `details[data-prompt-controls] summary` says `5 of 13 on`
6. → the heading **Explain it Like I'm 14…** is visible
7. Press `label:has([data-prompt-toggle=eli14])`
8. → `details[data-prompt-controls] summary` says `4 of 13 on`
9. → the heading **Explain it Like I'm 14…** is not visible
10. Press `label:has([data-prompt-toggle=feynman-explanation])`
11. → `details[data-prompt-controls] summary` says `5 of 13 on`
12. → `.learn-prompt-toggle-row:has([data-prompt-toggle=feynman-explanation])` says `not written yet`
13. → `.learn-prompt-toggle-row:has([data-prompt-toggle=glossary])` does not say `not written yet`
14. → the button **Feynman Explanation** is visible
15. Reload the page
16. → the button **Feynman Explanation** is visible
17. → the heading **Explain it Like I'm 14…** is not visible
18. → `.learn-contents a:has-text("Explain it Like I'm 14")` is not visible

</details>

<details><summary><code>learn.topic-with-media</code> (normal) A topic with a video but no text: each part has its place, and a prompt that came later is there</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop, phone · effect: none

The records of this site were written before its prompts.

1. Open the page *a topic with videos*
2. → `:nth-match(article h2, 1)` says `Summary`
3. → `[data-section=summary] [data-generate]` is visible
4. → `:nth-match(article h2, 2)` says `Media`
5. → `:nth-match(.learn-group h3, 1)` says `Video`
6. → `.learn-parts a:has-text('Video')` is not visible
7. → `.learn-parts a:has-text('Audio')` is visible
8. → `:nth-match(article h2, 3)` says `Topic Prompts`
9. → the button **Glossary** is visible
10. → the button **Feynman Explanation** is not visible
11. → `:nth-match(article h2, 5)` says `Continue Learning`
12. → `[data-section=continue-learning] [data-generate]` is visible

</details>

<details><summary><code>learn.source-missing</code> (normal) A source names at its end what nobody has written about it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *a source*
2. → `:nth-match(article h2, 1)` says `Overview`
3. → `:nth-match(article h2, 3)` says `Not written yet`
4. Press the button **Key Points**
5. → the keyboard is in the heading **Key Points…**
6. → `[data-section=key-points] [data-section-ai-run]` is inside the window and nothing covers it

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
2. Press `.learn-more > summary`
3. Press `[data-generate]`
4. Press `[data-section-ai-run]`
5. → `[data-section-ai-status]` says `AI draft ready`
6. → 1 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.section-desk</code> (normal) A section gets its desk when it is opened, and two can be written side by side</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *a topic*
2. → there are 0 of `[data-section-ai-panel]`
3. Press `[data-section=summary] .learn-more > summary`
4. Press `[data-section=summary] [data-generate]`
5. → `[data-section=summary] h4` says `Generate Summary`
6. Press `[data-section=glossary] .learn-more > summary`
7. Press `[data-section=glossary] [data-generate]`
8. → there are 2 of `[data-section-ai-panel]`
9. Press `[data-section=summary] [data-section-ai-run]`
10. Press `[data-section=glossary] [data-section-ai-run]`
11. → `[data-section=summary] [data-section-ai-status]` says `AI draft ready`
12. → `[data-section=glossary] [data-section-ai-status]` says `AI draft ready`
13. → 2 request(s) went to the chat service since the page was opened
14. Reload the page
15. → there are 0 of `[data-section-ai-panel]`
16. → `[data-section=summary] [data-state-label]` says `AI draft`
17. → `[data-section=glossary] [data-state-label]` says `AI draft`

</details>

<details><summary><code>learn.section-desk-first</code> (normal) The form for a text starts with what a draft needs: the text box and the button are in one window</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *a topic*
2. Press `[data-section=glossary] .learn-more > summary`
3. Press `[data-section=glossary] [data-generate]`
4. → the keyboard is in `[data-section=glossary] [data-section-ai-instructions]`
5. → `[data-section=glossary] [data-section-ai-instructions]` is inside the window and nothing covers it
6. → `[data-section=glossary] [data-section-ai-run]` is inside the window and nothing covers it

</details>

<details><summary><code>learn.section-lists</code> (normal) A list is a list: published, in a draft, and after going back to the published text</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *a topic*
2. → there are 5 of `[data-section=continue-learning] .learn-prose li`
3. Press `[data-section=continue-learning] .learn-more > summary`
4. Press `[data-section=continue-learning] [data-generate]`
5. Press `[data-section=continue-learning] [data-section-ai-run]`
6. → `[data-section=continue-learning] [data-section-ai-status]` says `AI draft ready`
7. Press `[data-section=continue-learning] [data-edit]`
8. Type into `[data-section=continue-learning] [name=body]`: `- one
- two

End`
9. Press `[data-section=continue-learning] [data-ai-edit] [type=submit]`
10. → there are 2 of `[data-section=continue-learning] .learn-prose li`
11. Choose `Published text` in `[data-section=continue-learning] .learn-drafts-shown select`
12. → there are 5 of `[data-section=continue-learning] .learn-prose li`

</details>

<details><summary><code>learn.overview-draft</code> (normal) Write an overview of the whole topic</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *a topic*
2. Press `[data-overview-generate]`
3. Press `[data-overview-run]`
4. → `[data-overview-status]` says `AI overview ready`
5. → 1 request(s) went to the chat service since the page was opened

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

<details><summary><code>learn.rating-not-now</code> (edge) An answer that is not sent stays in the browser with its text</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *a topic*
2. Press the button **Helpful**
3. Type into the field **What helped you?…**: `The picture.`
4. Reload the page
5. → there are 1 of `[data-rate][aria-pressed=true]`
6. → `.learn-rating-form` is not visible
7. Press the button **Helpful**
8. → the field **What helped you?…** holds `The picture.`
9. Press the button **Not now**
10. → `[data-rating-status]` says `Nothing was sent.`
11. → the keyboard is in `[data-rate='1']`
12. Press the button **Helpful**
13. Press the button **Helpful**
14. → `[data-rating-status]` says `Your answer is removed.`
15. → there are 0 of `[data-rate][aria-pressed=true]`

</details>

<details><summary><code>learn.topic-link-to-hidden</code> (edge) A link leads to a part that is switched off, or to its name when nobody has written it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *a part that is switched off*
2. → the keyboard is in the button **Feynman Explanation**
3. → the button **Feynman Explanation** is inside the window and nothing covers it
4. Reload the page
5. → the keyboard is in the button **Feynman Explanation**
6. Press `details[data-prompt-controls] summary`
7. Press `label:has([data-prompt-toggle=glossary])`
8. → the heading **Glossary…** is not visible
9. Open the page *topics*
10. Open the page *the glossary of a topic*
11. → the heading **Glossary…** is inside the window and nothing covers it

</details>

<details><summary><code>learn.section-again</code> (edge) The same section again: the reader is asked, and both drafts stay</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *a topic*
2. Press `.learn-more > summary`
3. Press `[data-generate]`
4. Press `[data-section-ai-run]`
5. → `[data-section-ai-status]` says `AI draft ready`
6. Press `[data-section-ai-run]`
7. → “You already made this” is visible
8. → 1 request(s) went to the chat service since the page was opened
9. Press the button **Make another version**
10. → `.learn-drafts-shown` says `Draft 2`
11. → `.learn-drafts-shown` says `Draft 1`
12. → 2 request(s) went to the chat service since the page was opened
13. Reload the page
14. → `.learn-drafts-shown` says `Draft 2`
15. → `.learn-drafts-shown` says `Draft 1`
16. → `.learn-section[data-state=ai-draft] [data-state-label]` says `AI draft`

</details>

<details><summary><code>learn.section-edit</code> (edge) An edit is not closed by another button, and it is saved</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *a topic*
2. Press `.learn-more > summary`
3. Press `[data-generate]`
4. Press `[data-section-ai-run]`
5. → `[data-section-ai-status]` says `AI draft ready`
6. Press the button **Edit section**
7. Type into `.learn-section[data-state=ai-draft] [name=body]`: `My own words`
8. Press `[data-generate]`
9. → `.learn-message` says `Save or cancel your edit first`
10. Press the button **Save changes**
11. → `.learn-section[data-state=ai-draft] .learn-prose` says `My own words`
12. Reload the page
13. → `.learn-section[data-state=ai-draft] .learn-prose` says `My own words`
14. Press the button **Delete AI draft…**
15. → `.learn-message` says `The published text is shown`
16. → `.learn-section[data-state=ai-draft]` is not visible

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
3. Type into `[data-publication-credit]`: `sample:refuse`
4. Press the button **Generate Now**
5. → `[data-record-result]` says `Gradient descent, draft`
6. Press the button **Open pull request**
7. → `[data-record-publication-status]` says `Publication failed; this draft is still local.`
8. → the button **Open pull request** cannot be used
9. → `[data-studio-status]` says `Refused`
10. → `[data-record-result]` says `Gradient descent, draft`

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
2. Press the button **Helpful**
3. → `[data-rating-place]` says `becomes public in`
4. Let the publication service answer `lost`
5. Press the button **Send to the maintainers (public)**
6. → `[data-rating-status]` says `it counts once.`
7. Let every service answer normally again
8. Press the button **Send to the maintainers (public)**
9. → `[data-rating-status]` says `Sent.`

</details>

<details><summary><code>learn.rating-refused</code> (failure) GitHub refuses the site's key: the answer stays, and no button pretends</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: publish

1. Open the page *a topic*
2. Press the button **Not helpful**
3. Type into the field **What was missing or wrong?…**: `sample:refuse`
4. Press the button **Send to the maintainers (public)**
5. → `[data-rating-status]` says `This site cannot receive answers at the moment`
6. → `.learn-rating-form` is not visible
7. → there are 1 of `[data-rate][aria-pressed=true]`

</details>

<details><summary><code>learn.section-cut</code> (failure) A section whose end is missing is not published until the reader completes it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: publish

1. Open the page *a topic*
2. Press `.learn-more > summary`
3. Press `[data-generate]`
4. Press `[data-section-ai-panel]:not([hidden]) [aria-label='Try a different model']`
5. Press the menuitem **demo/short…**
6. Press `[data-section-ai-run]`
7. → `[data-section-ai-status]` says `its end is missing`
8. → `.learn-drafts-shown` says `the end is missing`
9. Press `[data-section-ai-publish]`
10. → `[data-section-ai-status]` says `This draft is not sent`
11. → 0 request(s) went to the publication service since the page was opened
12. Press the button **Edit section**
13. Type into `.learn-section[data-state=ai-draft] [name=body]`: `A complete text.`
14. Press the button **Save changes**
15. → `.learn-drafts-shown` does not say `the end is missing`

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

<details><summary><code>learn.secret-in-rating</code> (hostile) A key in the text of a rating is refused, and the text stays</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: publish

1. Open the page *a topic*
2. Press the button **Not helpful**
3. Type into the field **What was missing or wrong?…**: `my key @TOKEN@`
4. Press the button **Send to the maintainers (public)**
5. → `[data-rating-status]` says `looks like it holds a GitHub token`
6. → the field **What was missing or wrong?…** holds `my key`

</details>
