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
3. Press `[data-form-line=model] > summary`
4. Press the button **Try a different model**
5. Press the menuitem **writer · Empty AI…**
6. → `[data-studio-status-line]` says `from Empty AI`
7. → `[data-studio-status-line]` does not say `does not list`

</details>

<details><summary><code>learn.generate-topic</code> (normal) Write a topic draft, copy it, save it as a file, delete it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new topic*
2. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
3. Press the button **Generate draft**
4. → `[data-record-result]` says `Gradient descent, draft`
5. → 1 request(s) went to the chat service since the page was opened
6. Press the button **Copy text**
7. → the clipboard holds `Gradient descent, draft`
8. Press the button **Save as file**
9. → a file named `.*json` was saved
10. Press the button **Delete draft…**
11. → `[data-record-result]` is not visible

</details>

<details><summary><code>learn.entry-draft-is-read-and-changed</code> (normal) The answer of a model is shown as a page shows it, changed in plain fields, and made once more</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new topic*
2. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
3. Press the button **Generate draft**
4. → `[data-record-result-preview]` says `A model learns with it by small steps.`
5. → there are 3 of `[data-record-result-preview] ol > li`
6. → `[data-draft-parts-said]` says `You can send the overview alone.`
7. Press `[data-record-edit-open]`
8. → `[data-record-result-preview]` is not visible
9. Type into `[data-record-edit] [name=title]`: `Small steps`
10. Type into `[data-record-edit-part]`: `It goes down.`
11. → `[data-record-another]` is not visible
12. Press the button **Generate draft**
13. → `[data-generation-status-message]` says `Save or cancel your edit first.`
14. → 1 request(s) went to the chat service since the page was opened
15. Press the button **Save changes**
16. → `[data-record-result-title]` says `Small steps`
17. → `[data-record-result-preview]` says `It goes down.`
18. → `[data-record-result-badge]` says `AI draft, changed by you`
19. Reload the page
20. → `[data-record-result-title]` says `Small steps`
21. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
22. Press `[data-record-another]`
23. → `[data-record-result-title]` says `Gradient descent, draft`
24. → 2 request(s) went to the chat service since the page was opened
25. → `[data-generation-library-status]` says `2 topic drafts`

</details>

<details><summary><code>learn.look-further</code> (normal) Below a draft stand the pages of this site about it, and the searches that the site chose</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new topic*
2. → `[data-look-further]` is not visible
3. Type into `[data-form-title]`: `Bayesian Regression`
4. Type into the field **What do you want?…**: `Explain it to a beginner`
5. Press the button **Generate draft**
6. → `[data-look-here]` says `Bayesian Regression (the same title) ·`
7. → `[data-look-away]` says `Search for “Bayesian Regression”: Films ↗ · Birds ↗`
8. → there are 1 of `[data-look-links] a[href='https://films.example/find?q=Bayesian%20Regression'][target=_blank]`
9. → there are 1 of `[data-look-further] a[href$='sources/new.html']`
10. Press `[data-record-edit-open]`
11. Type into `[data-record-edit] [name=title]`: `Zebra & crossing`
12. Press the button **Save changes**
13. → `[data-look-here]` says `nothing about this yet.`
14. → there are 1 of `[data-look-links] a[href='https://birds.example/Zebra%20%26%20crossing']`

</details>

<details><summary><code>learn.generate-open-problem</code> (normal) Write an open problem draft, copy it, save it as a file, delete it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new open problem*
2. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
3. Press the button **Generate draft**
4. → `[data-record-result]` says `Gradient descent, draft`
5. → 1 request(s) went to the chat service since the page was opened
6. Press the button **Copy text**
7. → the clipboard holds `Gradient descent, draft`
8. Press the button **Save as file**
9. → a file named `.*json` was saved
10. Press the button **Delete draft…**
11. → `[data-record-result]` is not visible

</details>

<details><summary><code>learn.generate-skill</code> (normal) Write a skill draft, copy it, save it as a file, delete it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new skill*
2. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
3. Press the button **Generate draft**
4. → `[data-record-result]` says `Gradient descent, draft`
5. → 1 request(s) went to the chat service since the page was opened
6. Press the button **Copy text**
7. → the clipboard holds `Gradient descent, draft`
8. Press the button **Save as file**
9. → a file named `.*json` was saved
10. Press the button **Delete draft…**
11. → `[data-record-result]` is not visible

</details>

<details><summary><code>learn.generate-topic-prompt</code> (normal) Write a topic prompt draft, copy it, save it as a file, delete it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic prompt*
2. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
3. Press the button **Generate draft**
4. → `[data-record-result]` says `Gradient descent, draft`
5. → 1 request(s) went to the chat service since the page was opened
6. Press the button **Copy text**
7. → the clipboard holds `Gradient descent, draft`
8. Press the button **Save as file**
9. → a file named `.*json` was saved
10. Press the button **Delete draft…**
11. → `[data-record-result]` is not visible

</details>

<details><summary><code>learn.generate-source</code> (normal) A source needs an address and a note</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new source*
2. Type into the field **Web address…**: `https://example.org/paper`
3. Type into `[data-generation-context-prompt]`: `The abstract of the paper.`
4. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
5. Press the button **Generate draft**
6. → `[data-record-result]` says `Gradient descent, draft`

</details>

<details><summary><code>learn.library-open</code> (normal) Open an older draft from the list, then delete the newer one</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new topic*
2. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
3. Press the button **Generate draft**
4. → `[data-record-result]` says `Gradient descent, draft`
5. Type into the field **What do you want?…**: `Explain something else`
6. Press the button **Generate draft**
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
2. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
3. Press the button **Generate draft**
4. → `[data-record-result]` says `Gradient descent, draft`
5. Reload the page
6. → `[data-record-result]` says `Gradient descent, draft`

</details>

<details><summary><code>learn.draft-parts-one-by-one</code> (normal) The other parts of a new topic: written, read, changed, taken out, and still there after a reload</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new topic*
2. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
3. Press the button **Generate draft**
4. → `[data-draft-parts-said]` says `You can send the overview alone.`
5. → there are 6 of `[data-draft-parts-list] > li:not([hidden])`
6. Press the button **Generate Now: Glossary**
7. → `[data-draft-part=glossary] .learn-draft-part-state` says `Written`
8. → `[data-draft-part=glossary] .learn-prose` says `of the test model.`
9. → 2 request(s) went to the chat service since the page was opened
10. → what went to the chat service contains `Create the AI Learn section “Glossary”`
11. → the button **Send for review: overview and 1 part** is visible
12. Press the button **Edit: Glossary**
13. Type into `[data-draft-part=glossary] textarea`: `A step: how far it goes.`
14. Press the button **Generate draft**
15. → `[data-generation-status-message]` says `Save or cancel your edit first.`
16. → 2 request(s) went to the chat service since the page was opened
17. Press `[data-draft-part=glossary] [type=submit]`
18. → `[data-draft-part=glossary] .learn-draft-part-state` says `Written, and changed by you`
19. Press the button **Make another version: Glossary**
20. → the button **Use the earlier text: Glossary** is visible
21. Press the button **Use the earlier text: Glossary**
22. → `[data-draft-part=glossary] .learn-prose` says `A step: how far it goes.`
23. Reload the page
24. → `[data-draft-part=glossary] .learn-draft-part-state` says `Written, and changed by you`
25. Press `[data-record-edit-open]`
26. Type into `[data-record-edit-part]`: `It goes down.`
27. Press `[data-record-edit] [type=submit]`
28. → `[data-draft-part=glossary] .learn-draft-part-state` says `The overview changed since.`
29. Press the button **Read: Glossary**
30. Press the button **Yes, it still fits: Glossary**
31. → `[data-draft-part=glossary] .learn-draft-part-state` does not say `changed since`
32. Press the button **Take out: Glossary**
33. → the button **Send for review: the overview** is visible
34. → the keyboard is in the button **Undo: Glossary**
35. Press the button **Undo: Glossary**
36. → the button **Send for review: overview and 1 part** is visible

</details>

<details><summary><code>learn.draft-parts-are-sent</code> (normal) Each part goes along with its own writer, and the notes of the reader stay</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: publish

1. Open the page *new source*
2. Type into `[data-generation-context-url]`: `https://example.org/owls`
3. Type into `[data-generation-context-prompt]`: `My private notes about owls.`
4. Press the button **Generate draft**
5. → there are 2 of `[data-draft-parts-list] > li:not([hidden])`
6. Press the button **Generate Now: Key Points**
7. → `[data-draft-part=key-points] .learn-draft-part-state` says `Written`
8. → `[data-publication-recipe]` says `Key Points (`
9. Press `[data-record-metadata-reviewed]`
10. Press the button **Send for review: overview and 1 part**
11. → `[data-record-publication-status]` says `Publication queued`
12. → what went to the publication service contains `key-points`
13. → what went to the publication service contains `source-analysis-agent`
14. → what went to the publication service does not contain `private notes`

</details>

<details><summary><code>learn.publish-accepted</code> (normal) Publish a draft: a pull request is on its way, and the page links the run</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: publish

1. Open the page *new topic*
2. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
3. Press the button **Generate draft**
4. → `[data-record-result]` says `Gradient descent, draft`
5. Press the button **Send for review: the overview**
6. → `[data-record-publication-status]` says `Publication queued`
7. → 1 request(s) went to the publication service since the page was opened
8. → the link **Review GitHub Actions run** is visible

</details>

<details><summary><code>learn.what-becomes-public</code> (normal) Before a text is sent, its author sees what becomes public; the wish for the model is not, until the author says so</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: publish

A wish can hold something private, and it went to the public pull request service without a word.

1. Open the page *a topic*
2. Press `[data-section=summary] [data-options]`
3. Type into `[data-section=summary] [data-form-wish]`: `For my sister Ada`
4. → `[data-section=summary] [data-publication-box]` is not visible
5. Press `[data-section=summary] [data-section-ai-run]`
6. → `[data-section=summary] [data-section-ai-status]` says `AI draft ready`
7. → `[data-section=summary] [data-publication-recipe]` says `Bayesian Regression`
8. → `[data-section=summary] [data-publication-recipe]` says `General readers, to understand · some detail`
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
2. Type into the field **What do you want?…**: `Explain it to my sister Ada`
3. Press the button **Generate draft**
4. → `[data-record-result]` says `Gradient descent, draft`
5. → `[data-publication-recipe]` says `General readers, to understand · some detail`
6. → `[data-publication-recipe]` says `evidence gaps`
7. → `[data-publication-instruction]` says `Explain it to my sister Ada`
8. → `[data-record-result-preview]` does not say `my sister`
9. Press the button **Send for review: the overview**
10. → `[data-record-publication-status]` says `Publication queued`
11. → what went to the publication service contains `Gradient descent, draft`
12. → what went to the publication service does not contain `my sister`
13. → `[data-publication-instruction-late]` is visible
14. Press `[data-publication-instruction] input`
15. Press the button **Send for review: the overview**
16. → what went to the publication service contains `my sister`

</details>

<details><summary><code>learn.whiteboard</code> (normal) Draw a whiteboard from a topic</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new whiteboard*
2. Press `[data-form-line=about] > summary`
3. Press the radio **Bayesian Regression…**
4. Press the button **Generate whiteboard**
5. → `[data-generation-status-message]` says `The whiteboard is ready. It is saved in this browser.`
6. → `[data-media-view] img` is visible
7. → `[data-media-result]` says `This is a sample picture, not a whiteboard.`
8. Press the button **Download**
9. → a file named `bayesian-regression.png` was saved

</details>

<details><summary><code>learn.audio</code> (normal) Speak a topic, and leave the page while the service works</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new audio*
2. Press `[data-form-line=about] > summary`
3. Press the radio **Bayesian Regression…**
4. Press the button **Generate audio**
5. → `[data-generation-status-message]` says `You can leave this page and come back within an hour.`
6. Open the page *new document*
7. Open the page *new audio*
8. → `[data-media-result]` says `Bayesian Regression`
9. → `[data-media-view] audio` is visible
10. → `[data-generation-library-status]` says `1 audio shown`
11. Press the button **Download**
12. → a file named `bayesian-regression.wav` was saved

</details>

<details><summary><code>learn.document</code> (normal) Write a document, and find it again after a reload</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new document*
2. Press `[data-form-line=about] > summary`
3. Press the radio **Bayesian Regression…**
4. Press `[data-form-line=settings] > summary`
5. Type into the field **Title**: `Notes for my class`
6. Press the button **Generate document**
7. → `[data-generation-status-message]` says `The document is ready. It is saved in this browser.`
8. Reload the page
9. → `[data-media-result]` says `Notes for my class`
10. → `[data-media-view]` says `of the test model.`
11. → `[data-form-line=settings] [data-form-said]` says `“Notes for my class”`
12. Press the button **Copy text**
13. → the clipboard holds `of the test model.`
14. Press the button **Download**
15. → a file named `notes-for-my-class.md` was saved

</details>

<details><summary><code>learn.form-one-line</code> (normal) With enough space all buttons of the form stand in one line</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new whiteboard*
2. → the button **Generate whiteboard** stands beside button: Copy request, at the same height
3. → the button **Copy request** stands beside button: Clear, at the same height
4. → the button **Generate whiteboard** is inside the window as it stands, and nothing lies on any part of it
5. → the button **Copy request** is inside the window as it stands, and nothing lies on any part of it
6. → the button **Clear** is inside the window as it stands, and nothing lies on any part of it
7. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
8. Press the button **Generate whiteboard**
9. → `[data-media-view] img` is visible
10. Press the button **Generate whiteboard**
11. → the button **Show it** stands beside button: Make another version, at the same height
12. → the button **Make another version** stands beside button: Copy request, at the same height
13. → the button **Copy request** stands beside button: Clear, at the same height
14. → the button **Make another version** is inside the window as it stands, and nothing lies on any part of it
15. → the button **Clear** is inside the window as it stands, and nothing lies on any part of it
16. → 1 request(s) went to the pictures service since the page was opened

</details>

<details><summary><code>learn.problem-from-topic</code> (normal) From the page of a topic to an open problem about it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *a topic*
2. → `[data-section=open-problems]` says `Nobody has written an open problem about this topic yet.`
3. Press the link **Create an open problem**
4. → `h1` says `Open Problem`
5. → `[data-form-line=about] [data-form-said]` says `Bayesian Regression`
6. → `[data-form-linked]` says `it is linked with “Bayesian Regression”, and that page shows it.`
7. → 0 request(s) went to the chat service since the page was opened
8. Press the button **Generate draft**
9. → `[data-record-result]` says `Bayesian Regression`
10. → 1 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.problem-from-gap</code> (normal) A gap on a page becomes an open problem in the reader's hands</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *a topic*
2. Press `[data-section=knowledge-gaps] [data-make-problem] >> nth=0`
3. → `[data-form-line=about] [data-form-said]` says `Bayesian Regression`
4. → the field **What do you want?…** holds `No specific source text beyond`
5. → `[data-generation-status-message]` says `Filled in from the page you came from.`
6. → 0 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.topic-from-source</code> (normal) From the page of a source to a topic about it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *a source*
2. Press the link **Create a topic about this**
3. → `h1` says `Create a Topic`
4. → `[data-form-linked]` is visible
5. → `[data-form-linked]` says `that page shows it.`
6. → 0 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.media-settings</code> (normal) Make a new one from the settings of an older one</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new document*
2. Press `[data-form-line=about] > summary`
3. Press the radio **Bayesian Regression…**
4. Press `[data-form-line=settings] > summary`
5. Type into the field **Title**: `First`
6. Press `[data-form-setting=format][value='text']`
7. Press the button **Generate document**
8. → `[data-media-result]` says `Plain text`
9. Type into the field **Title**: `Second`
10. Press the button **Generate document**
11. → `[data-media-result]` says `Second`
12. Press the button **Open First**
13. → `[data-media-result]` says `First`
14. Press the button **Use these settings**
15. → the field **Title** holds `First`
16. → `[data-generation-status-message]` says `The form holds the settings of`

</details>

<details><summary><code>learn.media-delete</code> (normal) Delete a result: it is gone, also after a reload</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new document*
2. Press `[data-form-line=about] > summary`
3. Press the radio **Bayesian Regression…**
4. Press the button **Generate document**
5. → `[data-generation-library-status]` says `1 document shown`
6. Press `[data-media-delete]`
7. → `[data-media-result]` is not visible
8. → `[data-generation-library-status]` says `0 documents`
9. → the keyboard is in `[data-generation-library-filter]`
10. Reload the page
11. → `[data-generation-library-status]` says `0 documents`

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

<details><summary><code>learn.save-form</code> (normal) An unfinished form is there again after a reload, without a press</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic*
2. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
3. → `[data-form-kept]` says `Kept in this browser until you clear it.`
4. Reload the page
5. → the field **What do you want?…** holds `Explain gradient descent`

</details>

<details><summary><code>learn.form-goes-along</code> (normal) A wish goes from one form to the next, is there after a reload, and Clear has a way back</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *new video*
2. Type into `[data-form-wish]`: `With a story about a garden`
3. Press `[data-form-line=whom] > summary`
4. Press `[data-form-audience=beginner]`
5. → `[data-form-line=whom] [data-form-said]` says `General, Beginner · Understand`
6. Press `[data-form-line=kinds] > summary` if it is shown
7. Press `[data-form-line=kinds] a[href*=documents]`
8. → `h1` says `Create a Document`
9. → `[data-form-wish]` holds `With a story about a garden`
10. → `[data-form-line=whom] [data-form-said]` says `General, Beginner · Understand`
11. Reload the page
12. → `[data-form-wish]` holds `With a story about a garden`
13. Press the button **Clear**
14. → `[data-generation-status-message]` says `The form is empty again. Press Undo to get it back.`
15. → the keyboard is in `[data-form-wish]`
16. → `[data-form-line=whom] [data-form-said]` says `General · Understand`
17. → the button **Undo** is inside the window and nothing covers it
18. Press the button **Undo**
19. → `[data-form-wish]` holds `With a story about a garden`
20. → 0 request(s) went to the documents service since the page was opened

</details>

<details><summary><code>learn.form-button-in-sight</code> (normal) The button that sends stays in sight while a line is open, and nothing that floats over the page covers it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *new video*
2. → the button **Generate video** is inside the window and nothing covers it
3. → `[data-generation-status-message]` is inside the window and nothing covers it
4. Press `[data-form-line=whom] > summary`
5. Press `.learn-form-more > summary`
6. → the button **Generate video** is inside the window and nothing covers it
7. → `[data-generation-status-message]` is inside the window and nothing covers it
8. → every text in `[data-create-form]` stands out from its ground (contrast 4.5, large text 3)
9. → a finger hits each `[data-create-form] button` on an area of at least 24x24 px, and never the button beside it
10. → the text of `[data-create-form] button` is not cut off
11. Turn the wheel over `.bd-header` by 400 px (less than 0: up)
12. Turn the wheel over `.bd-header` by -150 px (less than 0: up)
13. → `#pst-back-to-top` is not visible
14. Open the page *new source*
15. → the button **Generate draft** is inside the window and nothing covers it
16. → `[data-generation-status-message]` is inside the window and nothing covers it

</details>

<details><summary><code>learn.form-by-keyboard</code> (normal) The whole form with the keyboard alone</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic*
2. Press `[data-form-title]`
3. Press the key `Tab`
4. → the keyboard is in `[data-form-line=about] > summary`
5. Press the key `Enter`
6. Press the key `Tab`
7. → the keyboard is in the tab **Topic…**
8. Press the key `ArrowRight`
9. → the keyboard is in the tab **Source…**
10. Press the key `Shift+Tab`
11. Press the key `Enter`
12. Press the key `Tab`
13. → the keyboard is in `[data-form-wish]`
14. Press the key `Tab`
15. Press the key `Space`
16. → `[data-form-wish]` holds `Show examples from real life.`
17. Press the key `Space`
18. → `[data-form-wish]:placeholder-shown` is visible
19. Press `[data-form-wish]`
20. Press the key `Tab`
21. Press the key `Tab`
22. Press the key `Tab`
23. Press the key `Tab`
24. Press the key `Tab`
25. Press the key `Tab`
26. Press the key `Tab`
27. → the keyboard is in the button **Open points**
28. → the button **Open points** is inside the window and nothing covers it
29. Press the key `Tab`
30. → the keyboard is in `[data-form-line=whom] > summary`
31. → `[data-form-line=whom] > summary` is inside the window and nothing covers it
32. Press the key `Enter`
33. Press the key `Tab`
34. → the keyboard is in `[data-form-audience=general]`
35. → `[data-form-audience=general]` is inside the window and nothing covers it
36. Press the key `Tab`
37. Press the key `Tab`
38. Press the key `Tab`
39. Press the key `Tab`
40. Press the key `Tab`
41. Press the key `Tab`
42. Press the key `Tab`
43. Press the key `Tab`
44. Press the key `Tab`
45. → the keyboard is in `[data-form-purpose=understand]`
46. → `[data-form-purpose=understand]` is inside the window and nothing covers it
47. Press the key `Shift+Tab`
48. → `[data-form-audience=expert]` is inside the window and nothing covers it
49. Press the key `Space`
50. → `[data-form-line=whom] [data-form-said]` says `General, Expert · Understand`

</details>

<details><summary><code>learn.form-left</code> (normal) What was left is offered, never put in by itself, and can be opened or deleted with a way back</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *new video*
2. Type into `[data-form-wish]`: `First plan`
3. Wait 0.5 s
4. Open new document in another tab and go on there
5. → `[data-form-wish]:placeholder-shown` is visible
6. → `[data-form-left]` says `You wrote something here today.`
7. → a finger hits each the button **Open what you wrote here before** on an area of at least 24x24 px, and never the button beside it
8. → a finger hits each the button **Delete what you wrote here before** on an area of at least 24x24 px, and never the button beside it
9. Type into `[data-form-wish]`: `Second plan`
10. Wait 0.5 s
11. Go to the tab that was in front before
12. Reload the page
13. → `[data-form-wish]` holds `First plan`
14. → `[data-form-left]` says `You wrote something here today.`
15. Press the button **Open what you wrote here before**
16. → `[data-form-wish]` holds `Second plan`
17. → the keyboard is in the button **Open what you wrote here before**
18. Press the button **Open what you wrote here before**
19. → `[data-form-wish]` holds `First plan`
20. Press the button **Clear**
21. → `[data-form-wish]:placeholder-shown` is visible
22. → `[data-form-left]` says `You wrote something here today.`
23. Press the button **Undo**
24. → `[data-form-wish]` holds `First plan`
25. → the keyboard is in `[data-form-wish]`
26. Press the button **Delete what you wrote here before**
27. → the button **Delete what you wrote here before** is not visible
28. → `[data-generation-status-message]` says `Deleted. Press Undo to get it back.`
29. → `[data-form-wish]` holds `First plan`
30. → the keyboard is in `[data-form-line=about] > summary`
31. Press the button **Undo**
32. → the keyboard is in the button **Open what you wrote here before**
33. Press the button **Open what you wrote here before**
34. → `[data-form-wish]` holds `Second plan`

</details>

<details><summary><code>learn.form-line-in-sight</code> (normal) What a press opens comes into sight, also from a line that stands just above the main button</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *new video*
2. Press `[data-form-line=whom] > summary`
3. → `[data-form-purpose=research]` is inside the window and nothing covers it
4. → `[data-form-line=whom] > summary` is inside the window and nothing covers it
5. Press `.learn-form-more > summary`
6. → `[data-form-role=research-scout]` is inside the window and nothing covers it
7. Press `[data-form-line=whom] > summary`
8. Press `[data-form-line=settings] > summary`
9. → `[data-form-setting=branding]` is inside the window and nothing covers it
10. → `[data-form-line=settings] > summary` is inside the window and nothing covers it
11. Press `[data-form-line=settings] > summary`
12. Press `[data-form-line=model] > summary`
13. → `[data-studio-generation]` is inside the window and nothing covers it
14. → the button **Generate video** is inside the window and nothing covers it

</details>

<details><summary><code>learn.copy-request</code> (normal) Copy the request instead of sending it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic*
2. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
3. Press `[data-generation-copy-request]`
4. → the clipboard holds `Explain gradient descent to a beginner`
5. → 0 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.lenses</code> (normal) A chosen audience and role reach the model</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
3. Press `[data-form-line=whom] > summary`
4. Press `[data-form-audience=young-learner]`
5. Press `.learn-form-more > summary`
6. Press `[data-form-role=skeptic]`
7. Press the button **Generate draft**
8. → `[data-record-result]` says `Gradient descent, draft`
9. → what went to the chat service contains `young`
10. → what went to the chat service contains `kept`

</details>

<details><summary><code>learn.library-archive</code> (normal) Archive a draft, undo it, and find it in the archive</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new topic*
2. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
3. Press the button **Generate draft**
4. → `[data-record-result]` says `Gradient descent, draft`
5. Press `[data-generation-library] summary`
6. Press the button **Archive**
7. → `.learn-generation-library-gone` says `is in the archive.`
8. → the keyboard is in the button **Undo**
9. Press the button **Undo**
10. → `[data-generation-library-status]` says `1 topic draft shown`
11. Press `[data-generation-library] summary`
12. Press the key `Escape`
13. → the button **Archive** is not visible
14. Press `[data-generation-library] summary`
15. Press the button **Archive**
16. → the button **Undo** is visible
17. Reload the page
18. → `[data-generation-library-empty]` says `No active topic drafts. 1 is in the archive.`
19. Press the button **Show the archive**
20. → `[data-generation-library]` says `Gradient descent, draft`

</details>

<details><summary><code>learn.studio-links</code> (normal) Go from one studio to the next</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic*
2. Press `[data-form-line=kinds] a[href*=whiteboards]`
3. → the address contains `learn-ai/whiteboards/new`
4. → `h1` says `Create a Whiteboard`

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
3. Type into `[data-form-wish]`: `sample:table`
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
4. → `[data-section=summary] [data-section-ai-settings]` is visible
5. Press `[data-section=glossary] [data-options]`
6. → there are 2 of `[data-section-ai-panel]`
7. Press `[data-section=summary] [data-section-ai-run]`
8. Press `[data-section=glossary] [data-section-ai-run]`
9. → `[data-section=summary] [data-section-ai-status]` says `AI draft ready`
10. → `[data-section=glossary] [data-section-ai-status]` says `AI draft ready`
11. → 2 request(s) went to the chat service since the page was opened
12. Reload the page
13. → `[data-section=summary] [data-state-label]` says `AI draft`
14. → `[data-section=glossary] [data-state-label]` says `AI draft`
15. → there are 0 of `[data-section-ai-panel]`
16. → `[data-section=summary] [data-section-ai-settings]` is not visible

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
3. Press `[data-section=summary] [data-form-line=about] > summary`
4. Press `[data-section=summary] [data-section-ai-parts]`
5. → `[data-section=summary] [data-section-gets]` says `other sections`
6. Press `[data-section=summary] [data-section-ai-run]`
7. → `[data-section=summary] [data-section-ai-status]` says `AI draft ready`
8. → what went to the chat service contains `Practical considerations`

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
4. → there are 0 of `[data-media-controls], [data-section=whiteboard], [data-section=video], [data-section=audio], [data-section=document]`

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
2. Press the button **Generate draft**
3. → 0 request(s) went to the chat service since the page was opened
4. → `[data-generation-status-message]` says `Nothing was sent. Write what you want, or choose what it is about.`
5. → the keyboard is in `[data-form-wish]`

</details>

<details><summary><code>learn.entry-draft-with-words-around-it</code> (edge) A model that chats around its answer, and one that writes too much: nothing is lost</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new topic*
2. Type into the field **What do you want?…**: `Explain gradient descent sample:fenced`
3. Press the button **Generate draft**
4. → `[data-record-result-title]` says `Gradient descent, draft`
5. → there are 3 of `[data-record-result-preview] ol > li`
6. → there are 0 of `[data-record-result-preview] pre`
7. → `[data-record-result-preview]` says `Let me know if you want more.`
8. → `[data-generation-status-message]` says `It has a note that asks you to look.`
9. → `[data-record-result-preview] [data-doubt=words]` says `The first or last words can be a greeting of the model.`
10. → `[data-draft-parts-said] strong` says `1 note asks you to look first.`
11. Reload the page
12. → `[data-record-result-preview] [data-doubt=words]` says `The first or last words can be a greeting of the model.`
13. → `[data-doubt=words] button` is visible
14. Press `[data-doubt=words] button`
15. → `[data-generation-status-message]` says `The note is gone.`
16. → `[data-doubt]` is not visible
17. → `[data-record-result-preview]` says `Let me know if you want more.`
18. → `[data-record-aside]` is not visible
19. Type into the field **What do you want?…**: `Explain gradient descent sample:notes`
20. Press the button **Generate draft**
21. → `[data-generation-status-message]` says `The model also wrote something that is not in the draft.`
22. → `[data-record-result-preview]` does not say `The user wants`
23. Press `[data-record-aside] > summary`
24. → `[data-record-aside-text]` says `The user wants gradient descent.`
25. Type into `[data-form-title]`: `Which way`
26. Type into the field **What do you want?…**: `Explain gradient descent sample:example`
27. Press the button **Generate draft**
28. → `[data-record-result-title]` says `Which way`
29. → `[data-record-result-preview]` says `This old text is wrong:`
30. → `[data-record-result-preview] pre` says `It goes up.`
31. → `[data-record-result-preview]` says `It goes down.`
32. → `[data-record-aside]` is not visible
33. Type into `[data-form-title]`: `One step`
34. Type into the field **What do you want?…**: `Explain gradient descent sample:wrapped`
35. Press the button **Generate draft**
36. → `[data-record-result-title]` says `One step`
37. → there are 1 of `[data-record-result-preview] pre`
38. → `[data-record-result-preview] pre` says `x = x - rate * slope`
39. → `[data-record-result-preview] > p:last-of-type` says `Small steps are safe.`
40. Type into `[data-form-title]`: `Too much`
41. Type into the field **What do you want?…**: `Explain gradient descent sample:endless`
42. Press the button **Generate draft**
43. → `[data-generation-status-message]` says `The draft is here, but it cannot be sent yet. “Overview” is`
44. → `[data-record-aside]` is not visible
45. Press the button **Save as file**
46. → `[data-publication-box] [role=status]` says `This draft is not sent. “Overview” is`
47. Reload the page
48. → `[data-generation-library-status]` says `5 topic drafts`

</details>

<details><summary><code>learn.double-click</code> (edge) Two quick presses ask the model once</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
3. Press the button **Generate draft** twice, quickly
4. → `[data-record-result]` says `Gradient descent, draft`
5. → 1 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.again</code> (edge) The same settings again: the reader is told before anything is sent</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
3. Press the button **Generate draft**
4. → `[data-record-result]` says `Gradient descent, draft`
5. Press the button **Generate draft**
6. → “You already made this” is visible
7. → 1 request(s) went to the chat service since the page was opened
8. → the button **Generate draft** is not visible
9. → `[data-create-form] .learn-drafts-again` is visible
10. Press the button **Show it**
11. → the button **Show it** is not visible
12. → the button **Generate draft** is visible
13. → `[data-record-result]` says `Gradient descent, draft`
14. Press the button **Generate draft**
15. Press the button **Make another version**
16. → `[data-generation-library]` says `Version 2 with these settings`
17. → `[data-generation-library]` says `Version 1 with these settings`
18. → 2 request(s) went to the chat service since the page was opened
19. Reload the page
20. → `[data-generation-library]` says `Version 2 with these settings`
21. → `[data-generation-library]` says `Version 1 with these settings`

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

<details><summary><code>learn.whiteboard-needs-topic</code> (edge) An empty form says what is missing and goes there; a wish alone is enough</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *new whiteboard*
2. → `[data-studio-status-line]` says `you get a sample picture, not a whiteboard`
3. Press the button **Generate whiteboard**
4. → `[data-generation-status-message]` says `Nothing was sent. Write what you want, or choose what it is about.`
5. → the keyboard is in `[data-form-wish]`
6. Press `[data-form-line=about] > summary`
7. Press the tab **Your text**
8. Press the button **Generate whiteboard**
9. → `[data-generation-status-message]` says `Nothing was sent. Write what you want, or choose what it is about.`
10. → 0 request(s) went to the pictures service since the page was opened
11. Type into `[data-form-wish]`: `How a tree grows from a seed`
12. → `[data-generation-status-message]` says `Ready: one request.`
13. Press the button **Generate whiteboard**
14. → `[data-generation-status-message]` says `The whiteboard is ready.`
15. → 1 request(s) went to the pictures service since the page was opened

</details>

<details><summary><code>learn.video-off</code> (edge) Video is off on this server, and the page says so before the reader starts</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new video*
2. → `[data-studio-status-line]` says `This site does not make videos yet.`
3. Press `[data-form-line=about] > summary`
4. Press the radio **Bayesian Regression…**
5. Press the button **Generate video**
6. → `[data-generation-status-message]` says `This site does not make videos yet. Nothing was sent. You can copy the request.`
7. → 0 request(s) went to the videos service since the page was opened
8. Press the button **Copy request**
9. → the clipboard holds `learn.video-generation-request.v1`

</details>

<details><summary><code>learn.media-again</code> (edge) The same settings again: open the one that is there, or pay for another</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new whiteboard*
2. Press `[data-form-line=about] > summary`
3. Press the radio **Bayesian Regression…**
4. Press the button **Generate whiteboard**
5. → `[data-media-view] img` is visible
6. Press the button **Generate whiteboard**
7. → `[data-generation-status-message]` says `You already made this with the same settings, on`
8. → 1 request(s) went to the pictures service since the page was opened
9. Press the button **Show it**
10. → the keyboard is in `[data-media-title]`
11. Press the button **Generate whiteboard**
12. Press the button **Make another version**
13. → `[data-media-result]` says `Version 2 with these settings`
14. → 2 request(s) went to the pictures service since the page was opened
15. → `[data-generation-library-status]` says `2 whiteboards`

</details>

<details><summary><code>learn.media-again-model</code> (edge) Another model ends the question about the same settings</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new document*
2. Press `[data-form-line=about] > summary`
3. Press the radio **Bayesian Regression…**
4. Press the button **Generate document**
5. → `[data-media-view] pre` is visible
6. Press the button **Generate document**
7. → the button **Make another version** is visible
8. Press `[data-form-line=model] > summary`
9. Press the button **Try a different model**
10. Press the menuitem **demo/short…**
11. → the button **Make another version** is not visible
12. → the button **Generate document** is visible
13. → `[data-generation-status-message]` says `Ready: one request`
14. → 1 request(s) went to the documents service since the page was opened

</details>

<details><summary><code>learn.double-click-on-copy</code> (edge) A double click on Copy request empties nothing, although the line of buttons moves</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
3. Press the button **Generate draft**
4. → `[data-record-result]` says `Gradient descent, draft`
5. Press the button **Generate draft**
6. → the button **Make another version** is visible
7. Press the button **Copy request** twice, quickly
8. → `[data-generation-status-message]` says `The request is copied.`
9. → the button **Generate draft** is visible
10. → `[data-form-wish]` holds `Explain gradient descent to a beginner`
11. → the keyboard is in the button **Copy request**
12. → 1 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.form-buttons-phone</code> (edge) On a phone the main button stays in sight, and no button lies under Ask AI</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: phone · effect: model

1. Open the page *new whiteboard*
2. → the button **Generate whiteboard** is inside the window as it stands, and nothing lies on any part of it
3. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
4. Press the button **Copy request**
5. → `[data-generation-status-message]` says `The request is copied.`
6. → the button **Clear** is inside the window as it stands, and nothing lies on any part of it
7. Press the button **Generate whiteboard**
8. → `[data-media-view] img` is visible
9. Press the button **Generate whiteboard**
10. Turn the wheel over the button **Show it** by -4000 px (less than 0: up)
11. → the button **Show it** is inside the window as it stands, and nothing lies on any part of it
12. → the button **Make another version** is inside the window as it stands, and nothing lies on any part of it
13. Press the button **Clear**
14. → the button **Undo** is visible
15. → 1 request(s) went to the pictures service since the page was opened

</details>

<details><summary><code>learn.media-cancel</code> (edge) Stop waiting for a picture</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new whiteboard*
2. Press `[data-form-line=about] > summary`
3. Press the radio **Bayesian Regression…**
4. Let the pictures service answer `silent`
5. Press the button **Generate whiteboard**
6. → `[data-media-result]` says `Working`
7. Press the button **Stop**
8. → `[data-generation-status-message]` says `It was cancelled. The form is unchanged.`
9. → `[data-media-result]` is not visible
10. → the keyboard is in the button **Generate whiteboard**
11. Let every service answer normally again
12. Press the button **Generate whiteboard**
13. → `[data-media-view] img` is visible

</details>

<details><summary><code>learn.media-menu</code> (edge) The studios stay inside a phone</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: phone · effect: none

1. Open the page *new audio*
2. Press `[data-form-line=kinds] > summary`
3. → the link **Document** is inside the window and nothing covers it
4. → the button **Copy request** is visible
5. → the text of `.learn-form-end button:not([hidden])` is not cut off
6. Open the page *new whiteboard*
7. → the text of `.learn-form-end button:not([hidden])` is not cut off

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

<details><summary><code>learn.form-evidence</code> (edge) Add evidence: the form of a source says which part it is for, and forgets it when it is cleared</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *a topic*
2. Press `:nth-match(a[href*='sources/new.html?subject='], 1)`
3. → `[data-form-line=about] [data-form-said]` says `Bayesian Regression · section`
4. Press `[data-form-line=about] > summary`
5. → `[data-context-part] input:checked` is visible
6. → `[data-context-part]` says `Evidence for Bayesian Regression · section`
7. Press the button **Clear**
8. → `[data-form-line=about] [data-form-said]` says `Optional`
9. Open the page *an open problem*
10. Press `:nth-match(a[href*='sources/new.html?subject='], 1)`
11. → `[data-form-line=about] [data-form-said]` says `· section`
12. → 0 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.form-waiting-text</code> (edge) A text that waits in the form of a medium is there after a way over a topic</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new document*
2. Press `[data-form-line=about] > summary`
3. Press `[data-generation-context-tab=prompt]`
4. Type into `[data-generation-context-prompt]`: `A long text of mine.`
5. Press `[data-generation-context-tab=topic]`
6. Press the radio **Gaussian Processes…**
7. Wait 0.5 s
8. Open the page *new topic*
9. Press `[data-form-line=about] > summary`
10. Press the checkbox **Bayesian Regression…**
11. Wait 0.5 s
12. Open the page *new document*
13. → `[data-form-line=about] [data-form-said]` says `Bayesian Regression`
14. → `[data-form-only]` is visible
15. Press `[data-form-line=about] > summary`
16. Press `[data-generation-context-tab=prompt]`
17. → `[data-generation-context-prompt]` holds `A long text of mine.`
18. → `[data-generation-context-idle=prompt]` is visible

</details>

<details><summary><code>learn.form-only-what-is-seen</code> (edge) A field keeps only what its reader can see, and says how much it took out</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Type into the field **What do you want?…**: `Explain gradient@UNSEEN@ descent to a beginner`
3. → `[data-form-wish]` holds `Explain gradient descent to a beginner`
4. → “3 characters that nobody can see were taken out.” is visible
5. Press the button **Generate draft**
6. → `[data-record-result]` says `Gradient descent, draft`
7. → what went to the chat service contains `Explain gradient descent to a beginner`
8. Type into the field **What do you want?…**: `Explain it to a child`
9. → “3 characters that nobody can see were taken out.” is not visible

</details>

<details><summary><code>learn.form-paste-and-undo</code> (edge) A pasted text is read before it is in the field, and Undo of the browser brings the own words back</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic*
2. Press the field **What do you want?…**
3. Type into the field **What do you want?…**: `An hour of my own words.`
4. Press the key `ControlOrMeta+a`
5. Paste `Owls@UNSEEN@ at night` where the keyboard is, over what is marked there
6. → `[data-form-wish]` holds `Owls at night`
7. → “3 characters that nobody can see were taken out.” is visible
8. Press the key `ControlOrMeta+z`
9. → `[data-form-wish]` holds `An hour of my own words.`
10. → “3 characters that nobody can see were taken out.” is not visible
11. Press the key `End`
12. Paste `@UNSEEN@` where the keyboard is, over what is marked there
13. → `[data-form-wish]` holds `An hour of my own words.`
14. → “3 characters that nobody can see were taken out.” is visible
15. Press `[data-form-title]`
16. Paste `Barn@UNSEEN@ owl` where the keyboard is, over what is marked there
17. → `[data-form-title]` holds `Barn owl`

</details>

<details><summary><code>learn.form-words-of-a-link</code> (edge) Words that came with a link are named, and nothing is sent before a press</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic, by a link with a question*
2. → `[data-form-wish]` holds `How do owls see?`
3. → `[data-generation-status-message]` says `These words came with a link. Read them before you send them.`
4. → 0 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.form-from-a-page</code> (edge) A link from a page begins a form about it: the wish for the last subject does not go along, and is one press away</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new video*
2. Press `[data-form-line=about] > summary`
3. Press the radio **Gaussian Processes…**
4. Type into `[data-form-wish]`: `My own words`
5. Wait 0.5 s
6. Open the page *a topic*
7. Press `[data-section=video] a.learn-primary`
8. → `[data-form-line=about] [data-form-said]` says `Bayesian Regression`
9. → `[data-form-wish]:placeholder-shown` is visible
10. → `[data-generation-status-message]` says `Filled in from the page you came from.`
11. → `[data-form-left]` says `You wrote something here today.`
12. Reload the page
13. → `[data-form-line=about] [data-form-said]` says `Bayesian Regression`
14. → `[data-form-wish]:placeholder-shown` is visible
15. → the button **Open what you wrote here before** is inside the window and nothing covers it
16. Press the button **Open what you wrote here before**
17. → `[data-form-line=about] [data-form-said]` says `Gaussian Processes`
18. → `[data-form-wish]` holds `My own words`
19. → 0 request(s) went to the videos service since the page was opened

</details>

<details><summary><code>learn.form-two-tabs</code> (edge) Two tabs with the same form show the same, without a reload</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new video*
2. Type into `[data-form-wish]`: `First plan`
3. Wait 0.5 s
4. Open new document in another tab and go on there
5. Press the button **Open what you wrote here before**
6. → `[data-form-wish]` holds `First plan`
7. Type into `[data-form-wish]`: `First plan, and more`
8. Wait 0.5 s
9. Go to the tab that was in front before
10. → `[data-form-wish]` holds `First plan, and more`
11. → the button **Open what you wrote here before** is not visible
12. Press the button **Clear**
13. Go to the tab that was in front before
14. → `[data-form-wish]` holds `First plan, and more`
15. Type into `[data-form-wish]`: `Another plan`
16. Wait 0.5 s
17. Go to the tab that was in front before
18. → `[data-form-wish]:placeholder-shown` is visible
19. → `[data-form-left]` says `You wrote something here today.`
20. Press the button **Undo**
21. → `[data-form-wish]` holds `First plan, and more`
22. Press the button **Open what you wrote here before**
23. → `[data-form-wish]` holds `Another plan`

</details>

<details><summary><code>learn.form-one-thing</code> (edge) A medium is about one thing: what is marked is used, and a text that waits says so</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new document*
2. Press `[data-form-line=about] > summary`
3. Press the tab **Your text…**
4. Type into `[data-generation-context-prompt]`: `A dovetail holds against a pull.`
5. → the button **Use this text** is not visible
6. Press the tab **Topic…**
7. Press the radio **Gaussian Processes…**
8. → `[data-form-line=about] [data-form-said]` says `Gaussian Processes`
9. Press the tab **Your text…**
10. → `[data-generation-context-idle=prompt]` says `Not used now. This form is about one thing only.`
11. → a finger hits each the button **Use this text** on an area of at least 24x24 px, and never the button beside it
12. Press the button **Use this text**
13. → the button **Use this text** is not visible
14. → the keyboard is in `[data-generation-context-prompt]`
15. → `[data-form-line=about] [data-form-said]` says `A dovetail holds against a pull.`
16. Press the tab **Topic…**
17. → `[data-generation-context-panel=topic] [data-generation-context-none] input:checked` is visible
18. Press the button **Generate document**
19. → 1 request(s) went to the documents service since the page was opened
20. → what went to the documents service contains `A dovetail holds against a pull.`
21. → what went to the documents service does not contain `Gaussian`

</details>

<details><summary><code>learn.form-enter</code> (edge) Enter in a field or on a tick sends nothing</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new document*
2. Type into `[data-form-wish]`: `Three rules for a clean notebook`
3. Press `[data-form-line=settings] > summary`
4. Type into `[data-form-title]`: `Rules`
5. Press `[data-form-title]`
6. Press the key `Enter`
7. Press `[data-form-setting=include_glossary]`
8. → `[data-form-line=settings] [data-form-said]` says `hard words explained`
9. Press the key `Enter`
10. → `[data-form-line=settings] [data-form-said]` does not say `hard words explained`
11. Press the key `Enter`
12. → `[data-form-line=settings] [data-form-said]` says `hard words explained`
13. Wait 0.5 s
14. → 0 request(s) went to the documents service since the page was opened
15. Press the button **Generate document**
16. → 1 request(s) went to the documents service since the page was opened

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

<details><summary><code>learn.section-line</code> (edge) The line below the button says the settings of the draft before the press that uses them</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *a topic*
2. → `[data-section=summary] [data-section-gets]` says `only this section`
3. Press `[data-section=summary] [data-options]`
4. Type into `[data-section=summary] [data-form-wish]`: `Use one example from cooking.`
5. → `[data-section=summary] [data-section-gets]` says `the words “Use one example from cooking.”`
6. Press `[data-section=summary] [data-section-ai-settings] [data-form-line=about] > summary`
7. Press `[data-section=summary] [data-section-ai-parts]`
8. Press `[data-section=summary] [data-section-ai-run]`
9. → `[data-section=summary] [data-section-ai-status]` says `AI draft ready`
10. Reload the page
11. → `[data-section=summary] [data-state-label]` says `AI draft`
12. → `[data-section=summary] [data-section-gets]` says `the words “Use one example from cooking.”`
13. → `[data-section=summary] [data-section-gets]` does not say `only this section`
14. → 1 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.section-no-service</code> (edge) A site without an AI service: one press says why nothing is sent, and the request can be copied</summary>

`_sphinx_ai_learn` · sites: many · windows: desktop, phone · effect: none

The public template has no AI service.

1. Open the page *a topic*
2. → `[data-section=summary] [data-section-gets]` says `This site has no AI service`
3. Press `[data-section=summary] [data-generate]`
4. → `[data-section=summary] [data-section-ai-status]` says `Nothing was sent. This site has no AI service`
5. → the keyboard is in `[data-section=summary] [data-section-ai-copy]`
6. Press the key `Enter`
7. → the clipboard holds `Target section:`

</details>

<details><summary><code>learn.section-by-keyboard</code> (edge) The keyboard stays at the button when a section is made twice</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *a topic*
2. Press `[data-section=summary] [data-generate]`
3. → `[data-section=summary] [data-section-ai-status]` says `AI draft ready`
4. Press the key `Enter`
5. → “You already made this” is visible
6. Press the key `Tab`
7. Press the key `Enter`
8. → `[data-section=summary] [data-section-ai-status]` says `AI draft ready`
9. → 2 request(s) went to the chat service since the page was opened
10. → the keyboard is in `[data-section=summary] [data-generate]`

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
9. → `[data-form-wish]` holds `What is a volcano?`
10. → 0 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.address-of-a-form</code> (edge) A form takes a kind and a record from its address, and a source its web address</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic, by a link with more*
2. Type into the field **What do you want?…**: `Explain gradient descent`
3. Press the button **Generate draft**
4. → `[data-record-result]` says `Gradient descent, draft`
5. → 1 request(s) went to the chat service since the page was opened
6. → what went to the chat service contains `Explain gradient descent`
7. → what went to the chat service does not contain `kite`
8. Open the page *new source, by a link with its address*
9. Press `[data-form-line=about] > summary`
10. → `[data-generation-context-url]` is visible
11. → `[data-generation-context-url]` holds `https://example.org/kite`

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
7. → `[data-form-wish]` holds `What is a volcano?`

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
8. Press `[data-form-line=about] > summary`
9. → `[data-generation-context-url]` holds `https://trees.example/oak`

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
2. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
3. Press the button **Generate draft**
4. → `[data-record-result]` says `Gradient descent, draft`
5. Type into `[data-publication-credit]`: `sample:refuse`
6. Press the button **Send for review: the overview**
7. → `[data-record-publication-status]` says `Publication failed; this draft is still local.`
8. → the button **Send for review: the overview** cannot be used
9. → the keyboard is in the button **Save as file**
10. Press `[data-form-line=model] > summary`
11. → `[data-studio-status]` says `Refused`
12. → `[data-record-result]` says `Gradient descent, draft`

</details>

<details><summary><code>learn.the-box-is-not-in-a-copied-page</code> (failure) Copy page leaves out what the author has not published</summary>

`_sphinx_ai_learn` · sites: learn · windows: desktop · effect: model

Copy page, and a question about the page, took the private wish along.

1. Open the page *a topic*
2. Press `[data-section=summary] [data-options]`
3. Type into `[data-section=summary] [data-form-wish]`: `For my sister Ada`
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
2. Press `[data-form-line=model] > summary`
3. Press the button **Try a different model**
4. Press the menuitem **demo/broke…**
5. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
6. Press the button **Generate draft**
7. → `[data-record-result]` says `Gradient descent, draft`
8. → `[data-generation-status-message]` says `could not answer`
9. → 2 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.chosen-provider-empty</code> (failure) The chosen provider has no credit: nobody else gets the text unasked</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Wait 1 s
3. Press `[data-form-line=model] > summary`
4. Press the button **Try a different model**
5. Press the menuitem **writer · Empty AI…**
6. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
7. Press the button **Generate draft**
8. → `[data-generation-status-message]` says `credit`
9. → `[data-generation-status-message]` says `is selected now`
10. → 1 request(s) went to the chat service since the page was opened
11. Press the button **Generate draft**
12. → `[data-record-result]` says `Gradient descent, draft`

</details>

<details><summary><code>learn.cut-reply</code> (failure) The model stopped in the middle: the reader is told so</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Press `[data-form-line=model] > summary`
3. Press the button **Try a different model**
4. Press the menuitem **demo/short…**
5. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
6. Press the button **Generate draft**
7. Wait 2 s
8. → `[data-generation-status-message]` says `The answer stopped at the length limit`

</details>

<details><summary><code>learn.no-text</code> (failure) The model used its whole budget for thinking</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Press `[data-form-line=model] > summary`
3. Press the button **Try a different model**
4. Press the menuitem **demo/thinker…**
5. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
6. Press the button **Generate draft**
7. Wait 2 s
8. → `[data-generation-status-message]` says `used the whole length limit for thinking`

</details>

<details><summary><code>learn.offline</code> (failure) No connection: the text in the form stays</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic*
2. Let the chat service answer `offline`
3. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
4. Press the button **Generate draft**
5. Wait 1.5 s
6. → `[data-record-result]` is not visible
7. → the field **What do you want?…** holds `Explain gradient descent`

</details>

<details><summary><code>learn.offline-says-so</code> (failure) No connection: the studio says that, and not a message of the browser</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *new topic*
2. Let the chat service answer `offline`
3. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
4. Press the button **Generate draft**
5. → `[data-generation-status-message]` says `The connection broke before an answer came. Your request may have arrived.`
6. → `[data-generation-status-message]` does not say `Failed to fetch`
7. → the keyboard is in the button **Generate draft**
8. Press `[data-form-line=model] > summary`
9. → `[data-studio-status]` says `Ready`
10. → the field **What do you want?…** holds `Explain gradient descent`

</details>

<details><summary><code>learn.service-goes-away</code> (failure) The AI service stops answering: the studio says that, its head too, and it comes back by itself</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *new topic*
2. Press `[data-form-line=model] > summary`
3. → `[data-studio-status]` says `Ready`
4. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
5. Let the any service answer `offline`
6. Press the button **Generate draft**
7. → `[data-generation-status-message]` says `The AI service does not answer. It may still be starting.`
8. → `[data-studio-status]` says `Unreachable`
9. → `[data-studio-status]` does not say `Ready`
10. → the field **What do you want?…** holds `Explain gradient descent`
11. → the keyboard is in the button **Generate draft**
12. Let every service answer normally again
13. Switch the internet connection off
14. Switch the internet connection on
15. → `[data-studio-status]` says `Ready`
16. Press the button **Generate draft**
17. → `[data-record-result]` says `Gradient descent, draft`

</details>

<details><summary><code>learn.cancel</code> (failure) Cancel while the AI service is silent: it ends at once, and the form and the keyboard stay</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *new topic*
2. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
3. Let the any service answer `silent`
4. Press the button **Generate draft**
5. Press `[data-record-cancel]`
6. → `[data-generation-status-message]` says `Generation cancelled.`
7. → the field **What do you want?…** holds `Explain gradient descent`
8. → the keyboard is in the button **Generate draft**

</details>

<details><summary><code>learn.service-not-for-this-site</code> (failure) The AI service does not allow this site: the studio says who has to change that</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new document*
2. Let the any service answer `refused`
3. Reload the page
4. Press `[data-form-line=about] > summary`
5. Press the radio **Bayesian Regression…**
6. Press the button **Generate document**
7. → `[data-generation-status-message]` says `not open to this site. Nothing was sent.`
8. Open the page *new topic*
9. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
10. Press the button **Generate draft**
11. → `[data-generation-status-message]` says `its owner has to add 127.0.0.1`

</details>

<details><summary><code>learn.paused</code> (failure) The owner paused the AI models: the page says so before the press, sends nothing, and goes on by itself when they are back</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new topic*
2. Let the site's owner switch everything that costs money off
3. Reload the page
4. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
5. → `[data-generation-status-message]` says `The owner of this site has paused the AI models for now. You can copy the request.`
6. → `[data-form-line=model] [data-form-said]` says `Paused`
7. Press the button **Generate draft**
8. → `[data-generation-status-message]` says `paused the AI models for now. Nothing was sent. You can copy the request.`
9. → 0 request(s) went to the chat service since the page was opened
10. Press the button **Copy request**
11. → `[data-generation-status-message]` says `The request is copied.`
12. Let the site's owner switch everything that costs money on
13. Press the button **Generate draft**
14. → `[data-record-result]` says `Gradient descent, draft`
15. → 1 request(s) went to the chat service since the page was opened
16. → `[data-form-line=model] [data-form-said]` does not say `Paused`

</details>

<details><summary><code>learn.paused-media</code> (failure) A paused service makes no document, and the page asks again at the next press</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new document*
2. Let the site's owner switch everything that costs money off
3. Reload the page
4. Press `[data-form-line=about] > summary`
5. Press the radio **Bayesian Regression…**
6. Press the button **Generate document**
7. → `[data-generation-status-message]` says `The owner of this site has paused the AI models for now. Nothing was sent. You can copy the request.`
8. → 0 request(s) went to the documents service since the page was opened
9. Let the site's owner switch everything that costs money on
10. Press the button **Generate document**
11. → `[data-media-view] pre` is visible
12. → 1 request(s) went to the documents service since the page was opened

</details>

<details><summary><code>learn.paused-section</code> (failure) The models are paused while a page is open: the section says so after the press, and its next press works when they are back</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *a topic*
2. Let the site's owner switch everything that costs money off
3. Press `[data-options]`
4. Press `[data-section-ai-run]`
5. → `[data-section-ai-status]` says `The owner of this site has paused the AI models for now.`
6. → `[data-section-gets]` says `You can copy the request under Options.`
7. Let the site's owner switch everything that costs money on
8. Press `[data-section-ai-run]`
9. → `[data-section-ai-status]` says `AI draft ready`
10. → `[data-section-gets]` says `The AI gets:`

</details>

<details><summary><code>learn.document-cut</code> (failure) The model stopped in the middle of a document: the reader is told so, also after a reload</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new document*
2. Press `[data-form-line=model] > summary`
3. Press the button **Try a different model**
4. Press the menuitem **demo/short…**
5. Press `[data-form-line=about] > summary`
6. Press the radio **Bayesian Regression…**
7. Press the button **Generate document**
8. → `[data-generation-status-message]` says `The document stopped at the length limit, so its end is missing. It is saved in this browser.`
9. → `[data-media-view]` says `of the test model.`
10. Reload the page
11. → `[data-media-state]` says `Its end is missing`
12. → `[data-generation-library]` says `Its end is missing`

</details>

<details><summary><code>learn.document-no-text</code> (failure) The model used its whole budget for thinking and wrote no document</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new document*
2. Press `[data-form-line=model] > summary`
3. Press the button **Try a different model**
4. Press the menuitem **demo/thinker…**
5. Press `[data-form-line=about] > summary`
6. Press the radio **Bayesian Regression…**
7. Press the button **Generate document**
8. → `[data-generation-status-message]` says `used the whole length limit for thinking and wrote no text. Choose another model.`
9. → `[data-media-result]` is not visible
10. → the keyboard is in the button **Generate document**

</details>

<details><summary><code>learn.media-refused</code> (failure) The service refuses: the reader hears why and keeps the form and the last result</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new document*
2. Press `[data-form-line=about] > summary`
3. Press the radio **Bayesian Regression…**
4. Press the button **Generate document**
5. → `[data-media-result]` says `Bayesian Regression`
6. Press `[data-form-line=settings] > summary`
7. Type into the field **Title**: `Second try`
8. Let the documents service answer `503`
9. Press the button **Generate document**
10. → `[data-generation-status-message]` says `The document was not made: HTTP 503 from the test.`
11. → `[data-media-result]` says `Bayesian Regression`
12. → the field **Title** holds `Second try`
13. Let every service answer normally again
14. Press the button **Generate document**
15. → `[data-media-result]` says `Second try`

</details>

<details><summary><code>learn.audio-lost-answer</code> (failure) The answer to an accepted request gets lost: the second press finds the same job</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new audio*
2. Press `[data-form-line=about] > summary`
3. Press the radio **Bayesian Regression…**
4. Let the speech service answer `lost`
5. Press the button **Generate audio**
6. → `[data-generation-status-message]` says `The audio was not made`
7. Let every service answer normally again
8. Press the button **Generate audio**
9. → `[data-media-view] audio` is visible
10. → `[data-generation-library-status]` says `1 audio shown`

</details>

<details><summary><code>learn.media-not-saved</code> (failure) The browser stores nothing: the reader is told while the result is still there</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new document*
2. Let the browser refuse its database from now on, as some private windows do
3. Reload the page
4. Press `[data-form-line=about] > summary`
5. Press the radio **Bayesian Regression…**
6. Press the button **Generate document**
7. → `[data-generation-status-message]` says `This browser did not save it. Copy or download it before you leave the page.`
8. → `[data-media-result]` says `Not saved: gone when you leave this page`
9. Press the button **Download**
10. → a file named `bayesian-regression.md` was saved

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

<details><summary><code>learn.form-not-kept</code> (failure) A browser that keeps nothing: the form says so and still works</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new document*
2. Let the browser refuse to store entries that begin with `learn-form` from the next page on, as when it is full
3. Reload the page
4. Type into `[data-form-wish]`: `Three rules for a clean notebook`
5. → `[data-form-kept]` says `This browser does not keep the form. Stay on this page until you are done.`
6. Press the button **Generate document**
7. → `[data-generation-status-message]` says `The document is ready.`

</details>

<details><summary><code>learn.section-cut</code> (failure) A section whose end is missing is not published until the reader completes it</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: publish

1. Open the page *a topic*
2. Press `[data-options]`
3. Press `[data-section-ai-panel]:not([hidden]) [data-form-line=model] > summary`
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
2. Press `[data-form-line=model] > summary`
3. Press the button **Try a different model**
4. Press the menuitem **demo/hostile…**
5. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
6. Press the button **Generate draft**
7. → `[data-record-result]` says `End of the answer.`
8. → there are 0 of `[data-record-result] iframe`
9. → there are 0 of `[data-record-result] img`
10. → there are 0 of `[data-record-result] a[href^='javascript']`

</details>

<details><summary><code>learn.hostile-address</code> (hostile) A script address is no source</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: model

1. Open the page *new source*
2. Type into the field **Web address…**: `javascript:window.__canary=1`
3. Type into `[data-generation-context-prompt]`: `Notes.`
4. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
5. Press the button **Generate draft**
6. Wait 1.5 s
7. → 0 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.tampered-storage</code> (hostile) A damaged draft in the browser storage does not break the studio</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic*
2. Put `{"title":"<img src=x onerror=window.__canary=1>","sections":"no list"}` into the browser storage entry `learn-record-result:v1:learn-hub:topic:old` (`name…`: into every entry that begins so; there must be one)
3. Put `{"title":"<img src=x onerror=window.__canary=1>","sections":"no list"}` into the browser storage entry `learn-record-result:v1:scikit-plots:topic:old` (`name…`: into every entry that begins so; there must be one)
4. Reload the page
5. → the button **Generate draft** can be used
6. → `[data-generation-library-status]` says `0 topic drafts`

</details>

<details><summary><code>learn.secret-in-draft</code> (hostile) A key in what would be published is refused; the draft stays</summary>

`_sphinx_ai_learn` · sites: template, learn · windows: desktop · effect: publish

Drafts become pull requests in a public repository.

1. Open the page *new topic*
2. Type into the field **What do you want?…**: `Explain gradient descent to a beginner`
3. Press the button **Generate draft**
4. → `[data-record-result]` says `Gradient descent, draft`
5. Type into `[data-publication-credit]`: `@TOKEN@`
6. Press the button **Send for review: the overview**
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
3. Press `[data-section-ai-panel]:not([hidden]) [data-form-line=model] > summary`
4. Press `[data-section-ai-panel]:not([hidden]) [aria-label='Try a different model']`
5. Press the menuitem **demo/hostile…**
6. Press `[data-section=continue-learning] :nth-match(.learn-question, 2)`
7. → `.learn-answer-turn` says `End of the answer.`
8. → there are 0 of `.learn-answer-turn img`
9. → there are 0 of `.learn-answer-turn a`

</details>
