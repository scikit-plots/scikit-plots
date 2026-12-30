# What is tested: learn-requests

Written by `docs_stack_ui.py guide` from `tools/maint_tools/docs_stack_ui_data/cases/learn-requests.json`. Do not edit it.
How to use it: [`UI_TESTING.md`](../UI_TESTING.md).

<details><summary><code>requests.video-as-it-opens</code> (normal) What the form for video sends when nothing was changed, for the topic whose page led to it</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

No server of the tests makes videos, so only the copy of the request can be compared.

1. Open the page *a topic with files*
2. Press the link **Create Another Video**
3. Press `[data-generation-copy-request]`
4. → the clipboard holds the kept request *video, as it opens*, letter by letter

</details>

<details><summary><code>requests.video-all-changed</code> (normal) What the form for video sends when every choice was changed, and again after it was saved and the page loaded anew</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new video*
2. Press `[data-form-line=about] > summary`
3. Press `[data-generation-context-tab=source]`
4. Press `[data-generation-context-record][value=source-joints]`
5. Type into `[data-form-wish]`: `Say which joint holds best.`
6. Press `[data-form-line=whom] > summary`
7. Press `[data-form-audience=student]`
8. Press `[data-form-audience=general]`
9. Press `[data-form-purpose=teach]`
10. Press `[data-form-purpose=understand]`
11. Press `.learn-form-more > summary`
12. Press `[data-form-skill=gaps]`
13. Press `[data-form-skill=explain]`
14. Press `[data-form-role=skeptic]`
15. Press `[data-form-role=explainer]`
16. Press `[data-form-line=settings] > summary`
17. Press `[data-form-setting=style][value='lecture']`
18. Press `[data-form-setting=length][value='deep']`
19. Press `[data-form-setting=aspect_ratio][value='9:16']`
20. Press `[data-form-setting=captions]`
21. Press `[data-form-setting=branding]`
22. Press `[data-generation-copy-request]`
23. → the clipboard holds the kept request *video, all changed*, letter by letter
24. Reload the page
25. Press `[data-generation-copy-request]`
26. → the clipboard holds the kept request *video, all changed*, letter by letter

</details>

<details><summary><code>requests.audio-as-it-opens</code> (normal) What the form for audio sends when nothing was changed, for the topic whose page led to it</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *a topic with files*
2. Press the link **Create Another Audio**
3. Press `[data-generation-copy-request]`
4. → the clipboard holds the kept request *audio, as it opens*, letter by letter
5. Press `[data-generation-submit]`
6. → what went to the speech service last is the kept request *audio, as it opens*, letter by letter

</details>

<details><summary><code>requests.audio-all-changed</code> (normal) What the form for audio sends when every choice was changed, and again after it was saved and the page loaded anew</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new audio*
2. Press `[data-form-line=about] > summary`
3. Press `[data-generation-context-tab=url]`
4. Type into `[data-generation-context-url]`: `https://example.org/joints`
5. Press `[data-form-line=settings] > summary`
6. Press `[data-form-standard]`
7. Type into `[data-form-wish]`: `Say which joint holds best.`
8. Press `[data-form-line=whom] > summary`
9. Press `[data-form-audience=student]`
10. Press `[data-form-audience=general]`
11. Press `[data-form-purpose=teach]`
12. Press `[data-form-purpose=understand]`
13. Press `.learn-form-more > summary`
14. Press `[data-form-skill=gaps]`
15. Press `[data-form-skill=explain]`
16. Press `[data-form-role=skeptic]`
17. Press `[data-form-role=explainer]`
18. Press `[data-form-setting=pacing][value='deliberate']`
19. Press `[data-form-setting=expand_acronyms]`
20. Press `[data-form-setting=verbalize_uncertainty]`
21. Press `[data-generation-copy-request]`
22. → the clipboard holds the kept request *audio, all changed*, letter by letter
23. Reload the page
24. Press `[data-generation-copy-request]`
25. → the clipboard holds the kept request *audio, all changed*, letter by letter
26. Press `[data-generation-submit]`
27. → what went to the speech service last is the kept request *audio, all changed*, letter by letter

</details>

<details><summary><code>requests.whiteboard-as-it-opens</code> (normal) What the form for whiteboard sends when nothing was changed, for the topic whose page led to it</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *a topic with files*
2. Press the link **Create Another Whiteboard**
3. Press `[data-generation-copy-request]`
4. → the clipboard holds the kept request *whiteboard, as it opens*, letter by letter
5. Press `[data-generation-submit]`
6. → what went to the pictures service last is the kept request *whiteboard, as it opens*, letter by letter

</details>

<details><summary><code>requests.whiteboard-all-changed</code> (normal) What the form for whiteboard sends when every choice was changed, and again after it was saved and the page loaded anew</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new whiteboard*
2. Press `[data-form-line=about] > summary`
3. Press `[data-generation-context-tab=prompt]`
4. Type into `[data-generation-context-prompt]`: `How a dovetail is cut.`
5. Press `[data-form-line=settings] > summary`
6. Press `[data-form-standard]`
7. Type into `[data-form-wish]`: `Say which joint holds best.`
8. Press `[data-form-line=whom] > summary`
9. Press `[data-form-audience=student]`
10. Press `[data-form-audience=general]`
11. Press `[data-form-purpose=teach]`
12. Press `[data-form-purpose=understand]`
13. Press `.learn-form-more > summary`
14. Press `[data-form-skill=gaps]`
15. Press `[data-form-skill=explain]`
16. Press `[data-form-role=skeptic]`
17. Press `[data-form-role=explainer]`
18. Press `[data-form-setting=size][value='1024x1536']`
19. Press `[data-form-setting=quality][value='high']`
20. Press `[data-form-setting=include_legend]`
21. Press `[data-form-setting=number_flow]`
22. Press `[data-generation-copy-request]`
23. → the clipboard holds the kept request *whiteboard, all changed*, letter by letter
24. Reload the page
25. Press `[data-generation-copy-request]`
26. → the clipboard holds the kept request *whiteboard, all changed*, letter by letter
27. Press `[data-generation-submit]`
28. → what went to the pictures service last is the kept request *whiteboard, all changed*, letter by letter

</details>

<details><summary><code>requests.document-as-it-opens</code> (normal) What the form for document sends when nothing was changed, for the topic whose page led to it</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *a topic with files*
2. Press the link **Create Another Document**
3. Press `[data-generation-copy-request]`
4. → the clipboard holds the kept request *document, as it opens*, letter by letter
5. Press `[data-generation-submit]`
6. → what went to the documents service last is the kept request *document, as it opens*, letter by letter

</details>

<details><summary><code>requests.document-all-changed</code> (normal) What the form for document sends when every choice was changed, and again after it was saved and the page loaded anew</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new document*
2. Press `[data-form-line=about] > summary`
3. Press `[data-generation-context-record][value=topic-wood]`
4. Press `[data-form-line=settings] > summary`
5. Press `[data-form-standard]`
6. Type into `[data-form-wish]`: `Say which joint holds best.`
7. Press `[data-form-line=whom] > summary`
8. Press `[data-form-audience=student]`
9. Press `[data-form-audience=general]`
10. Press `[data-form-purpose=teach]`
11. Press `[data-form-purpose=understand]`
12. Press `.learn-form-more > summary`
13. Press `[data-form-skill=gaps]`
14. Press `[data-form-skill=explain]`
15. Press `[data-form-role=skeptic]`
16. Press `[data-form-role=explainer]`
17. Type into `[data-form-title]`: `Joints in a table`
18. Press `[data-form-setting=format][value='rst']`
19. Press `[data-form-setting=structure][value='outline']`
20. Press `[data-form-setting=include_glossary]`
21. Press `[data-form-setting=include_applications]`
22. Press `[data-generation-copy-request]`
23. → the clipboard holds the kept request *document, all changed*, letter by letter
24. Reload the page
25. Press `[data-generation-copy-request]`
26. → the clipboard holds the kept request *document, all changed*, letter by letter
27. Press `[data-generation-submit]`
28. → what went to the documents service last is the kept request *document, all changed*, letter by letter

</details>

<details><summary><code>requests.topic-as-it-opens</code> (normal) What the form for a topic sends when only the least was filled in</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new topic*
2. Type into `[data-form-wish]`: `Which joints hold without glue.`
3. Press `[data-generation-copy-request]`
4. → the clipboard holds the kept request *topic, as it opens*, letter by letter
5. Press `[data-generation-submit]`
6. → what went to the chat service last is the kept request *topic, as it opens*, letter by letter

</details>

<details><summary><code>requests.topic-all-changed</code> (normal) What the form for a topic sends when every choice was changed, and again after it was saved and the page loaded anew</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new topic*
2. Press `[data-form-line=about] > summary`
3. Press `[data-generation-context-tab=topic]`
4. Press `[data-generation-context-record][value=topic-wood]`
5. Press `[data-generation-context-tab=source]`
6. Press `[data-generation-context-record][value=source-joints]`
7. Press `[data-generation-context-tab=url]`
8. Type into `[data-generation-context-url]`: `https://example.org/dovetail`
9. Press `[data-generation-context-tab=prompt]`
10. Type into `[data-generation-context-prompt]`: `A dovetail holds against a pull.`
11. Type into `[data-form-title]`: `Joints`
12. Type into `[data-form-wish]`: `Which joints hold without glue.`
13. Press `[data-form-line=whom] > summary`
14. Press `[data-form-audience=student]`
15. Press `[data-form-audience=general]`
16. Press `[data-form-purpose=teach]`
17. Press `[data-form-purpose=understand]`
18. Press `.learn-form-more > summary`
19. Press `[data-form-skill=structure]`
20. Press `[data-form-skill=explain]`
21. Press `[data-form-role=skeptic]`
22. Press `[data-form-role=explainer]`
23. Press `[data-form-line=settings] > summary`
24. Press `[data-form-setting=depth][value='deep']`
25. Press `[data-form-setting=strategy][value='critical']`
26. Press `[data-form-setting=surface_evidence_gaps]`
27. Press `[data-form-setting=include_review_questions]`
28. Press `[data-generation-copy-request]`
29. → the clipboard holds the kept request *topic, all changed*, letter by letter
30. Reload the page
31. Press `[data-generation-copy-request]`
32. → the clipboard holds the kept request *topic, all changed*, letter by letter
33. Press `[data-generation-submit]`
34. → what went to the chat service last is the kept request *topic, all changed*, letter by letter

</details>

<details><summary><code>requests.source-as-it-opens</code> (normal) What the form for a source sends when only the least was filled in</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new source*
2. Type into `[data-generation-context-url]`: `https://example.org/dovetail`
3. Type into `[data-generation-context-prompt]`: `A dovetail holds against a pull.`
4. Press `[data-generation-copy-request]`
5. → the clipboard holds the kept request *source, as it opens*, letter by letter
6. Press `[data-generation-submit]`
7. → what went to the chat service last is the kept request *source, as it opens*, letter by letter

</details>

<details><summary><code>requests.source-all-changed</code> (normal) What the form for a source sends when every choice was changed, and again after it was saved and the page loaded anew</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new source*
2. Press `[data-form-line=about] > summary`
3. Press `[data-generation-context-tab=topic]`
4. Press `[data-generation-context-record][value=topic-wood]`
5. Press `[data-generation-context-tab=source]`
6. Press `[data-generation-context-record][value=source-joints]`
7. Type into `[data-generation-context-url]`: `https://example.org/dovetail`
8. Type into `[data-generation-context-prompt]`: `A dovetail holds against a pull.`
9. Type into `[data-form-title]`: `Joints`
10. Type into `[data-form-wish]`: `Which joints hold without glue.`
11. Press `[data-form-line=whom] > summary`
12. Press `[data-form-audience=student]`
13. Press `[data-form-audience=general]`
14. Press `[data-form-purpose=teach]`
15. Press `[data-form-purpose=understand]`
16. Press `.learn-form-more > summary`
17. Press `[data-form-skill=structure]`
18. Press `[data-form-skill=explain]`
19. Press `[data-form-role=skeptic]`
20. Press `[data-form-role=explainer]`
21. Press `[data-form-line=settings] > summary`
22. Press `[data-form-setting=depth][value='deep']`
23. Press `[data-form-setting=strategy][value='critical']`
24. Press `[data-form-setting=surface_evidence_gaps]`
25. Press `[data-form-setting=include_review_questions]`
26. Press `[data-generation-copy-request]`
27. → the clipboard holds the kept request *source, all changed*, letter by letter
28. Reload the page
29. Press `[data-generation-copy-request]`
30. → the clipboard holds the kept request *source, all changed*, letter by letter
31. Press `[data-generation-submit]`
32. → what went to the chat service last is the kept request *source, all changed*, letter by letter

</details>

<details><summary><code>requests.problem-as-it-opens</code> (normal) What the form for an open problem sends when only the least was filled in</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new open problem*
2. Type into `[data-form-wish]`: `Which joints hold without glue.`
3. Press `[data-generation-copy-request]`
4. → the clipboard holds the kept request *open problem, as it opens*, letter by letter
5. Press `[data-generation-submit]`
6. → what went to the chat service last is the kept request *open problem, as it opens*, letter by letter

</details>

<details><summary><code>requests.problem-all-changed</code> (normal) What the form for an open problem sends when every choice was changed, and again after it was saved and the page loaded anew</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new open problem*
2. Press `[data-form-line=about] > summary`
3. Press `[data-generation-context-tab=topic]`
4. Press `[data-generation-context-record][value=topic-wood]`
5. Press `[data-generation-context-tab=source]`
6. Press `[data-generation-context-record][value=source-joints]`
7. Press `[data-generation-context-tab=url]`
8. Type into `[data-generation-context-url]`: `https://example.org/dovetail`
9. Press `[data-generation-context-tab=prompt]`
10. Type into `[data-generation-context-prompt]`: `A dovetail holds against a pull.`
11. Type into `[data-form-title]`: `Joints`
12. Type into `[data-form-wish]`: `Which joints hold without glue.`
13. Press `[data-form-line=whom] > summary`
14. Press `[data-form-audience=student]`
15. Press `[data-form-audience=general]`
16. Press `[data-form-purpose=teach]`
17. Press `[data-form-purpose=understand]`
18. Press `.learn-form-more > summary`
19. Press `[data-form-skill=structure]`
20. Press `[data-form-skill=explain]`
21. Press `[data-form-role=skeptic]`
22. Press `[data-form-role=explainer]`
23. Press `[data-form-line=settings] > summary`
24. Press `[data-form-setting=depth][value='deep']`
25. Press `[data-form-setting=strategy][value='critical']`
26. Press `[data-form-setting=surface_evidence_gaps]`
27. Press `[data-form-setting=include_review_questions]`
28. Press `[data-generation-copy-request]`
29. → the clipboard holds the kept request *open problem, all changed*, letter by letter
30. Reload the page
31. Press `[data-generation-copy-request]`
32. → the clipboard holds the kept request *open problem, all changed*, letter by letter
33. Press `[data-generation-submit]`
34. → what went to the chat service last is the kept request *open problem, all changed*, letter by letter

</details>

<details><summary><code>requests.skill-as-it-opens</code> (normal) What the form for a skill sends when only the least was filled in</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new skill*
2. Type into `[data-form-wish]`: `Which joints hold without glue.`
3. Press `[data-generation-copy-request]`
4. → the clipboard holds the kept request *skill, as it opens*, letter by letter
5. Press `[data-generation-submit]`
6. → what went to the chat service last is the kept request *skill, as it opens*, letter by letter

</details>

<details><summary><code>requests.skill-all-changed</code> (normal) What the form for a skill sends when every choice was changed, and again after it was saved and the page loaded anew</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new skill*
2. Press `[data-form-line=about] > summary`
3. Press `[data-generation-context-tab=topic]`
4. Press `[data-generation-context-record][value=topic-wood]`
5. Press `[data-generation-context-tab=source]`
6. Press `[data-generation-context-record][value=source-joints]`
7. Press `[data-generation-context-tab=url]`
8. Type into `[data-generation-context-url]`: `https://example.org/dovetail`
9. Press `[data-generation-context-tab=prompt]`
10. Type into `[data-generation-context-prompt]`: `A dovetail holds against a pull.`
11. Type into `[data-form-title]`: `Joints`
12. Type into `[data-form-wish]`: `Which joints hold without glue.`
13. Press `[data-form-line=whom] > summary`
14. Press `[data-form-audience=student]`
15. Press `[data-form-audience=general]`
16. Press `[data-form-purpose=teach]`
17. Press `[data-form-purpose=understand]`
18. Press `.learn-form-more > summary`
19. Press `[data-form-skill=structure]`
20. Press `[data-form-skill=explain]`
21. Press `[data-form-role=skeptic]`
22. Press `[data-form-role=explainer]`
23. Press `[data-form-line=settings] > summary`
24. Press `[data-form-setting=depth][value='deep']`
25. Press `[data-form-setting=strategy][value='critical']`
26. Press `[data-form-setting=surface_evidence_gaps]`
27. Press `[data-form-setting=include_review_questions]`
28. Press `[data-generation-copy-request]`
29. → the clipboard holds the kept request *skill, all changed*, letter by letter
30. Reload the page
31. Press `[data-generation-copy-request]`
32. → the clipboard holds the kept request *skill, all changed*, letter by letter
33. Press `[data-generation-submit]`
34. → what went to the chat service last is the kept request *skill, all changed*, letter by letter

</details>

<details><summary><code>requests.topic-prompt-as-it-opens</code> (normal) What the form for a topic prompt sends when only the least was filled in</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new topic prompt*
2. Type into `[data-form-wish]`: `Which joints hold without glue.`
3. Press `[data-generation-copy-request]`
4. → the clipboard holds the kept request *topic prompt, as it opens*, letter by letter
5. Press `[data-generation-submit]`
6. → what went to the chat service last is the kept request *topic prompt, as it opens*, letter by letter

</details>

<details><summary><code>requests.topic-prompt-all-changed</code> (normal) What the form for a topic prompt sends when every choice was changed, and again after it was saved and the page loaded anew</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new topic prompt*
2. Press `[data-form-line=about] > summary`
3. Press `[data-generation-context-tab=topic]`
4. Press `[data-generation-context-record][value=topic-wood]`
5. Press `[data-generation-context-tab=source]`
6. Press `[data-generation-context-record][value=source-joints]`
7. Press `[data-generation-context-tab=url]`
8. Type into `[data-generation-context-url]`: `https://example.org/dovetail`
9. Press `[data-generation-context-tab=prompt]`
10. Type into `[data-generation-context-prompt]`: `A dovetail holds against a pull.`
11. Type into `[data-form-title]`: `Joints`
12. Type into `[data-form-wish]`: `Which joints hold without glue.`
13. Press `[data-form-line=whom] > summary`
14. Press `[data-form-audience=student]`
15. Press `[data-form-audience=general]`
16. Press `[data-form-purpose=teach]`
17. Press `[data-form-purpose=understand]`
18. Press `.learn-form-more > summary`
19. Press `[data-form-skill=structure]`
20. Press `[data-form-skill=explain]`
21. Press `[data-form-role=skeptic]`
22. Press `[data-form-role=explainer]`
23. Press `[data-form-line=settings] > summary`
24. Press `[data-form-setting=depth][value='deep']`
25. Press `[data-form-setting=strategy][value='critical']`
26. Press `[data-form-setting=surface_evidence_gaps]`
27. Press `[data-form-setting=include_review_questions]`
28. Press `[data-generation-copy-request]`
29. → the clipboard holds the kept request *topic prompt, all changed*, letter by letter
30. Reload the page
31. Press `[data-generation-copy-request]`
32. → the clipboard holds the kept request *topic prompt, all changed*, letter by letter
33. Press `[data-generation-submit]`
34. → what went to the chat service last is the kept request *topic prompt, all changed*, letter by letter

</details>

<details><summary><code>requests.overview-as-it-opens</code> (normal) What one press sends for the overview of a topic when nothing was changed</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *a topic with files*
2. Press `.learn-section[data-section=summary] [data-generate]`
3. → what went to the chat service last is the kept request *overview, as it opens*, letter by letter
4. Press `.learn-section[data-section=summary] [data-options]`
5. Press `[data-section-ai-panel]:not([hidden]) [data-section-ai-copy]`
6. → the clipboard holds the kept request *overview, as it opens*, letter by letter

</details>

<details><summary><code>requests.overview-all-changed</code> (normal) What is sent for the overview of a topic when every choice was changed and the other sections go along, and again after its draft brought the choices back</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *a topic with files*
2. Press `.learn-section[data-section=summary] [data-options]`
3. Press `[data-section-ai-panel]:not([hidden]) [data-form-line=about] > summary`
4. Press `[data-section-ai-parts]`
5. Press `[data-section-ai-panel]:not([hidden]) [data-form-line=whom] > summary`
6. Press `[data-form-audience=student]`
7. Press `[data-form-audience=general]`
8. Press `[data-form-purpose=teach]`
9. Press `[data-form-purpose=understand]`
10. Press `[data-section-ai-panel]:not([hidden]) .learn-form-more > summary`
11. Press `[data-form-skill=gaps]`
12. Press `[data-form-skill=explain]`
13. Press `[data-form-role=skeptic]`
14. Press `[data-form-role=explainer]`
15. Press `[data-section-ai-panel]:not([hidden]) [data-form-line=settings] > summary`
16. Press `[data-section-ai-panel]:not([hidden]) [data-form-setting=depth][value='deep']`
17. Type into `[data-form-wish]`: `Say which joint holds best.`
18. Press `[data-section-ai-panel]:not([hidden]) [data-section-ai-copy]`
19. → the clipboard holds the kept request *overview, all changed*, letter by letter
20. Press `[data-section-ai-panel]:not([hidden]) [data-section-ai-run]`
21. → what went to the chat service last is the kept request *overview, all changed*, letter by letter
22. Wait 1 s
23. Reload the page
24. Press `.learn-section[data-section=summary] [data-options]`
25. Press `[data-section-ai-panel]:not([hidden]) [data-section-ai-copy]`
26. → the clipboard holds the kept request *overview, all changed*, letter by letter

</details>

<details><summary><code>requests.part-as-it-opens</code> (normal) What one press sends for one part of a topic when nothing was changed</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *a topic with files*
2. Press `.learn-section[data-section=stock] [data-generate]`
3. → what went to the chat service last is the kept request *part, as it opens*, letter by letter
4. Press `.learn-section[data-section=stock] [data-options]`
5. Press `[data-section-ai-panel]:not([hidden]) [data-section-ai-copy]`
6. → the clipboard holds the kept request *part, as it opens*, letter by letter

</details>

<details><summary><code>requests.part-all-changed</code> (normal) What is sent for one part of a topic when every choice was changed, and again after its draft brought the choices back</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *a topic with files*
2. Press `.learn-section[data-section=stock] [data-options]`
3. Press `[data-section-ai-panel]:not([hidden]) [data-form-line=whom] > summary`
4. Press `[data-form-audience=student]`
5. Press `[data-form-audience=general]`
6. Press `[data-form-purpose=teach]`
7. Press `[data-form-purpose=understand]`
8. Press `[data-section-ai-panel]:not([hidden]) .learn-form-more > summary`
9. Press `[data-form-skill=gaps]`
10. Press `[data-form-skill=explain]`
11. Press `[data-form-role=skeptic]`
12. Press `[data-form-role=explainer]`
13. Press `[data-section-ai-panel]:not([hidden]) [data-form-line=settings] > summary`
14. Press `[data-section-ai-panel]:not([hidden]) [data-form-setting=depth][value='deep']`
15. Type into `[data-form-wish]`: `Say which joint holds best.`
16. Press `[data-section-ai-panel]:not([hidden]) [data-section-ai-copy]`
17. → the clipboard holds the kept request *part, all changed*, letter by letter
18. Press `[data-section-ai-panel]:not([hidden]) [data-section-ai-run]`
19. → what went to the chat service last is the kept request *part, all changed*, letter by letter
20. Wait 1 s
21. Reload the page
22. Press `.learn-section[data-section=stock] [data-options]`
23. Press `[data-section-ai-panel]:not([hidden]) [data-section-ai-copy]`
24. → the clipboard holds the kept request *part, all changed*, letter by letter

</details>

<details><summary><code>requests.video-saved-before</code> (edge) A form for a video that was saved in December 2026 comes back whole</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: browser

1. Open the page *new video*
2. Put `{"version":1,"saved_at":"2026-12-29T09:00:00.000Z","state":{"context":{"policy":"exclusive","active":"source","topic_ids":[],"source_ids":["source-joints"],"url":"","prompt":""},"lenses":{"audiences":["student"],"purposes":["teach"],"skills":["gaps"],"roles":["skeptic"]},"instructions":"Say which joint holds best.","style":"lecture","length":"deep","aspect_ratio":"9:16","captions":false,"branding":false}}` into the browser storage entry `learn-video:v2:learn-hub:draft` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. → `[data-form-left-said]` says `You saved a form here on December 29`
5. Press `[data-form-open]`
6. Press `[data-generation-copy-request]`
7. → the clipboard holds the kept request *video, all changed*, letter by letter

</details>

<details><summary><code>requests.audio-saved-before</code> (edge) A form for an audio that was saved in December 2026 comes back whole</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: browser

1. Open the page *new audio*
2. Put `{"version":1,"saved_at":"2026-12-29T09:00:00.000Z","state":{"context":{"policy":"exclusive","active":"url","topic_ids":[],"source_ids":[],"url":"https://example.org/joints","prompt":""},"lenses":{"audiences":["student"],"purposes":["teach"],"skills":["gaps"],"roles":["skeptic"]},"instructions":"Say which joint holds best.","pacing":"deliberate","expand_acronyms":true,"verbalize_uncertainty":true}}` into the browser storage entry `learn-audio:v2:learn-hub:draft` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. → `[data-form-left-said]` says `You saved a form here on December 29`
5. Press `[data-form-open]`
6. Press `[data-generation-copy-request]`
7. → the clipboard holds the kept request *audio, all changed*, letter by letter

</details>

<details><summary><code>requests.whiteboard-saved-before</code> (edge) A form for a whiteboard that was saved in December 2026 comes back whole</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: browser

1. Open the page *new whiteboard*
2. Put `{"version":1,"saved_at":"2026-12-29T09:00:00.000Z","state":{"context":{"policy":"exclusive","active":"prompt","topic_ids":[],"source_ids":[],"url":"","prompt":"How a dovetail is cut."},"lenses":{"audiences":["student"],"purposes":["teach"],"skills":["gaps"],"roles":["skeptic"]},"instructions":"Say which joint holds best.","size":"1024x1536","quality":"high","include_legend":true,"number_flow":true}}` into the browser storage entry `learn-whiteboard:v2:learn-hub:draft` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. → `[data-form-left-said]` says `You saved a form here on December 29`
5. Press `[data-form-open]`
6. Press `[data-generation-copy-request]`
7. → the clipboard holds the kept request *whiteboard, all changed*, letter by letter

</details>

<details><summary><code>requests.document-saved-before</code> (edge) A form for a document that was saved in December 2026 comes back whole</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: browser

1. Open the page *new document*
2. Put `{"version":1,"saved_at":"2026-12-29T09:00:00.000Z","state":{"context":{"policy":"exclusive","active":"topic","topic_ids":["topic-wood"],"source_ids":[],"url":"","prompt":""},"lenses":{"audiences":["student"],"purposes":["teach"],"skills":["gaps"],"roles":["skeptic"]},"instructions":"Say which joint holds best.","document_title":"Joints in a table","format":"rst","structure":"outline","include_glossary":true,"include_applications":true}}` into the browser storage entry `learn-document:v2:learn-hub:draft` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. → `[data-form-left-said]` says `You saved a form here on December 29`
5. Press `[data-form-open]`
6. Press `[data-generation-copy-request]`
7. → the clipboard holds the kept request *document, all changed*, letter by letter

</details>

<details><summary><code>requests.topic-saved-before</code> (edge) A form for a topic that was saved in December 2026 comes back whole</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: browser

1. Open the page *new topic*
2. Put `{"version":1,"saved_at":"2026-12-29T09:00:00.000Z","state":{"title":"Joints","brief":"Which joints hold without glue.","context":{"policy":"composable","active":"prompt","topic_ids":["topic-wood"],"source_ids":["source-joints"],"url":"https://example.org/dovetail","prompt":"A dovetail holds against a pull."},"profile":{"audiences":["student"],"purposes":["teach"],"skills":["structure"],"roles":["skeptic"],"depth":"deep"},"advanced":{"strategy":"critical","surface_evidence_gaps":false,"include_review_questions":false}}}` into the browser storage entry `learn-record-studio:v3:learn-hub:topic` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. → `[data-form-left-said]` says `You saved a form here on December 29`
5. Press `[data-form-open]`
6. Press `[data-generation-copy-request]`
7. → the clipboard holds the kept request *topic, all changed*, letter by letter

</details>

<details><summary><code>requests.source-saved-before</code> (edge) A form for a source that was saved in December 2026 comes back whole</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: browser

1. Open the page *new source*
2. Put `{"version":1,"saved_at":"2026-12-29T09:00:00.000Z","state":{"title":"Joints","brief":"Which joints hold without glue.","context":{"policy":"composable","active":"prompt","topic_ids":["topic-wood"],"source_ids":["source-joints"],"url":"https://example.org/dovetail","prompt":"A dovetail holds against a pull."},"profile":{"audiences":["student"],"purposes":["teach"],"skills":["structure"],"roles":["skeptic"],"depth":"deep"},"advanced":{"strategy":"critical","surface_evidence_gaps":false,"include_review_questions":false}}}` into the browser storage entry `learn-record-studio:v3:learn-hub:source` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. → `[data-form-left-said]` says `You saved a form here on December 29`
5. Press `[data-form-open]`
6. Press `[data-generation-copy-request]`
7. → the clipboard holds the kept request *source, all changed*, letter by letter

</details>

<details><summary><code>requests.problem-saved-before</code> (edge) A form for an open problem that was saved in December 2026 comes back whole</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: browser

1. Open the page *new open problem*
2. Put `{"version":1,"saved_at":"2026-12-29T09:00:00.000Z","state":{"title":"Joints","brief":"Which joints hold without glue.","context":{"policy":"composable","active":"prompt","topic_ids":["topic-wood"],"source_ids":["source-joints"],"url":"https://example.org/dovetail","prompt":"A dovetail holds against a pull."},"profile":{"audiences":["student"],"purposes":["teach"],"skills":["structure"],"roles":["skeptic"],"depth":"deep"},"advanced":{"strategy":"critical","surface_evidence_gaps":false,"include_review_questions":false}}}` into the browser storage entry `learn-record-studio:v3:learn-hub:problem` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. → `[data-form-left-said]` says `You saved a form here on December 29`
5. Press `[data-form-open]`
6. Press `[data-generation-copy-request]`
7. → the clipboard holds the kept request *open problem, all changed*, letter by letter

</details>

<details><summary><code>requests.skill-saved-before</code> (edge) A form for a skill that was saved in December 2026 comes back whole</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: browser

1. Open the page *new skill*
2. Put `{"version":1,"saved_at":"2026-12-29T09:00:00.000Z","state":{"title":"Joints","brief":"Which joints hold without glue.","context":{"policy":"composable","active":"prompt","topic_ids":["topic-wood"],"source_ids":["source-joints"],"url":"https://example.org/dovetail","prompt":"A dovetail holds against a pull."},"profile":{"audiences":["student"],"purposes":["teach"],"skills":["structure"],"roles":["skeptic"],"depth":"deep"},"advanced":{"strategy":"critical","surface_evidence_gaps":false,"include_review_questions":false}}}` into the browser storage entry `learn-record-studio:v3:learn-hub:skill` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. → `[data-form-left-said]` says `You saved a form here on December 29`
5. Press `[data-form-open]`
6. Press `[data-generation-copy-request]`
7. → the clipboard holds the kept request *skill, all changed*, letter by letter

</details>

<details><summary><code>requests.topic-prompt-saved-before</code> (edge) A form for a topic prompt that was saved in December 2026 comes back whole</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: browser

1. Open the page *new topic prompt*
2. Put `{"version":1,"saved_at":"2026-12-29T09:00:00.000Z","state":{"title":"Joints","brief":"Which joints hold without glue.","context":{"policy":"composable","active":"prompt","topic_ids":["topic-wood"],"source_ids":["source-joints"],"url":"https://example.org/dovetail","prompt":"A dovetail holds against a pull."},"profile":{"audiences":["student"],"purposes":["teach"],"skills":["structure"],"roles":["skeptic"],"depth":"deep"},"advanced":{"strategy":"critical","surface_evidence_gaps":false,"include_review_questions":false}}}` into the browser storage entry `learn-record-studio:v3:learn-hub:topic-prompt` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. → `[data-form-left-said]` says `You saved a form here on December 29`
5. Press `[data-form-open]`
6. Press `[data-generation-copy-request]`
7. → the clipboard holds the kept request *topic prompt, all changed*, letter by letter

</details>
