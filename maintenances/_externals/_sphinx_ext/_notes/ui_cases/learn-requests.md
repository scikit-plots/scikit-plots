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
2. Press `[data-generation-context-tab=source]`
3. Press `[data-generation-context-record][value=source-joints]`
4. Type into `[name=instructions]`: `Say which joint holds best.`
5. Press `[data-video-audience=student]`
6. Press `[data-video-audience=general]`
7. Press `[data-video-purpose=teach]`
8. Press `[data-video-purpose=understand]`
9. Press `[data-video-skill=gaps]`
10. Press `[data-video-skill=explain]`
11. Press `[data-video-role=skeptic]`
12. Press `[data-video-role=explainer]`
13. Choose `Lecture` in `[name=style]`
14. Choose `Deep · 6–10 min` in `[name=length]`
15. Press `.learn-generation-advanced > summary`
16. Choose `9:16 · Portrait` in `[name=aspect_ratio]`
17. Press `[name=captions]`
18. Press `[name=branding]`
19. Press `[data-generation-copy-request]`
20. → the clipboard holds the kept request *video, all changed*, letter by letter
21. Press `[data-generation-save-draft]`
22. Reload the page
23. Press `[data-generation-copy-request]`
24. → the clipboard holds the kept request *video, all changed*, letter by letter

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
2. Press `[data-generation-context-tab=url]`
3. Type into `[data-generation-context-url]`: `https://example.org/joints`
4. Type into `[name=instructions]`: `Say which joint holds best.`
5. Press `[data-audio-audience=student]`
6. Press `[data-audio-audience=general]`
7. Press `[data-audio-purpose=teach]`
8. Press `[data-audio-purpose=understand]`
9. Press `[data-audio-skill=gaps]`
10. Press `[data-audio-skill=explain]`
11. Press `[data-audio-role=skeptic]`
12. Press `[data-audio-role=explainer]`
13. Press `.learn-generation-advanced > summary`
14. Choose `Deliberate · explain step by step` in `[name=pacing]`
15. Press `[name=expand_acronyms]`
16. Press `[name=verbalize_uncertainty]`
17. Press `[data-generation-copy-request]`
18. → the clipboard holds the kept request *audio, all changed*, letter by letter
19. Press `[data-generation-save-draft]`
20. Reload the page
21. Press `[data-generation-copy-request]`
22. → the clipboard holds the kept request *audio, all changed*, letter by letter
23. Press `[data-generation-submit]`
24. → what went to the speech service last is the kept request *audio, all changed*, letter by letter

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
2. Press `[data-generation-context-tab=prompt]`
3. Type into `[data-generation-context-prompt]`: `How a dovetail is cut.`
4. Type into `[name=instructions]`: `Say which joint holds best.`
5. Press `[data-whiteboard-audience=student]`
6. Press `[data-whiteboard-audience=general]`
7. Press `[data-whiteboard-purpose=teach]`
8. Press `[data-whiteboard-purpose=understand]`
9. Press `[data-whiteboard-skill=gaps]`
10. Press `[data-whiteboard-skill=explain]`
11. Press `[data-whiteboard-role=skeptic]`
12. Press `[data-whiteboard-role=explainer]`
13. Choose `Portrait · 2:3` in `[name=size]`
14. Press `.learn-generation-advanced > summary`
15. Choose `High` in `[name=quality]`
16. Press `[name=include_legend]`
17. Press `[name=number_flow]`
18. Press `[data-generation-copy-request]`
19. → the clipboard holds the kept request *whiteboard, all changed*, letter by letter
20. Press `[data-generation-save-draft]`
21. Reload the page
22. Press `[data-generation-copy-request]`
23. → the clipboard holds the kept request *whiteboard, all changed*, letter by letter
24. Press `[data-generation-submit]`
25. → what went to the pictures service last is the kept request *whiteboard, all changed*, letter by letter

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
2. Press `[data-generation-context-record][value=topic-wood]`
3. Type into `[name=instructions]`: `Say which joint holds best.`
4. Press `[data-document-audience=student]`
5. Press `[data-document-audience=general]`
6. Press `[data-document-purpose=teach]`
7. Press `[data-document-purpose=understand]`
8. Press `[data-document-skill=gaps]`
9. Press `[data-document-skill=explain]`
10. Press `[data-document-role=skeptic]`
11. Press `[data-document-role=explainer]`
12. Type into `[name=document_title]`: `Joints in a table`
13. Choose `reStructuredText (.rst)` in `[name=format]`
14. Press `.learn-generation-advanced > summary`
15. Choose `Outline-first` in `[name=structure]`
16. Press `[name=include_glossary]`
17. Press `[name=include_applications]`
18. Press `[data-generation-copy-request]`
19. → the clipboard holds the kept request *document, all changed*, letter by letter
20. Press `[data-generation-save-draft]`
21. Reload the page
22. Press `[data-generation-copy-request]`
23. → the clipboard holds the kept request *document, all changed*, letter by letter
24. Press `[data-generation-submit]`
25. → what went to the documents service last is the kept request *document, all changed*, letter by letter

</details>

<details><summary><code>requests.topic-as-it-opens</code> (normal) What the form for a topic sends when only the least was filled in</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new topic*
2. Type into `[data-record-brief]`: `Which joints hold without glue.`
3. Press `[data-generation-copy-request]`
4. → the clipboard holds the kept request *topic, as it opens*, letter by letter
5. Press `[data-generation-submit]`
6. → what went to the chat service last is the kept request *topic, as it opens*, letter by letter

</details>

<details><summary><code>requests.topic-all-changed</code> (normal) What the form for a topic sends when every choice was changed, and again after it was saved and the page loaded anew</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new topic*
2. Press `[data-generation-context-tab=topic]`
3. Press `[data-generation-context-record][value=topic-wood]`
4. Press `[data-generation-context-tab=source]`
5. Press `[data-generation-context-record][value=source-joints]`
6. Press `[data-generation-context-tab=url]`
7. Type into `[data-generation-context-url]`: `https://example.org/dovetail`
8. Press `[data-generation-context-tab=prompt]`
9. Type into `[data-generation-context-prompt]`: `A dovetail holds against a pull.`
10. Type into `[data-record-title]`: `Joints`
11. Type into `[data-record-brief]`: `Which joints hold without glue.`
12. Press `[data-record-audience=student]`
13. Press `[data-record-audience=general]`
14. Press `[data-record-purpose=teach]`
15. Press `[data-record-purpose=understand]`
16. Press `[data-record-skill=structure]`
17. Press `[data-record-skill=explain]`
18. Press `[data-record-role=skeptic]`
19. Press `[data-record-role=explainer]`
20. Choose `Deep` in `[data-record-depth]`
21. Press `.learn-generation-advanced > summary`
22. Choose `Critical · assumptions and limitations first` in `[data-record-advanced-strategy]`
23. Press `[data-record-advanced-evidence]`
24. Press `[data-record-advanced-questions]`
25. Press `[data-generation-copy-request]`
26. → the clipboard holds the kept request *topic, all changed*, letter by letter
27. Press `[data-generation-save-draft]`
28. Reload the page
29. Press `[data-generation-copy-request]`
30. → the clipboard holds the kept request *topic, all changed*, letter by letter
31. Press `[data-generation-submit]`
32. → what went to the chat service last is the kept request *topic, all changed*, letter by letter

</details>

<details><summary><code>requests.source-as-it-opens</code> (normal) What the form for a source sends when only the least was filled in</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new source*
2. Press `[data-generation-context-tab=url]`
3. Type into `[data-generation-context-url]`: `https://example.org/dovetail`
4. Press `[data-generation-context-tab=prompt]`
5. Type into `[data-generation-context-prompt]`: `A dovetail holds against a pull.`
6. Press `[data-generation-copy-request]`
7. → the clipboard holds the kept request *source, as it opens*, letter by letter
8. Press `[data-generation-submit]`
9. → what went to the chat service last is the kept request *source, as it opens*, letter by letter

</details>

<details><summary><code>requests.source-all-changed</code> (normal) What the form for a source sends when every choice was changed, and again after it was saved and the page loaded anew</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new source*
2. Press `[data-generation-context-tab=topic]`
3. Press `[data-generation-context-record][value=topic-wood]`
4. Press `[data-generation-context-tab=source]`
5. Press `[data-generation-context-record][value=source-joints]`
6. Press `[data-generation-context-tab=url]`
7. Type into `[data-generation-context-url]`: `https://example.org/dovetail`
8. Press `[data-generation-context-tab=prompt]`
9. Type into `[data-generation-context-prompt]`: `A dovetail holds against a pull.`
10. Type into `[data-record-title]`: `Joints`
11. Type into `[data-record-brief]`: `Which joints hold without glue.`
12. Press `[data-record-audience=student]`
13. Press `[data-record-audience=general]`
14. Press `[data-record-purpose=teach]`
15. Press `[data-record-purpose=understand]`
16. Press `[data-record-skill=structure]`
17. Press `[data-record-skill=explain]`
18. Press `[data-record-role=skeptic]`
19. Press `[data-record-role=explainer]`
20. Choose `Deep` in `[data-record-depth]`
21. Press `.learn-generation-advanced > summary`
22. Choose `Critical · assumptions and limitations first` in `[data-record-advanced-strategy]`
23. Press `[data-record-advanced-evidence]`
24. Press `[data-record-advanced-questions]`
25. Press `[data-generation-copy-request]`
26. → the clipboard holds the kept request *source, all changed*, letter by letter
27. Press `[data-generation-save-draft]`
28. Reload the page
29. Press `[data-generation-copy-request]`
30. → the clipboard holds the kept request *source, all changed*, letter by letter
31. Press `[data-generation-submit]`
32. → what went to the chat service last is the kept request *source, all changed*, letter by letter

</details>

<details><summary><code>requests.problem-as-it-opens</code> (normal) What the form for an open problem sends when only the least was filled in</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new open problem*
2. Type into `[data-record-brief]`: `Which joints hold without glue.`
3. Press `[data-generation-copy-request]`
4. → the clipboard holds the kept request *open problem, as it opens*, letter by letter
5. Press `[data-generation-submit]`
6. → what went to the chat service last is the kept request *open problem, as it opens*, letter by letter

</details>

<details><summary><code>requests.problem-all-changed</code> (normal) What the form for an open problem sends when every choice was changed, and again after it was saved and the page loaded anew</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new open problem*
2. Press `[data-generation-context-tab=topic]`
3. Press `[data-generation-context-record][value=topic-wood]`
4. Press `[data-generation-context-tab=source]`
5. Press `[data-generation-context-record][value=source-joints]`
6. Press `[data-generation-context-tab=url]`
7. Type into `[data-generation-context-url]`: `https://example.org/dovetail`
8. Press `[data-generation-context-tab=prompt]`
9. Type into `[data-generation-context-prompt]`: `A dovetail holds against a pull.`
10. Type into `[data-record-title]`: `Joints`
11. Type into `[data-record-brief]`: `Which joints hold without glue.`
12. Press `[data-record-audience=student]`
13. Press `[data-record-audience=general]`
14. Press `[data-record-purpose=teach]`
15. Press `[data-record-purpose=understand]`
16. Press `[data-record-skill=structure]`
17. Press `[data-record-skill=explain]`
18. Press `[data-record-role=skeptic]`
19. Press `[data-record-role=explainer]`
20. Choose `Deep` in `[data-record-depth]`
21. Press `.learn-generation-advanced > summary`
22. Choose `Critical · assumptions and limitations first` in `[data-record-advanced-strategy]`
23. Press `[data-record-advanced-evidence]`
24. Press `[data-record-advanced-questions]`
25. Press `[data-generation-copy-request]`
26. → the clipboard holds the kept request *open problem, all changed*, letter by letter
27. Press `[data-generation-save-draft]`
28. Reload the page
29. Press `[data-generation-copy-request]`
30. → the clipboard holds the kept request *open problem, all changed*, letter by letter
31. Press `[data-generation-submit]`
32. → what went to the chat service last is the kept request *open problem, all changed*, letter by letter

</details>

<details><summary><code>requests.skill-as-it-opens</code> (normal) What the form for a skill sends when only the least was filled in</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new skill*
2. Type into `[data-record-brief]`: `Which joints hold without glue.`
3. Press `[data-generation-copy-request]`
4. → the clipboard holds the kept request *skill, as it opens*, letter by letter
5. Press `[data-generation-submit]`
6. → what went to the chat service last is the kept request *skill, as it opens*, letter by letter

</details>

<details><summary><code>requests.skill-all-changed</code> (normal) What the form for a skill sends when every choice was changed, and again after it was saved and the page loaded anew</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new skill*
2. Press `[data-generation-context-tab=topic]`
3. Press `[data-generation-context-record][value=topic-wood]`
4. Press `[data-generation-context-tab=source]`
5. Press `[data-generation-context-record][value=source-joints]`
6. Press `[data-generation-context-tab=url]`
7. Type into `[data-generation-context-url]`: `https://example.org/dovetail`
8. Press `[data-generation-context-tab=prompt]`
9. Type into `[data-generation-context-prompt]`: `A dovetail holds against a pull.`
10. Type into `[data-record-title]`: `Joints`
11. Type into `[data-record-brief]`: `Which joints hold without glue.`
12. Press `[data-record-audience=student]`
13. Press `[data-record-audience=general]`
14. Press `[data-record-purpose=teach]`
15. Press `[data-record-purpose=understand]`
16. Press `[data-record-skill=structure]`
17. Press `[data-record-skill=explain]`
18. Press `[data-record-role=skeptic]`
19. Press `[data-record-role=explainer]`
20. Choose `Deep` in `[data-record-depth]`
21. Press `.learn-generation-advanced > summary`
22. Choose `Critical · assumptions and limitations first` in `[data-record-advanced-strategy]`
23. Press `[data-record-advanced-evidence]`
24. Press `[data-record-advanced-questions]`
25. Press `[data-generation-copy-request]`
26. → the clipboard holds the kept request *skill, all changed*, letter by letter
27. Press `[data-generation-save-draft]`
28. Reload the page
29. Press `[data-generation-copy-request]`
30. → the clipboard holds the kept request *skill, all changed*, letter by letter
31. Press `[data-generation-submit]`
32. → what went to the chat service last is the kept request *skill, all changed*, letter by letter

</details>

<details><summary><code>requests.topic-prompt-as-it-opens</code> (normal) What the form for a topic prompt sends when only the least was filled in</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new topic prompt*
2. Type into `[data-record-brief]`: `Which joints hold without glue.`
3. Press `[data-generation-copy-request]`
4. → the clipboard holds the kept request *topic prompt, as it opens*, letter by letter
5. Press `[data-generation-submit]`
6. → what went to the chat service last is the kept request *topic prompt, as it opens*, letter by letter

</details>

<details><summary><code>requests.topic-prompt-all-changed</code> (normal) What the form for a topic prompt sends when every choice was changed, and again after it was saved and the page loaded anew</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: model

1. Open the page *new topic prompt*
2. Press `[data-generation-context-tab=topic]`
3. Press `[data-generation-context-record][value=topic-wood]`
4. Press `[data-generation-context-tab=source]`
5. Press `[data-generation-context-record][value=source-joints]`
6. Press `[data-generation-context-tab=url]`
7. Type into `[data-generation-context-url]`: `https://example.org/dovetail`
8. Press `[data-generation-context-tab=prompt]`
9. Type into `[data-generation-context-prompt]`: `A dovetail holds against a pull.`
10. Type into `[data-record-title]`: `Joints`
11. Type into `[data-record-brief]`: `Which joints hold without glue.`
12. Press `[data-record-audience=student]`
13. Press `[data-record-audience=general]`
14. Press `[data-record-purpose=teach]`
15. Press `[data-record-purpose=understand]`
16. Press `[data-record-skill=structure]`
17. Press `[data-record-skill=explain]`
18. Press `[data-record-role=skeptic]`
19. Press `[data-record-role=explainer]`
20. Choose `Deep` in `[data-record-depth]`
21. Press `.learn-generation-advanced > summary`
22. Choose `Critical · assumptions and limitations first` in `[data-record-advanced-strategy]`
23. Press `[data-record-advanced-evidence]`
24. Press `[data-record-advanced-questions]`
25. Press `[data-generation-copy-request]`
26. → the clipboard holds the kept request *topic prompt, all changed*, letter by letter
27. Press `[data-generation-save-draft]`
28. Reload the page
29. Press `[data-generation-copy-request]`
30. → the clipboard holds the kept request *topic prompt, all changed*, letter by letter
31. Press `[data-generation-submit]`
32. → what went to the chat service last is the kept request *topic prompt, all changed*, letter by letter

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
3. Press `[data-section-ai-parts]`
4. Press `[data-section-ai-audience=student]`
5. Press `[data-section-ai-audience=general]`
6. Press `[data-section-ai-purpose=teach]`
7. Press `[data-section-ai-purpose=understand]`
8. Press `[data-section-ai-skill=gaps]`
9. Press `[data-section-ai-skill=explain]`
10. Press `[data-section-ai-role=skeptic]`
11. Press `[data-section-ai-role=explainer]`
12. Choose `Deep` in `[data-section-ai-depth]`
13. Type into `[data-section-ai-instructions]`: `Say which joint holds best.`
14. Press `[data-section-ai-panel]:not([hidden]) [data-section-ai-copy]`
15. → the clipboard holds the kept request *overview, all changed*, letter by letter
16. Press `[data-section-ai-panel]:not([hidden]) [data-section-ai-run]`
17. → what went to the chat service last is the kept request *overview, all changed*, letter by letter
18. Wait 1 s
19. Reload the page
20. Press `.learn-section[data-section=summary] [data-options]`
21. Press `[data-section-ai-panel]:not([hidden]) [data-section-ai-copy]`
22. → the clipboard holds the kept request *overview, all changed*, letter by letter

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
3. Press `[data-section-ai-audience=student]`
4. Press `[data-section-ai-audience=general]`
5. Press `[data-section-ai-purpose=teach]`
6. Press `[data-section-ai-purpose=understand]`
7. Press `[data-section-ai-skill=gaps]`
8. Press `[data-section-ai-skill=explain]`
9. Press `[data-section-ai-role=skeptic]`
10. Press `[data-section-ai-role=explainer]`
11. Choose `Deep` in `[data-section-ai-depth]`
12. Type into `[data-section-ai-instructions]`: `Say which joint holds best.`
13. Press `[data-section-ai-panel]:not([hidden]) [data-section-ai-copy]`
14. → the clipboard holds the kept request *part, all changed*, letter by letter
15. Press `[data-section-ai-panel]:not([hidden]) [data-section-ai-run]`
16. → what went to the chat service last is the kept request *part, all changed*, letter by letter
17. Wait 1 s
18. Reload the page
19. Press `.learn-section[data-section=stock] [data-options]`
20. Press `[data-section-ai-panel]:not([hidden]) [data-section-ai-copy]`
21. → the clipboard holds the kept request *part, all changed*, letter by letter

</details>

<details><summary><code>requests.video-saved-before</code> (edge) A form for a video that was saved in December 2026 comes back whole</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: browser

1. Open the page *new video*
2. Put `{"version":1,"saved_at":"2026-12-29T09:00:00.000Z","state":{"context":{"policy":"exclusive","active":"source","topic_ids":[],"source_ids":["source-joints"],"url":"","prompt":""},"lenses":{"audiences":["student"],"purposes":["teach"],"skills":["gaps"],"roles":["skeptic"]},"instructions":"Say which joint holds best.","style":"lecture","length":"deep","aspect_ratio":"9:16","captions":false,"branding":false}}` into the browser storage entry `learn-video:v2:learn-hub:draft` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. Press `[data-generation-copy-request]`
5. → the clipboard holds the kept request *video, all changed*, letter by letter

</details>

<details><summary><code>requests.audio-saved-before</code> (edge) A form for an audio that was saved in December 2026 comes back whole</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: browser

1. Open the page *new audio*
2. Put `{"version":1,"saved_at":"2026-12-29T09:00:00.000Z","state":{"context":{"policy":"exclusive","active":"url","topic_ids":[],"source_ids":[],"url":"https://example.org/joints","prompt":""},"lenses":{"audiences":["student"],"purposes":["teach"],"skills":["gaps"],"roles":["skeptic"]},"instructions":"Say which joint holds best.","pacing":"deliberate","expand_acronyms":true,"verbalize_uncertainty":true}}` into the browser storage entry `learn-audio:v2:learn-hub:draft` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. Press `[data-generation-copy-request]`
5. → the clipboard holds the kept request *audio, all changed*, letter by letter

</details>

<details><summary><code>requests.whiteboard-saved-before</code> (edge) A form for a whiteboard that was saved in December 2026 comes back whole</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: browser

1. Open the page *new whiteboard*
2. Put `{"version":1,"saved_at":"2026-12-29T09:00:00.000Z","state":{"context":{"policy":"exclusive","active":"prompt","topic_ids":[],"source_ids":[],"url":"","prompt":"How a dovetail is cut."},"lenses":{"audiences":["student"],"purposes":["teach"],"skills":["gaps"],"roles":["skeptic"]},"instructions":"Say which joint holds best.","size":"1024x1536","quality":"high","include_legend":true,"number_flow":true}}` into the browser storage entry `learn-whiteboard:v2:learn-hub:draft` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. Press `[data-generation-copy-request]`
5. → the clipboard holds the kept request *whiteboard, all changed*, letter by letter

</details>

<details><summary><code>requests.document-saved-before</code> (edge) A form for a document that was saved in December 2026 comes back whole</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: browser

1. Open the page *new document*
2. Put `{"version":1,"saved_at":"2026-12-29T09:00:00.000Z","state":{"context":{"policy":"exclusive","active":"topic","topic_ids":["topic-wood"],"source_ids":[],"url":"","prompt":""},"lenses":{"audiences":["student"],"purposes":["teach"],"skills":["gaps"],"roles":["skeptic"]},"instructions":"Say which joint holds best.","document_title":"Joints in a table","format":"rst","structure":"outline","include_glossary":true,"include_applications":true}}` into the browser storage entry `learn-document:v2:learn-hub:draft` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. Press `[data-generation-copy-request]`
5. → the clipboard holds the kept request *document, all changed*, letter by letter

</details>

<details><summary><code>requests.topic-saved-before</code> (edge) A form for a topic that was saved in December 2026 comes back whole</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: browser

1. Open the page *new topic*
2. Put `{"version":1,"saved_at":"2026-12-29T09:00:00.000Z","state":{"title":"Joints","brief":"Which joints hold without glue.","context":{"policy":"composable","active":"prompt","topic_ids":["topic-wood"],"source_ids":["source-joints"],"url":"https://example.org/dovetail","prompt":"A dovetail holds against a pull."},"profile":{"audiences":["student"],"purposes":["teach"],"skills":["structure"],"roles":["skeptic"],"depth":"deep"},"advanced":{"strategy":"critical","surface_evidence_gaps":false,"include_review_questions":false}}}` into the browser storage entry `learn-record-studio:v3:learn-hub:topic` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. Press `[data-generation-copy-request]`
5. → the clipboard holds the kept request *topic, all changed*, letter by letter

</details>

<details><summary><code>requests.source-saved-before</code> (edge) A form for a source that was saved in December 2026 comes back whole</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: browser

1. Open the page *new source*
2. Put `{"version":1,"saved_at":"2026-12-29T09:00:00.000Z","state":{"title":"Joints","brief":"Which joints hold without glue.","context":{"policy":"composable","active":"prompt","topic_ids":["topic-wood"],"source_ids":["source-joints"],"url":"https://example.org/dovetail","prompt":"A dovetail holds against a pull."},"profile":{"audiences":["student"],"purposes":["teach"],"skills":["structure"],"roles":["skeptic"],"depth":"deep"},"advanced":{"strategy":"critical","surface_evidence_gaps":false,"include_review_questions":false}}}` into the browser storage entry `learn-record-studio:v3:learn-hub:source` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. Press `[data-generation-copy-request]`
5. → the clipboard holds the kept request *source, all changed*, letter by letter

</details>

<details><summary><code>requests.problem-saved-before</code> (edge) A form for an open problem that was saved in December 2026 comes back whole</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: browser

1. Open the page *new open problem*
2. Put `{"version":1,"saved_at":"2026-12-29T09:00:00.000Z","state":{"title":"Joints","brief":"Which joints hold without glue.","context":{"policy":"composable","active":"prompt","topic_ids":["topic-wood"],"source_ids":["source-joints"],"url":"https://example.org/dovetail","prompt":"A dovetail holds against a pull."},"profile":{"audiences":["student"],"purposes":["teach"],"skills":["structure"],"roles":["skeptic"],"depth":"deep"},"advanced":{"strategy":"critical","surface_evidence_gaps":false,"include_review_questions":false}}}` into the browser storage entry `learn-record-studio:v3:learn-hub:problem` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. Press `[data-generation-copy-request]`
5. → the clipboard holds the kept request *open problem, all changed*, letter by letter

</details>

<details><summary><code>requests.skill-saved-before</code> (edge) A form for a skill that was saved in December 2026 comes back whole</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: browser

1. Open the page *new skill*
2. Put `{"version":1,"saved_at":"2026-12-29T09:00:00.000Z","state":{"title":"Joints","brief":"Which joints hold without glue.","context":{"policy":"composable","active":"prompt","topic_ids":["topic-wood"],"source_ids":["source-joints"],"url":"https://example.org/dovetail","prompt":"A dovetail holds against a pull."},"profile":{"audiences":["student"],"purposes":["teach"],"skills":["structure"],"roles":["skeptic"],"depth":"deep"},"advanced":{"strategy":"critical","surface_evidence_gaps":false,"include_review_questions":false}}}` into the browser storage entry `learn-record-studio:v3:learn-hub:skill` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. Press `[data-generation-copy-request]`
5. → the clipboard holds the kept request *skill, all changed*, letter by letter

</details>

<details><summary><code>requests.topic-prompt-saved-before</code> (edge) A form for a topic prompt that was saved in December 2026 comes back whole</summary>

`_sphinx_ai_learn` · sites: stores · windows: desktop · effect: browser

1. Open the page *new topic prompt*
2. Put `{"version":1,"saved_at":"2026-12-29T09:00:00.000Z","state":{"title":"Joints","brief":"Which joints hold without glue.","context":{"policy":"composable","active":"prompt","topic_ids":["topic-wood"],"source_ids":["source-joints"],"url":"https://example.org/dovetail","prompt":"A dovetail holds against a pull."},"profile":{"audiences":["student"],"purposes":["teach"],"skills":["structure"],"roles":["skeptic"],"depth":"deep"},"advanced":{"strategy":"critical","surface_evidence_gaps":false,"include_review_questions":false}}}` into the browser storage entry `learn-record-studio:v3:learn-hub:topic-prompt` (`name…`: into every entry that begins so; there must be one)
3. Reload the page
4. Press `[data-generation-copy-request]`
5. → the clipboard holds the kept request *topic prompt, all changed*, letter by letter

</details>
