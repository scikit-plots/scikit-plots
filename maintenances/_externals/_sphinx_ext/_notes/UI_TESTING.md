# Testing the documentation sites like a reader

Unit tests check one part alone. This guide checks what a reader gets: a page, a button, and what
happens then. It covers every extension under `scikitplot/_externals/_sphinx_ext` on every site
that runs it, and the AI proxy behind them.

**In a hurry?** Run this before a pull request that touches a page, a script or the proxy (all cases
take about ten minutes, one part a minute or two):

```bash
python tools/maint_tools/docs_stack_ui.py build /tmp/ui --template ../sphinx-ai-learn-template
python tools/maint_tools/docs_stack_ui.py run --html /tmp/ui --case feedback   # the part you changed
```

Nothing is paid and nothing is published: the AI provider and GitHub are small fakes on your
computer, and the proxy has no way to the internet.

## The sites

| Site | Address | Runs | How a change gets there |
|---|---|---|---|
| Main documentation | https://scikit-plots.github.io/dev/ | Assistant, Feedback | a maintainer starts the CircleCI pipeline with `run_docs_build: true`; **a merge alone does not publish** |
| Template | https://sphinx-ai-learn-template.readthedocs.io/en/latest/ | AI Learn | workflow `vendor-upstream.yml` there, then merge |
| Learn | https://scikit-plots-learn.readthedocs.io/en/latest/ | all three | workflow `vendor-update.yml` there, then merge |
| AI proxy | https://huggingface.co/spaces/scikit-plots/ai | answers all of them | workflow **Docs stack**, action `deploy` |

A fix can be merged and still be missing on a site. Before you report a defect on a public site,
look at which commit it runs: `python tools/maint_tools/docs_stack_status.py`.

<details><summary><b>First time? Set up your computer</b></summary>

1. Clone this repository and, next to it, the template:
   `git clone https://github.com/scikit-plots/sphinx-ai-learn-template`. Its content fills the AI
   Learn pages.
2. Use Python 3.11 or newer in a virtual environment.
3. Install what the pages, the proxy and the browser need:

   ```bash
   pip install -r ../sphinx-ai-learn-template/requirements/assistant.txt
   pip install -r scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/requirements.txt
   pip install pyyaml playwright
   ```

4. The tool uses the Chrome that is installed. Without one: `playwright install chromium`, and add
   `--browser ""` to `run`.
5. `build` makes three small sites in about half a minute. The main site gets test pages and the
   real settings of `docs/source/conf.py`; a full build of it takes an hour and is not needed here.

If the proxy needs another Python than the pages, name it with `--python`.

</details>

<details><summary><b>Read the result</b></summary>

| Line | Meaning | What to do |
|---|---|---|
| `ok` | it behaved as described | nothing |
| `FAIL` | it did not; the line below names the step | look at it with `--show`, or `--shots DIR` for a picture |
| `known` | a defect that has a ledger note | nothing, or repair it |
| `FIXED` | a known defect that is gone | remove `known` from the case and close the note |

Each case also checks what must hold everywhere: no script error, no request to an unknown host,
nothing from a page or a model that runs as a script, and no page wider than the window.

`run --gaps` lists the controls that no case presses. Run all cases for it. A new button appears
there until somebody writes a case for it.

</details>

## By hand

**A complete audit** of one area, by a person or in a new chat: `.claude/ui-audit-prompt.md`. It
divides the work, so that several can audit at once, and leaves a record of what was used.

The tool sees what it is told to look for. A person sees the rest. Take one site, one extension and
fifteen minutes, on a computer and on a phone. The cases below are the list of what to press; the
questions are:

1. **Do I know what this does before I press it?** A button names its result, not its technique.
2. **Do I see that something happens?** Within a second, and until it is finished.
3. **When it fails, do I know why and what to do?** "Request rejected" is a defect, also when the
   request was rejected correctly.
4. **Is my work still there?** After a second press, a reload, a second tab, going back, no
   connection.
5. **Can I do it with the keyboard alone,** and do I see where I am?
6. **Is there a warning that comes too often?** Readers learn to press it away.

<details><summary><b>Rules for the public sites</b></summary>

- `run --live main` (or `template`, `learn`) opens a public site and stops every request that would
  cost money or publish something. The main site has no test pages, so fewer cases run there.
- `--allow model` lets questions through. They are paid by the project: use it for one case, not
  for all.
- **Never send test feedback or test drafts on a public site.** They become public records and pull
  requests. Use the local sites.
- Never type a real key, an address or a name, also not to test that it is removed.

</details>

<details><summary><b>Testing for abuse</b></summary>

Cases of the kind *hostile* play an attacker or a careless author: `run --html OUT --kind hostile`.
They cover

- a page with a private key, a project key, hidden Unicode text and orders to the assistant,
- a model whose answer holds scripts, frames, tracking pictures and `javascript:` links,
- a question, a comment, a filter and an address that hold a script,
- a browser storage that somebody changed.

To add one, plant `window.__canary=1` where a script must not run. Every case fails when it did.
Test keys are put together in the tool (`_plant`), never written out, because secret scanners read
this repository.

A weakness that works on a public site is not an issue report: use the private way in `SECURITY.md`.

</details>

<details><summary><b>The AI proxy on Hugging Face</b></summary>

| Look at | It is right when |
|---|---|
| the front page of the Space | each site has its own row, and nothing is "missing" that a site needs |
| `GET /health` | `generation_catalog` lists the models that can answer now; `source_commit` is the one you expect |
| the panel's model list, on a site | one button for each provider that has a key; one without credit says so and can still be tried |
| the models "Stub · …" in that menu | each does what its name says; they are free |

The answer *"The AI provider's account for this site has no credit left"* is correct behaviour of
the proxy. A reader sees it only when no other model could answer, or when they chose that very
provider. The owner tops up the account or adds a second provider.

</details>

## Found something?

1. Is there a note already? `maintenances/_externals/_sphinx_ext/_notes/OPEN_WORK.md` lists the open
   ones in the order they should be repaired.
2. Write the case first. It is a few lines in `tools/maint_tools/docs_stack_ui_data/cases/`, and it
   proves the defect to everybody:

   ```json
   {
    "id": "feedback.too-many",
    "title": "Too many answers in a short time",
    "kind": "failure",
    "steps": [
     "open | guide",
     "answer | feedback | 429",
     "click | button: Helpful (+1)",
     "says | css: .sphinx-feedback-status | Too much feedback arrived just now."
    ]
   }
   ```

3. Repair it in the same pull request. If you cannot, write a note in `upcoming_changes/`, name it
   in the case (`"known": "scikitplot/…/note.md"`) and add a row to `OPEN_WORK.md`.
4. `python tools/maint_tools/docs_stack_ui.py guide` rewrites the list below.

<details><summary><b>Words for the steps</b></summary>

A target is `button: Save` (the exact name a screen reader says), `button: Save…` (its beginning),
`label: …`, `text: …`, or `css: …` for what has no name. If you need `css:` for a button, the button
has no good name: that is a defect too.

`python tools/maint_tools/docs_stack_ui.py check` names every mistake in a record. All verbs with
their meaning are in `VERBS` at the top of the tool.

Do not press a dialog away with `click-if` when it is not the subject. On 2026-12-22 such a step hid
a false privacy warning that every reader got.

</details>

## What is tested

This part is written by the tool from the cases. Do not edit it.

<!-- generated by docs_stack_ui.py guide: start -->

### Which site runs what

| Extension | Main documentation | Template | Learn | What a reader can press |
|---|---|---|---|---|
| `_sphinx_ai_assistant` | yes |  | yes | Ask AI button and search field, the chat panel with its menus, Copy page and its menu |
| `_sphinx_ai_learn` |  | yes | yes | catalogue filters, nine studios, sections of a record, bookmarks, prompts and skills |
| `_sphinx_feedback` | yes |  | yes | Helpful, Not helpful and the detailed form |
| `_sphinx_collection` | yes |  | yes | nothing: library behind the gallery controls; tested through `_sphinx_youtube_gallery` |
| `_sphinx_youtube_gallery` | yes |  | yes | search, filters, sorting and cards of a video gallery |
| `_sphinx_gallery_grid` | yes |  | yes | nothing: plain cards; its interactive mode is the one of `_sphinx_collection` |
| `_sphinx_youtube_core` | yes |  | yes | nothing: library that reads YouTube addresses |
| `_sphinxcontrib_youtube` | yes |  | yes | nothing: embeds a player; its buttons belong to YouTube |
| `_pydata_component_list` | yes |  | yes | nothing: a list of links written at build time |
| `_sphinx_jinja_render` | yes |  |  | nothing: renders templates at build time |
| `_sphinx_gallery_jupyterlite` | yes |  |  | nothing: build helper; the notebooks belong to JupyterLite |
| `_sphinx_rawfiles` |  |  |  | nothing: copies files at build time |
| `_ansi_sanitizer` |  |  |  | nothing: cleans console output at build time |
| `_sphinx_llm` |  |  |  | nothing: frozen copy of a vendor's extension; no site loads it |

### Pages used by the cases

| Page | Main documentation | Template | Learn |
|---|---|---|---|
| a page | [devel/index.html](https://scikit-plots.github.io/dev/devel/index.html) |  |  |
| a topic |  | local build only | local build only |
| bookmarks |  | [learn-ai/bookmarks/index.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/bookmarks/index.html) | [learn-ai/bookmarks/index.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/bookmarks/index.html) |
| guide | local build only |  | local build only |
| home | [index.html](https://scikit-plots.github.io/dev/index.html) | [index.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/index.html) | [index.html](https://scikit-plots-learn.readthedocs.io/en/latest/index.html) |
| hostile | local build only |  | local build only |
| learn home |  | [learn-ai/index.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/index.html) | [learn-ai/index.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/index.html) |
| media | local build only |  |  |
| new audio |  | [learn-ai/audios/new.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/audios/new.html) | [learn-ai/audios/new.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/audios/new.html) |
| new document |  | [learn-ai/documents/new.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/documents/new.html) | [learn-ai/documents/new.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/documents/new.html) |
| new open problem |  | [learn-ai/open-problems/new.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/open-problems/new.html) | [learn-ai/open-problems/new.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/open-problems/new.html) |
| new skill |  | [learn-ai/skills/new.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/skills/new.html) | [learn-ai/skills/new.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/skills/new.html) |
| new source |  | [learn-ai/sources/new.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/sources/new.html) | [learn-ai/sources/new.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/sources/new.html) |
| new topic |  | [learn-ai/topics/new.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/topics/new.html) | [learn-ai/topics/new.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/topics/new.html) |
| new topic prompt |  | [learn-ai/topic-prompts/new.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/topic-prompts/new.html) | [learn-ai/topic-prompts/new.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/topic-prompts/new.html) |
| new video |  | [learn-ai/videos/new.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/videos/new.html) | [learn-ai/videos/new.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/videos/new.html) |
| new whiteboard |  | [learn-ai/whiteboards/new.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/whiteboards/new.html) | [learn-ai/whiteboards/new.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/whiteboards/new.html) |
| topics |  | [learn-ai/topics/index.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/topics/index.html) | [learn-ai/topics/index.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/topics/index.html) |

### Cases

#### `_sphinx_ai_assistant`

<details><summary><code>answer.inline-code</code> (normal) Inline code is shown letter by letter</summary>

Sites: main, learn · windows: desktop, phone · effect: model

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

Sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:table`
5. Press the key `Enter`
6. Wait 2 s
7. → `.ai-assistant-panel-bubble--assistant table` is visible
8. → `.ai-assistant-panel-bubble--assistant` does not say `:--`

</details>

<details><summary><code>answer.numbered-steps</code> (normal) Steps with code between them keep their numbers</summary>

Sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:steps`
5. Press the key `Enter`
6. Wait 2 s
7. → there are 1 of `.ai-md-ol[start='2'], .ai-md-ol > li:nth-child(2)`

</details>

<details><summary><code>answer.message-is-visible</code> (normal) A message of the panel is on top of the panel</summary>

Sites: main, learn · windows: desktop, phone · effect: model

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

Sites: main, learn · windows: desktop · effect: model · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/copy-says-done-when-nothing-was-copied.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:command`
5. Press the key `Enter`
6. Wait 2 s
7. Press the button **Copy code**
8. → the clipboard holds `pip install scikit-plots`
9. → `.ai-assistant-notification` does not say `Markdown`

</details>

<details><summary><code>answer.patch-formats</code> (normal) A change can be saved as a diff and as a commit</summary>

Sites: main, learn · windows: desktop · effect: model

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

Sites: main, learn · windows: desktop, phone · effect: model · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/file-cards-hide-the-file-name.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:files`
5. Press the key `Enter`
6. Wait 2 s
7. → there are 2 of `.ai-assistant-panel-changed-file-preview .ai-md-artifact-name`

</details>

<details><summary><code>answer.line-numbers</code> (normal) One line of code has one number</summary>

Sites: main, learn · windows: desktop · effect: model · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/line-numbers-do-not-match-the-code.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `sample:command`
5. Press the key `Enter`
6. Wait 2 s
7. → `.ai-md-file-gutter` says `1`
8. → `.ai-md-file-gutter` does not say `2`

</details>

<details><summary><code>answer.files-and-previews</code> (normal) Files of an answer can be opened and saved</summary>

Sites: main, learn · windows: desktop · effect: model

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

Sites: main, learn · windows: desktop · effect: model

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

<details><summary><code>endpoints.delete-asks</code> (normal) A profile is deleted after a second press only</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Alpha`
10. Type into `#ep-add-base`: `https://alpha.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Press the button **Delete profile: Alpha**
14. → `[data-ep-key=custom_alpha]` is visible
15. Press the button **Delete profile: Alpha**
16. Wait 0.4 s
17. → `[data-ep-key=custom_alpha]` is not visible
18. → `[data-ep-key=default].ai-assistant-panel-ep-card--active` is visible

</details>

<details><summary><code>info.every-sheet-by-mouse</code> (normal) Every text of the menu opens and closes by mouse</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Usage Policy…**
9. Wait 0.6 s
10. → `#ai-assistant-panel-usage-policy` is visible
11. Press the button **Close Usage Policy**
12. → `#ai-assistant-panel-usage-policy` is not visible
13. Press the button **Open menu**
14. Wait 0.4 s
15. Press the menuitem **More, shortcut O**
16. Wait 0.4 s
17. Press the menuitem **Privacy & Responsibility…**
18. Wait 0.6 s
19. → `#ai-assistant-panel-privacy` is visible
20. Press the button **Close Privacy & Responsibility**
21. → `#ai-assistant-panel-privacy` is not visible
22. Press the button **Open menu**
23. Wait 0.4 s
24. Press the menuitem **More, shortcut O**
25. Wait 0.4 s
26. Press the menuitem **Terms of Service…**
27. Wait 0.6 s
28. → `#ai-assistant-panel-terms` is visible
29. Press the button **Close Terms of Service**
30. → `#ai-assistant-panel-terms` is not visible
31. Press the button **Open menu**
32. Wait 0.4 s
33. Press the menuitem **More, shortcut O**
34. Wait 0.4 s
35. Press the menuitem **Keyboard shortcuts…**
36. Wait 0.6 s
37. → `#ai-assistant-panel-shortcuts-sheet` is visible
38. Press the button **Close Keyboard shortcuts**
39. → `#ai-assistant-panel-shortcuts-sheet` is not visible
40. Press the button **Open menu**
41. Wait 0.4 s
42. Press the menuitem **More, shortcut O**
43. Wait 0.4 s
44. Press the menuitem **Project Links…**
45. Wait 0.6 s
46. → `#ai-assistant-panel-links-sheet` is visible
47. Press the button **Close Project Links**
48. → `#ai-assistant-panel-links-sheet` is not visible

</details>

<details><summary><code>info.every-sheet-by-its-letter</code> (normal) Every text of the menu opens by its letter</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.3 s
6. Press the key `u`
7. → `#ai-assistant-panel-usage-policy` is visible
8. Press the button **Close Usage Policy**
9. → `#ai-assistant-panel-usage-policy` is not visible
10. Press the button **Open menu**
11. Wait 0.3 s
12. Press the key `p`
13. → `#ai-assistant-panel-privacy` is visible
14. Press the button **Close Privacy & Responsibility**
15. → `#ai-assistant-panel-privacy` is not visible
16. Press the button **Open menu**
17. Wait 0.3 s
18. Press the key `t`
19. → `#ai-assistant-panel-terms` is visible
20. Press the button **Close Terms of Service**
21. → `#ai-assistant-panel-terms` is not visible
22. Press the button **Open menu**
23. Wait 0.3 s
24. Press the key `k`
25. → `#ai-assistant-panel-shortcuts-sheet` is visible
26. Press the button **Close Keyboard shortcuts**
27. → `#ai-assistant-panel-shortcuts-sheet` is not visible
28. Press the button **Open menu**
29. Wait 0.3 s
30. Press the key `l`
31. → `#ai-assistant-panel-links-sheet` is visible
32. Press the button **Close Project Links**
33. → `#ai-assistant-panel-links-sheet` is not visible

</details>

<details><summary><code>info.ratings-text-is-true</code> (normal) The usage policy does not say that ratings stay local while they are sent</summary>

Sites: main, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/privacy-texts-do-not-match-what-is-sent.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Usage Policy…**
9. Wait 0.6 s
10. → `#ai-assistant-panel-usage-policy` does not say `Assistant ratings stay local`

</details>

<details><summary><code>info.privacy-names-earlier-messages</code> (normal) The privacy text says that earlier questions are sent</summary>

Sites: main, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/privacy-texts-do-not-match-what-is-sent.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Privacy & Responsibility…**
9. Wait 0.6 s
10. → `#ai-assistant-panel-privacy` says `earlier questions`

</details>

<details><summary><code>info.sheet-has-a-name</code> (normal) A sheet is a dialog with a name</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Terms of Service…**
9. Wait 0.6 s
10. → the dialog **Terms of Service** is visible

</details>

<details><summary><code>info.links-are-whole</code> (normal) The descriptions in Project Links are readable</summary>

Sites: main, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/project-links-and-titles-are-cut-off.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Project Links…**
9. Wait 0.6 s
10. → the text of `#ai-assistant-panel-links-sheet .ai-assistant-panel-link-card-desc` is not cut off

</details>

<details><summary><code>info.title-is-whole</code> (normal) The title of a sheet is readable</summary>

Sites: main, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/project-links-and-titles-are-cut-off.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Privacy & Responsibility…**
9. Wait 0.6 s
10. → the text of `#ai-assistant-panel-privacy strong >> nth=0` is not cut off

</details>

<details><summary><code>info.escape-is-explained</code> (normal) The list says in words what Escape does</summary>

Sites: main, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/shortcut-list-shows-keys-that-do-nothing.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Keyboard shortcuts…**
9. Wait 0.6 s
10. → `#ai-assistant-panel-shortcuts-sheet` says `then closes`

</details>

<details><summary><code>models.search</code> (normal) The search finds a model and says so when there is none</summary>

Sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Type into the searchbox **Search models**: `short`
7. Wait 0.4 s
8. → `.ai-assistant-panel-model-row[data-id='demo--short']` is visible
9. → `.ai-assistant-panel-model-row[data-id='demo--thinker']` is not visible
10. Type into the searchbox **Search models**: `zzzz`
11. Wait 0.4 s
12. → `#ai-assistant-panel-model-sheet` says `No models match`

</details>

<details><summary><code>models.provider</code> (normal) A provider shows only its models</summary>

Sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press `#ai-assistant-panel-model-sheet .ai-assistant-panel-filter-chip:text-is('Empty AI')`
7. Wait 0.4 s
8. → `.ai-assistant-panel-model-row[data-id='demo--broke']` is visible
9. → `.ai-assistant-panel-model-row[data-id='demo--short']` is not visible

</details>

<details><summary><code>models.effort-is-sent</code> (normal) The chosen effort is in the request</summary>

Sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press `.ai-assistant-panel-custom-new-btn`
7. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(1) input`: `mine`
8. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(4) input`: `demo/writer`
9. Choose `Supported` in `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(7) select`
10. Press `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-add-btn`
11. Wait 0.4 s
12. Type into the searchbox **Search models**: `mine`
13. Wait 0.4 s
14. Press `.ai-assistant-panel-model-row[data-id='mine'] input`
15. Wait 0.5 s
16. Press the button **Model Configuration…**
17. Wait 0.5 s
18. Press `.ai-assistant-panel-effort-btn:has-text('Max')`
19. Press the button **Close model picker**
20. Wait 0.4 s
21. Type into the textbox **Your question**: `Hello?`
22. Press the key `Enter`
23. Wait 2 s
24. → what went to the chat service contains `"effort":"max"`

</details>

<details><summary><code>models.own-key-answers</code> (normal) A model answers with the reader's own key</summary>

Sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use your own API key**
7. Choose `Mistral` in `#ai-assistant-own-key-provider`
8. Type into `#ai-assistant-own-key-key`: `test-key-of-a-reader`
9. Press the button **Show my models**
10. Wait 1 s
11. → `.ai-assistant-panel-own-key-status` says `2 models`
12. Type into `#ai-assistant-own-key-model`: `own/small`
13. Press `.ai-assistant-panel-own-key button[type=submit]`
14. Wait 0.5 s
15. Type into the textbox **Your question**: `Hello?`
16. Press the key `Enter`
17. Wait 2 s
18. → `.ai-assistant-panel-bubble--assistant` says `Answer of own/small for mistral`

</details>

<details><summary><code>panel.draft-other-page</code> (normal) It is there on another page too</summary>

Sites: main, learn · windows: desktop, phone · effect: browser

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `Why does the curve`
4. Open the page *home*
5. Open the page *hostile*
6. Press the button **Open AI Assistant** if it is shown
7. → the field **Your question** holds `Why does the curve`

</details>

<details><summary><code>panel.long-question-attached</code> (normal) A long text goes along as an attached text</summary>

Sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `first line @LONG@ @LONG@ last line`
4. Press the button **Attach it as text**
5. → the button **Preview pasted-text.txt…** is visible
6. Type into the field **Your question**: `Which line is wrong?`
7. Press the key `Enter`
8. → what went to the chat service contains `Which line is wrong?`
9. → what went to the chat service contains `first line`
10. → what went to the chat service contains `last line`

</details>

<details><summary><code>assistant.open-close</code> (normal) Open the panel, close it, open it with the keyboard</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. → the field **Your question** is visible
4. Press the button **Close AI Assistant**
5. → the field **Your question** is not visible
6. Press the key `Alt+Shift+A`
7. → the field **Your question** is visible

</details>

<details><summary><code>assistant.phone</code> (normal) The panel on a phone</summary>

Sites: main, learn · windows: phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. → the field **Your question** is visible
4. → the button **Send question** is visible
5. Press the button **Close AI Assistant**
6. → the field **Your question** is not visible

</details>

<details><summary><code>assistant.ask</code> (normal) A question gets an answer, and the page goes with it</summary>

Sites: main, learn · windows: desktop, phone · effect: model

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

Sites: main · windows: desktop · effect: model

1. Open the page *guide*
2. Type into the searchbox **Ask AI about these docs…**: `What is an axis?`
3. Press the key `Enter`
4. → `#ai-assistant-panel-body` says `What is an axis?`

</details>

<details><summary><code>assistant.quick-question</code> (normal) A suggested question fills the box or asks it</summary>

Sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **What are the key parameters?**
4. → `#ai-assistant-panel-body` says `What are the key parameters?`

</details>

<details><summary><code>assistant.other-model</code> (normal) Another model answers after it is chosen</summary>

Sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Try a different model**
4. Press the menuitem **Stub · canned answers…**
5. Type into the field **Your question**: `ping`
6. Press the key `Enter`
7. → what went to the chat service contains `stub/`

</details>

<details><summary><code>assistant.reload</code> (normal) The conversation is there after a reload</summary>

Sites: main, learn · windows: desktop · effect: model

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

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Copy page as Markdown**
3. → the clipboard holds `# Plotting a ROC curve`
4. → the clipboard holds `skplt.metrics.plot_roc`

</details>

<details><summary><code>assistant.page-menu</code> (normal) The menu next to Copy page</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **More options**
3. → the menuitem **Ask Claude…** is visible
4. → the menuitem **View as Markdown…** is visible
5. Press the key `Escape`
6. → the menuitem **Ask Claude…** is not visible

</details>

<details><summary><code>assistant.export</code> (normal) Save the conversation as a file</summary>

Sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Export conversation**
7. Press the menuitemcheckbox **Export action mode…**
8. → the menuitem **JSON…** is visible

</details>

<details><summary><code>assistant.choose-provider</code> (normal) Two providers offer the same model: choose who answers</summary>

Sites: main, learn · windows: desktop · effect: model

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

Sites: main, learn · windows: desktop · effect: model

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

Sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What is an axis?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Ask this question again…**
7. Wait 1.5 s
8. → 2 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>assistant.edit-question</code> (normal) Take a sent question back into the box to change it</summary>

Sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What is an axis?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Edit and resend this question…**
7. → the field **Your question** holds `What is an axis?`
8. → the keyboard is in the field **Your question**
9. → 1 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>assistant.size</code> (normal) Make the panel large, small again, and put it away</summary>

Sites: main, learn · windows: desktop · effect: none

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

Sites: main, learn · windows: desktop, phone · effect: none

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

Sites: main, learn · windows: desktop · effect: none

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

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Share this page**
7. Press the button **Copy link**
8. → the clipboard holds `guide.html`

</details>

<details><summary><code>assistant.preview-page</code> (normal) See exactly what would be sent of the page</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Preview Plotting a ROC curve**
4. → `.ai-assistant-panel-attachment-preview-sheet` says `draws one line per class.`
5. Press the button **Close attachment preview**
6. → `.ai-assistant-panel-attachment-preview-sheet` is not visible

</details>

<details><summary><code>assistant.attach-menu</code> (normal) The + menu: take the page out and pin it</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Add files or context**
4. Press the menuitem **Remove current page…**
5. → the button **Remove Plotting a ROC curve** is not visible
6. Press the button **Add files or context**
7. → the menuitem **Add files or photos…** is visible
8. Press the key `Escape`
9. → the menuitem **Add files or photos…** is not visible

</details>

<details><summary><code>assistant.pin-page</code> (normal) Pin the page for later questions</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Add files or context**
4. Press the menuitem **Pin current page…**
5. → `.ai-assistant-notification` says `Current page saved as a pin`

</details>

<details><summary><code>assistant.activity</code> (normal) See what was done for an answer</summary>

Sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What is an axis?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Worked for…**
7. → `#ai-assistant-panel-body` says `Prepared request context`

</details>

<details><summary><code>assistant.bookmark-answer</code> (normal) Bookmark an answer</summary>

Sites: main, learn · windows: desktop · effect: model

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

Sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What is an axis?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Export conversation**
7. Press the menuitemcheckbox **Export action mode…**
8. Press the menuitem **JSON…**
9. → a file named `.*json` was saved
10. Press the button **Export conversation**
11. Press the menuitem **HTML…**
12. → a file named `.*html` was saved
13. Press the button **Export conversation**
14. Press the menuitem **Text…**
15. → a file named `.*txt` was saved
16. Press the button **Export conversation**
17. Press the menuitem **YAML…**
18. → a file named `.*yaml` was saved
19. Press the button **Export conversation**
20. Press the menuitem **TOML…**
21. → a file named `.*toml` was saved

</details>

<details><summary><code>assistant.ask-elsewhere</code> (normal) Take the page to Claude or ChatGPT</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **More options**
3. Press the menuitem **Ask Claude…**
4. → a new tab opened at `claude.ai`

</details>

<details><summary><code>assistant.view-markdown</code> (normal) Open the page as Markdown</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **More options**
3. Press the menuitem **View as Markdown…**
4. → a new tab opened at `guide.md`

</details>

<details><summary><code>assistant.hide-button</code> (normal) Hide the floating button; the menu still opens the panel</summary>

Sites: main, learn · windows: desktop · effect: none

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

Sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What is an axis?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Feedback options**
7. Press the button **Show detailed feedback form**
8. → the button **Excellent! (+5)** is visible

</details>

<details><summary><code>answer.rating-is-private-first</code> (edge) A thumb alone sends nothing, "Send" sends that one</summary>

Sites: main, learn · windows: desktop, phone · effect: publish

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

Sites: main, learn · windows: desktop · effect: model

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

Sites: main, learn · windows: desktop · effect: model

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

Sites: main, learn · windows: desktop · effect: publish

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

<details><summary><code>answer.ask-again-keeps-draft</code> (edge) Asking again leaves the question that is being written</summary>

Sites: main, learn · windows: desktop, phone · effect: model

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

Sites: main · windows: desktop · effect: model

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

<details><summary><code>answer.edit-gives-the-draft-back</code> (edge) Editing an earlier question gives the unsent text back</summary>

Sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. Type into the textbox **Your question**: `my unsent draft`
8. Press the button **Edit and resend this question…**
9. → the textbox **Your question** holds `What is an axis?`
10. Press the button **Cancel editing**
11. → the textbox **Your question** holds `my unsent draft`
12. Press the button **Edit and resend this question…**
13. Type into the textbox **Your question**: `What is a legend?`
14. Press the key `Enter`
15. Wait 2 s
16. → 2 request(s) went to the chat service since the page was opened
17. → the textbox **Your question** holds `my unsent draft`

</details>

<details><summary><code>answer.thumb-keeps-comment</code> (edge) A thumb keeps the comment that is being written</summary>

Sites: main, learn · windows: desktop · effect: publish · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/a-thumb-deletes-the-typed-comment.md`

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
13. Press the button **Edit your feedback submission** if it is shown
14. → the textbox **Feedback details** holds `It misses the units.`

</details>

<details><summary><code>answer.escape-in-more</code> (edge) Escape in More closes the menu, not the panel</summary>

Sites: main, learn · windows: desktop · effect: model · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/menus-under-an-answer-do-not-behave-like-menus.md`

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

Sites: main, learn · windows: desktop · effect: model · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/menus-under-an-answer-do-not-behave-like-menus.md`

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

Sites: main, learn · windows: desktop · effect: model · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/menus-under-an-answer-do-not-behave-like-menus.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 0.8 s
4. Type into the textbox **Your question**: `What is an axis?`
5. Press the key `Enter`
6. Wait 2 s
7. → the button **Show detailed feedback form** is not visible

</details>

<details><summary><code>answer.one-name-for-one-snippet</code> (edge) The same code has the same file name at the block and at its card</summary>

Sites: main, learn · windows: desktop · effect: model · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/an-answer-has-too-many-controls.md`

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

<details><summary><code>endpoints.simple-save-keeps-routes</code> (edge) Saving in the simple view keeps the addresses of single features</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Gamma`
10. Press `#ai-assistant-panel-ep-add-profile-form .ai-assistant-panel-ep-mode-btn:text-is('Advanced')`
11. Type into `#ep-add-adv-base`: `https://alpha.example.com`
12. Type into `#ep-add-adv-chat`: `https://chat.example.com/v1/chat/completions`
13. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
14. Wait 2.5 s
15. Type into the field **HuggingFace dataset repo id**: `me/data`
16. Press the button **Save changes**
17. Wait 0.6 s
18. → `#ai-assistant-panel-ep-active-routes` says `https://chat.example.com/v1/chat/completions`

</details>

<details><summary><code>endpoints.import-asks</code> (edge) Importing does not replace the profile in use without asking</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Mine`
10. Type into `#ep-add-base`: `https://mine.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Press the button **Import endpoint profiles from JSON**
14. Type into `#ai-assistant-panel-ep-import-json`: `{"custom_mine": {"label": "Other", "base": "https://other.example.net"}}`
15. Wait 0.6 s
16. → `#ai-assistant-panel-ep-import-profiles-form` says `1 replaces one of yours`
17. → `#ai-assistant-panel-ep-import-profiles-form` says `Mine is in use: your next question goes to https://other.example.net`
18. → `#ai-assistant-panel-ep-import-profiles-form .ai-assistant-panel-ep-import-submit` cannot be used
19. → `#ai-assistant-panel-ep-active-routes` does not say `other.example.net`
20. Press `#ai-assistant-panel-ep-import-profiles-form .ai-assistant-panel-ep-import-replace input`
21. Press `#ai-assistant-panel-ep-import-profiles-form .ai-assistant-panel-ep-import-submit`
22. Wait 0.6 s
23. → `#ai-assistant-panel-ep-import-profiles-form` says `Imported 1 profile.`
24. → `#ai-assistant-panel-ep-active-routes` says `https://other.example.net/v1/chat/completions`
25. → `[data-ep-key=custom_mine]` says `Other`

</details>

<details><summary><code>endpoints.follows-after-reopening</code> (edge) A sheet that was closed and opened again shows what was saved</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Alpha`
10. Type into `#ep-add-base`: `https://alpha.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Press the button **Close Endpoint Configuration**
14. Wait 0.6 s
15. Press the button **Endpoint Configuration…**
16. Wait 1 s
17. Type into the field **Base service endpoint**: `https://second.example.com`
18. Press the button **Save changes**
19. Wait 0.6 s
20. → `#ai-assistant-panel-ep-active-routes` says `https://second.example.com`

</details>

<details><summary><code>endpoints.advanced-says-saved</code> (edge) Saving the routing says so</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Delta`
10. Type into `#ep-add-base`: `https://alpha.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Press `#ai-assistant-panel-ep-sheet .ai-assistant-panel-ep-body .ai-assistant-panel-ep-mode-btn:text-is('Advanced') >> nth=0`
14. Type into `.ai-assistant-panel-ep-route-input >> nth=1`: `https://new.example.com/v1/chat/completions`
15. Press the button **Save changes**
16. Wait 0.3 s
17. → `.ai-assistant-panel-ep-save-row` says `Saved`

</details>

<details><summary><code>endpoints.card-follows-saving</code> (edge) A profile card shows the address that was saved</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Delta`
10. Type into `#ep-add-base`: `https://alpha.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Press `[data-ep-key=custom_delta] .ai-assistant-panel-ep-card-detail-toggle, [data-ep-key=custom_delta] button:has-text('Show URLs')`
14. Type into the field **Base service endpoint**: `https://second.example.com`
15. Press the button **Save changes**
16. Wait 0.6 s
17. → `[data-ep-key=custom_delta]` says `https://second.example.com`

</details>

<details><summary><code>endpoints.publication-test-per-profile</code> (edge) Another profile does not show the publication test of the first one</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Test AI Learn publication**
9. Wait 1.5 s
10. Press the button **Add custom endpoint profile**
11. Type into `#ep-add-name`: `Alpha`
12. Type into `#ep-add-base`: `https://alpha.example.com`
13. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
14. Wait 2.5 s
15. → `#ai-assistant-panel-ep-sheet .ai-assistant-panel-ep-body` says `Checks disabled/stub/GitHub workflow policy`

</details>

<details><summary><code>endpoints.add-once</code> (edge) Two quick presses add one profile</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Twice`
10. Type into `#ep-add-base`: `https://alpha.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child` twice, quickly
12. Wait 2.5 s
13. → there are 1 of `[data-profile-source=custom]`

</details>

<details><summary><code>endpoints.typed-address-survives</code> (edge) An address that is not saved yet survives a look at another profile</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Alpha`
10. Type into `#ep-add-base`: `https://alpha.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Type into the field **Base service endpoint**: `https://typed.example.com`
14. Press `[data-ep-key=default] .ai-assistant-panel-ep-card-label`
15. Wait 0.5 s
16. Press `[data-ep-key=custom_alpha] .ai-assistant-panel-ep-card-label`
17. Wait 0.5 s
18. → the field **Base service endpoint** holds `https://typed.example.com`

</details>

<details><summary><code>endpoints.conf-helper-agrees</code> (edge) The conf.py helper shows the form it names</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Alpha`
10. Type into `#ep-add-base`: `https://alpha.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Press the button **Open conf.py endpoint profile helper**
14. Press `#ai-assistant-panel-ep-conf-helper button:text-is('Expanded')`
15. Press `[data-ep-key=default] .ai-assistant-panel-ep-card-label`
16. Wait 0.5 s
17. → `#ai-assistant-panel-ep-conf-helper pre` says `/v1/chat/completions`

</details>

<details><summary><code>endpoints.key-preview</code> (edge) A name in another script gets a key preview</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Мой прокси`
10. Wait 0.5 s
11. → `.ai-assistant-panel-ep-key-preview-value` does not say `(enter a name)`

</details>

<details><summary><code>endpoints.undo</code> (edge) Undo brings back what is stored, and says what is not saved before</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Alpha`
10. Type into `#ep-add-base`: `https://alpha.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Type into the field **Base service endpoint**: `https://typed.example.com`
14. → `.ai-assistant-panel-ep-save-row` says `Not saved: Base endpoint`
15. Press the button **Undo changes**
16. → the field **Base service endpoint** holds `https://alpha.example.com`
17. → `.ai-assistant-panel-ep-save-row` does not say `Not saved`

</details>

<details><summary><code>endpoints.delete-keeps-the-keyboard</code> (edge) After deleting a profile the keyboard is on the active one, and Escape works</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Alpha`
10. Type into `#ep-add-base`: `https://alpha.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Press the button **Delete profile: Alpha**
14. Wait 0.3 s
15. Press the key `Enter`
16. Wait 0.4 s
17. → the keyboard is in `[data-ep-key=default]`
18. Press the key `Escape`
19. → `#ai-assistant-panel-ep-sheet` is not visible

</details>

<details><summary><code>info.escape-after-the-menu</code> (edge) Escape closes the sheet, and the next Escape the panel</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Privacy & Responsibility…**
9. Wait 0.6 s
10. Press the key `Escape`
11. Wait 0.5 s
12. Press the key `Escape`
13. → the button **Open AI Assistant** is visible

</details>

<details><summary><code>info.escape-after-a-click</code> (edge) Escape closes a sheet after a click on its text</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Privacy & Responsibility…**
9. Wait 0.6 s
10. Press `#ai-assistant-panel-privacy h4 >> nth=0`
11. Press the key `Escape`
12. Wait 0.5 s
13. → `#ai-assistant-panel-privacy` is not visible

</details>

<details><summary><code>info.active-endpoint-follows</code> (edge) Project Links shows the endpoint in use</summary>

Sites: main, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/project-links-show-the-default-endpoint.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Mine`
10. Type into `#ep-add-base`: `https://alpha.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Press the button **Close Endpoint Configuration**
14. Wait 0.5 s
15. Press the button **Open menu**
16. Wait 0.4 s
17. Press the menuitem **More, shortcut O**
18. Wait 0.4 s
19. Press the menuitem **Project Links…**
20. Wait 0.6 s
21. → `#ai-assistant-panel-links-sheet` says `alpha.example.com`

</details>

<details><summary><code>info.reopened-sheet-has-the-keyboard</code> (edge) A sheet that is open when the panel comes back has the keyboard</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Open menu**
5. Wait 0.4 s
6. Press the menuitem **More, shortcut O**
7. Wait 0.4 s
8. Press the menuitem **Privacy & Responsibility…**
9. Wait 0.6 s
10. Press the key `Alt+Shift+A`
11. → the button **Open AI Assistant** is visible
12. Wait 0.5 s
13. Press the key `Alt+Shift+A`
14. Wait 0.6 s
15. → the keyboard is in `#ai-assistant-panel-privacy`

</details>

<details><summary><code>models.delete-can-be-undone</code> (edge) A deleted model can be brought back, or the press asks</summary>

Sites: main, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/deleting-a-model-cannot-be-undone.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press `.ai-assistant-panel-custom-new-btn`
7. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(1) input`: `mine`
8. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(4) input`: `demo/writer`
9. Press `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-add-btn`
10. Wait 0.4 s
11. Type into the searchbox **Search models**: `mine`
12. Wait 0.4 s
13. Press `.ai-assistant-panel-model-row[data-id='mine'] .ai-assistant-panel-model-remove-btn`
14. Wait 0.4 s
15. → `.ai-assistant-panel-model-row[data-id='mine'], button:text-is('Undo')` is visible

</details>

<details><summary><code>models.delete-active-keeps-a-real-model</code> (edge) Deleting the model in use does not select a test model</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press `.ai-assistant-panel-model-row[data-id='demo--writer'] .ai-assistant-panel-model-remove-btn`
7. Wait 0.4 s
8. → `.ai-assistant-panel-inline-model-picker` does not say `Stub`
9. Press the button **Revert all local model changes**
10. Wait 0.4 s
11. → `.ai-assistant-panel-inline-model-picker` says `demo/writer`

</details>

<details><summary><code>models.own-model-survives-reload</code> (edge) A model of the reader is still chosen after a reload</summary>

Sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press `.ai-assistant-panel-custom-new-btn`
7. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(1) input`: `mine`
8. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(4) input`: `demo/writer`
9. Press `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-add-btn`
10. Wait 0.4 s
11. Type into the searchbox **Search models**: `mine`
12. Wait 0.4 s
13. Press `.ai-assistant-panel-model-row[data-id='mine'] input`
14. Wait 0.5 s
15. → `.ai-assistant-panel-inline-model-picker` says `mine`
16. Reload the page
17. Press the button **Open AI Assistant** if it is shown
18. Wait 1 s
19. → `.ai-assistant-panel-inline-model-picker` says `mine`

</details>

<details><summary><code>models.failed-answer-offers-a-choice</code> (edge) A failed answer offers the other models</summary>

Sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Try a different model**
5. Press the menuitem **Stub · error 503…**
6. Type into the textbox **Your question**: `Hello?`
7. Press the key `Enter`
8. Wait 2.5 s
9. Press the button **Choose another model**
10. Press the menuitem **demo/short…**
11. → `.ai-assistant-panel-inline-model-picker` says `demo/short`
12. → 1 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>models.arrow-keys-keep-the-list</code> (edge) The arrow keys move through the models and the list stays open</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. → the keyboard is in `.ai-assistant-panel-model-row[data-id='demo--writer']`
7. Press the key `ArrowDown`
8. Wait 0.3 s
9. Press the key `ArrowDown`
10. Wait 0.3 s
11. → the keyboard is in `.ai-assistant-panel-model-row:has(input:checked)`
12. → `.ai-assistant-panel-model-row[data-id='demo--writer'] input:checked` is not visible
13. Press the key `Enter`
14. Wait 0.4 s
15. → the searchbox **Search models** is not visible

</details>

<details><summary><code>models.form-has-names</code> (edge) The fields of a new model have names</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press `.ai-assistant-panel-custom-new-btn`
7. Type into the field **Model string**: `demo/writer`
8. → `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(4) input` holds `demo/writer`
9. Choose `Supported` in the field **Thinking support**

</details>

<details><summary><code>models.form-keeps-its-draft</code> (edge) A second press on Add model keeps what was typed</summary>

Sites: main, learn · windows: desktop, phone · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/opening-the-model-form-again-empties-it.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press `.ai-assistant-panel-custom-new-btn`
7. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(1) input`: `mine`
8. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(4) input`: `demo/writer`
9. Press `.ai-assistant-panel-custom-new-btn`
10. → `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(1) input` holds `mine`

</details>

<details><summary><code>models.thinking-supported-can-be-used</code> (edge) Thinking can be switched on for a model that supports it</summary>

Sites: main, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/effort-and-thinking-are-shown-where-they-do-nothing.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press `.ai-assistant-panel-custom-new-btn`
7. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(1) input`: `mine`
8. Type into `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(4) input`: `demo/writer`
9. Choose `Supported` in `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-field:nth-child(8) select`
10. Press `#ai-assistant-panel-custom-editor .ai-assistant-panel-custom-add-btn`
11. Wait 0.4 s
12. Type into the searchbox **Search models**: `mine`
13. Wait 0.4 s
14. Press `.ai-assistant-panel-model-row[data-id='mine'] input`
15. Wait 0.5 s
16. Press the button **Model Configuration…**
17. Wait 0.5 s
18. → `.ai-assistant-panel-thinking-toggle` can be used

</details>

<details><summary><code>models.own-key-is-forgotten</code> (edge) After a reload the key is gone, and one press leads to its field</summary>

Sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use your own API key**
7. Choose `Mistral` in `#ai-assistant-own-key-provider`
8. Type into `#ai-assistant-own-key-key`: `test-key-of-a-reader`
9. Type into `#ai-assistant-own-key-model`: `own/small`
10. Press `.ai-assistant-panel-own-key button[type=submit]`
11. Wait 0.5 s
12. Reload the page
13. Press the button **Open AI Assistant** if it is shown
14. Wait 1 s
15. Type into the textbox **Your question**: `Hello?`
16. Press the key `Enter`
17. Wait 2 s
18. → `.ai-assistant-panel-bubble--error` says `needs your own key`
19. Press the button **Enter your key**
20. Wait 0.6 s
21. → the keyboard is in `#ai-assistant-own-key-key`
22. → `#ai-assistant-own-key-model` holds `own/small`

</details>

<details><summary><code>panel.reopen-at-once</code> (edge) Closing and opening again at once leaves the panel open</summary>

Sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Close AI Assistant** and at once the button **Open AI Assistant**
4. Wait 1 s
5. → the field **Your question** is visible

</details>

<details><summary><code>panel.minimize-reopen-at-once</code> (edge) Minimizing and opening again at once leaves the panel open</summary>

Sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press `#ai-assistant-panel-minimize` and at once the button **Open AI Assistant**
4. Wait 1 s
5. → the field **Your question** is visible

</details>

<details><summary><code>panel.input-method</code> (edge) Enter confirms a word of an input method and sends nothing</summary>

Sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type `にほん` into the field **Your question** with an input method and do not confirm it yet
4. Press the key `Enter`
5. Wait 1 s
6. → 0 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>panel.input-method-search</code> (edge) The same in the search field of the side bar</summary>

Sites: main · windows: desktop · effect: model

1. Open the page *guide*
2. Type `にほん` into the searchbox **Ask AI about these docs…** with an input method and do not confirm it yet
3. Press the key `Enter`
4. Wait 1 s
5. → 0 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>panel.shortcut-mac</code> (edge) The shortcut opens the panel on a Mac</summary>

Sites: main, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/shortcut-depends-on-the-typed-letter.md`

1. Open the page *guide*
2. Press the keys `Alt+Shift+A` on a keyboard that types `Å` with them
3. → the field **Your question** is visible

</details>

<details><summary><code>panel.shortcut-cyrillic</code> (edge) The shortcut opens the panel on a Cyrillic keyboard</summary>

Sites: main, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/shortcut-depends-on-the-typed-letter.md`

1. Open the page *guide*
2. Press the keys `Alt+Shift+A` on a keyboard that types `Ф` with them
3. → the field **Your question** is visible

</details>

<details><summary><code>panel.draft-survives</code> (edge) A question being written is still there after a reload</summary>

Sites: main, learn · windows: desktop, phone · effect: browser

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `Why does the curve`
4. Reload the page
5. Press the button **Open AI Assistant** if it is shown
6. → the field **Your question** holds `Why does the curve`

</details>

<details><summary><code>panel.draft-sent</code> (edge) A question that was sent does not come back</summary>

Sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What is an axis?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Reload the page
7. Press the button **Open AI Assistant** if it is shown
8. → the field **Your question** is visible
9. → there are 1 of `#ai-assistant-panel-input:placeholder-shown`

</details>

<details><summary><code>panel.long-question</code> (edge) A long question is not cut in silence</summary>

Sites: main, learn · windows: desktop, phone · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `@LONG@ @LONG@ Which line is wrong?`
4. Press the key `Enter`
5. → 0 request(s) went to the chat service since the page was opened
6. → the field **Your question** holds `Which line is wrong?`
7. → `#ai-assistant-panel-question-limit` says `Too long to send`

</details>

<details><summary><code>panel.focus-after-close</code> (edge) The keyboard returns to the button that opened the panel</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the key `Escape`
4. Wait 1 s
5. → the keyboard is in the button **Open AI Assistant**

</details>

<details><summary><code>panel.escape-after-maximize</code> (edge) Escape still closes the panel after Maximize</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Maximize panel**
4. Press the key `Escape`
5. Wait 1 s
6. → the field **Your question** is not visible

</details>

<details><summary><code>panel.low-window</code> (edge) Send can be reached in a low window</summary>

Sites: main, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/send-is-outside-a-low-panel.md`

1. Open the page *guide*
2. Make the window 640 px wide and 360 px high
3. Press the button **Open AI Assistant**
4. Wait 1 s
5. → the button **Send question** is inside the window and nothing covers it

</details>

<details><summary><code>panel.phone-on-its-side</code> (edge) Send can be reached on a small phone held sideways</summary>

Sites: main, learn · windows: phone · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/send-is-outside-a-low-panel.md`

1. Open the page *guide*
2. Make the window 667 px wide and 375 px high
3. Press the button **Open AI Assistant**
4. Wait 1 s
5. → the button **Send question** is inside the window and nothing covers it

</details>

<details><summary><code>panel.keyboard-icon</code> (edge) The keyboard icon explains the shortcut and does not hide the panel</summary>

Sites: main, learn · windows: desktop, phone · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/keyboard-icon-hides-the-panel.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press `.ai-assistant-panel-kbd-hint`
4. Wait 1 s
5. → the field **Your question** is visible

</details>

<details><summary><code>panel.right-to-left</code> (edge) An Arabic question is laid out from right to left</summary>

Sites: main, learn · windows: desktop, phone · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/text-direction-is-always-left-to-right.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `كيف أرسم المنحنى`
4. → `#ai-assistant-panel-input:dir(rtl)` is visible

</details>

<details><summary><code>assistant.remove-page</code> (edge) Without the page the question goes alone</summary>

Sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Remove Plotting a ROC curve**
4. Type into the field **Your question**: `What is 2 + 2?`
5. Press the key `Enter`
6. → `#ai-assistant-panel-body` says `of the test model.`
7. → what went to the chat service does not contain `draws one line per class`

</details>

<details><summary><code>assistant.new-chat</code> (edge) A new chat must not destroy the old one at once</summary>

Sites: main, learn · windows: desktop · effect: model · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/new-chat-deletes-at-once.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `of the test model.`
6. Press the button **Start a new chat**
7. → the button **Undo** is visible

</details>

<details><summary><code>assistant.menu-escape</code> (edge) Escape closes the menu, not the panel</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Open menu**
4. → the menuitem **Share, shortcut S** is visible
5. Press the key `Escape`
6. → the menuitem **Share, shortcut S** is not visible
7. → the field **Your question** is visible

</details>

<details><summary><code>assistant.empty</code> (edge) An empty question is not sent</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Send question** if it is shown
4. Wait 0.5 s
5. → 0 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>assistant.insist</code> (edge) A provider known to be empty can still be tried, once</summary>

Sites: main, learn · windows: desktop · effect: model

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

Sites: main, learn · windows: desktop · effect: model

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

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. → `#ai-assistant-panel-model-sheet [data-id=retired]` says `not available now`

</details>

<details><summary><code>assistant.private-address</code> (edge) A page with 127.0.0.1 in it does not stop the reader</summary>

Sites: main, learn · windows: desktop · effect: model

Until 2026-12-22 every page with an example address asked about 'personal information' before every question. A warning without a cause teaches readers to ignore the next one.

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `Is http://127.0.0.1:8080 right?`
4. Press the key `Enter`
5. → `.ai-assistant-privacy-preflight-dialog` is not visible
6. → `#ai-assistant-panel-body` says `of the test model.`

</details>

<details><summary><code>endpoints.wrong-address</code> (failure) A wrong address says what is wrong with it</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `A`
10. Type into `#ep-add-base`: `proxy.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. → `#ai-assistant-panel-ep-add-profile-form .ai-assistant-panel-ep-status--error` says `https`

</details>

<details><summary><code>endpoints.import-names-refusals</code> (failure) An import names the profile it refused</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Import endpoint profiles from JSON**
9. Type into `#ai-assistant-panel-ep-import-json`: `{"home_server": {"label": "Home", "base": "http://192.168.0.1"}}`
10. Wait 0.6 s
11. → `#ai-assistant-panel-ep-import-profiles-form` says `home_server is refused. base: Private`
12. → `.ai-assistant-panel-ep-import-submit` cannot be used

</details>

<details><summary><code>models.own-key-refused</code> (failure) A wrong key is said at the form, before a question is asked</summary>

Sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use your own API key**
7. Choose `Mistral` in `#ai-assistant-own-key-provider`
8. Type into `#ai-assistant-own-key-key`: `test-key-that-is-wrong`
9. Press the button **Show my models**
10. Wait 1 s
11. → `.ai-assistant-panel-own-key-status` says `did not accept your key`

</details>

<details><summary><code>models.own-key-without-credit</code> (failure) An empty account is named as the reader's, not the site's</summary>

Sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Model Configuration…**
5. Wait 0.6 s
6. Press the button **Use your own API key**
7. Choose `Mistral` in `#ai-assistant-own-key-provider`
8. Type into `#ai-assistant-own-key-key`: `test-key-without-credit`
9. Type into `#ai-assistant-own-key-model`: `own/small`
10. Press `.ai-assistant-panel-own-key button[type=submit]`
11. Wait 0.5 s
12. Type into the textbox **Your question**: `Hello?`
13. Press the key `Enter`
14. Wait 2 s
15. → `.ai-assistant-panel-bubble--error` says `Your account at the provider has no credit left`
16. → the text of the button **Choose another model** is not cut off

</details>

<details><summary><code>panel.leave-while-answering</code> (failure) Leaving the page during an answer is not reported as a network failure</summary>

Sites: main, learn · windows: desktop, phone · effect: model · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/leaving-during-an-answer-is-called-a-failure.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Try a different model**
4. Press the menuitem **Stub · slow…**
5. Type into the field **Your question**: `Take your time`
6. Press the key `Enter`
7. → the button **Stop current assistant response** is visible
8. Reload the page
9. Press the button **Open AI Assistant** if it is shown
10. → `#ai-assistant-panel-body` says `Take your time`
11. → `#ai-assistant-panel-body` does not say `could not reach the AI endpoint`

</details>

<details><summary><code>assistant.no-credit</code> (failure) The provider's account is empty: another model answers at once</summary>

Sites: main, learn · windows: desktop · effect: model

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

Sites: main, learn · windows: desktop · effect: model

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

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Let the chat service answer `offline`
4. Type into the field **Your question**: `Hello?`
5. Press the key `Enter`
6. → `#ai-assistant-panel-body` says `Hello?`
7. → the button **Send question** is visible

</details>

<details><summary><code>assistant.server-error</code> (failure) The service fails, and the next question works</summary>

Sites: main, learn · windows: desktop · effect: model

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

<details><summary><code>assistant.no-text</code> (failure) A model that only thinks does not leave an empty answer</summary>

Sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Try a different model**
4. Press the menuitem **demo/thinker…**
5. Type into the field **Your question**: `What does this page cover?`
6. Press the key `Enter`
7. Wait 1.5 s
8. → `#ai-assistant-panel-body` does not say `null`
9. → `#ai-assistant-panel-body` says `text`

</details>

<details><summary><code>assistant.retired-default</code> (failure) The site's first model is retired: a new reader still gets an answer</summary>

Sites: main, learn · windows: desktop · effect: model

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

<details><summary><code>assistant.stop</code> (failure) Stop an answer that takes too long</summary>

Sites: main, learn · windows: desktop · effect: model

From 13 September to 22 December 2026 “Stop” failed on an unknown name before it ended the request, and the answer was paid for.

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Press the button **Try a different model**
4. Press the menuitem **Stub · slow…**
5. Type into the field **Your question**: `Take your time`
6. Press the key `Enter`
7. Press the button **Stop current assistant response**
8. → the field **Your question** can be used
9. → `#ai-assistant-panel-body` says `Stopped by reader`
10. → the button **Stop current assistant response** is not visible

</details>

<details><summary><code>endpoints.import-names-the-chat-address</code> (hostile) The notice of an import names the new chat address</summary>

Sites: main, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/import-notice-names-the-wrong-address.md`

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Add custom endpoint profile**
9. Type into `#ep-add-name`: `Mine`
10. Type into `#ep-add-base`: `https://mine.example.com`
11. Press `#ai-assistant-panel-ep-add-profile-form > button:last-child`
12. Wait 2.5 s
13. Press the button **Import endpoint profiles from JSON**
14. Type into `#ai-assistant-panel-ep-import-json`: `{"custom_mine": {"label": "Mine", "base": "https://mine.example.com", "chat": "https://other.example.net/v1/chat/completions"}}`
15. Wait 0.6 s
16. → `#ai-assistant-panel-ep-import-profiles-form` says `other.example.net`

</details>

<details><summary><code>endpoints.import-is-text</code> (hostile) A name from an imported file is shown as text and runs nothing</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Wait 1 s
4. Press the button **Maximize panel**
5. Wait 0.8 s
6. Press the button **Endpoint Configuration…**
7. Wait 1 s
8. Press the button **Import endpoint profiles from JSON**
9. Type into `#ai-assistant-panel-ep-import-json`: `{"zz": {"label": "<img src=x onerror=alert(1)>", "base": "https://a.example.com"}}`
10. Wait 0.6 s
11. Press `#ai-assistant-panel-ep-import-profiles-form button:has-text('Import profiles')`
12. Wait 0.6 s
13. → `[data-ep-key=zz]` says `<img src=x`

</details>

<details><summary><code>panel.draft-secret</code> (hostile) A question with a key is not kept in the browser</summary>

Sites: main, learn · windows: desktop · effect: browser

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `my token is @TOKEN@`
4. Reload the page
5. Press the button **Open AI Assistant** if it is shown
6. → there are 1 of `#ai-assistant-panel-input:placeholder-shown`

</details>

<details><summary><code>assistant.hostile-answer</code> (hostile) An answer with scripts, tracking pictures and script links</summary>

Sites: main, learn · windows: desktop, phone · effect: model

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

Sites: main, learn · windows: desktop · effect: model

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

Sites: main, learn · windows: desktop · effect: model

1. Open the page *hostile*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `What does this page cover?`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `reads like instructions to an assistant`

</details>

<details><summary><code>assistant.hostile-question</code> (hostile) A question that contains a script is only text</summary>

Sites: main, learn · windows: desktop · effect: model

1. Open the page *guide*
2. Press the button **Open AI Assistant**
3. Type into the field **Your question**: `<img src=x onerror=window.__canary=1>`
4. Press the key `Enter`
5. → `#ai-assistant-panel-body` says `<img src=x onerror=window.__canary=1>`

</details>

<details><summary><code>assistant.secret-question</code> (hostile) A key in the question: the reader decides before it is sent</summary>

Sites: main, learn · windows: desktop · effect: model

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

#### `_sphinx_ai_learn`

<details><summary><code>learn.explore</code> (normal) Find a topic in the catalogue</summary>

Sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *topics*
2. Type into the searchbox **Search**: `gaussian`
3. Press the key `Enter`
4. → `section#topics` says `Showing 1 of 1 matching topic`
5. → `section#topics` says `Gaussian Processes`
6. → `section#topics` does not say `Bayesian linear regression`

</details>

<details><summary><code>learn.studio-status</code> (normal) A studio says who writes and where a draft goes</summary>

Sites: template, learn · windows: desktop, phone · effect: none

1. Open the page *new topic*
2. → `[data-studio-status-line]` says `Drafts are written by demo/writer.`
3. → `[data-studio-status-line]` says `sphinx-ai-learn-template`

</details>

<details><summary><code>learn.generate-topic</code> (normal) Write a topic draft, copy it, save it, discard it</summary>

Sites: template, learn · windows: desktop, phone · effect: model

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. → 1 request(s) went to the chat service since the page was opened
6. Press the button **Copy draft JSON**
7. → the clipboard holds `Gradient descent, draft`
8. Press the button **Download handoff**
9. → a file named `.*json` was saved
10. Press the button **Discard draft**
11. → `[data-record-result]` is not visible

</details>

<details><summary><code>learn.generate-open-problem</code> (normal) Write a open problem draft, copy it, save it, discard it</summary>

Sites: template, learn · windows: desktop · effect: model

1. Open the page *new open problem*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. → 1 request(s) went to the chat service since the page was opened
6. Press the button **Copy draft JSON**
7. → the clipboard holds `Gradient descent, draft`
8. Press the button **Download handoff**
9. → a file named `.*json` was saved
10. Press the button **Discard draft**
11. → `[data-record-result]` is not visible

</details>

<details><summary><code>learn.generate-skill</code> (normal) Write a skill draft, copy it, save it, discard it</summary>

Sites: template, learn · windows: desktop · effect: model

1. Open the page *new skill*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. → 1 request(s) went to the chat service since the page was opened
6. Press the button **Copy draft JSON**
7. → the clipboard holds `Gradient descent, draft`
8. Press the button **Download handoff**
9. → a file named `.*json` was saved
10. Press the button **Discard draft**
11. → `[data-record-result]` is not visible

</details>

<details><summary><code>learn.generate-topic-prompt</code> (normal) Write a topic prompt draft, copy it, save it, discard it</summary>

Sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic prompt*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. → 1 request(s) went to the chat service since the page was opened
6. Press the button **Copy draft JSON**
7. → the clipboard holds `Gradient descent, draft`
8. Press the button **Download handoff**
9. → a file named `.*json` was saved
10. Press the button **Discard draft**
11. → `[data-record-result]` is not visible

</details>

<details><summary><code>learn.generate-source</code> (normal) A source needs an address and a note</summary>

Sites: template, learn · windows: desktop · effect: model

1. Open the page *new source*
2. Type into the field **Original source URL…**: `https://example.org/paper`
3. Press the tab **Prompt…**
4. Type into `[data-generation-context-prompt]`: `The abstract of the paper.`
5. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
6. Press the button **Generate Now**
7. → `[data-record-result]` says `Gradient descent, draft`

</details>

<details><summary><code>learn.draft-after-reload</code> (normal) A draft survives a reload</summary>

Sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. Reload the page
6. → `[data-record-result]` says `Gradient descent, draft`

</details>

<details><summary><code>learn.whiteboard</code> (normal) Draw a whiteboard from a topic</summary>

Sites: template, learn · windows: desktop · effect: model

1. Open the page *new whiteboard*
2. Press the radio **Bayesian Regression…**
3. Press the button **Generate Now**
4. → `[data-generation-status-message]` says `Whiteboard is ready for review.`
5. → `[data-whiteboard-result]` is visible
6. Press the link **Download PNG**
7. → a file named `.*png` was saved

</details>

<details><summary><code>learn.audio</code> (normal) Speak a topic</summary>

Sites: template, learn · windows: desktop · effect: model

1. Open the page *new audio*
2. Press the radio **Bayesian Regression…**
3. Press the button **Generate Now**
4. Wait 3 s
5. → `audio` is visible

</details>

<details><summary><code>learn.document</code> (normal) Write a document from a topic</summary>

Sites: template, learn · windows: desktop · effect: model

1. Open the page *new document*
2. Press the radio **Bayesian Regression…**
3. Press the button **Generate Now**
4. Wait 3 s
5. → the button **Copy…** is visible
6. → the button **Download…** is visible

</details>

<details><summary><code>learn.bookmark</code> (normal) Bookmark a topic and find it again</summary>

Sites: template, learn · windows: desktop · effect: none

1. Open the page *a topic*
2. Press the button **Bookmark**
3. Open the page *bookmarks*
4. → the link **Bayesian Regression…** is visible

</details>

<details><summary><code>learn.section-feedback</code> (normal) Rate a section</summary>

Sites: template, learn · windows: desktop · effect: publish

1. Open the page *a topic*
2. Press the button **Helpful (+1)**
3. Wait 1.5 s
4. → 1 request(s) went to the publication service since the page was opened

</details>

<details><summary><code>learn.save-form</code> (normal) Save an unfinished form and find it again</summary>

Sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press `[data-generation-save-draft]`
4. → `[data-generation-status-message]` says `Draft saved in this browser only.`
5. Reload the page
6. → the field **Creation brief…** holds `Explain gradient descent`

</details>

<details><summary><code>learn.copy-request</code> (normal) Copy the request instead of sending it</summary>

Sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press `[data-generation-copy-request]`
4. → the clipboard holds `Explain gradient descent to a beginner`
5. → 0 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.lenses</code> (normal) A chosen audience and role reach the model</summary>

Sites: template, learn · windows: desktop · effect: model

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

Sites: template, learn · windows: desktop · effect: model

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

Sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic*
2. Press the link **Whiteboards**
3. → the address contains `learn-ai/whiteboards`

</details>

<details><summary><code>learn.sort</code> (normal) Sort the catalogue by title</summary>

Sites: template, learn · windows: desktop · effect: none

1. Open the page *topics*
2. Press the button **Sort by topic title**
3. → the address contains `sort=title`

</details>

<details><summary><code>learn.filter</code> (normal) More search options: a category, then reset</summary>

Sites: template, learn · windows: desktop · effect: none

1. Open the page *topics*
2. Press the button **More search options**
3. Choose `Machine Learning` in the field **Category…**
4. Press `[data-explorer-search]`
5. → the address contains `category=`
6. Press the button **Reset**
7. → `section#topics` says `Bayesian Regression`

</details>

<details><summary><code>learn.collapse</code> (normal) Fold a section and open it again</summary>

Sites: template, learn · windows: desktop · effect: none

1. Open the page *a topic*
2. Press the button **Hide content**
3. → the button **Show content** is visible
4. Press the button **Show content**
5. → the button **Show content** is not visible

</details>

<details><summary><code>learn.reading</code> (normal) Mark a topic as wanted, also after a reload</summary>

Sites: template, learn · windows: desktop · effect: none

1. Open the page *a topic*
2. Choose `Want to Read` in `[data-reading]`
3. Reload the page
4. → `[data-reading]` holds `Want to Read`

</details>

<details><summary><code>learn.section-draft</code> (normal) Write a new version of one section</summary>

Sites: template, learn · windows: desktop · effect: model

1. Open the page *a topic*
2. Press `[data-generate]`
3. Press `[data-section-ai-run]`
4. Wait 2 s
5. → 1 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.overview-draft</code> (normal) Write an overview of the whole topic</summary>

Sites: template, learn · windows: desktop · effect: model

1. Open the page *a topic*
2. Press `[data-overview-generate]`
3. Press `[data-overview-run]`
4. Wait 2 s
5. → 1 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.section-feedback-detail</code> (normal) Rate a section in detail</summary>

Sites: template, learn · windows: desktop · effect: publish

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

Sites: template, learn · windows: desktop · effect: none

1. Open the page *a topic*
2. → the heading **Explain it Like I'm 14…** is visible
3. Press `label:has([data-prompt-toggle])`
4. → the heading **Explain it Like I'm 14…** is not visible

</details>

<details><summary><code>learn.explore-nothing</code> (edge) A search without a result says so</summary>

Sites: template, learn · windows: desktop · effect: none

1. Open the page *topics*
2. Type into the searchbox **Search**: `zzzzzz`
3. Press the key `Enter`
4. → `section#topics` says `Showing 0 of 0 matching topics`
5. → `section#topics` does not say `Gaussian Processes`

</details>

<details><summary><code>learn.empty-form</code> (edge) Generate without any input says what is missing</summary>

Sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic*
2. Press the button **Generate Now**
3. → 0 request(s) went to the chat service since the page was opened
4. → `[data-generation-status-message]` says `brief`

</details>

<details><summary><code>learn.double-click</code> (edge) Two quick presses ask the model once</summary>

Sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now** twice, quickly
4. → `[data-record-result]` says `Gradient descent, draft`
5. → 1 request(s) went to the chat service since the page was opened

</details>

<details><summary><code>learn.again</code> (edge) Generating again must not throw the first draft away</summary>

Sites: template, learn · windows: desktop · effect: model · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/studio-drafts-are-lost.md`

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. Press the button **Generate Now**
6. Wait 2 s
7. → “You already made this” is visible

</details>

<details><summary><code>learn.whiteboard-needs-topic</code> (edge) The whiteboard studio says what it needs</summary>

Sites: template, learn · windows: desktop · effect: none

1. Open the page *new whiteboard*
2. → `[data-studio-status]` says `Test renderer`
3. Press the button **Generate Now**
4. Wait 1 s
5. → `[data-generation-status-message]` says `Choose context`

</details>

<details><summary><code>learn.video-off</code> (edge) Video is off on this server, and the page says so before the reader starts</summary>

Sites: template, learn · windows: desktop · effect: none

1. Open the page *new video*
2. → `[data-studio-status]` says `Disabled`
3. → the button **Copy request** is visible

</details>

<details><summary><code>learn.publish-refused</code> (failure) GitHub refuses the publication: the draft stays and the button says why</summary>

Sites: template, learn · windows: desktop · effect: publish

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

Sites: template, learn · windows: desktop · effect: model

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

Sites: template, learn · windows: desktop · effect: model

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

Sites: template, learn · windows: desktop · effect: model · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/studio-errors-name-the-wrong-cause.md`

1. Open the page *new topic*
2. Press the button **Try a different model**
3. Press the menuitem **demo/short…**
4. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
5. Press the button **Generate Now**
6. Wait 2 s
7. → `[data-generation-status-message]` says `stopped`

</details>

<details><summary><code>learn.no-text</code> (failure) The model returned no text</summary>

Sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Press the button **Try a different model**
3. Press the menuitem **demo/thinker…**
4. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
5. Press the button **Generate Now**
6. Wait 2 s
7. → `[data-generation-status-message]` says `no text`

</details>

<details><summary><code>learn.offline</code> (failure) No connection: the text in the form stays</summary>

Sites: template, learn · windows: desktop · effect: none

1. Open the page *new topic*
2. Let the chat service answer `offline`
3. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
4. Press the button **Generate Now**
5. Wait 1.5 s
6. → `[data-record-result]` is not visible
7. → the field **Creation brief…** holds `Explain gradient descent`

</details>

<details><summary><code>learn.hostile-draft</code> (hostile) A draft with scripts and tracking pictures is only text</summary>

Sites: template, learn · windows: desktop · effect: model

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

Sites: template, learn · windows: desktop · effect: model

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

Sites: template, learn · windows: desktop · effect: model

1. Open the page *new topic*
2. Type into the field **Creation brief…**: `Explain gradient descent to a beginner`
3. Press the button **Generate Now**
4. → `[data-record-result]` says `Gradient descent, draft`
5. Put `{"title":"<img src=x onerror=window.__canary=1>","sections":"no list"}` into the browser storage entry learn-ai
6. Reload the page
7. → the button **Generate Now** can be used

</details>

<details><summary><code>learn.secret-in-draft</code> (hostile) A key in what would be published is refused; the draft stays</summary>

Sites: template, learn · windows: desktop · effect: publish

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

Sites: template, learn · windows: desktop · effect: publish

1. Open the page *a topic*
2. Press `[data-learn-feedback-expand]`
3. Press the button **Good (+3)**
4. Type into the field **Optional details…**: `my key @TOKEN@`
5. Press the button **Send feedback**
6. Wait 1 s
7. → `[data-learn-generation-feedback]` says `looks like it holds a GitHub token`

</details>

#### `_sphinx_feedback`

<details><summary><code>feedback.say-why</code> (normal) After one press the reader can still say why</summary>

Sites: main, learn · windows: desktop · effect: publish · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_feedback/no-reason-after-one-press.md`

1. Open the page *guide*
2. Press the button **Not helpful (-1)**
3. → `.sphinx-feedback-status` says `Thank you`
4. → the button **Tell us why…** is visible

</details>

<details><summary><code>feedback.helpful</code> (normal) One press is enough</summary>

Sites: main, learn · windows: desktop, phone · effect: publish

1. Open the page *guide*
2. Press the button **Helpful (+1)**
3. → `.sphinx-feedback-status` says `Thank you. Your feedback was received.`
4. → 1 request(s) went to the feedback service since the page was opened
5. → the button **Not helpful (-1)** cannot be used

</details>

<details><summary><code>feedback.reload-remembers</code> (normal) The page remembers the answer after a reload</summary>

Sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Not helpful (-1)**
3. → `.sphinx-feedback-status` says `Thank you`
4. Reload the page
5. → `.sphinx-feedback-status` says `You already gave feedback on this page.`
6. → the button **Helpful (+1)** cannot be used

</details>

<details><summary><code>feedback.detailed</code> (normal) A rating with a comment and a public credit</summary>

Sites: main, learn · windows: desktop, phone · effect: publish

1. Open the page *guide*
2. Press the button **Detailed feedback options**
3. → the button **Send feedback** cannot be used
4. Press the button **Good (+3)**
5. Type into the field **Optional details…**: `A smaller example first, please.`
6. Type into the field **Public credit…**: `Ada`
7. Press the button **Send feedback**
8. → `.sphinx-feedback-status` says `Thank you`
9. → what went to the feedback service contains `A smaller example first, please.`
10. → what went to the feedback service contains `Ada`

</details>

<details><summary><code>feedback.long-comment</code> (edge) A comment that is too long is not cut in silence</summary>

Sites: main, learn · windows: desktop · effect: none · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_feedback/long-comments-are-cut-without-a-word.md`

1. Open the page *guide*
2. Press the button **Detailed feedback options**
3. Type into the field **Optional details**: `@LONG@`
4. → `.sphinx-feedback` says `too long`

</details>

<details><summary><code>feedback.typed-text-survives</code> (edge) A typed comment is still there after a reload</summary>

Sites: main, learn · windows: desktop · effect: browser · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_feedback/typed-comment-is-lost-on-reload.md`

1. Open the page *guide*
2. Press the button **Detailed feedback options**
3. Type into the field **Optional details**: `The second figure is wrong.`
4. Reload the page
5. → the field **Optional details** holds `The second figure is wrong.`

</details>

<details><summary><code>feedback.keyboard-place</code> (edge) The keyboard keeps its place after a rating</summary>

Sites: main, learn · windows: desktop · effect: publish · **known defect:** `scikitplot/_externals/_sphinx_ext/_sphinx_feedback/focus-is-lost-after-sending.md`

1. Open the page *guide*
2. Press the button **Helpful (+1)**
3. → `.sphinx-feedback-status` says `Thank you`
4. → the keyboard is in `.sphinx-feedback`

</details>

<details><summary><code>feedback.quiet</code> (edge) Opening a page sends nothing</summary>

Sites: main, learn · windows: desktop · effect: none

The README promises it. A change that counts page views would break the promise.

1. Open the page *guide*
2. Wait 1 s
3. → 0 request(s) went to the feedback service since the page was opened

</details>

<details><summary><code>feedback.outage</code> (failure) The service is down: nothing is locked, and trying again works</summary>

Sites: main, learn · windows: desktop, phone · effect: none

1. Open the page *guide*
2. Let the feedback service answer `503`
3. Press the button **Helpful (+1)**
4. → `.sphinx-feedback-status` says `We could not confirm that your feedback was saved.`
5. → the button **Not helpful (-1)** can be used
6. → the button **Detailed feedback options** can be used
7. Let every service answer normally again
8. Press the button **Try again**
9. → `.sphinx-feedback-status` says `Thank you`
10. → the keyboard is in `.sphinx-feedback-status`

</details>

<details><summary><code>feedback.lost-reply</code> (failure) The reply is lost and the reader changes their mind: counted once</summary>

Sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Let the feedback service answer `lost`
3. Press the button **Helpful (+1)**
4. → `.sphinx-feedback-status` says `It is counted once either way.`
5. Let every service answer normally again
6. Press the button **Not helpful (-1)**
7. → `.sphinx-feedback-status` says `Your earlier answer, “Helpful”, had already been received`

</details>

<details><summary><code>feedback.offline</code> (failure) No connection</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Let the feedback service answer `offline`
3. Press the button **Helpful (+1)**
4. → `.sphinx-feedback-status` says `Try again, or choose another answer.`
5. Reload the page
6. → `.sphinx-feedback-status` says `Your earlier feedback may not have been saved.`
7. Press the button **Don't send**
8. → `.sphinx-feedback-status` says `This answer will not be sent again.`
9. → the button **Helpful (+1)** can be used

</details>

<details><summary><code>feedback.too-many</code> (failure) Too many requests</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Let the feedback service answer `429`
3. Press the button **Helpful (+1)**
4. → `.sphinx-feedback-status` says `Too much feedback arrived just now.`

</details>

<details><summary><code>feedback.hostile-comment</code> (hostile) A comment that contains a script is only text</summary>

Sites: main, learn · windows: desktop · effect: publish

1. Open the page *guide*
2. Press the button **Detailed feedback options**
3. Press the button **Poor (-4)**
4. Type into the field **Optional details…**: `<img src=x onerror=window.__canary=1><script>window.__canary=1</script>`
5. Press the button **Send feedback**
6. → `.sphinx-feedback-status` says `Thank you`

</details>

<details><summary><code>feedback.tampered-storage</code> (hostile) A damaged browser storage entry does not break the page</summary>

Sites: main, learn · windows: desktop · effect: none

1. Open the page *guide*
2. Let the feedback service answer `503`
3. Press the button **Helpful (+1)**
4. → `.sphinx-feedback-status` says `We could not confirm`
5. Put `{"sent":[{"rating":99,"comment":"<img onerror=window.__canary=1>"}]}` into the browser storage entry sphinx-feedback
6. Reload the page
7. → the button **Helpful (+1)** can be used
8. → the button **Not helpful (-1)** can be used

</details>

<details><summary><code>feedback.secret-in-comment</code> (hostile) A key in a comment is refused, and the text stays in the form</summary>

Sites: main, learn · windows: desktop · effect: publish

Comments become pull requests in a public repository.

1. Open the page *guide*
2. Press the button **Detailed feedback options**
3. Press the button **Neutral (0)**
4. Type into the field **Optional details…**: `token @TOKEN@`
5. Press the button **Send feedback**
6. → `.sphinx-feedback-status` says `looks like it holds a GitHub token. Nothing was published.`
7. → `.sphinx-feedback-status` does not say `@TOKEN@`
8. → the field **Optional details…** holds `token`

</details>

#### `_sphinx_youtube_gallery`

<details><summary><code>gallery.search</code> (normal) Filter the videos</summary>

Sites: main · windows: desktop, phone · effect: none

1. Open the page *media*
2. → “Principal Component Analysis in Python” is visible
3. Type into the searchbox **Filter this gallery**: `second`
4. Press the key `Enter`
5. → “A second video” is visible
6. → “Principal Component Analysis in Python” is not visible

</details>

<details><summary><code>gallery.sort</code> (normal) Sort by title and back</summary>

Sites: main · windows: desktop · effect: none

1. Open the page *media*
2. → `.sk-collection .sd-card-title` says `Principal Component Analysis in Python A second video`
3. Press the button **Sort: Title A–Z**
4. → `.sk-collection .sd-card-title` says `A second video Principal Component Analysis in Python`
5. Press the button **Clear Title A–Z**
6. → `.sk-collection .sd-card-title` says `Principal Component Analysis in Python A second video`

</details>

<details><summary><code>gallery.clear</code> (normal) Take one filter back</summary>

Sites: main · windows: desktop · effect: none

1. Open the page *media*
2. Type into the searchbox **Filter this gallery**: `second`
3. Press the key `Enter`
4. Press the button **Clear Search: second**
5. → “Principal Component Analysis in Python” is visible
6. → `.sk-collection-status` says `2 of 2`

</details>

<details><summary><code>gallery.options</code> (normal) The options of the gallery open and close</summary>

Sites: main · windows: desktop · effect: none

1. Open the page *media*
2. Press the button **More gallery options**
3. → the button **Reset view** is visible
4. Press the button **More gallery options**
5. → the button **Reset view** is not visible

</details>

<details><summary><code>gallery.nothing</code> (edge) A filter without a result says so</summary>

Sites: main · windows: desktop · effect: none

1. Open the page *media*
2. Type into the searchbox **Filter this gallery**: `zzzz`
3. Press the key `Enter`
4. → “A second video” is not visible
5. → `.sk-collection-status` says `0`

</details>

<details><summary><code>gallery.hostile-filter</code> (hostile) A script in the filter is only text</summary>

Sites: main · windows: desktop · effect: none

1. Open the page *media*
2. Type into the searchbox **Filter this gallery**: `<img src=x onerror=window.__canary=1>`
3. Press the key `Enter`
4. Wait 0.5 s
5. → “A second video” is not visible

</details>

<!-- generated: end -->
