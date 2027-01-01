# Testing the documentation sites like a reader

Unit tests check one part alone. This guide checks what a reader gets: a page, a button, and what
happens then. It covers every extension under `scikitplot/_externals/_sphinx_ext` on every site
that runs it, and the AI proxy behind them.

**In a hurry?** Run this before a pull request that touches a page, a script or the proxy. One area
takes a minute or two. All cases take more than an hour; six runners do them every night
(Actions > *Docs stack, used like a reader*):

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
5. `build` makes six small sites in about a minute. The main site gets test pages and the
   real settings of `docs/source/conf.py`; a full build of it takes an hour and is not needed here.
   Three are the template once more: with forty-two topics (`many`: a list is written in pages of
   twelve), without a record (`empty`: what an author has who begins), and with its files in stores,
   of which one is away (`stores`: a page has to go on to the copy).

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
there until somebody writes a case for it. The nightly run ends with this list.

**A red night opens one issue** with the cases that failed. The next night updates it, and a green
one closes it. Write what you find in a comment: the text above the comments is replaced.

Several computers can share the work: `run --part 2/6 --json > 2.json` does every sixth case, and
`report 1.json 2.json … --gaps` puts the reports together.

</details>

## By hand

**A complete audit** of one area, by a person or in a new chat: `.claude/ui-audit-prompt.md`. It
divides the work, so that several can audit at once, and leaves a record of what was used.

The tool sees what it is told to look for. A person sees the rest. Take one site, one extension and
fifteen minutes, on a computer and on a phone. The cases in [`ui_cases/`](ui_cases/) are the list of what to press; the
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

<details><summary><b>What a form sends</b></summary>

A new look must not change what the AI gets. So the requests of the nine forms of AI Learn, of the overview and of another
section are kept in `docs_stack_ui_data/requests/learn-requests.json`: each as it opens, and with every choice changed. The cases
`requests.…` do it in a browser and compare letter by letter; the failure names the first line that differs.
What *Copy request* gives, what is sent, and what comes back after the page was loaded again are compared with the same text.

```sh
python tools/maint_tools/docs_stack_ui.py run --html /tmp/ui --case requests.
```

- You changed only the form: the steps of a case may change, the kept request may not.
- You changed on purpose what is sent: run it with `--keep`, read the difference with `git diff`, and say in the pull
  request why the AI gets something else.
- Digits that are new in each request, and the fingerprint of the site, are kept as `<32 digits>`.
- These cases use the small site *stores*. Its records stand in `stack/records.py`, so a change of the template changes nothing here.

</details>

<details><summary><b>The AI proxy on Hugging Face</b></summary>

| Look at | It is right when |
|---|---|
| the front page of the Space | each site has its own row, and nothing is "missing" that a site needs |
| `GET /health` | `generation_catalog` lists the models that can answer now; `source_commit` is the newest commit that changed the service (command below) |
| the panel's model list, on a site | one button for each provider that has a key; one without credit says so and can still be tried |
| the models "Stub · …" in that menu | each does what its name says; they are free |

The commit to expect in `source_commit`:

```sh
gh api "repos/scikit-plots/scikit-plots/commits?path=scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy&per_page=1" --jq '.[0].sha'
```

It asks GitHub, because `git log` names a wrong commit in a clone without the whole history. An older commit means that the repair on `main` is not deployed yet. `null` means that the service was started by hand.

After a change by hand on the Space, `source_commit` still names the last deploy. Whoever changes a file there also deletes `_space/source_commit`; the next deploy puts it back.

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
4. `python tools/maint_tools/docs_stack_ui.py guide` rewrites the pages in `ui_cases/`.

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

[`ui_cases/`](ui_cases/) lists every case step by step, one page for each area. The tool writes these pages
from the cases, and the two tables below from `sites.json`. Do not edit them.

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

Only on this computer: `many`, the template with forty-two topics and without an AI service; `empty`, the template without a record; `stores`, the template with files in stores.

### Pages used by the cases

| Page | Main documentation | Template | Learn |
|---|---|---|---|
| a page | [devel/index.html](https://scikit-plots.github.io/dev/devel/index.html) |  |  |
| a part that is switched off |  | local build only | local build only |
| a source |  | local build only | local build only |
| a topic |  | local build only | local build only |
| an open problem |  | local build only | local build only |
| audios |  | [learn-ai/audios/index.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/audios/index.html) | [learn-ai/audios/index.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/audios/index.html) |
| bookmarks |  | [learn-ai/bookmarks/index.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/bookmarks/index.html) | [learn-ai/bookmarks/index.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/bookmarks/index.html) |
| collections |  | [learn-ai/collections/index.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/collections/index.html) | [learn-ai/collections/index.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/collections/index.html) |
| completed |  | [learn-ai/collections/completed/index.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/collections/completed/index.html) | [learn-ai/collections/completed/index.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/collections/completed/index.html) |
| contact | local build only |  | local build only |
| endless gallery | local build only |  |  |
| gallery with a button | local build only |  |  |
| guide | local build only |  | local build only |
| home | [index.html](https://scikit-plots.github.io/dev/index.html) | [index.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/index.html) | [index.html](https://scikit-plots-learn.readthedocs.io/en/latest/index.html) |
| hostile | local build only |  | local build only |
| learn home |  | [learn-ai/index.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/index.html) | [learn-ai/index.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/index.html) |
| long gallery | local build only |  |  |
| media | local build only | local build only | local build only |
| new audio |  | [learn-ai/audios/new.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/audios/new.html) | [learn-ai/audios/new.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/audios/new.html) |
| new document |  | [learn-ai/documents/new.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/documents/new.html) | [learn-ai/documents/new.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/documents/new.html) |
| new open problem |  | [learn-ai/open-problems/new.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/open-problems/new.html) | [learn-ai/open-problems/new.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/open-problems/new.html) |
| new skill |  | [learn-ai/skills/new.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/skills/new.html) | [learn-ai/skills/new.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/skills/new.html) |
| new source |  | [learn-ai/sources/new.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/sources/new.html) | [learn-ai/sources/new.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/sources/new.html) |
| new source, by a link with its address |  | local build only | local build only |
| new topic |  | [learn-ai/topics/new.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/topics/new.html) | [learn-ai/topics/new.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/topics/new.html) |
| new topic prompt |  | [learn-ai/topic-prompts/new.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/topic-prompts/new.html) | [learn-ai/topic-prompts/new.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/topic-prompts/new.html) |
| new topic, by a link with a question |  | local build only | local build only |
| new topic, by a link with more |  | local build only | local build only |
| new video |  | [learn-ai/videos/new.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/videos/new.html) | [learn-ai/videos/new.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/videos/new.html) |
| new whiteboard |  | [learn-ai/whiteboards/new.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/whiteboards/new.html) | [learn-ai/whiteboards/new.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/whiteboards/new.html) |
| own words | local build only |  | local build only |
| sources |  | [learn-ai/sources/index.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/sources/index.html) | [learn-ai/sources/index.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/sources/index.html) |
| topic prompts |  | [learn-ai/topic-prompts/index.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/topic-prompts/index.html) | [learn-ai/topic-prompts/index.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/topic-prompts/index.html) |
| topics |  | [learn-ai/topics/index.html](https://sphinx-ai-learn-template.readthedocs.io/en/latest/learn-ai/topics/index.html) | [learn-ai/topics/index.html](https://scikit-plots-learn.readthedocs.io/en/latest/learn-ai/topics/index.html) |

<!-- generated: end -->
