# `_sphinx_ai_learn`

`_sphinx_ai_learn` is a JSON-first Sphinx extension for the Scikit-Plots Learn
site. Canonical content lives below `docs/source/learn-ai` as validated JSON.
The extension deterministically materializes one sibling RST file for every
canonical JSON file during Sphinx `config-inited`; normal Sphinx rendering then
produces HTML or another builder output. Typed `design_grid` pages activate the
`sphinx_design` dependency through the extension itself, so correctness does not
depend on a project's extension-list ordering.

```text
*.json                     canonical repository authority
   ↓
_sphinx_ai_learn           deterministic compiler/materializer
   ↓
*.rst                      derived Sphinx source
   ↓
Sphinx                     renderer
   ↓
*.html                     build output
```

Generated Learn RST is never an authoring authority. Do not hand-edit it. The
Sphinx build performs no model calls, network fetches, Git operations, Hugging
Face writes, or canonical JSON mutations.

## Configuration and lifecycle

A normal documentation configuration needs the extension and its content root:

```python
extensions += ["_sphinx_ext._sphinx_ai_learn"]
ai_learn_content_root = "learn-ai"
ai_learn_site_id = "scikit-plots-learn"
ai_learn_runtime = "assistant"  # or "none", or "endpoint" (below)
ai_learn_show_more = (
    "press-then-scroll"  # or "press", "scroll", or one for each kind of list
)
ai_learn_buttons_ratings = {
    "left_button_rating": "left",
    "right_button_rating": "right",
}
```

### Runtimes: who answers the studios' requests

| `ai_learn_runtime` | In the page | Model authority |
|---|---|---|
| `"none"` (default) | the static catalogue; no requests | none |
| `"assistant"` | the AI Assistant panel and the studios | the assistant's model picker and endpoint profiles |
| `"endpoint"` | the studios only, no assistant panel | one proxy, named by `ai_learn_endpoint` |

```python
ai_learn_runtime = "endpoint"
ai_learn_endpoint = {
    "base": "https://<owner>-<space>.hf.space",  # the proxy's public base URL
    "models": [],  # model ids the proxy routes; [] = what its catalog lists
    "stub_models": True,  # also offer the proxy's test (stub) backends
}
```

`_static/endpoint-runtime.js` publishes the same two read-only bridges the
studios read from the assistant (`window.AI_ASSISTANT_MODEL_API` and
`window.AI_ASSISTANT_ENDPOINT_API`). Its models are the site's list when it has
one, else the live text backends in the proxy's generation catalog (`GET /`);
the catalog's test backends are added while `stub_models` is on. The selection
is remembered per proxy in the reader's browser. Requests carry no credentials:
provider keys are proxy secrets, never `conf.py` values. The build refuses a
base URL with credentials, a query or a fragment, a `/v1/...` route, a
credential-named key, an endpoint with another runtime, and the endpoint
runtime together with the AI Assistant extension (one authority per page).

It asks the proxy when a page opens, so it is only on pages where AI can write
and on the page of the models. A page loads the scripts of what stands on it
and no other (`_scripts.py`). A list and the start page only name the service:
with that they offer *Research*, and the page of the record asks.

### What a studio says about itself

`_static/studio-status.js` fills the status chips in every studio's header from
the service's own answers, never from the page's settings alone:

| Chip | Studios | Values |
|---|---|---|
| Mode | all nine | Online, Local (a service on this computer), Offline (no endpoint), Unreachable |
| Generation | Topic, Source, Open Problem, Skill, Topic Prompt, Document | Ready, Test model, Model not listed, Unavailable, Unknown |
| Generation | Audio, Whiteboard, Video | Ready, Test only, Not available |
| Publishes to | Topic, Source, Open Problem, Skill, Topic Prompt | the repository, Test only, Not ready, Off for this site, Site not registered, Unknown |

"Ready" means the service lists the selected model as live; it does not promise
that the next request is within its quota. "Unknown" never disables anything:
the service decides when the reader tries. A test service is named before the
reader starts and again beside each result, so a sample picture or a test tone is
never taken for the real thing.

When a request gets no answer, `runtimeFetch` in `_static/generation-ui.js` finds out why, because a browser
has one bare error for all of it. It asks the service again, without what the reader sent, and names one of
five reasons in the words of the AI Assistant: the connection broke, the reader is offline, the service does
not answer, it does not allow this site, or the page is opened from disk. The chips are read again at the
same moment, and when the connection goes or comes back. The form stays as it is.

A document whose end is missing is kept, and the studio says so beside it, also after a reload. The service
tells it with `finish_reason: "length"`. An older service does not, and then the studio cannot know it.

### A models and endpoints page

```rst
.. ai-learn-models::
```

At build time the directive lists what the configuration says: the runtime,
the proxy (or the assistant's endpoint profiles, a profile without a label
shown by its key), the models and whether stub (test) models are offered. With
a runtime, `_static/models-page.js` adds the active proxy's live generation
catalog in the browser: each modality's state, its backends (test ones marked
`(test)`) and the reason. It follows the reader's active profile, renders text
only, and the build itself makes no network call.

Materialization runs at `config-inited`, before Sphinx discovers/reads source
documents. That is required so RST newly derived from JSON participates in the
same build. The materializer validates the whole JSON tree, writes only changed
extension-owned RST, prunes only stale extension-owned RST, and records the
semantic content digest for Sphinx environment invalidation.

Every line of a list in *Continue Learning* is a question that a reader can press (`answer.js`). The answer opens
in a view of its own, at `#ask=<the question>` on the same page, because the model reads the texts of this page, its
sources and the records about the question. A press on the page asks the model; an address that somebody opens, shares or reloads shows
the kept answer or a button. Answers are entries of the reader's drafts, on this device. A reader can also type a
question, ask on below an answer, save it as Markdown and bookmark it. Without an AI service the questions can be
copied. A site needs no setting and no file for it.

*Explore a topic* stands above every record, on the start page of AI Learn and, with the name of the list, above
every list (`search.html`, `explore.js`). `.. ai-topic-search::` puts it on any other page, for example the first page
of a site. **Search** takes a word, a question in ordinary words or
the address of a source, and shows the records that are about it, the best one first, and then what the best one is
linked to. It runs in the page and asks no model. It knows no subject: what counts is how rare a word is among the
records of the site, so it works for owls and fire drills as for regression. A record with less than half of the
question is only offered as near, and words that no record has are named.

- **Research** opens the best record and has the answer written there, from the page, its sources and the other
  records about the question. They are numbered below the answer. Where no model can answer, there is only *Search*.
- **Nothing found** gives no answer. The reader can start the topic, or add the source, with the question or the
  address filled in (`#idea=`, `#address=`), if the site has that page, or search the whole site.
- **An address** finds its source. The same page in another version (`/stable/` for `/1.9/`) is named as nearly the
  same, so that nobody describes a source twice.
- **A word that most records have**, like *data* on a site about data, makes a record fit only when it stands in the
  title.
- **Recent** opens with the empty field: the questions that were answered on this device, each with its page. A search
  leaves nothing behind.

The records come from `_static/learn-records.js`, written at the end of a build with the texts of all records and read
once, when somebody searches. With 5,000 records of 2.4 KB they are 12 MB, 4 MB as sent; the first search then takes
0.6 seconds on a desktop computer, each further one 0.02. The small words of a question (how, which) come from the search of Sphinx for the
language of the site, and a list of English ones in `_explorer.py`.

Below the questions a reader can have 1 to 100 more written (`questions.js`), in groups of 5 or 10 because a model
cuts a long reply. One skill makes them for every topic, `NEXT_QUESTIONS` in `_registry.py`; the section draft of
*Generate Now* uses it as well. The reader can start from a question of the list or give a direction in own words;
both are added to the skill and stand below each question as its origin. A question that is there already is left
out. The list stays on the device. To publish questions, write them with *Generate Now* and open the pull request.

Below every published text stands the bar "Was This Helpful?" (`rating.js`). It looks and works like the
feedback at the end of a page (`_sphinx_feedback`). One press on a thumb sends that answer; it holds no text
and no name. The arrow opens eleven faces, a text and a public name, which are sent together, and says that
they become public and where. After a press on a thumb the arrow asks why, once. The bar is there on every
site. Where nobody can receive an answer, such as with `ai_learn_runtime = "none"`, a press says so, no answer
looks given, and a typed text stays in the form.

`ai_learn_buttons_ratings` says on which side of a thumb the number of readers stands:
`left_button_rating` for *Not helpful* and `right_button_rating` for *Helpful*, each `"left"` or
`"right"`. The default is `3 | 👎` and `👍 | 12`. A missing side comes from the default; an unknown key or
value fails the build.

The extension also owns custom feedback-dependency state in the Sphinx build
environment. Its setup metadata therefore carries an explicit `env_version`, and
parallel reads use `env-purge-doc` plus `env-merge-info` with replace-on-reread
semantics: worker docnames are removed from the master dependency map before the
worker's current registrations are merged. This prevents stale record→document
dependencies from surviving cached or parallel rebuilds. Optional YouTube thumbnail
state follows the same version/purge/merge rule when `ai_learn_media=True`; its
environment schema is separately versioned so changes in thumbnail-cache semantics
invalidate old Sphinx pickles.

## Canonical contracts

Repository JSON uses five source contracts:

- `learn.page.v1`: structural/library/create/explorer pages.
- `learn.topic-prompt.v1`: reusable Topic Prompt definitions at
  `topic-prompts/<id>/index.json`.
- `learn.skill.v1`: reusable Skill definitions at `skills/<id>/index.json`.
- `learn.record.v2`: immutable Topic/Source/Problem/media record routes and
  ordered section references.
- `learn.section.v1`: one record-owned section/result artifact.

`learn.catalog.v3` is only the validated normalized in-memory graph assembled
from that JSON tree. There is no repository `catalog.json` input.

### Heading of the prompt and skill libraries

The page of all prompts and the page of all skills may declare an `explorer_header`
object with exactly two bounded plain-text fields, `kicker` and `title`. The materializer
projects that object to the shared `ai-index-explorer-header` directive. The
renderer owns the Bookmarks/Collections routes, so canonical JSON cannot inject
link targets. Create-action labels remain canonical through `create_label`, on every index.

```json
{
  "create_label": "Create a Skill",
  "explorer_header": {
    "kicker": "Topic Skill",
    "title": "Exploring Skills"
  }
}
```

A list of records has a box that says what the list is, so it shows no such heading. The
field may still stand in the JSON of a list until both sites have taken it out. Other views
and unknown nested fields fail validation.

### Optional Sphinx-Design page grids

`learn.page.v1` may declare a typed `design_grid` projection. It is the only
canonical contract that may describe **structural page composition**; record/section
bodies remain plain data and can never inject RST directives. A separate bounded
boolean layout policy, `hide_secondary_sidebar`, is shared by every JSON contract
that owns a materialized RST document. `design_grid` maps a bounded subset
of Sphinx-Design `grid` / `grid-item-card` options plus nested toctrees into derived
RST. Raw RST, arbitrary directive names, image/link directives, unsafe docnames and
unbounded class/options are rejected. The field is optional, so omitting it preserves
the existing page renderer.

```json
{
  "design_grid": {
    "columns": [1, 1, 1, 1],
    "items": [
      {
        "title": "topics",
        "card": {"padding": 2, "columns": [12, 12, 6, 6]},
        "toctree": {"maxdepth": 2, "children": ["topics/index"]}
      }
    ]
  }
}
```

Supported grid options are responsive `columns`, `gutter`, `margin`, `padding`,
`outline`, `reverse`, `class_container` and `class_row`. Cards support responsive
`columns`/`margin`/`padding`, child direction/alignment, outline, text alignment,
shadow, and bounded class hooks. Nested toctrees support safe child docnames,
`maxdepth`, `hidden`, `titlesonly` and a plain-text caption.
For the root page, a declared `design_grid` must cover `children` exactly once and
in the same order. Every nested toctree target must resolve to another canonical
JSON-owned document, so layout typos and omissions fail during materialization rather
than becoming broken or orphaned navigation at Sphinx build time.

A `children` entry (root page or card toctree) may instead be an external link,
written as-is: `"https://sphinx-ai-learn-template.readthedocs.io/en/latest/index.html"`.
Sphinx shows it as an external toctree entry, and it needs no canonical document. Only
`https://` with a lower-case DNS host, an optional port and no user information is
accepted, using URL characters only: no whitespace, `<`, `>`, backtick, quote or
backslash, at most 2048 characters. The entry is written verbatim into the generated
`.. toctree::`, so those limits are what keep it a single entry. The explicit-title form
(`Title <target>`) stays refused.

The `.rst` beside each canonical JSON file is generated at every build (marked
"Generated by _sphinx_ai_learn from canonical JSON. DO NOT EDIT." with the source's
SHA-256): edit the JSON, never the `.rst`. A site keeps those files out of version
control, as `scikit-plots/learn` does with `learn-ai/.gitignore` (`**.rst`).


### Secondary sidebar policy

Every canonical JSON artifact that owns a sibling RST document may declare:

```json
{
  "hide_secondary_sidebar": true
}
```

The field is optional at the validator boundary and defaults to `true`, so older or
programmatically constructed artifacts remain fail-safe. Repository-owned canonical
JSON writes the field explicitly so the layout decision is visible in review. `true`
materializes `:html_theme.sidebar_secondary.remove:`; `false` omits that page metadata
and lets the active Sphinx theme render its secondary sidebar normally.

The policy applies uniformly to `learn.page.v1`, `learn.record.v2`,
`learn.section.v1`/`v2`, `learn.topic-prompt.v1`, and `learn.skill.v1`. Feedback
sidecars do not materialize RST and therefore do not accept this field. Publication
projection preserves existing record/section values and gives newly created
renderable artifacts the explicit hidden default.

## Record routes and section composition

Record folders are deterministic:

```text
<kind-directory>/<YYYYMMDDTHHMMSSZ>-<16-hex-digest>/
```

The timestamp is immutable `created_at`; the digest is derived from stable
record kind + ID. A title edit therefore does not move the public route.

`learn.record.v2` has `add_toctree`, default `false`.

### A line below the title

A record can have one line of its own below the title of its page, above the first part:

```json
{
  "record": {
    "title": "Bayesian Regression",
    "lead": "Read this first if you need to know how sure a prediction is."
  }
}
```

`lead` is `""` from the start, and then the page begins with its first part. A new record has the empty field, so it is
in sight. It is one line of at most 500 characters, with the marks for code, bold and italic, for
every kind of record. It is no copy of `summary`: that one is the text of the lists, and stands in the overview until
somebody has written it. Use `lead` for what neither of them says. The form and the AI never write it.

### The page of a record

Every part of a record has a heading and a card, also a part that nobody has written yet. This holds for
topics, open problems, sources and media (`section-start.html`, `section-end.html`):

1. **Its state** ("Published", "AI draft not generated", "Not available") and *Hide content*. While a draft
   of the reader stands in the place of the text, the state says so, and *Edit section*, *Publish draft…* and
   *Delete AI draft…* stand beside it.
2. **The text**, or one sentence that says what is missing. A sentence never asks for something that a reader
   cannot give, such as related topics.
3. **Evidence**, closed: the sources, numbered, each with the place in it (`add_sources()`). They are in the
   document once, so a PDF and a printed page have them, too.
4. **Who wrote it and what it rests on**: "Written by AI (model) · date" or "Contributed by …"
   (`byline()` in `_generation.py`), and whether somebody has checked the sources. A text of a model without a
   source says that it needs a check.
5. **Was This Helpful?** and, when there was another text before, *Versions*: the published one and the newest
   others to read, five in all (`_versions.py`). *All … versions* leads to pages of their own, fifty on each. They
   are no documents, so an old text is in no search, and a page is as long with a thousand versions as with six.
6. **What can be done**, in sight: *Generate Now*, *Options*, *Review sources* or *Add evidence*, and for a medium
   its studio and the list of all media of its kind. *Generate Now* makes this part with one press and nothing else;
   the line below it says what the AI gets, counted in the request itself. *Options* opens the settings, where the reader can let the AI read the
   other sections as well. Without a service they open by themselves, because the request can be copied there.

**The first part carries what belongs to the whole page** (`_head()` and `_page_facts()` in `_pages.py`): the reading
mark and the bookmark beside its buttons, and below them the contents, the authors, the references and the search for
citations. It is so for every kind of record, whatever an author left out. The first part of a topic is its
*Overview*: its id in the JSON stays `summary`, and the links to the former parts *Topic* and *Summary* lead to it.
A draft that the former page overview left in a browser is moved into the first part, once.

A source page also has a link to its source below the title.

**One order for all topics**, whatever the order in their `index.json` (`page_order()` in `_registry.py`):
overview, the texts written for this topic, the media with their menu, topic prompts with their texts,
 skills with theirs, open problems, questions to go on with, posts. The texts of prompts and
skills have the order of the prompts and skills, so the switches and the texts below them agree. A new prompt
or skill is on every topic page at once: a record does not have to list it. Other records keep the order of
their kind, with their own texts at the end.

A prompt or skill that is off by default is hidden from the start (class `learn-off`), and a reader switches it
on for all topic pages. Every part keeps its label, and a link to a hidden or switched-off part shows it. The
closed list *Content* in the first card is read from the finished page (`_contents()`), so it cannot disagree
with it. A PDF and plain text have only what somebody has written, without switches (`_for_paper()`).

### What a text can hold

The `body` of a section, an instruction and a description are plain text with a few marks:

| Written | Shown |
|---|---|
| a blank line | a new paragraph |
| `- item`, `* item`, `1. item` | a list; it keeps its first number |
| `- [ ] item`, `- [x] item` | an empty or a ticked box |
| a line of cells between bars, a line of dashes (`--:` for numbers), the rows | a table |
| `## Words` | a small heading inside the text |
| `**bold**`, `*slanted*`, `` `code` `` | bold, slanted, code |
| lines between two lines of three backticks | code, line by line |

HTML, links and pictures are shown letter by letter; a link belongs to a source. An incomplete mark is text, so nothing
is lost. `_text.py` is the rule and `_static/text.js` the same rule for drafts and answers in the browser.

### Default: include composition

The record `index.rst` is the navigable page. It owns public headings/labels and
includes child bodies:

```rst
.. _learn-topic-example-summary:

Overview
--------

.. include:: summary.rst
   :start-after: .. ai-learn-fragment-start
```

Child RST is a directly renderable but non-navigation fragment document:

```rst
:orphan:
:no-search:

.. Generated by _sphinx_ai_learn from canonical JSON. DO NOT EDIT.

:html_theme.sidebar_secondary.remove:

.. ai-learn-fragment-start

.. ai-topic-section:: summary
   :topic-id: topic-example
```

The sentinel deliberately decouples include boundaries from Sphinx metadata.
The parent owns global labels so parsing the child independently cannot duplicate
an explicit anchor.

### Optional: toctree composition

With `"add_toctree": true`, the record `index.rst` emits `.. toctree::`
instead of includes. Children are normal navigable documents, omit `:orphan:`,
and own their headings/labels. Include and toctree modes use the same JSON and
renderer; this is only a composition/navigation policy.

## Media

A page of a topic has one menu for its media (`media-group.html`): Whiteboard, Video, Audio, Document,
always in this order (`MEDIA` in `_registry.py`). Each row says how many there are and has a switch. What is on has a
section of its own below the menu. The choice stays in the browser (`learn-media:v1:<site>`) and holds for all pages.
No JSON lists the menu: it comes with the media of a topic. A medium that a site can neither make nor show has no row and
no section.

`media/index.json` with `"view": "media-library"` is the page of all media: what there is of each, its studio, its
list, and the same switches. The four lists keep their addresses. They stand below this page in the menu at the side
unless the first page (`index.json`) lists them itself, so a site can add the page and change its menu later:

```json
{
  "contract": "learn.page.v1",
  "view": "media-library",
  "title": "Media",
  "description": "Whiteboards, videos, audio and documents about the topics of this site."
}
```

Only a topic has media on its page. A source is there to track the real work that a site relies on, so its page has the way to
that work, the texts about it and the topics that use it. A form can still take a source as its beginning.

## Topic Prompts and Skills

Reusable definitions are distinct from per-Topic generated results.

```text
learn-ai/topic-prompts/eli14/index.json
    reusable prompt definition

learn-ai/topics/<topic-route>/topic-prompts/eli14.json
    result of that prompt for one Topic

learn-ai/skills/skill-check-reference/index.json
    reusable Skill definition

learn-ai/topics/<topic-route>/skills/skill-check-reference.json
    result of that Skill for one Topic
```

Each Topic also has `topic-prompts/index.json` and `skills/index.json` group
artifacts. In default include mode they are orphan/no-search child sources just
like other Topic sections.

Prompt and Skill definitions share the same bounded interaction shape:
`id`, `title`, `author`, `description`, `instruction`, `empty_message`,
`default_enabled`, and explicit `order`. Skills additionally carry `domains`
and `related`. Their IDs are required to be disjoint from each other and from
fixed structural Topic section IDs.

Python owns renderer/generation policy only. Prompt/Skill wording, ordering,
enablement, and reusable instructions are JSON content rather than a duplicate
Python registry.

Reusable Skill definitions are projected into the normalized in-memory catalog
as `kind="skill"` so existing graph relations/navigation can address them, but
there are no timestamped `learn.record.v2` Skill records in the repository.

## Publication

Browser/private generation remains private until review. Publication is
revision-bound and JSON-only:

```text
private draft
   ↓
reviewed transaction against exact tree revision
   ↓
canonical JSON diff only
   ↓
GitHub pull request / review / merge
   ↓
ReadTheDocs Sphinx build
   ↓
JSON → RST → HTML
```

`_publication.py` uses the same canonical projection helpers as the materializer,
so publication cannot invent a second folder convention. `create-topic-prompt`
and `create-skill` are fan-out operations: a new reusable definition, every
Topic's updated `index.json`, and every Topic's empty result JSON are proposed
atomically.

The CLI accepts record, Topic Prompt, and Skill drafts. `--created-at` is needed
only for record drafts:

```bash
PYTHONPATH=docs/source python -m _sphinx_ext._sphinx_ai_learn._publication_cli \
  docs/source/learn-ai /path/to/private-draft.json /tmp/learn-review
```

For records add `--created-at 2026-09-24T00:00:00Z`. For reusable interactions,
`--author`, `--order`, and `--default-enabled` are optional review-owned fields.
The review bundle contains canonical `.json` changes plus a hashed manifest;
it never contains generated RST as publication authority. Browser publication
handoffs may add an optional public contributor display name; blank credit becomes
`Anonymous`, is bounded plain text, and is never sent to the generation model.
Published state and evidence-review state are rendered separately. Record-level
`authors` describe overall stewardship; accepted section generations carry their own
`contributors`, provenance, creation time, and reviewed feedback events. Legacy
`learn.section.v1` content is promoted lazily to the versioned generation ledger only
when a reviewed update/feedback requires it. A draft that a model wrote (`provenance.authorship` is
`ai-generated` or `ai-assisted`) keeps its `provenance` when it is published, as a new record, a new version, a
prompt or a skill, so the page says "Written by AI" with the model and names the contributor as the one who
proposed it. Only the facts of `_schema.PROVENANCE` become public. Beside it stands the `recipe`, which the
page shows under "How this was made": the records that the model was given (`from`), `audiences`, `purposes`,
`skills`, `roles`, `depth`, and the `instruction` only when its author published it (see "The recipe of a text" in
`PUBLICATION_LIFECYCLE.md`). An answer to "Was This Helpful?" is `+1` or `-1` from a thumb,
or `-5` to `+5` with an optional text and an optional public name from the form. Its sign is the vote; a zero
is none, and so a text that a reader adds to an answer counts as no second vote. What a
page shows is counted from merged answers only. An answer has one random ID until its arrival is
confirmed, also when the reader changes it, and the repository holds one file for an ID: a reply that was
lost never counts a reader twice. The ID holds no time, account, device or address, and no two answers
share one. The proxy and the workflow both check its form. The number of answers for a text is bounded,
and limits against abuse are kept at the proxy, not in the answer.

See `PUBLICATION_LIFECYCLE.md` for the full lifecycle and security boundary.

## Materializer guarantees

`_materialize.py` is the sole JSON layout/RST compiler authority. It rejects:
unsafe paths, symlink canonical paths, duplicate JSON keys, non-finite values,
oversized files/trees, unknown contracts, orphan sections, duplicate IDs/orders,
Prompt/Skill/structural-ID collisions, invalid citation targets, cross-record
ownership, and handwritten RST collisions.

Model/user body text remains data consumed by trusted directives; it is not
interpreted as arbitrary model-authored RST structure. Writes use temporary
files plus `os.replace`. Unchanged outputs are not touched, preserving mtimes
and preventing source-watch rebuild loops.

Repository JSON uses deterministic pretty serialization; semantic revisions use
canonical compact serialization, so formatting-only edits do not alter the tree
revision.

Graph-integrity failures are reported as repository repair instructions, not generic
validation failures. Materialization aggregates every dangling `related` target and
invalid citation it can find before raising, and each message includes the owning
canonical JSON path, subject/section identity, and bad target. The compiler never
silently drops a broken relation or substitutes a placeholder subject.

## Shared index UI contract

Index presentation is derived from shared extension templates/CSS; generated RST
only selects directives and structural classes.

- Topic Prompt and Skill libraries intentionally share the same card, switch,
  action, edge, hover, focus, and responsive grid contract. Prompt/Skill semantics
  remain separate, but presentation must not fork. The nested Prompt/Skill detail
  shell owns the same `--learn-line`, `--learn-soft`, and `--learn-accent` tokens
  as the index libraries so identical `learn-switch` markup renders identically.
  Switch checkboxes own their accessible name through `aria-label`; do not add
  theme-owned `sr-only`/visually-hidden text inside the switch because hidden-helper
  availability is theme-dependent and any unhidden text changes the flex geometry.
  The visual switch footprint is fixed at 76px so title length never moves cards,
  topic rows, or detail headings.
- `topic.js` stores a reader's choice with `keep()`, which is true only when the value is there afterwards, and writes
  what became of it with `below()` into a line under the control (`.learn-said`). Use both for every new control that
  stores something: a browser can refuse to store, or be full. The switch takes the name it shows from `data-title`.
- What is stored can change in another tab. `keep()` and the browser tell everybody who said `follow()`, so a control has one function
  that shows what is stored, and never sets itself after a press. The marks of a reader (bookmark, answer, reading status) are read,
  kept and followed through `marksOf(site)`; other scripts get it as `window.AI_LEARN_MARKS.open(site)`.
- A mark is one word under `learn-user:v1:<site>:bookmark:<id>` or `...:reading:<id>`, and never more, so an older page at the same address
  still finds it. When it was set and what its record was called then stands beside it, as `{"at", "title"}` under `...:about-bookmark:<id>`
  or `...:about-reading:<id>`. Give `keep()` the `note()` for it; it goes when the mark goes. The library goes through what is stored, so a
  record that the site no longer has is still named. A note is text from the browser: show it as text.
- Every creation index uses `learn-index-actions` plus a page-specific hook such
  as `learn-topic-index-actions` or `learn-video-index-actions`. The shared class
  controls spacing only; the link deliberately keeps the native theme/Sphinx link
  treatment instead of introducing modality-specific filled buttons.
- UI motion added to cards must respect `prefers-reduced-motion`.

### Lists of records

`_explorer.py`, `explorer.html` and `explorer.js` make the list of every kind. One table, `KINDS` in
`_explorer.py`, says for each kind what one and many are called, whether it is a table or cards, and which details
a row shows. A detail that no record has stands nowhere: not in a row, not among the orders.

- **In the page:** twelve records, the newest first. `page-2.html` and so on hold the older ones, with links between
  them, so a list can be read without scripts and by a search engine. Up to six records never get a page of their own.
- **In `_static/learn-catalog.js`:** every record of the site as lists show it, written at the end of a build. A page
  loads it once, when a reader touches a control, wants more rows or opens an address that asks for something. Search,
  filters, orders and more rows come from it, so they know all records however many there are, and also on pages that
  were opened from a disk. A record takes about 500 bytes, 100 as sent.
- **More rows** come as in every gallery: "How a long list goes on" in the README of `_sphinx_collection`. The setting
  is `ai_learn_show_more`: one way for all lists, or one for each kind, for example `{"video": "press", "*": "scroll"}`.
  The kinds are those of `KINDS`, and `prompt`, `skill` and `library` (bookmarks and collections).
- **A row** is written by `explorer-row.html` or `explorer-card.html`. The same template, empty, is what the browser
  fills for the other records; `test_the_browser_makes_the_rows_of_the_build` compares the two for every kind.
- **A title, a summary, an author or a publisher** may be in another language than the site. A template that prints one gives it
  an element of its own with `dir="auto"`, or `<bdi>` inside a line, so that its letters say where it starts; a test reads every
  template for it. Where Sphinx writes a heading or a script writes a text, one rule of `topic.css` (`unicode-bidi:plaintext`)
  names the element.
- **The box** above the list is *Explore a topic* with the name of the list. What is found stands in the list: first
  the records that have what was typed, also a part of a word, in any order and place (title, summary, category,
  publisher, format, status, address of the source), then those whose texts are about it. Capital letters and accents
  make no difference. A question is put in the order of the best match, until the reader chooses another order.
- **Below the list** stand the lists of other kinds that have something, with their numbers, and what can be done next:
  *Research*, start the topic or the open problem, add the source, make the missing video from its topic. If only a
  filter hides a match, the list says so.
- **Without the texts** (no connection) the list searches titles and summaries, says that, and claims no gap.
- **The address** says what is shown and can be shared: `?find=`, `category`, `timeframe`, `sort`, `dir`. Not `q`:
  the search of Sphinx takes that name on every page. The older `q` is still read.
- **A video** shows its film: on YouTube only where the site has `ai_learn_media = True`, as a file always.
  A whiteboard shows its first picture.

There is one box and one list for all kinds; do not add a second controller or a list for one kind.

### Shared generation context chooser

Step 1 context selection is one shared component: `learn/generation-context.html`
plus `generation-context.js`. Every creation studio uses the same four visible
context types: **Topic**, **Source**, **URL**, and **Prompt**. Tabs switch the
inspector; the tab itself is not a selected context. The summary and tab badges
remain the authoritative visible audit of what is active.

The component has two explicit policies because visual parity must not disguise
different provider contracts:

- `composable` — Topic, Source, Open Problem, Skill, and Topic Prompt creation may
  combine zero or more Learn Topics, zero or more canonical Sources, an optional
  URL, and Prompt/notes. Topic/Source rows are checkboxes. Multi-selection is
  available but not globally required. Source creation is the exception: the
  user must supply a real source URL plus Source notes/excerpt; custom validation
  owns that requirement so a required field on a hidden tab never traps browser
  focus.
- `exclusive` — Video, Audio, Document, and Whiteboard generation keep exactly
  one active context type because their current provider requests encode one
  `mode`. Topic/Source rows are radio buttons. Activating another context type
  changes which branch is sent; selecting a Source clears a selected Topic and
  vice versa. Do not introduce context arrays into those provider requests until
  the provider contract explicitly supports them.

Primary grounding deliberately stays narrow: Learn Topics and canonical Sources
are selectable catalog context. Open Problems, Skills, Topic Prompts, Videos,
Audio, Documents, and Whiteboards are outputs/workflows/related artifacts, not
additional first-class context tabs. This prevents a visually convenient chooser
from creating unclear provenance semantics.

`window.AI_LEARN_CONTEXT_API` is the sole browser state API for this component.
Studio controllers consume `snapshot()`, `restore()`, `activeType()`,
`selectedIds()`/`singleId()`, `url()`, and `prompt()` rather than owning duplicate
context DOM logic. The component is responsive, uses proper tab/tabpanel ARIA
relationships, and reports selection counts/active context in a live status.

These are source/template contracts. Do not patch generated HTML to alter them.

## Development checks

Core tests do not require Sphinx:

```bash
PYTHONPATH=docs/source pytest -q \
  docs/source/_sphinx_ext/_sphinx_ai_learn/tests \
  --ignore=docs/source/_sphinx_ext/_sphinx_ai_learn/tests/_integration
```

A clean-room check should copy only `learn-ai/**/*.json`, call `materialize()`,
compare every generated RST byte with the checkout, then call `materialize()` a
second time and require zero changes.

The integration suite requires Sphinx plus the documentation theme/extensions
from the docs environment. It verifies real source discovery, warnings, routes,
and HTML rendering.

## Multi-select AI lens visibility

Audience, Purpose, Supporting skills, and Role lenses are one shared UI contract.
The canonical template is `learn/ai-lens-profile.html`; record creation and
in-place section generation must include that component rather
than maintaining separate checkbox grids.

Each group exposes a compact live selection summary (`N selected` plus up to two
visible labels and `+N more`). Audience and Purpose are marked required and show
an attention state when empty. A profile-level summary reports the total number
of selections across active lens groups. The visible preview stays compact on
small screens while the live region's accessible label contains the complete
selected-label list.

`lens-selection.js` counts the choices when the page is ready and again after each
change, also in a profile that comes later. `restoreLensProfile()` tells it when a
script has changed the choices.

All creation studios share the same numbered steps:

1. **Choose context**
2. **Shape the draft** for Topic/Source/Open Problem/Skill/Topic Prompt creation,
   or **Shape the explanation** for Video/Audio/Document/Whiteboard generation
3. **Choose AI lenses**
4. **Output settings** for a Document, a Whiteboard and a Video

The media studios write the lens profile into the text of the request. Do not add
`lenses` keys to provider requests merely for symmetry. Nothing that the reader
wrote is cut without a word: a text above the limit of the service is not sent, and
the page says how many characters are too many.

The shaping preset buttons remain additive guidance rather than selections. They
must not be counted as lens selections.

## Where media files are kept

A record names a file, and the site says where files are. So a site can move them without a change to a
record.

| In a record | Means |
|---|---|
| `"media": {"src": "/_static/talk.mp3"}` | a file of the site itself; good for a few small ones |
| `"media": {"path": "audio/ab/ab12….mp3", "bytes": 73421}` | a file in a store, named after its content |
| `"media": {"youtube_id": "…"}` | a film on YouTube; it may have a `path` as well |

A whiteboard has `image` for a file of the site, or `path` and `bytes`, always with `alt`, and more pictures in
`images`. `duration_seconds` and `made_with` (the AI model) are shown when they are known.

```python
ai_learn_media_store = {
    "site": "https://github.com/lab/course",  # the others are named after it
    "image": ["github", "github"],  # lab/course-image, lab/course-image-backup
    "audio": ["huggingface", "github"],  # lab/course-audio, lab/course-audio-backup
    "video": ["youtube", "huggingface"],  # YouTube shows it, lab/course-video keeps it
}
```

The first place is the main one, the others are copies. A page names all of them, and the browser goes on to the
next one when a place does not answer. A kind that the setting does not name has the default of `_stores.py`; a
site without the setting is built as before. Other ways to write a place:

| Place | Means |
|---|---|
| `huggingface:people` | the same name, but of another owner |
| `github:lab/sounds@files` | this repository, this branch |
| `https://media.example.org/{path}` | any other server or cloud |
| `/_static/media`, `../media` | a folder, seen from the root of the site; for a disk, or a site without a network |

The build stops when a record names a file in a store and the setting names none for its kind, and warns when a
file that belongs into `_static` is missing or has another size. It asks no server. Nothing is fetched from a store
before the reader presses play; pictures are fetched with the page.

Bring a file in, ask every place for every file, fill a copy:

```bash
python -m scikitplot._externals._sphinx_ext._sphinx_ai_learn._media_cli add talk.mp3 \
    --root docs/learn-ai --to ../course-audio --title "Ridge in five minutes" \
    --about topic-ridge --from source-hoerl@"p. 55" --made-with hexgrad/Kokoro-82M
python -m scikitplot._externals._sphinx_ext._sphinx_ai_learn._media_cli check \
    https://course.readthedocs.io/en/latest/_static/learn-media.json
python -m scikitplot._externals._sphinx_ext._sphinx_ai_learn._media_cli copy \
    https://course.readthedocs.io/en/latest/_static/learn-media.json --to ../course-audio-backup --kind audio
```

`add` writes the record, the file and its receipt into folders; `git push` is yours. `check` and `copy` need no
checkout and no key. The rules behind all this, the limits of each platform and what the receipt holds are in
`maintenances/_externals/_sphinx_ext/_notes/STORAGE.md`.

## Unified generation studio architecture

Creation and nested AI generation now share one interaction vocabulary without
pretending that every provider has the same execution contract.

`STUDIO_DEFINITIONS` in `_pages.py` is the renderer-owned registry for all nine
creation studios, in this visible order: Topics, Sources, Open Problems,
Whiteboards, Videos, Audio, Documents, Skills, Topic Prompts. The registry owns
both the shared studio navigation model and generation-route lookup. Do not add a
second route/label list to templates or JavaScript.

All nine `new.html` studios include `generation-studio-header.html`, which owns
the AI Learn Studio hero and the shared `generation-studio-nav.html`. The nav is
a grid rather than a hard-coded row count: five columns on wide studio shells,
three at the medium container breakpoint, two on phone-width containers, and one
only on very narrow containers. Labels may wrap inside their cell; horizontal
scrolling is not the navigation contract.

Generation authority is one shared Assistant contract. `generation-authority.html`
and the global authority manager in `generation-ui.js` own model configuration,
quick model switching, effort/readout state, and synchronization. A studio reads
the chosen model with `assistantModelSnapshot()`. One model API subscription updates every
visible authority picker, including hidden nested generation panels; do not create
one subscription per section.

The desk of a section (`section-desk.html`: the request, the form to edit a draft, the
way to a pull request) is in a page once, as a `<template>`. `section-generation.js`
gives a section a copy when somebody opens it, with names that are unique in the page.
Do not put a form into `section-end.html`: a topic has more than 20 sections.

In-place section generation uses the shared
Generation authority, lens helpers, and **text-generation workflow kernel**.
`text-generation-ui.js::createWorkflow()` owns the mechanics that must not drift:
profile validation, canonical request normalization, request-copy behavior,
abort/cancel handling, bounded runtime execution, serialized run/publication busy
states, request-time provenance snapshots, reviewed publication transport, receipt
links, and finally-state cleanup. Text-generation token budgets are strict integers
from 256 through 32000; malformed or oversized values fail before network I/O.
Runtime fetches omit credentials, disable cache, and reject redirects. The canonical
request returned for **Copy request** is the same object sent by `runRequest()`, and
generation adapters receive the exact request-start profile/context snapshot rather
than rereading live controls after validation. `section-generation.js` remains the
domain adapter: it owns its context/message, token budget, draft contract and publication
target. The shared workflow asks before
it sends the same request again (`drafts`, `again`) and marks a sent draft
(`draftId`).
What becomes public, the name and **Open pull request** by
`publication-box.html` with `publication-box.js`, for new records as well. A draft leaves the browser only
as `AI_LEARN_PUBLICATION_BOX.bind(root, {...}).ready()` returns it, as a pull request or as a file, or `why` it cannot:
the wish for the model stays unless its author ticked it. Build the request to a model with `contextOf(parts)`, which says
which records fit into it and in which state, and note them as `context_ids` and `context_marks`. The visible private-generation lifecycle is rendered by
`generation-private-flow.html` with the shared vocabulary **Choose context →
Generate draft → Review → Handoff**.
`setFlowStage()` is the single lifecycle state helper. Workflow/skill/agent
metadata remains separate request metadata; it must not masquerade as a second
model-authority picker.

**Private drafts.** `draft-store.js` keeps every result of the nine studios and of a
section as an entry of its own (`learn.local-draft.v1`) in the
browser's IndexedDB: a text, or a file with the settings that made it. Nothing
replaces or drops an entry; only the reader deletes one.

| Situation | What the reader gets |
|---|---|
| the same settings again | "You already made this on ...", before anything is sent, with **Open it** and **Make another version** |
| the site was rebuilt | the draft is still there and says that it was made for an earlier build |
| two tabs | both add their drafts and show each other's |
| a section has drafts | **Text shown** offers each draft and the published text; a draft of a section for an earlier build is offered, but not put over the published text |
| an edit, while another tab changes or deletes the draft | the edit becomes a draft of its own |
| audio or a video takes minutes | the job is an entry from its start; after a reload, or in another tab, the page goes on asking for it |
| the answer to a request gets lost | the next press asks for the same job, not for a second one |
| the page is left while a document or a picture is being made | the browser asks first: no later page could go on with it |
| the browser stores nothing | the result stays on the page, and the page says that it must be downloaded |
| 200 drafts in one place, or a file above 72 MiB | the new result stays on the page only, and the page says why |

`base_revision` is a field of the entry and not a part of its key. The key of a
running job is in its entry until the job ends. It is sent only to the address that
gave it, and never to one without HTTPS other than this computer.

Action wording follows one operation vocabulary:

- a section, the overview of a page too: **Generate Now** makes this section with one press, **Regenerate Now** below a draft;
  **Options** opens its settings, and the line below says what the AI gets;
- creation studios: **Generate Now**, **Save form**, **Copy request**.

The four media studios are one template (`media-generation.html`) and one script
(`media-generation.js`). What differs between them is an entry of `KINDS` in that
script: what the request holds, whether the result comes at once or from a job, and
the words for a sample of a test service. A new medium is a new entry there, a line
in `STUDIO_DEFINITIONS` and its words in the template. Keep the request of each
service in its entry; the form, the list, the drafts and the jobs are shared.

`generation-ui.js` owns the requests of all studios. They are bounded in bytes and
time, omit browser credentials and referrers, disable caching, reject redirects,
require HTTPS except for this computer, and accept a file only with the type that
was asked for. `bindPrivateLibrary()` shows the entries of a studio; it stores
nothing itself. Page disposal is BFCache-aware: `pagehide.persisted` freezes keep
listeners and object URLs alive, while a true disposal releases subscriptions,
timers, and generated URLs.
