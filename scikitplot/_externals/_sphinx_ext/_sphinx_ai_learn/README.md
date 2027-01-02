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
ai_learn_look_further = {
    "Wikipedia": "https://en.wikipedia.org/w/index.php?search={title}",
}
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

`_static/studio-status.js` says it in one sentence below the buttons of every form, and in three words in its line
*Model*. It asks the service, and never trusts the settings of the page alone:

| Word | Forms | Values |
|---|---|---|
| Service | all nine | Online, Local (a service on this computer), Offline (no endpoint), Unreachable |
| It makes this | Topic, Source, Open Problem, Skill, Topic Prompt, Document | Ready, Test model, Paused, Model not listed, Unavailable, Unknown |
| It makes this | Audio, Whiteboard, Video | Ready, Test only, Not available |
| Drafts go to | Topic, Source, Open Problem, Skill, Topic Prompt | the repository, Test only, Not ready, Off for this site, Site not registered, Unknown |

"Ready" means the service lists the selected model as live; it does not promise
that the next request is within its quota. "Unknown" never disables anything:
the service decides when the reader tries. A test service is named before the
reader starts and again beside each result, so a sample picture or a test tone is
never taken for the real thing.

When a request gets no answer, `runtimeFetch` in `_static/generation-ui.js` finds out why, because a browser
has one bare error for all of it. It asks the service again, without what the reader sent, and names one of
five reasons in the words of the AI Assistant: the connection broke, the reader is offline, the service does
not answer, it does not allow this site, or the page is opened from disk. The words are read again at the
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
   the line below it says before the press what the AI gets, counted in the request itself: the sections and references, the notes and the
   words of the reader, the readers and the model. With a draft these are the settings of that draft. *Options* opens the settings, where the
   reader can let the AI read the other sections as well. Without a service the line says so, and a press opens them at *Copy request*.
   The part *Open Problems* has *Create an open problem*, the related topics of a source have *Create a topic about this*, and each
   point of *Knowledge Gaps* and *Future Research Directions* has *Make it an open problem*. The form opens with the record chosen and
   the words filled in, and nothing is sent. When the entry is published, both pages show each other.

**The first part carries what belongs to the whole page** (`_head()` and `_page_facts()` in `_pages.py`): the reading
mark and the bookmark beside its buttons, and below them the contents, the authors, the references and the search for
citations. It is so for every kind of record, whatever an author left out. The first part of a topic is its
*Overview*: its id in the JSON stays `summary`, and the links to the former parts *Topic* and *Summary* lead to it.
A draft that the former page overview left in a browser is moved into the part of the overview, once (`summary`, `statement`,
`overview` or `description`). A record without this part shows it above its message line, until the reader deletes it.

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
section of its own below the menu. The choice stays in the browser (`learn-media:v1:<site>`) and holds for the pages of all topics.
No JSON lists the menu: it comes with the media of a topic. A medium that a site can neither make nor show has no row and
no section.

`media/index.json` with `"view": "media-library"` is the page of all media: what there is of each, its studio, its
list, and the same switches. The four lists keep their addresses. They stand below this page in the menu at the side
unless the first page (`index.json`) lists them itself, so a site can add the page and change its menu later. The page itself has to
stand in the first page, in `children` of its `toctree` and in one group of its `design_grid`: without it a build with `-W` stops.

```json
{
  "contract": "learn.page.v1",
  "view": "media-library",
  "title": "Media",
  "description": "Whiteboards, videos, audio and documents of this site."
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

### The form for everything that a reader creates

One form makes all nine kinds: a topic, an open problem, a source, a topic prompt, a skill, a whiteboard, a video, audio and
a document. Whoever knows one of them knows all of them.

| In the form | What it is |
|---|---|
| **Entry**, **Media** | the nine kinds, each a link to its form. On a phone they are one line |
| **Model** | which model answers, for every form in the same place near the top. It opens in its place, and says where a draft goes |
| **Title** | of an entry, optional |
| **About** | a topic, a source, a web address, or a text of the reader. An entry can be about many things, a medium about one: the one that was chosen or typed last. Words that wait stay in their field, which says so and has a button to use them. A source needs its address and its text, so both stand in the open. *Add evidence* on the page of a record brings the part that the source is for: a tick says which, and the request and the draft name it only as long as it is on |
| **What do you want?** | the words of the reader. They are enough: nothing else has to be chosen. A small button adds a ready sentence, and takes it away again |
| **For whom**, **Settings** | one line each. It says what is chosen, and opens in its place |
| **Generate …** | the only button that sends; Enter in a field does not. It stays in sight, and the sentence above it says what a press would do, before the press |
| **Copy request**, **Clear**, **Undo** | nothing is sent, and nothing is lost. From 720 px on they share one line with the main button and stay in sight with it. On a phone only the main button stays, and they come after it |
| **You wrote something here …**, **Open**, **Delete** | only when there is something. See below |

The browser keeps the form while the reader types:

- Each tab has a form of its own. It goes along from a video to a document, and is there after a reload.
- What was written at another time or in another tab is offered above the fields ("You wrote something here on December 28.
  Open") and never put in by itself: the wish for one subject is not the wish for the next one, and a request costs money.
  Twenty forms with words are kept, and five that only have a thing that was chosen, so a link never pushes out words. Before
  a new form takes the place of the oldest one, the line below the buttons says it. *Open* goes from one to the next, and *Delete* takes the one away that is offered.
- From an entry to a medium goes the last thing that was chosen, and the form says that the others stay behind. A text or an
  address that waits in a field is never written over: when both forms have one, they are two forms.
- A link to a form about a topic begins a new one, and so does *Use these settings* of an earlier result. What stood in the
  form is offered then.
- For whom, and the settings of each kind, stay as they were chosen last.
- *Clear* empties this form. **Undo** brings back what *Clear* and *Delete* took away, press after press, until the page is left.
- Two tabs with the same form, as after *Duplicate tab*, show the same. No tab takes the words of another one away.
- A field keeps only what its reader can see. Text from a web page, a PDF or an office program often brings soft hyphens, zero-width
  spaces and the like. They are taken out, and a line below the field says how many there were. What a language, an emoji or a flag
  needs stays: a joiner in Persian or Hindi, the place where a line may break in Khmer, Thai or Burmese. One thing is lost: the sign that
  chooses another form of a Chinese or Japanese letter, as in some names; the letter itself stays. Ctrl+Z brings back what stood in the
  field before. A request, an answer and a publication are read the same way.
- Words that came with a link from another site are named: *Read them before you send them.*
- A browser that keeps nothing is named below the buttons.

A section of a page has the same form in small, behind **Options**: it is about this section, so it asks for less.

The form is plain. A site can color its ground with one line in its own CSS, and the number says how strong the color is:

```css
:root { --learn-form-tint: 11%; }
```

The color is the main color of the theme, in light and dark. The fields and the button that sends keep the ground of the page, so
every word can be read as before.

**For developers.** Each part has one owner:

| File | What it does |
|---|---|
| `_form.py` | the table: the kinds, their words and settings, and the choices of the readers |
| `create-form.html`, `form-parts.html`, `generation-context.html`, `form-model.html` | draw the form of any row of the table |
| `create-form.js` (`AI_LEARN_FORM`) | `answers()` reads and writes the fields. `bind()` keeps the form, clears it, takes that back, and says what a press would do |
| `generation-context.js` (`AI_LEARN_CONTEXT_API`) | what the form is about: `snapshot()`, `restore()`, `chosen()`, `selectId()` |
| `media-generation.js`, `record-generation.js`, `section-generation.js` | make the request from the answers, and show what comes back |
| `readable.js` (`AI_LEARN_READABLE`), `_readable.py` | what a text keeps: the same rule for the fields and every request in the browser, and for a publication. A test compares both |
| `look-further.js` (`AI_LEARN_LOOK_FURTHER`), `_searches.py` | the links from a title: in the browser for a draft, in the build for a page. A test compares both |
| `entry-draft.js` (`AI_LEARN_ENTRY_DRAFT`) | what an entry is asked for, how its answer becomes a draft, and which fields its edit has |
| `draft-parts.js` (`AI_LEARN_DRAFT_PARTS`) | the other parts of a draft: the list, what goes along, and what stays in the browser |
| `section-request.js` (`AI_LEARN_SECTION_REQUEST`) | the words that ask for one part, the same below a draft and on a page |

A script of a kind never reads a field. It gets the answers, with the same names for every kind: `title`, `wish`, `standard`,
`whom`, `set` and `about`. So a new look of the form changes no request, and a test holds every request letter by letter
(`tools/maint_tools/docs_stack_ui_data/requests/learn-requests.json`).

*One more kind* needs a row in `KINDS` of `_form.py`, and somebody who sends it: a medium an entry in `KINDS` of
`media-generation.js` and its directive in `_pages.py`, an entry its words in `entry-draft.js`. The tests of
`test__form.py` hold for the new row by themselves. *Another word* is a change in the table alone. A key or a value never
changes, because published records and the drafts of readers hold them; only the words around it do.

**A new entry begins with its overview.** *Generate draft* asks for a plain text: the title in the first line, then the overview (a topic,
a source, an open problem), or one sentence and the instruction (a topic prompt, a skill). The other parts come one by one, below the draft
or later on the page. Nobody asks for a data format, so every model works, and an answer that came is always shown:

- every word of the text stays in the draft, at its place. Only a line that says the title goes;
- the title is the one that the reader typed, else `# Title` or `Title:` in the first line or behind one line of words, else a
  smaller heading or a short line at the very start, else the first sentence. The name of a part ("What it is") is no title;
- the line of the lists is made from the first paragraph, in whole sentences;
- a fence around the whole answer is taken off, also behind a greeting when it begins with the title. Every other block of code is an
  example in the text and stays, because what a model shows as wrong must not become the page. Blocks of code inside of the outer fence
  stay blocks: the empty lines around a mark say whether it opens or ends one;
- no rule can tell an entry with code inside from a wrong example, a sentence and the right example, when both have the same marks. Where
  the marks speak for two examples, the answer stays as it came: its title can be wrong then, but no sentence changes its meaning. Where
  they say nothing, a fence that begins with the title is taken off. In both cases a note asks the reader to look;
- an answer that is one JSON object and nothing else is read as before;
- what is surely no text, such as the notes that a model wrote to itself, stands below the draft as *What the model also wrote*. It is not
  sent. The line above the button says so. Words around a fence, or before the title, can be a greeting. They stay in the text, with
  a note. A block of code that is smaller than the words around it is an example, and asks nobody.
  Known limit: a long greeting before a very short answer gets no note either;
  Known limit: when a text ends a sentence, names the mark `</think>` in the same line and goes on with a title, what stands before it is taken
  for such notes. Every other `</think>` outside of code stays in the text, with a note;
- such a note stands above its text, in the overview and in each other part, also after the page was loaded again. It goes when the reader
  presses *It is right*, changes the words that it is about or makes another version, and an earlier text brings its own back. The line above the button counts
  the open notes. The draft can be sent with them, but they are not sent: they stand in `local.doubts` (`DOUBTS` in `draft-parts.js`);
- an answer that stopped at the length limit, or that is too long for a page, is kept whole. It cannot be sent before somebody has
  repaired it with *Edit*.

**Other parts** stand below the overview of a topic, a source and an open problem. They are optional, and the overview can be sent alone:

- The list has the parts that a page of this kind can have and a model may write (`_writable_parts` in `_pages.py`). For a topic these are
  the topic prompts and the skills of the site, in their order.
- One press sends one request, for one part. It has the same words as on a page. The model gets the title, the overview, and what the draft
  was made from: its records, the notes and the settings. The form above can say something else by then.
- Each part has a state of its own: not written, being written, not answered, without its end, too long, taken out, written, changed by the
  reader. One that fails changes no other one. Several can be written at the same time, also in two tabs.
- *Make another version* keeps the text before it, and every text that a person has changed. *Use the earlier text* goes through them.
  *Take out* has *Undo*, and a part that is taken out while it is being written stays out.
- An answer can hold a part together with its overview, as a section or as a list ("Knowledge gaps"). It is known by its name or by its
  title. Such a part stands above, and a new version takes its place, so that a page has each part once.
- Typed words of an open *Edit* are never dropped: it stays when another tab changes or deletes the draft, and none begins while the next
  draft is on its way. Whatever opens a draft for a reader goes through `openDraft(id, true)`, which asks for the edit first.
- After a change of the overview each older part asks whether it still fits.
- The button says what goes along. A part without its end, one that is too long and one that was taken out stay behind, and the line above it
  names them. It also says when all together are too large for one request (60,000 bytes).
- Each part goes with its own writer, time and readers (`PUBLICATION_LIFECYCLE.md`, "A draft whose parts were written one by one"). What only
  the page needs, `local`, never leaves the browser: the notes, the earlier texts, and what was taken out.

**Look further** stands below a draft and on the page of every record. The page makes its links from the title, and asks no model, because a
model invents addresses:

- *On this site* names up to five records that are about the title. One with the same title comes first and says so, so nobody starts a page
  that is there already. The three answers "here
  they are", "nothing about this yet" and "could not be read" are different sentences. It stands only below a draft.
- *Search for* leads to the search pages that the site names in `ai_learn_look_further`, in their order. The address is `https`, and
  `{title}` stands in it once, behind the name of the server. A wrong one stops the build and says what to change. At most twelve.
  The build also stops when no browser could open the server or its port, and when a name stands twice.
- Nothing is built in: a site about films needs other pages than one about papers, and a German site the German page of an encyclopedia. A
  title in any script goes along whole. Without a choice there are no such links.
- Another site hears of a title only when somebody presses its link, and then it gets the title and no page address.

*Edit* has a field for the title and one for each text. *Make another version* sends the form once more, and the first draft stays. *Copy
text* gives Markdown; the JSON of a draft is in *Save as file*.

What a request can be about stays small on purpose: topics and sources of the site, an address and a text. An address is
passed on as text, and the page never opens it. A medium takes one thing, because its service takes one.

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

## How a text or a medium is made

The model is chosen once for the whole site. `form-model.html` shows the choice of the AI Assistant, and
`generation-ui.js` keeps every place in step that shows it, with one subscription. A script reads the chosen model with
`assistantModelSnapshot()`.

The desk of a section (`section-desk.html`: its form, the form to edit a draft, the
way to a pull request) is in a page once, as a `<template>`. `section-generation.js`
gives a section a copy when somebody opens it, with names that are unique in the page.
Do not put a form into `section-end.html`: a topic has more than 20 sections.

A section is made by the shared **text-generation workflow kernel**.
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
which records fit into it and in which state, and note them as `context_ids` and `context_marks`.

**Paused.** The owner of a service can pause every model that costs money. The service says so in its public answer
(`capabilities.spend_guard.access.state` is `standby`), and the page reads it in one place, `isPaused()` in
`generation-ui.js`. A form says it before the press, a section after its first request, because reading a page asks nobody.
`heldBack()` asks once more before anything is sent, so the first press after the pause works and a press during it sends
nothing. Test models, an address of the owner's own and models that the service does not list are not held back.

**Private drafts.** `draft-store.js` keeps every result of the nine studios and of a
section as an entry of its own (`learn.local-draft.v1`) in the
browser's IndexedDB: a text, or a file with the settings that made it. Nothing
replaces or drops an entry; only the reader deletes one.

| Situation | What the reader gets |
|---|---|
| the same settings again | "You already made this with the same settings, on ...", before anything is sent. **Show it** and **Make another version** stand in the place of the main button until the line says something else, another model is chosen or that draft is gone. For 0.9 seconds *Make another version* takes no click, so a double click never pays |
| **Archive** or **Restore** in *What you made* | nothing is asked, because nothing is lost. The entry goes, and **Undo** stands in its place until another entry is archived or restored, *Show* is changed, or the page is opened again. Only **Delete…** asks |
| every entry is in the archive | the list says so, and has a button that shows the archive |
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
- the form of an entry or a medium: **Generate draft**, **Generate video** and so on, **Copy request**, **Clear**. The page of a record has
  *Create*, which goes to that form and sends nothing.

The four media are one template (`media-generation.html`) and one script
(`media-generation.js`). What differs between them is an entry of `KINDS` in that
script: what the request holds, whether the result comes at once or from a job, and
the words for a sample of a test service. Keep the request of each
service in its entry; the form, the list, the drafts and the jobs are shared.

`generation-ui.js` owns the requests of all studios. They are bounded in bytes and
time, omit browser credentials and referrers, disable caching, reject redirects,
require HTTPS except for this computer, and accept a file only with the type that
was asked for. `bindPrivateLibrary()` shows the entries of a studio; it stores
nothing itself. Page disposal is BFCache-aware: `pagehide.persisted` freezes keep
listeners and object URLs alive, while a true disposal releases subscriptions,
timers, and generated URLs.
