---
title: "_sphinx_ai_learn: a draft of an existing subject becomes a duplicate record, every site publishes to one repository, and the studios do not say what they will do"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "a Topic draft published from sphinx-ai-learn-template.readthedocs.io failed in scikit-plots/learn (run 50826228262, 2026-12-21)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_learn: a draft of an existing subject becomes a duplicate record, every site publishes to one repository, and the studios do not say what they will do

## Summary

The AI Learn studios let anyone draft content with a model and hand it to a
repository for review. Three faults stop this from working as a growing,
multi-contributor site:

1. A draft for a subject that already exists becomes a second record
   (`topic-bayesian-regression-2`) instead of a new version of the first.
2. Any merged publication makes every other open draft fail ("catalog
   changed"), even when the two touch different records.
3. Every site publishes to one repository (`scikit-plots/learn`), and no
   page says which repository, model or runtime it uses, or what happened
   after "Open pull request".

## Why it matters

- The catalog fills with near-duplicate records, and contributions to one
  subject are split across them instead of competing as versions of it.
- With more than one contributor, almost every publication fails and must
  be regenerated: the more the site grows, the less it can grow.
- A draft made on the template site was dispatched to learn; the template
  has no way to publish to its own repository.
- A newcomer cannot tell what is private, what will be public, where it
  goes, or why it failed.

## Current evidence

- learn run 50826228262 (from the template site): `publication request.base_revision:
  catalog changed; regenerate/review the draft`. The draft named
  `tree-ba19d24b39455099` (the template's catalog), not learn's. The guard
  worked; the target was wrong.
- `_hf_spaces_proxy/_space/_utils/_shared_logic.py`: one
  `learn-ai-publication` target (`github-learn-ai` → `scikit-plots/learn`);
  the loader requires exactly one. sphinx-ai-learn-template has no
  publication workflow (`ci.yml`, `vendor-upstream.yml` only).
- `_publication_request_cli.py` `_request_operation`: a record draft always
  becomes `create-record`; `artifact_id: "auto"` takes the title slug and
  adds `-2`, `-3`... when the ID exists (`_publication.py`
  `suggested_artifact_id`). The drafted "Bayesian Regression" Topic used
  the existing `topic-bayesian-regression` as context and would publish as
  `topic-bayesian-regression-2`.
- `_publication_request_cli.py:222`: every non-feedback request whose
  `base_revision` differs from the current catalog fails. Feedback already
  has a narrower rule: it proceeds while the exact generation exists.
- `PUBLICATION_LIFECYCLE.md`: sections already carry an append-only
  generations ledger with a reviewed active generation, per-generation
  contributors and feedback. Only `upsert-section` uses it.
- `_templates/learn/generation-studio-header.html`: the four media studios
  render a live runtime line and an Endpoint/Generation/Publishing check;
  the five text studios render a fixed strip that checks nothing. The
  proxy's `GET /v1/learn` already returns `repository`; no page shows it.
  After dispatch the page says "queued" and never reports the outcome.

## Root cause / current understanding

Verified. Record identity is derived per draft instead of per subject, so
the generations ledger is bypassed for whole-record drafts. Staleness is
checked on the whole catalog instead of on what each operation touches.
The publication target is a per-deployment setting instead of a per-site
one, and the studios render status only where media generation needed it.

## Expected behavior

Design rules (the guideline every increment follows):

1. **One subject, many generations.** A subject's identity is its kind and
   canonical title slug. A record draft whose identity matches an existing
   record publishes as a new generation of that record's matching sections
   (`upsert-section`, appended to the ledger); its new sections are added.
   The active generation changes only by review. A draft becomes a
   separate record only when the request says so (`as_new_record`), and
   then the ID suffix rule applies.
2. **Conflict-aware publication.** A publication is replanned against the
   current catalog when each operation still applies: a new record whose
   ID is free, a generation for a section that exists, a source attachment
   to a record that exists, a prompt or skill whose ID is free (its
   fan-out is computed against the current Topics). It fails only on a real
   conflict: an ID taken by another kind, a target section or record that
   no longer exists.
3. **Revision-aware provenance.** The draft keeps the catalog revision it
   was generated against. When context records changed since, the review
   pull request lists them ("generated against an older version of …"):
   the reviewer decides, nothing is rebased silently.
4. **Idempotent at every level.** An identical request replays (request
   ID = SHA-256 of the canonical request, as today). Two different drafts of
   one subject, by one person or many, become two generations of one
   record, each with its own contributors and feedback. The browser draft
   library groups drafts by their settings (kind, subject, lenses, depth,
   model, context, base revision) and says "N drafts with these settings",
   so regenerating is a choice, never an accident.
5. **One target per site.** The publication repository, branch, workflow
   and draft-PR flag come from the calling site's profile
   (`proxy.site-profiles.v1` → storage target). `scikit-plots-learn`
   publishes to `scikit-plots/learn`; `scikit-plots` (the API
   documentation) has no AI Learn and publishes nothing;
   `sphinx-ai-learn-template` publishes to its own repository as draft pull
   requests that are never merged automatically; a clone points its own
   proxy profile at its own repository.
6. **Status is separate from content.** Every studio (all nine) shows the
   same live readiness: endpoint, model and runtime, and generation. The
   five text studios (Topic, Source, Open Problem, Skill, Topic Prompt) also
   show the publication target (repository and whether its pull requests are
   drafts); the four media studios have no route into the catalog, and say
   so instead of showing a target. "Not configured", "unavailable" and "ready" are distinct
   states, never implied by silence. After dispatch the page follows the
   run and reports "pull request opened", "replayed", "nothing to change"
   or the failure, with its reason.
7. **Progressive disclosure.** One status line for everyone; a collapsed
   "How this works" per studio for newcomers: the steps, what is private
   and what becomes public, which model and why, what happens to a draft of
   an existing subject, and the common failures. One shared template serves
   all nine studios.
8. **Local and offline parity.** Every step works without the public
   Space, through the same code and contracts, and the page names the mode
   it is in:
   - *offline* (`runtime = "none"`, or no endpoint reachable): the studios
     still build context and the request; "Copy request" and "Save as
     file" work; nothing pretends to generate;
   - *local* (`runtime = "endpoint"` pointed at a loopback proxy, such as
     `dev_proxy.py`, a local model server, or `stub` models): the same
     generation contract, marked "local";
   - *offline publication*: the downloaded handoff
     (`learn.publication-request.v1`) is applied in a checkout with the
     same planner the workflow runs (the template's
     `tools/learn_content.py apply [--dry-run] handoff.json`; learn's
     `python -m ..._sphinx_ai_learn._publication_request_cli`), giving
     the same files, the same subject identity, the same conflict rules
     and the same drift list as the online pull request.
   A test runs one handoff through both paths and requires identical
   output.

## Affected paths and ownership

- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/`: `_publication.py`,
  `_publication_request_cli.py`, `_templates/learn/`, `_static/`,
  `PUBLICATION_LIFECYCLE.md`, tests.
- `_sphinx_ai_assistant/_hf_spaces_proxy/_space/`: storage targets, site
  profiles (`learn_publication` per site), `GET /v1/learn` for the calling
  site, the dispatch.
- scikit-plots/learn: `ai-learn-publish.yml` (drift report in the PR body).
- scikit-plots/sphinx-ai-learn-template: a publication workflow (draft PRs).

## Constraints and non-goals

- No backward compatibility (maintainer decision 2026-12-21).
- Generated text stays private until a person sends it; merging stays a
  human review in the target repository.
- No ranking or voting decides the active generation.
- Contributor names stay self-declared public credit, not identity.

## Edge cases to cover

- Titles that differ only in case, punctuation or spacing (one subject).
- A draft of an existing subject with more, fewer or renamed sections.
- Two pull requests adding generations to the same section. They conflict in Git
  today, because both write to the end of one list; the second must be planned again.
- A new record whose ID was taken meanwhile by the same kind (becomes a
  generation) or another kind (conflict).
- A context record deleted since generation (a new record fails; a text is published,
  and its recipe names the record) or changed (drift report).
- An identical request sent twice, and a lost response retried.
- A text that was cut in the middle of an emoji. The planner ends with a traceback
  today, not with a sentence.
- A prompt or skill created while Topics were added (fan-out recomputed).
- A site with publication off, a target whose token is missing, a dispatch
  that fails: each reported on the page with its reason.
- No network at all, a local proxy on a loopback port, stub models: each
  named on the page; a handoff applied offline equals the online plan.

## Proposed direction

Increments, one root cause each:

1. **Done in #1266 (commit d35947ec).** `_sphinx_ai_learn` publication
   logic: subject identity (source URL, else full title in any script) and
   generations for record drafts (`as_new_record` to opt out), conflict-aware
   base check (fails only on a missing subject or context record or a taken
   ID), a `review` object in the plan and the review bundle, one planner for
   the online and offline paths; `PUBLICATION_LIFECYCLE.md`. The drift
   *list* moved to increment 3: a tree revision is a hash, so the planner
   can say that the catalog moved but not what changed; the workflow has the
   git history to list it.
2. Proxy: per-site publication targets from the site profiles (the
   site-profiles increment 5), a `draft_pull_requests` target flag, a
   template target, and `GET /v1/learn` answering for the calling site.
   Design: the request `Origin` selects the site profile, its
   `learn_publication` names a code-owned target, and the profile's
   optional `repository`/`branch` override it; one policy per site is built
   and validated at startup. Origin is routing, not authentication: a forged
   Origin can only pick among configured targets, each of which opens a
   reviewed pull request. A request with no matching site, or from a site
   whose publication is off, is refused and dispatches nothing. The four
   global destination variables (`AI_LEARN_GITHUB_REPOSITORY`,
   `AI_LEARN_GITHUB_DEFAULT_BRANCH`, `AI_LEARN_GITHUB_WORKFLOW`,
   `AI_LEARN_CANONICAL_PREFIX`) are removed and stop startup when set. The
   template profile stays off until its workflow exists (increment 3).
3. Repositories: learn's workflow prints the drift list (records changed
   between the draft's base and the current catalog, from git history) in
   the PR body; the template gains a publication workflow opening draft PRs.
   Template part: sphinx-ai-learn-template#24 (draft pull requests; the job
   that runs Python is read-only, the job that pushes runs no repository
   code) and, after it, the template's site profile switched to
   `github-template-ai` here (#1269). Drift list: `_publication_drift_cli`
   (this pull request); the two workflows call it after the next resync.
   Both workflows call it since learn#66 and sphinx-ai-learn-template#26.
4. Studios, one pull request each:
   a. live status: the offline / local / online mode on all nine pages, live
      model, generation and publication target on the five text studios
      (they showed a static strip), and no "Publishing: Separate step"
      claim on media pages that have no such step. Publishing is disabled,
      with the reason, when the proxy says the site cannot publish;
   b. offline handoff. Done: **Save as file** in the box below every draft, also
      of a section, saves the `learn.publication-request.v1` that the online
      route sends, and `learn_content.py apply` takes it. Left of it: "Copy
      request" needs a selected model;
   c. outcome tracking after dispatch;
   d. "How this works";
   e. draft-library grouping by settings. Done: every studio, section and overview
      keeps each result with its settings, numbers the versions, and asks before the
      same settings are sent again (`_static/draft-store.js`);
   f. many versions and repeated generations.
      Done on 2026-12-25: any number of versions. A page shows the published text and the
      newest four, and a page of its own has all of them (`_versions.py`). The data of a
      page, the lists and the size of a site hold published texts only. Measured with 200
      versions of one text: the topic page has 227 KB, it had 1.7 MB; all pages of the trial
      site 7 MB, they had 34 MB. With 4,000 versions the site is built in 5.5 s.
      Tried on 2026-12-25 with `_publication_request_cli` on a copy of the template's records:
      the same words, made an hour later by somebody else, become another version and another
      pull request, because the number of a generation is made from its time too
      (`_generation.py`). A text with the same settings takes the place of the published one,
      and the reviewer is not told. A text for researchers takes the place of the one for
      students, for everybody.
      Left, as proposed to the maintainer with two drawings on 2026-12-25. No answer yet, so
      ask before building. In this order, one pull request each:
      - **One text for each kind of reader.** A reader sees the newest text that was written
        for them, else the text for everyone. A new text becomes the one for everyone when it
        is written for general readers, or when the present one is not and both are for one
        kind. A text without a recipe is for general readers. Today's rule, "the last one
        wins", was wrong in seven of ten sequences that were tried; this one in none. It
        reads the recipes, so the format does not change: `active_generation_id` stays the
        text for everyone, and lists, search and page files keep it. Above a part with several
        texts stands "Published for", with Everyone, Students, Researchers. The choice holds
        for all parts and pages and stays in the browser. A part without a text for the chosen
        kind says "Generate for students". A page without such texts stays as it is.
        Mind: in the studios *General* is ticked from the start and more can be ticked, so a
        text "for general readers and researchers" takes the place for everyone. The choice of
        the reader fills the studio.
      - **Where it goes**, a row in the box below a draft: beside the others; in the place of
        which text, and that it is a repeat when the settings are the same; or that the same
        words are published already. Nobody is asked: the readers of the text decide.
      - **The same words again**, compared without provenance, time, credit and blanks at the
        end of a line: nothing opens, and the reader gets the link of the published text. The
        two workflows `ai-learn-publish.yml` end with an error when a plan changes nothing;
        they need a good end for it first.
      - **The reviewer is told** what a text replaces, that it is a repeat, and which readers
        keep theirs. `_publication_drift_cli --markdown` writes the text of the pull request
        and does not get the plan today.
      - **The same settings again**: before anything is sent, the desk says that a published
        text with them exists. For the reader's own drafts it does so already.
      - When another review of the same subject is open, the receipt links to it.
   g. what a reviewer is told: the pull request names the records of a recipe that are
      not in the catalog. Today only the page shows an identifier in the place of a title.
   h. the way with the keyboard from a new text to the tick in the box: 36 presses of
      Tab on 2026-12-25.
5. Cutover: resync learn and the template, deploy the Space, and run the
   live matrix (each studio, each site, duplicate and concurrent
   publications).

## Verification / acceptance criteria

- The Bayesian Regression Topic draft from 2026-12-21 publishes as new
  generations of `topic-bayesian-regression`, not as a new record.
- Two publications planned from one catalog, touching different records or
  adding generations, both merge cleanly in either order.
- A draft made on the template site opens a draft pull request in
  sphinx-ai-learn-template, and the page names that repository before and
  after sending.
- Each increment's tests fail on the previous tree, a mutation of its new
  logic fails them, and the suites pass with warnings as errors.

## Documentation impact

`PUBLICATION_LIFECYCLE.md`, the `_sphinx_ai_learn` README, the proxy README
(publication targets), learn's and the template's maintainer sections.

## Release-note promotion

Required at increment 1 (publication behaviour changes).
