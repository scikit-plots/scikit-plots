# Dataset tools and guides

This folder holds the HF Space's dataset tool and the three guides for the
records the proxy stores: ratings, feedback and contributions.

## Which guide to read

| You want to | Read |
|---|---|
| Review local ratings, generic page feedback or a maintainer Q&A review | [`feedback-review.md`](./feedback-review.md) |
| Run the contribution lifecycle: intake, native review, receipts, publishing | [`contributions.md`](./contributions.md) |
| Set up storage targets (Hugging Face, GitHub, GitLab, Bitbucket), mirrors, migration, or build a training set | [`storage.md`](./storage.md) |

Start with the guide for your job; each one links to the others where they
meet. Variables and Secrets for the whole Space are in the
[proxy README](../README.md).

## The dataset tool

Run it from the Space root (the folder that holds `app.py`, `_space/` and
`_dataset/`):

```bash
python -m _dataset.deduplicate --help
python -m _dataset.deduplicate --from-storage-config --stats-only
```

It reads the stored records, keeps the eligible ones, removes duplicates and
writes the result. Its options and workflows are in
[`storage.md`](./storage.md), Part IV.

The tool needs the record schema, the share-page sanitizer and the log
redactor from `_space/_utils`. If one of them is missing it stops with an
import error rather than writing unnormalized rows or logging credentials.

## Which model wrote an answer

The field `modelEvidence` says how far you can trust the name of the model in a
contribution. `client_reported` on a question and its answer: do not trust it, it is the
model that was chosen when the contribution was made, and another one may have written the
answer. `client_reported_per_record`: the model that this answer was asked from, as the
browser says it. No name: nobody knows it, or two models wrote the answer.

In a whole conversation (`client_reported_per_message`) from a site that was built before
2027 the name can be wrong too, where the reader changed the model while an answer was
written or before **Continue**. Nothing in the data shows it.

## What ships where

- The Space image copies `_dataset/` beside `app.py` and `_space/`; the
  release evidence binds every file in it.
- The guides here are documentation only: the tool reads none of them.
