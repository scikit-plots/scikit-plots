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

## What ships where

- The Space image copies `_dataset/` beside `app.py` and `_space/`; the
  release evidence binds every file in it.
- The guides here are documentation only: the tool reads none of them.
