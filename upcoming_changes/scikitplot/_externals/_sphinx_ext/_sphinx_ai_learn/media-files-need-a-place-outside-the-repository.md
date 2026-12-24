---
title: "_sphinx_ai_learn: what a reader makes in a media studio cannot be stored"
status: planned
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "request of the maintainer (#1382, 2026-12-23)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "feature"
towncrier_fragment: ""
---

# _sphinx_ai_learn: what a reader makes in a media studio cannot be stored

## Summary

A site can keep its recordings, films, pictures and documents in stores: `ai_learn_media_store`, one
repository for each kind, with copies (`STORAGE.md`). The author of a site brings a file in with a command.
A reader who made a good recording in a studio can still only download it, and nothing copies the files by
itself.

## Current evidence

- The media studios keep their files in the reader's browser, up to 72 MB each (`draft-store.js`), and say
  that they stay there.
- `_media_cli.py add` works on folders. The maintainer pushes them.
- `_media_cli.py copy` fills a copy when somebody runs it.

## Expected behavior

1. **Send for review** in a media studio stores the file and proposes the record. Without a store at the
   proxy the studio says what to do by hand: download the file, `_media_cli add`. That way works everywhere,
   needs no secret and works offline.
2. The receipt of such a file is **signed by the proxy**: this proxy made this file, with this model, from this
   record and these sources. A reader cannot claim it for another file, and the store takes nothing else, so it
   is no free hosting for strangers.
3. A private draft stays in the browser. Only what the reader sends is stored.
4. A film goes to YouTube as well when the site has a channel: unlisted, marked as made with AI, with a link to
   its topic. The maintainer makes it public, or leaves it: a page can show both.
5. Copies are complete the next morning without anybody's help, and a file that no record names goes away after
   thirty days.

## What the stores ask for

The limits of each platform, with dates and sources, are in `STORAGE.md`. For YouTube, read on 2026-12-23:

- A project may upload 100 videos a day
  ([`videos.insert`](https://developers.google.com/youtube/v3/docs/videos/insert)). Since 2 November 2026 a
  project without an audit may upload public and unlisted videos; before, they were locked as private, and many
  pages still say so ([history](https://developers.google.com/youtube/v3/revision_history),
  [guide](https://developers.google.com/youtube/v3/guides/uploading_a_video)).
- The owner of the channel must agree once in a browser. The key that comes from it ends after seven days while
  the consent screen is in "Testing" ([OAuth](https://developers.google.com/identity/protocols/oauth2#expiration)).
- AI-made content has a mark of its own, `status.containsSyntheticMedia`.

## Proposed direction

One pull request each, in this order. Each is of use alone.

1. **A job for copies**, after the pattern of the feedback backup (`tools/maint_tools/feedback_backup.py`: names that follow
   from the site, one workflow, any pair of platforms, off until switched on; it refuses large files, so the copying
   itself is `_media_cli copy`): a workflow of the template and of `learn` that runs `check` and `copy` every night for each
   copy that the site names, and pushes. It needs one key that can write to the copies only.
2. **The proxy stores**: one small interface, `put(path, file)` and `has(path)`. The feedback service writes to
   GitHub, GitLab, Bitbucket (each also on an own server) and to a folder already, through one engine
   (`_sphinx_feedback/_service/_forge.py`, `_git.py`). It takes one JSON file; let it take a set of files, and
   media need no second engine. New are only Hugging Face and S3. The profile of a site names its stores with
   the words of `_stores.py`.
3. **Send for review** (1, 2, 3) on top of it.
4. **YouTube** (4).
5. **Files without a record** (5): `_media_cli check` lists them, the job removes them.

## What only the maintainer can do

- Create a repository when a kind is first used, and give the proxy a key that can write to these
  repositories only, not to the one of the pages.
- For step 4: a Google Cloud project with the YouTube Data API, an OAuth client, one consent with the
  account of the channel, and its key as a secret of the Space. Never in a chat or a file.

## Affected paths and ownership

`_static/media-generation.js`, `_media_cli.py`; `_hf_spaces_proxy/_space/` (`_utils/_media_store.py`, new;
`site_profiles.json`); `_sphinx_feedback/_service/_forge.py`; workflows of `learn` and the template.

## Constraints and non-goals

- No file goes through the repository of the pages, also not for a moment: a branch keeps it.
- No key in a page, a record or `conf.py`.
- The proxy names a file after its checksum and looks at its first bytes (`_media_cli.what_is`). A reader
  chooses neither the name nor the type.
- The project runs no storage of its own.

## Edge cases to cover

- a proposal is refused: its file is not used and goes away with step 5
- the same file twice; two people send the same one at the same time
- the store is full, or refuses the key: the reader keeps the draft and is told who can help
- YouTube removes a video, or its owner makes it private: `check` finds it, the page shows the file instead
- a reader who sends a hundred videos: a limit for each reader, and one for each site and day

## Verification / acceptance criteria

- Each store passes the same tests against a stand-in on the own computer.
- UI cases: send an audio and a video for review, with and without a store at the proxy.
- A copy that was emptied is complete after the job.

## Release-note promotion

A feature fragment for each step that readers or authors see.
