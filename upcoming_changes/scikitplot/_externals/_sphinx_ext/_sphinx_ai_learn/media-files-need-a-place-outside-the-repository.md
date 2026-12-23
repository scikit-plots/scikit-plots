---
title: "_sphinx_ai_learn: audio and video need a place outside the repository"
status: planned
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "request of the maintainer (#1382, 2026-12-23)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "feature"
towncrier_fragment: ""
---

# _sphinx_ai_learn: audio and video need a place outside the repository

## Summary

A published audio or document must be a file in the repository, and a published video must be on
YouTube. There is no third place: not a bucket, not a disk at home, not a folder of an offline
site. What a reader makes in a media studio has no way at all into the catalog.

The maintainer wants the same rule for all media: **the repository holds the record, the file is
where there is room for it.**

## Why it matters

- Files add up. GitHub refuses a file over 100 MB, recommends 1 GB for a repository, and a site
  on GitHub Pages may have 1 GB in all
  ([files](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github),
  [Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits)).
  Git also keeps every file that was ever deleted.
- People who use the template have their own room: a cloud, a server, a disk, an offline system.
- A reader who made a good explanation can only download it.

## Current evidence

`main` at `485c5b64`, `_schema.py`:

| Kind | Where its file may be | Check |
|---|---|---|
| audio | `/_static/….mp3`, `.wav` | `_local_media_audio` |
| document | `/_static/….md`, `.rst`, `.txt`, `.pdf` | `_local_media_document` |
| whiteboard | `/_static/….png`, `.jpg`, `.webp`, `.svg` | `_local_media_image` |
| video | YouTube, by its ID | `media.youtube_id` |

The media studios keep their files in the reader's browser, up to 72 MB each
(`draft-store.js`), and say that they stay there.

## Expected behavior

1. A record names a file by its content: `path`, `sha256`, `bytes`, `mime_type`. The path is
   `<kind>/<first two letters>/<sha256>.<ending>`. The same file has the same path everywhere, so
   storing it twice changes nothing, and it can be checked.
2. The site says **where** its files are, for each kind. One repository for each kind, named after
   the site, is the rule:

   | What | Where | Name |
   |---|---|---|
   | pages and records | a Git platform, see `publication-works-only-with-github.md` | `scikit-plots/sphinx-ai-learn-template`, folder `docs/` |
   | feedback | in the same repository or its own | `…-template-feedback`, see `feedback-stored-per-site-and-channel.md` |
   | documents | a Git platform or Hugging Face | `…-template-document` |
   | pictures | a Git platform or Hugging Face | `…-template-image` |
   | audio | a Git platform or Hugging Face | `…-template-audio` |
   | video | YouTube, Hugging Face or a Git platform | `…-template-video` |

   ```python
   ai_learn_media_store = {
       "document": "github",
       "image": "github",
       "audio": "huggingface",
       "video": "youtube",
   }
   ```

   `github`, `gitlab`, `bitbucket` and `huggingface` follow the rule for the name;
   `gitlab:<group>/<name>` names another one. An address with `{path}`
   (`https://codeberg.org/lab/site-audio/raw/branch/main/{path}`) is any other platform, a bucket or
   a web server. A folder (`../media/`) is a disk at home or a site without a network. A kind that
   is not named stays in `/_static/`, as today, and needs no repository. Moving to another store is
   one line in `conf.py`. No record changes.
3. A video may also be on YouTube. It has a button that opens it there. Nothing from YouTube is
   loaded before the reader presses play.
4. **Send for review** in a media studio stores the file and proposes the record. Without a store
   at the proxy the studio says what to do by hand: download the file, put it there, give the
   address. That way works everywhere, needs no secret and works offline.
5. A private draft stays in the browser. Only what the reader sends is stored.
6. A page loads media only from the store of its site, never from an address in a record.

## What the stores ask for

Read on 2026-12-23:

- **YouTube, videos only.** A project may upload 100 videos a day
  ([`videos.insert`](https://developers.google.com/youtube/v3/docs/videos/insert)). Since
  2 November 2026 a project without an audit may upload public and unlisted videos; before, they
  were locked as private, and many pages still say so
  ([history](https://developers.google.com/youtube/v3/revision_history),
  [guide](https://developers.google.com/youtube/v3/guides/uploading_a_video)). The owner of the
  channel must agree once in a browser. The key that comes from it ends after seven days while the
  consent screen is in "Testing"
  ([OAuth](https://developers.google.com/identity/protocols/oauth2#expiration)). AI-made content
  has a mark of its own, `status.containsSyntheticMedia`.
- **YouTube takes no sound files** ([formats](https://support.google.com/youtube/troubleshooter/2888402)).
  An audio needs another store, or a picture to become a video.
- **GitHub** serves a file of a repository as it is. Measured at `raw.githubusercontent.com`: `.mp3`
  comes as `audio/mpeg`, and a player can jump in it; `.mp4` comes as `application/octet-stream`, a
  type that a player may refuse. With 100 MB for a file and 1 GB for a repository it is a good place
  for documents and pictures, a place for some audio, and none for videos. Measure GitLab and
  Bitbucket the same way before step 1 gives them a short name.
- **Hugging Face** gives public repositories of free accounts storage on a "best effort" basis and
  asks for content of use to others ([limits](https://huggingface.co/docs/hub/storage-limits)). One
  address may ask for 3,000 files in five minutes
  ([rates](https://huggingface.co/docs/hub/rate-limits)). Safari could not play its videos until
  August 2026 ([report](https://discuss.huggingface.co/t/safari-cannot-play-xet-hosted-embedded-mp4s-cdn-returns-403-auth-failed-invalid-range-for-valid-byte-range/178503)):
  try it there before a site relies on it. The Space has a key for it already.
- **Any S3 address** (a cloud, or MinIO on a computer at home) needs a key and a bucket.

## Proposed direction

One pull request each, in this order. Each is of use alone.

1. **The record and the setting** (1, 2, 3, 6): `media.path` for audio, document, whiteboard and
   video beside today's forms; `ai_learn_media_store`; a player of the browser for videos;
   `preload="none"`. The build stops when a record needs a store and the site has none.
2. **By hand** (4): the studio checks the address (it plays, its size and checksum fit) and makes
   the record. An address of YouTube works, too.
3. **The proxy stores**: one small interface, `put(path, file)` and `has(path)`. The feedback service
   writes to GitHub, GitLab, Bitbucket (each also on an own server) and to a folder already, through
   one engine (`_sphinx_feedback/_service/_forge.py`, `_git.py`). It takes one JSON file; let it take a
   set of files, and media need no second engine. New are only Hugging Face and S3. Which store, and
   how much a day, stands in the profile of the site.
4. **The proxy uploads to YouTube**: unlisted, marked as made with AI, with a link to the topic. The
   maintainer makes it public in YouTube Studio, or leaves it unlisted: a page can show both.
5. **A command that looks after the store**: files that a record names and the store lacks, a wrong
   size, files that no record names after thirty days.

## What only the maintainer can do

- Choose the store for each kind of each site, and create a repository when a kind is first used.
- Give the proxy a key that can write to these repositories only, not to the one of the pages.
- For step 4: a Google Cloud project with the YouTube Data API, an OAuth client, one consent with
  the account of the channel, and its key as a secret of the Space. Never in a chat or a file.

## Affected paths and ownership

`_schema.py`, `_sphinx.py`, `_pages.py`, `_publication.py`, `_templates/learn/`,
`_static/media-generation.js`; `_hf_spaces_proxy/_space/` (`_utils/_media_store.py`, new;
`site_profiles.json`); `_sphinx_feedback/_service/_forge.py`.

## Constraints and non-goals

- No file goes through Git, also not for a moment: a branch keeps it.
- No key in a page, a record or `conf.py`.
- The proxy names a file after its checksum and looks at its first bytes. A reader chooses neither
  the name nor the type.
- The project runs no storage of its own.

## Edge cases to cover

- the store is away: the page says what is missing and shows the text that belongs to it
- the file was changed or replaced: its checksum no longer fits
- the site is opened from a disk (`file://`), or in a folder of a larger site
- a bucket that other pages may not read from; one that cannot jump to a place in the file
- a proposal is refused: its file is not used and goes away with step 5
- the same file twice; two people send the same one at the same time
- YouTube removes a video, or its owner makes it private
- a reader who sends a hundred videos: a limit for each reader, and one for each site and day

## Verification / acceptance criteria

- One catalog, built with an address and with a folder, plays the same files, also without a
  network.
- A site without the setting is built as before, byte for byte.
- Each store passes the same tests against a stand-in on the own computer.
- UI cases: send an audio and a video for review, with and without a store at the proxy.

## Release-note promotion

A feature fragment for each step that readers or authors see.
