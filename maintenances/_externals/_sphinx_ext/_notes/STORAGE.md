# Where the docs stack keeps things

One rule for everything that people and models make on a site: pictures, recordings, films, documents,
ratings, conversations. It says where a thing goes, what its place is called, how a copy is made, and how
anybody can prove later what a file is. When code and this page disagree, change one of them in the same
pull request.

Order of priority: **nothing private becomes public, nothing that somebody made is lost, a copy can prove
what it is, then room, then price.**

## Rules

| # | Rule | Why, and where it comes from |
|---|---|---|
| 1 | The repository of a site holds texts and records. What grows for ever has a repository of its own for each kind. | Git keeps every file that was ever deleted. GitHub refuses a file over 100 MB and recommends less than 1 GB for a repository ([large files](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)). |
| 2 | The name follows from the site: `<owner>/<site>-<kind>`. A copy ends in `-backup`, the next one on the same platform in `-backup-2`. | Request of the maintainer, 2026-12-23. Anybody finds it, and a key can be limited to it. |
| 3 | A list names the places. The first is the main place, the others are copies. | A second repository on the same platform helps against a mistake. Only another platform helps against an outage, a closed account or new terms. The usual advice is three copies, two kinds of storage, one elsewhere ([CISA](https://www.cisa.gov/back-government-data)). |
| 4 | A thing is stored when the main place has it. Copies are filled by a job that compares, not by the request that wrote. | What a request could not copy stays missing. The assistant's proxy tried for 42 seconds, in memory, and what a person merged later never reached the copy at all (until 2026-12-23). And a copy that takes proposals asks for a second review of everything. |
| 5 | A file is named after its content: `<kind>/<first two digits>/<sha256>.<ending>`. | It has the same name in every place, so storing it twice changes nothing and a copy can be compared. What a page names is never replaced; a new version is a new file. |
| 6 | A receipt stands beside every file: what it is, when it came, which model made it, from which sources and for which record. It is written once. | This is the log. It must be of use without the site. What nobody said stays empty; nothing is guessed. |
| 7 | A record never says where its file is. One setting of the site does. | Moving to another place is one line, and no record changes. |
| 8 | A player is not a store. A film on YouTube is a file in a second place as well. | YouTube can remove a film, and its API has no call that gives it back ([methods](https://developers.google.com/youtube/v3/docs/videos)). |
| 9 | What is private never goes into a Git repository, not for a moment. | Git does not forget: a removed text stays in clones, forks and pull requests ([GitHub](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository)). |
| 10 | Nothing leaves the browser, and nothing is fetched from another server, before a press that says so. | `UI_DESIGN.md`, rule 8. |
| 11 | Keys are at the proxy, one for each platform, limited to these repositories. | A page, a record and `conf.py` are public. |
| 12 | Each writer has a limit: for a file, for a reader and for a day. | A store that anybody can fill is free hosting for everybody. |
| 13 | What somebody took back stays away. A copy is filled from the main place, and it loses what was taken back there. | Otherwise the copy of rule 4 brings it back the next night. |

## Names and defaults

`_sphinx_feedback/_stores.py` is the rule as code: pure functions, no network. AI Learn and the
proxy carry equal copies. For a site at `https://github.com/lab/course`:

| Kind | Place, when the site names none | Name |
|---|---|---|
| document, image | the platform of the site | `lab/course-document`, `lab/course-image` |
| audio | the platform of the site; Hugging Face for a site on Bitbucket or Codeberg | `lab/course-audio` |
| video | YouTube shows it, Hugging Face keeps the file | `lab/course-video` |
| feedback: answers to "Was this page helpful?" | the platform of the site; Hugging Face and Codeberg can be a copy only | `lab/course-feedback` |
| records: rated answers and conversations of the assistant | the platform of the site; Codeberg can be a copy only | `lab/course-records` |

No copy is made until a site names one. One more word is enough: `["github", "huggingface"]`. A
repository is created when a record first needs it, not before.

When to choose something else:

- 1 GB is about 17 hours of sound at 128 kbit/s. For more, `huggingface`.
- Films: never Git alone. Some tens of them fill a repository.
- A site without a network, on a disk or on an own server: a folder (`/_static/media`, `../media`) or an
  address with `{path}`.

The words are the same everywhere: `github`, `huggingface:people`, `gitlab:lab/answers@main`,
`gitlab:https://git.example.org/lab/answers`, `site@main:docs/_feedback`, a folder, an address. Where they
are written: `ai_learn_media_store` in `conf.py`; `FEEDBACK_SITE` and `FEEDBACK_STORAGE`, or `site` and `storage`
of a route, at the service; `site` and `records` in the profile of a site at the proxy.

## How a copy is filled

From one Git platform to another, the main repository does it. It needs one key, which can write to the copy
and nowhere else. Put this file into the main repository, for example `lab/course-feedback`:

```yaml
# .github/workflows/copy.yml
name: Copy
on:
  push: {branches: [main]}
  schedule: [{cron: "41 3 * * *"}]  # makes good what failed
  workflow_dispatch:
    inputs:
      replace:
        description: The history was rewritten on purpose, so replace the one of the copy
        type: boolean
permissions: {contents: read}
concurrency: copy
jobs:
  copy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
        with: {fetch-depth: 0, persist-credentials: false}
      - name: Push what is new
        env:
          # On another platform: the variable COPY_TO, such as https://gitlab.com/lab/course-feedback-backup.git
          COPY_TO: ${{ vars.COPY_TO || format('https://github.com/{0}-backup.git', github.repository) }}
          COPY_KEY: ${{ secrets.COPY_KEY }}
          COPY_FORCE: ${{ inputs.replace && '--force' || '' }}
        run: |
          export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=http.extraheader
          export GIT_CONFIG_VALUE_0="Authorization: Basic $(printf 'x-token-auth:%s' "$COPY_KEY" | base64 -w0)"
          git push $COPY_FORCE "$COPY_TO" HEAD:refs/heads/main
```

**A dataset on Hugging Face** has nothing that runs such a job. Put the file into another repository on GitHub, for
example that of the site. Leave out `push:`, set the variable `COPY_TO`, and in place of the first step write:

```yaml
      - name: Get the dataset
        env: {COPY_FROM: "https://huggingface.co/datasets/lab/course-records", GIT_LFS_SKIP_SMUDGE: "1"}
        run: git clone --single-branch --branch main "$COPY_FROM" .
```

- A copy has everything a minute after each merge, that of a dataset after the next night. The nightly run
  repairs what failed, and the platform writes to you when it cannot.
- Without `replace` it only adds. When the main repository was emptied or rewritten by mistake, the copy keeps
  what was there and the job fails. When something was taken back (rule 13), rewrite the main repository and run
  the job with `replace`.
- Tried on 2026-12-23 against a Git server with a key: a first run, a second one without news, a rewritten
  history without and with `replace`, a wrong key; and from another repository: new records, one taken back,
  a rewritten history.
- GitLab has this built in ([push mirroring](https://docs.gitlab.com/user/project/repository/mirror/push/), also for
  free accounts). Select *Keep divergent refs*: without it a rewritten history replaces the one of the copy.
- The name `x-token-auth` is what Bitbucket
  [asks for](https://support.atlassian.com/bitbucket-cloud/docs/using-access-tokens/); GitHub and GitLab take any name
  with a token.

Large files for Hugging Face, a folder or a server go with `_media_cli copy` (below).

## What the platforms give

Read and tried on 2026-12-23. *Tried*: a page of another site in Chrome played a public sample file and
jumped to a place in it. Try again before you rely on a line that matters to you.

| Platform | Room for a free account | One file | A sound, a film | A script may read it | How often |
|---|---|---|---|---|---|
| GitHub | under 1 GB for a repository recommended | 100 MB | both play; a film comes as `application/octet-stream` | yes | limited, no number given ([2025-05-08](https://github.blog/changelog/2025-05-08-updated-rate-limits-for-unauthenticated-requests/)) |
| GitLab.com | [10 GiB](https://docs.gitlab.com/user/storage_usage_quotas) for a project | [100 MiB](https://docs.gitlab.com/user/free_push_limit/) | both play | no | [300 a minute](https://docs.gitlab.com/user/gitlab_com/rate_limits/) for a file, 800 for a project |
| Codeberg | [750 MiB](https://docs.codeberg.org/getting-started/faq/) for an account, 1.5 GiB more for LFS | – | a sound plays | no | – |
| Bitbucket Cloud | [1 GB](https://support.atlassian.com/bitbucket-cloud/docs/reduce-repository-size/) for a workspace | – | not tried; it says of itself that it is [no file sharing service](https://confluence.atlassian.com/bbkb/what-are-the-repository-and-file-size-limits-1167700604.html) | – | – |
| Hugging Face, dataset | public ones: [best effort](https://huggingface.co/docs/hub/storage-limits) | – | both play, with their right type | yes | [3,000 files](https://huggingface.co/docs/hub/rate-limits) in 5 minutes for an address |
| YouTube | 100 uploads a day for a project | – | its own player; [no sound files](https://support.google.com/youtube/troubleshooter/2888402) | – | – |

`jsdelivr.net` serves files of GitHub with the right type and seven days of cache, and played both:
`https://cdn.jsdelivr.net/gh/lab/course-audio@main/{path}`. It is one more party that can fail.

## The log

Three things answer "what is this, and is it still there?". None of them needs a server of ours.

1. **The receipt** `<sha256>.json` beside the file (`learn.file-receipt.v1`): path, size, title, time, model,
   sources with address and place, records, revision of the catalog, credit, license. `_media_cli add`
   writes it. It is what the person at the keyboard says. When the proxy stores a file that it made
   itself, it can sign the receipt; that is planned in the media note.
2. **The list** `_static/learn-media.json` (`learn.media-files.v1`), written by every build: each file of
   the site, its size, its places, the records that use it.
3. **The check.** `_media_cli check <list>` asks every place for every file, and YouTube for every film. With
   `--deep` it reads them and compares checksums. `_media_cli copy <list> --to <folder>` fills a copy from the
   first place that has the right file. Both work from the published site, without a checkout or a key, and
   read a film piece by piece.

## Who follows the rules today

| What | Today | Missing | Note |
|---|---|---|---|
| Media of AI Learn | rules 1 to 8 and 10 | the studio and the proxy cannot store; no job makes copies by itself | `_sphinx_ai_learn/media-files-need-a-place-outside-the-repository.md` |
| Page feedback | rules 1 to 5, 7, 11 and 12; an answer is one file with a random name, reviewed | the form does not say that an answer becomes public (rule 10); no command prepares a new store | `_sphinx_feedback/feedback-stored-per-site-and-channel.md` |
| Rated answers and conversations given to the assistant's maintainers | a place for each site, by name; copies by the job | our two sites still share the old dataset until their own exist; receipts live in the memory of the server | `_sphinx_ai_assistant/records-of-all-sites-are-kept-together.md` |
| Shared links | in the memory of the server | a restart ends every link | `_sphinx_ai_assistant/a-shared-link-ends-with-the-server.md` |
| Chats | in the tab | closing the tab ends the chat; there is no list of earlier ones | `_sphinx_ai_assistant/a-chat-ends-with-its-tab.md` |

A chat and a shared link are private or can be taken back, so rule 9 keeps them out of Git. Their place is
the device of the reader, and a store that can forget.
