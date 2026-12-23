---
title: "_sphinx_ai_learn: a site on GitLab, Bitbucket or Hugging Face cannot take contributions"
status: planned
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "request of the maintainer (#1382, 2026-12-23)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "feature"
towncrier_fragment: ""
---

# _sphinx_ai_learn: a site on GitLab, Bitbucket or Hugging Face cannot take contributions

## Summary

The template builds everywhere. But *Open pull request* works only when the site's repository is on
GitHub. A lab with its own GitLab, a class on Bitbucket and a site on Hugging Face get a catalog that
nobody can add to from the page.

## Why it matters

The template is meant for anybody and any subject. Where the repository is, is often not theirs to
choose: a university or a company has its own server.

## Current evidence

`main` at `485c5b64`, and the template at the same day:

| Part | Works with |
|---|---|
| building, checking, updating the vendored code | any platform: `nox`, `tools/*.py` and Git |
| where the page says the source is | any `https` address (`site.toml`, `repository_url`), shown with the GitHub mark (`docs/conf.py`) |
| continuous checks and the vendor update | GitHub: `.github/workflows/` |
| a contribution from the page | GitHub: the proxy starts `ai-learn-publish.yml` with `workflow_dispatch` |

At the proxy, `_learn_publication.py` knows the modes `disabled`, `stub` and `github`, one name of the
form `owner/name` (a GitLab group in a group does not fit), and links only to
`https://github.com/`.

The page feedback is further: `_sphinx_feedback/_service` opens a reviewed change on GitHub, GitLab and
Bitbucket, each also on an own server, and writes to a local Git folder without a network.

## Expected behavior

1. The profile of a site says its platform, server and project. Everything else follows from it: how
   a contribution is sent, what the button and the messages say ("merge request" on GitLab), and
   which links are shown.
2. The rules stay the same everywhere: a contribution is a proposal, a person accepts it, the same
   contribution twice is one proposal, and only JSON of the catalog changes.
3. The key at the proxy can do as little as today: start the check, not write to the repository.
4. Without a network: the proposal is a commit on a branch of a local repository, or a file to
   import (`drafts-duplicate-subjects-and-publish-to-one-repo.md`, step 4c).

## Proposed direction

The plan and its checks are plain Python already (`tools/learn_content.py apply`), so a platform only
has to run them:

| Platform | Started by | Runs | Proposal |
|---|---|---|---|
| GitHub | `workflow_dispatch`, as today | `ai-learn-publish.yml` | draft pull request |
| GitLab, also an own server | a pipeline trigger with a variable | a job in `.gitlab-ci.yml` | draft merge request |
| Bitbucket | a custom pipeline with a variable | `bitbucket-pipelines.yml` | pull request |
| Hugging Face, a plain Git server, a folder | nothing runs there | the proxy itself makes the plan | pull request of the Hub, or a branch |

One pull request each:

1. The profile names the platform; the words and links follow (1). GitHub behaves as before.
2. GitLab: the trigger at the proxy and the job in the template.
3. Bitbucket, the same way.
4. The proxy makes the plan where nothing else can. It then needs a key that can write, so this is only
   for a proxy that belongs to the site, and it says so.
5. The template: `copier` asks for the platform and writes the files for it; the mark beside the source
   link fits.

## Affected paths and ownership

- `_sphinx_ai_assistant/_hf_spaces_proxy/_space/`: `_learn_publication.py`, `_server.py`,
  `_site_profiles.py`, `site_profiles.json`
- `_sphinx_ai_learn/_static/studio-status.js`, `text-generation-ui.js`: the words
- `sphinx-ai-learn-template`: `copier.yml`, `site.toml`, the files for each platform, the guide

## Constraints and non-goals

- One proxy can serve sites on different platforms.
- No platform is asked for more rights than it needs. A key never reaches a page.
- Moving `scikit-plots` itself is not part of this.

## Edge cases to cover

- a group in a group (`lab/teaching/site`), an own server with a path, a private certificate
- a server that only the campus can reach: the public proxy cannot; the own one can
- a platform that starts the job and never answers
- a variable of a pipeline has a size limit; a long document does not fit
- two proposals for the same section at the same time

## Verification / acceptance criteria

- The same contribution gives the same JSON on every platform.
- Each platform passes the same tests against a stand-in on the own computer.
- UI cases: publish on a site of each platform; the words fit.
- A clone of the template on GitLab takes a contribution without a change to its code.

## Release-note promotion

A feature fragment for each platform.
