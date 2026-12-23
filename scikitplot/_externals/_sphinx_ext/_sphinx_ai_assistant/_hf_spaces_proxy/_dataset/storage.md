# Keep what readers give

Readers of a documentation site can give two things to its maintainers: a **rated answer** (the
question, the answer, a rating and perhaps a note) and a **conversation** for a dataset. The proxy
proposes each one as a file in a repository of the site. A person merges it or closes it.

This page sets that up. What happens to a single record, from the button to the withdrawal, is in
[contributions.md](./contributions.md) and [feedback-review.md](./feedback-review.md). Answers to
"Was this page helpful?" are kept elsewhere, by
[page feedback](https://github.com/scikit-plots/scikit-plots/blob/main/scikitplot/_externals/_sphinx_ext/_sphinx_feedback/README.md).

## Set it up

**1. Make a repository** for the site at `https://github.com/lab/course`:

| You want | Make |
|---|---|
| a dataset that others can load | the dataset `lab/course-records` on Hugging Face |
| everything on the platform of the site | the repository `lab/course-records` on GitHub, GitLab or Bitbucket |
| a copy | `lab/course-records-backup`, better on another platform |

Give it one first commit, for example a README, so that the branch `main` exists. Make it private
unless readers agreed that everybody can read what they give: the consent text of your site has to
say what is true.

**2. Make a key** that can write to this repository and to nothing else. It goes into the Space
under *Settings*, *Variables and secrets*, as a **secret**:

| Platform | Secret | The key needs |
|---|---|---|
| Hugging Face | `RECORD_HF_TOKEN` | a fine-grained [token](https://huggingface.co/docs/hub/security-tokens) with write access to the dataset |
| GitHub | `RECORD_GITHUB_TOKEN` | a [fine-grained token](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens) with *Contents* and *Pull requests*: read and write |
| GitLab | `RECORD_GITLAB_TOKEN` | the scope [`api`](https://docs.gitlab.com/security/tokens/access_token_scopes/); `write_repository` is not enough for merge requests |
| Bitbucket Cloud | `RECORD_BITBUCKET_TOKEN` | a [repository access token](https://support.atlassian.com/bitbucket-cloud/docs/repository-access-token-permissions/) that writes to the repository and to pull requests |

Several sites can use one key: give it access to the repository of each.

**3. Name the place** in the profile of the site (`_space/site_profiles.json`, or your
`SITE_PROFILES_FILE`):

```json
"site": "https://github.com/lab/course",
"records": ["huggingface", "github"]
```

The first word is the place that counts, the others are copies. The names follow from `site`. Every
other way to write a place, and what happens without these lines, is in the
[README](../README.md#where-records-are-kept).

**4. Start the Space and read the log.** There is one line for each place:

```text
Place for records: provider=huggingface key=verified copies=1
```

| `key=` | Meaning |
|---|---|
| `verified` | the key can write; Hugging Face says so without a test file |
| `unverified` | the repository answers. That the key can write shows with the first record |
| `denied` | the platform refuses the key |
| `not-found` | there is no such repository, or the key cannot see it |
| `missing-token` | the secret is not set |

With the last three the site takes no records: the panel does not offer to send any, and `GET /`,
asked from a page of the site, says `"contribute_ready": false`. After you made the repository or gave the
key access, wait five minutes and reload the page: the proxy asks again. After a new secret the Space
starts by itself. The *settings report* on the page of the Space has a line `RECORD_STORAGE` with the count.

**5. Try it.** Open a page of the site, ask something, and choose *Contribute to dataset*. Then look at
the platform: there is a pull request (GitLab: a merge request) with one file and no change to `main`.
Merge it, press *Check status* in the panel, and it says that the record was accepted. Withdraw it, and
the file is gone from `main`.

## Copies

A copy is filled from the main repository with Git, by a job that runs on GitHub:
[how a copy is filled](https://github.com/scikit-plots/scikit-plots/blob/main/maintenances/_externals/_sphinx_ext/_notes/STORAGE.md#how-a-copy-is-filled).
The proxy never writes to it and needs no key for it.

- The copy has everything that was merged, whoever merged it and wherever.
- When the platform of the copy was away, the next run adds what is missing.
- What a reader took back leaves the copy with the next run.
- Nothing is proposed twice: only the main repository has reviews.

## One clean file of all records

```bash
python -m _dataset.deduplicate huggingface:lab/course-records --output clean.jsonl
```

Run it from the folder that holds `_dataset/` and `_space/`. It reads the records, keeps those that were
accepted, leaves out what was withdrawn or rated anew, and writes one line for each that is left. The
same records give the same file.

| You want | Add |
|---|---|
| the records of several sites | more places: `huggingface:lab/course-records github:lab/handbook-records` |
| a folder on this computer, for example a clone | `--local-dir course-records` instead of a place |
| numbers only | `--stats-only` |
| the accepted ratings alone, with a checksum beside them | `--feedback-review-cloud-merged` |
| the accepted conversations alone, with a checksum beside them | `--contribution-cloud-merged` |
| also what was never reviewed, for an inspection | `--include-unreviewed` |

The key of a private repository is read from the environment, under the name in the table above; one
that can only read is enough. When two places hold different records of one name, the tool stops: nobody
guesses which one is right.

The two merged files are a view. The single files stay the source: they carry the withdrawals, and the
tool does not read a merged file as a record, wherever it lies.

## Good to know

- **Nothing is ever fully gone from Git.** *Withdraw* removes the file from the branch that counts and
  leaves a note without content, so that it stays out of every later dataset. The history of the
  platform, clones and forks keep it. The panel says so before a reader sends anything.
- **A record keeps its place.** When you give a site another place, new records go there. What a reader
  takes back is removed where it was put, as long as the key still works there.
- **One write at a time** goes to a repository, tried twice. After three failures in a row the place gets
  a rest of a minute, and readers are asked to try again.
- **A protected branch** refuses the note of a withdrawal and, with `CONTRIBUTION_REVIEW_MODE=ledger`,
  every record. Let the key pass, or name another branch: `"huggingface:lab/course-records@records"`.
- **A server of one's own** can be a place when it is a GitLab:
  `"gitlab:https://git.example.org/lab/answers"`, with an `https` address.
