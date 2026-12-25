# HF Spaces proxy: release tooling

This folder mirrors `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/`
and holds what a maintainer runs to verify and publish a Space release. The
installed library and the Space image carry none of it: the runtime folder
holds only the deploy unit (`Dockerfile`, `app.py`, `_space/`, `_dataset/`,
`requirements*`, `README.md`).

```text
gate.py                                 starts one gate: python -I gate.py security.<gate> [ARGS]
requirements.txt                        what the gates need (the Space's pins, cryptography)
security/                               the release gates, their policies and the Python SBOM
security/README.md                      gate-to-guide table, how to run them, history
security/*.md                           one guide per release gate, plus the release checklist
ci/                                     the live Redis 7/8 chaos runner, image and CI references
ci/README.md                            how to run the chaos suite
docker-compose.hardened.reference.yml   operator reference: read-only, rootless deployment
```

## Run a gate

From a source checkout (the only place the tooling exists):

```sh
python -m pip install -r maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/requirements.txt
python -I maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/gate.py --list
python -I maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/gate.py security.verify_supply_chain
```

`gate.py` joins the runtime proxy folder and this folder into one package,
`_hf_spaces_proxy`, so a gate imports the Space code it checks (`_space`) as
the same files the Space runs. A module name present in both folders is
refused. Gates find the runtime through `security/_runtime.py`, never by
walking up from their own path.

## The docs stack: update, deploy, track

Four places run the Sphinx extensions and this proxy together, and they move to a new
scikit-plots commit together:

| Target | What it runs | Updated by (one click) | Records its scikit-plots commit in |
|---|---|---|---|
| [scikit-plots](https://github.com/scikit-plots/scikit-plots) | the source | a merged pull request | `main` |
| [learn](https://github.com/scikit-plots/learn) | a copy of `scikitplot/_externals/_sphinx_ext` | **vendor-update** (opens a PR) | `docs/source/scikitplot/_externals/_sphinx_ext/vendor.lock.json` |
| [sphinx-ai-learn-template](https://github.com/scikit-plots/sphinx-ai-learn-template) | a subset of it, under `vendor/` | **Vendor upstream** (opens a PR; also weekly) | `sphinx-ext.lock.json` |
| [HF Space scikit-plots/ai](https://huggingface.co/spaces/scikit-plots/ai) | this proxy | **CD 🤗 HF Space proxy** | its newest `Deploy scikit-plots@...` commit |
| [main documentation](https://scikit-plots.github.io/dev/) | the extensions, in its built pages | the CircleCI pipeline, started by hand on `main` with `run_docs_build` = `true` | the newest commit message of [scikit-plots.github.io](https://github.com/scikit-plots/scikit-plots.github.io/commits/main/dev) |

**CD 📚 Docs stack** (`.github/workflows/ci_docs_stack.yml`) drives learn, the template and the
Space from this repository, and reports the main documentation, too. Run it from `main`:

| action | what it does |
|---|---|
| `status` (default; also daily) | a table of each target against this commit: `identical`, `up to date` (older, but nothing it copies changed since), `behind by N` (stale), `unknown` |
| `propose` | starts learn's **vendor-update** and the template's **Vendor upstream** at this commit, only for the one that is behind; each opens its own PR. Automatic on pushes that change the extensions when the repository variable `DOCS_STACK_AUTO_PROPOSE` is `true` |
| `deploy` | deploys this commit to the Space, only when learn and the template are current, but also when nothing in the Space changed; afterwards checks that all three are |

**Update the Space** is a checkbox, on by default. With it, one click on `status` (or `propose`)
also deploys, when learn and the template are current and the Space is behind. A deploy restarts
the Space, and what it keeps in memory is gone; untick the box to only look. Two things are
decided here:

- Only a click deploys. The daily run and the runs after a merge have no box and never do.
- A guess never deploys. A Space that cannot be read, or that runs a newer commit than the run
  (an old run started again), stays as it is; the table says so, and `deploy` replaces it.

An update day:

1. Merge the change in scikit-plots.
2. **Docs stack** → `propose`, then review and merge the two PRs it links. Read the Docs rebuilds
   learn and the template.
3. **Docs stack** → **Run workflow**, as it is: it updates the Space. Approve the `hf-space`
   environment when asked.
4. Start the CircleCI pipeline on `main` with `run_docs_build` = `true`: the main documentation
   is not rebuilt by itself.
5. The run's summary ends with every target current. In the Space's startup log,
   `[SITE_PROFILES_LOADED]` shows the fingerprint from the deploy summary.

The same table, from any checkout (no credential; `GITHUB_TOKEN` raises the API rate limit):

```sh
python tools/maint_tools/docs_stack_status.py            # against main
python tools/maint_tools/docs_stack_status.py --commit <sha> --json
```

When something is stale, the table ends with **Next**: what to run or merge, in order, with links.

Setup, once:

- **propose** (optional: both updates can also be started by hand): a GitHub App owned by scikit-plots, installed on learn and
  sphinx-ai-learn-template only, with "Actions: read and write" and nothing else. Put its client
  ID in the `docs-stack` environment variable `DOCS_STACK_APP_CLIENT_ID` and its private key in the
  secret `DOCS_STACK_APP_PRIVATE_KEY`. In learn and the template, enable Settings > Actions >
  General > "Allow GitHub Actions to create and approve pull requests".
- **deploy**: the `hf-space` environment, below.

### Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `propose is not set up` | The `docs-stack` environment lacks the App's client ID or key | Open the run summary: it links learn's **vendor-update** and the template's **Vendor upstream**, with the `ref` to give them. Or finish the setup above |
| `propose`: `Resource not accessible by integration` or HTTP 403/404 on `dispatches` | The App is not installed on that repository, or lacks "Actions: write" | Install it on learn and the template with that permission |
| `propose`: "the run did not appear within a minute" | GitHub is slow to list runs, or the downstream workflow is disabled | Open that repository's Actions tab; enable the workflow |
| Downstream run fails: "GitHub Actions is not permitted to create or approve pull requests" | The repository setting is off | Enable it (see Setup) |
| The resync PR shows no checks | A PR opened with `GITHUB_TOKEN` does not start other workflows (a GitHub rule) | The workflow already ran the lock check itself; to run the repository's checks, close and reopen the PR |
| Downstream run ends "nothing to propose" | The extensions did not change since the commit it already runs | Nothing to do; `status` reports it as current |
| `deploy` stops at the status job: `not aligned with <sha>: learn (behind by N)` | A resync PR is not merged yet, or was never proposed | Run `propose`, merge both PRs, run `deploy` again |
| `deploy` succeeds, but the Space still shows an older commit and date | Every file on the Space is the same already, and Hugging Face makes no empty commit. The summary says "Already up to date, nothing was uploaded" | Nothing to do. A change of the assistant in the browser is not on the Space: readers see it when learn and the main documentation are rebuilt |
| `status` did not update the Space | The box was not ticked, a site is behind, the Space is current already, or its state is not known | The run's table says which |
| `deploy` waits with "Waiting for review" | The `hf-space` environment has required reviewers | Approve it in the run |
| `build` is skipped | The workflow was run from a branch other than `main` | Run it from `main` |
| `HF_SPACE_TOKEN is not set in the hf-space environment` | The secret is missing or is a repository secret | Add it as an *environment* secret of `hf-space` |
| The same message only when **CD 📚 Docs stack** deploys, while **CD 🤗 HF Space proxy** run by hand works | The deploy workflow, when called, sees only secrets it declares under `on.workflow_call.secrets` and that the caller passes by name (fixed in scikit-plots#1273; a regression test checks both files) | Keep `HF_SPACE_TOKEN` declared in `ci_hf_space_deploy.yml` and passed in `ci_docs_stack.yml`; the `hf-space` environment still supplies the value |
| `Space stage BUILD_ERROR` or `RUNTIME_ERROR` | The image failed to build or the server failed to start | Read the Space's build and container logs. A `[SITE_PROFILES_INVALID]` or `[ROUTE_CLASSES_INVALID]` line names the problem; `python -m _space._utils._site_profiles validate <file>` reproduces it |
| `the Space did not start the new build within 20 minutes` | Hugging Face is queuing builds | Watch the Space; when it runs, re-run the `verify` job |
| `status`: space `unknown`, "deployed by hand?" | The Space's newest deploy was not made by the workflow | Deploy once through the workflow |
| learn's `vendor-check` fails on the tree hash | A vendored file was edited in learn | Run **vendor-update** again; fix upstream, never in the copy |
| The template's `make check` fails on the vendor lock | A file under `vendor/` was edited | Run **Vendor upstream** again |
| The Space's status page says "Owner control is not configured" | The Space has no `PROXY_ADMIN_TOKEN` secret | Add one (32+ characters, 12+ distinct); see the proxy README |

## Deploy to the Space

Normally through **CD 📚 Docs stack** (above), which first checks learn and the
template. Directly, without that check: **Actions > "CD 🤗 HF Space proxy" > Run workflow**
(`.github/workflows/ci_hf_space_deploy.yml`).

- Run it from `main` (the default "Use workflow from"); it deploys that commit and does
  nothing on any other branch. To roll back, re-run the `deploy` job of an earlier run (its
  verified unit is kept for 7 days), or revert on `main` and run again.
- `deploy`: off by default (a dry run: verify and build only). On, it also uploads.

The first job runs on the Space's Python (3.11) with `requirements.lock` installed
`--require-hashes`, validates `_space/site_profiles.json` (its fingerprint goes in the run
summary), imports the server so every startup check runs, runs
`security.verify_supply_chain`, and packs the committed deploy unit reproducibly. The second
job runs no repository code: it checks the unit's digest, uploads it with `huggingface_hub`,
and waits until the Space runs the new build and `/health` answers. After a deploy, the
Space's startup log should show `[SITE_PROFILES_LOADED]` with the same fingerprint.

Setup, once:

1. On Hugging Face, create a fine-grained token with write access to the Space
   `scikit-plots/ai` only.
2. On GitHub, go to Settings > Environments and create `hf-space`. Add the token as the
   environment secret `HF_SPACE_TOKEN`, add required reviewers, and limit deployment
   branches to `main`.

The upload adds and replaces files; a file that exists only on the Space stays until it is
removed there.

## Owner control

`../_maintenance/tools/space_owner.py` sets up and checks a Space's owner token
(`PROXY_ADMIN_TOKEN`) for people new to Space settings:

```sh
python maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_maintenance/tools/space_owner.py new
python maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_maintenance/tools/space_owner.py check [--space owner/name | --url http://127.0.0.1:7860] [--json]
```

`new` prints a token that passes the proxy's own rule, once, with where to paste it. `check`
takes the token from `PROXY_ADMIN_TOKEN` only (never an argument), sends it only to that Space
over HTTPS (or to a loopback address), never prints it, and stops at the first step to fix:
the Space is awake, owner control is configured (401 without a token), the local token has the
right shape, and the Space accepts it. The step-by-step guide for Space owners is in the proxy
README, under "Owner control in five steps".

## Tests

The gates' tests are in `../_maintenance/tests/` (CI's maintenance-test job
installs `../_maintenance/tests/requirements.txt` first):

```sh
python -m pytest -c /dev/null --rootdir . maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_maintenance/tests
```

Space owners start from the proxy's own `README.md` in the library: deploy,
Variables and Secrets, and troubleshooting.
