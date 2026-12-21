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

## Deploy to the Space

One click: **Actions > "CD 🤗 HF Space proxy" > Run workflow**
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

## Tests

The gates' tests are in `../_maintenance/tests/` (CI's maintenance-test job
installs `../_maintenance/tests/requirements.txt` first):

```sh
python -m pytest -c /dev/null --rootdir . maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_maintenance/tests
```

Space owners start from the proxy's own `README.md` in the library: deploy,
Variables and Secrets, and troubleshooting.
