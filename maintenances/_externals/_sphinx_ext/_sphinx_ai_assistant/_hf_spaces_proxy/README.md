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

## Tests

The gates' tests are in `../_maintenance/tests/` (CI's maintenance-test job
installs `../_maintenance/tests/requirements.txt` first):

```sh
python -m pytest -c /dev/null --rootdir . maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_maintenance/tests
```

Space owners start from the proxy's own `README.md` in the library: deploy,
Variables and Secrets, and troubleshooting.
