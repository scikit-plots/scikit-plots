# HF Spaces proxy: maintenance documents

This folder mirrors `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/`
and holds the documents a maintainer needs but the installed library and the
Space image do not.

```text
security/README.md   release gates: how to run them, gate-to-guide table, history
security/*.md        one guide per release gate, plus the release checklist
ci/README.md         the live Redis 7/8 chaos suite and its container images
```

Space owners start from the proxy's own `README.md` in the library: deploy,
Variables and Secrets, and troubleshooting.
