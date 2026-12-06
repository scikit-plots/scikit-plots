Vendored repository information
===============================

|     |     |     |
| --: | :-- | --- |
| Repository (Remote Git repo URL)         : | https://github.com/NVIDIA/sphinx-llm.git ||
| Version (Ref Branch, Tag, or Commit SHA) : | 2a971d7da6a5d7df81f7bff3612ee1822a060c17 ||
| Commit                                   : | 2a971d7da6a5d7df81f7bff3612ee1822a060c17 ||
| Tree Mode                                : | sha256-tree-v1 ||
| Tree Hash                                : | 70c9d41c1b4f9d1770bd794b794af3ec282fd8449a7c915fc42cfbf39b740860 ||
| Retrieved                                : | 2026-12-06T00:05:36Z ||

To update (git clone), run:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --repo-url https://github.com/NVIDIA/sphinx-llm.git \
  --repo-ref 2a971d7da6a5d7df81f7bff3612ee1822a060c17 \
  --target-dir /home/claude/scikit-plots/third_party/sphinx_llm \
  --move-to /home/claude/scikit-plots/scikitplot/_externals/_sphinx_ext/_sphinx_llm/sphinx_llm \
  --nested-folder src/sphinx_llm \
  --src-subdirs src/sphinx_llm \
  --readme-name README.md
~~~

To update only the tree hash (no git clone):

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir /home/claude/scikit-plots/scikitplot/_externals/_sphinx_ext/_sphinx_llm/sphinx_llm \
  --update-hash
~~~

To add missing __init__.py files and/or future-annotations imports without re-cloning:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir /home/claude/scikit-plots/scikitplot/_externals/_sphinx_ext/_sphinx_llm/sphinx_llm \
  --ensure-init-py \
  --future-annotations
~~~

To verify in CI:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh --target-dir /home/claude/scikit-plots/scikitplot/_externals/_sphinx_ext/_sphinx_llm/sphinx_llm --check
~~~

~~~bash
# python ./tools/maint_tools/verify_vendor.py ./scikitplot/
python ./tools/maint_tools/verify_vendor.py "/home/claude/scikit-plots/scikitplot/_externals/_sphinx_ext/_sphinx_llm/sphinx_llm"  # --json --pretty
~~~
