Vendored repository information
===============================

|     |     |     |
| --: | :-- | --- |
| Repository (Remote Git repo URL)         : | https://github.com/mwaskom/seaborn.git ||
| Version (Ref Branch, Tag, or Commit SHA) : | 03d80c1dc2d3551f99ae7d595b07aeb1c42c7576 ||
| Commit                                   : | 03d80c1dc2d3551f99ae7d595b07aeb1c42c7576 ||
| Tree Mode                                : | sha256-tree-v1 ||
| Tree Hash                                : | 87d93722483a912f497c34dd664f03068345c68fe54848ad3cc8dbaecc4f5b6d ||
| Retrieved                                : | 2026-12-06T00:05:30Z ||

To update (git clone), run:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --repo-url https://github.com/mwaskom/seaborn.git \
  --repo-ref 03d80c1dc2d3551f99ae7d595b07aeb1c42c7576 \
  --target-dir /home/claude/scikit-plots/third_party/seaborn \
  --move-to /home/claude/scikit-plots/scikitplot/externals/_seaborn \
  --nested-folder seaborn \
  --src-subdirs seaborn \
  --readme-name README.md
~~~

To update only the tree hash (no git clone):

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir /home/claude/scikit-plots/scikitplot/externals/_seaborn \
  --update-hash
~~~

To add missing __init__.py files and/or future-annotations imports without re-cloning:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir /home/claude/scikit-plots/scikitplot/externals/_seaborn \
  --ensure-init-py \
  --future-annotations
~~~

To verify in CI:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh --target-dir /home/claude/scikit-plots/scikitplot/externals/_seaborn --check
~~~

~~~bash
# python ./tools/maint_tools/verify_vendor.py ./scikitplot/
python ./tools/maint_tools/verify_vendor.py "/home/claude/scikit-plots/scikitplot/externals/_seaborn"  # --json --pretty
~~~
