Vendored repository information
===============================

|     |     |     |
| --: | :-- | --- |
| Repository (Remote Git repo URL)         : | https://github.com/numpy/meson.git ||
| Version (Ref Branch, Tag, or Commit SHA) : | 136c5f59983210f763f7fd37415b1c12c3be3e8f ||
| Commit                                   : | 136c5f59983210f763f7fd37415b1c12c3be3e8f ||
| Tree Mode                                : | sha256-tree-v1 ||
| Tree Hash                                : | be3637af2ad3ab3b1b659166b6439c9b365176bb7e8f227cbc9810d806d2ec3c ||
| Retrieved                                : | 2026-12-11T01:51:05Z ||

To update (git clone), run:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --repo-url https://github.com/numpy/meson.git \
  --repo-ref 136c5f59983210f763f7fd37415b1c12c3be3e8f \
  --target-dir /tmp/vr_try/clone \
  --move-to /tmp/vr_try/out \
  --nested-folder mesonbuild/modules/features \
  --src-subdirs mesonbuild/modules/features COPYING \
  --readme-name README.md
~~~

To update only the tree hash (no git clone):

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir /tmp/vr_try/out \
  --update-hash
~~~

To add missing __init__.py files and/or future-annotations imports without re-cloning:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir /tmp/vr_try/out \
  --ensure-init-py \
  --future-annotations
~~~

To verify in CI:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh --target-dir /tmp/vr_try/out --check
~~~

~~~bash
# python ./tools/maint_tools/verify_vendor.py ./scikitplot/
python ./tools/maint_tools/verify_vendor.py "/tmp/vr_try/out"  # --json --pretty
~~~
