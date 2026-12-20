Vendored repository information
===============================

|     |     |     |
| --: | :-- | --- |
| Repository (Remote Git repo URL)         : | https://github.com/numpy/meson.git ||
| Version (Ref Branch, Tag, or Commit SHA) : | 136c5f59983210f763f7fd37415b1c12c3be3e8f ||
| Commit                                   : | 136c5f59983210f763f7fd37415b1c12c3be3e8f ||
| Tree Mode                                : | sha256-tree-v1 ||
| Tree Hash                                : | d208c5390d5366b7733caed14cb067134186c6426c914e76c52c632edbb6453d ||
| Retrieved                                : | 2026-12-20T22:54:00Z ||

To update (git clone), run:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --repo-url https://github.com/numpy/meson.git \
  --repo-ref 136c5f59983210f763f7fd37415b1c12c3be3e8f \
  --target-dir ./third_party/numpy_meson \
  --move-to ./scikitplot/_build_utils/_meson_features \
  --nested-folder mesonbuild/modules/features \
  --src-subdirs mesonbuild/modules/features \
  --readme-name README.md
~~~

To update only the tree hash (no git clone):

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir ./scikitplot/_build_utils/_meson_features \
  --update-hash
~~~

To add missing __init__.py files and/or future-annotations imports without re-cloning:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir ./scikitplot/_build_utils/_meson_features \
  --ensure-init-py \
  --future-annotations
~~~

To verify in CI:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh --target-dir ./scikitplot/_build_utils/_meson_features --check
~~~

~~~bash
# python ./tools/maint_tools/verify_vendor.py ./scikitplot/
python ./tools/maint_tools/verify_vendor.py "./scikitplot/_build_utils/_meson_features"  # --json --pretty
~~~
