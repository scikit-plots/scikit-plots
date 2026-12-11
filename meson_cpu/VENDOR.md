Vendored repository information
===============================

|     |     |     |
| --: | :-- | --- |
| Repository (Remote Git repo URL)         : | https://github.com/numpy/numpy.git ||
| Version (Ref Branch, Tag, or Commit SHA) : | adce933a83f0e6520d1f10769c18a921361063c1 ||
| Commit                                   : | adce933a83f0e6520d1f10769c18a921361063c1 ||
| Tree Mode                                : | sha256-tree-v1 ||
| Tree Hash                                : | b3bd7ef5e31db760d2974b3196eceb93928c7ac88b722e00be939c152311a38d ||
| Retrieved                                : | 2026-12-11T02:18:22Z ||

To update (git clone), run:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --repo-url https://github.com/numpy/numpy.git \
  --repo-ref adce933a83f0e6520d1f10769c18a921361063c1 \
  --target-dir /home/claude/scikit-plots/third_party/numpy_meson_cpu \
  --move-to /home/claude/scikit-plots/meson_cpu \
  --nested-folder meson_cpu \
  --src-subdirs meson_cpu \
  --readme-name VENDOR.md
~~~

To update only the tree hash (no git clone):

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir /home/claude/scikit-plots/meson_cpu \
  --update-hash
~~~

To add missing __init__.py files and/or future-annotations imports without re-cloning:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir /home/claude/scikit-plots/meson_cpu \
  --ensure-init-py \
  --future-annotations
~~~

To verify in CI:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh --target-dir /home/claude/scikit-plots/meson_cpu --check
~~~

~~~bash
# python ./tools/maint_tools/verify_vendor.py ./scikitplot/
python ./tools/maint_tools/verify_vendor.py "/home/claude/scikit-plots/meson_cpu"  # --json --pretty
~~~
