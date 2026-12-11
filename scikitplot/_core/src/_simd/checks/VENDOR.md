Vendored repository information
===============================

|     |     |     |
| --: | :-- | --- |
| Repository (Remote Git repo URL)         : | https://github.com/numpy/numpy.git ||
| Version (Ref Branch, Tag, or Commit SHA) : | adce933a83f0e6520d1f10769c18a921361063c1 ||
| Commit                                   : | adce933a83f0e6520d1f10769c18a921361063c1 ||
| Tree Mode                                : | sha256-tree-v1 ||
| Tree Hash                                : | eb4674422fbfb3e6da36435bf87d47cea3346d58a17aaf023210a3ee849b0481 ||
| Retrieved                                : | 2026-12-11T02:18:24Z ||

To update (git clone), run:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --repo-url https://github.com/numpy/numpy.git \
  --repo-ref adce933a83f0e6520d1f10769c18a921361063c1 \
  --target-dir /home/claude/scikit-plots/third_party/numpy_simd_checks \
  --move-to /home/claude/scikit-plots/scikitplot/_core/src/_simd/checks \
  --nested-folder numpy/_core/src/_simd/checks \
  --src-subdirs numpy/_core/src/_simd/checks \
  --readme-name VENDOR.md
~~~

To update only the tree hash (no git clone):

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir /home/claude/scikit-plots/scikitplot/_core/src/_simd/checks \
  --update-hash
~~~

To add missing __init__.py files and/or future-annotations imports without re-cloning:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir /home/claude/scikit-plots/scikitplot/_core/src/_simd/checks \
  --ensure-init-py \
  --future-annotations
~~~

To verify in CI:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh --target-dir /home/claude/scikit-plots/scikitplot/_core/src/_simd/checks --check
~~~

~~~bash
# python ./tools/maint_tools/verify_vendor.py ./scikitplot/
python ./tools/maint_tools/verify_vendor.py "/home/claude/scikit-plots/scikitplot/_core/src/_simd/checks"  # --json --pretty
~~~
