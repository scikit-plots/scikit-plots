Vendored repository information
===============================

|     |     |     |
| --: | :-- | --- |
| Repository (Remote Git repo URL)         : | https://github.com/paulgavrikov/visualkeras.git ||
| Version (Ref Branch, Tag, or Commit SHA) : | 51c1564803a50999e6721f0a8bd1d26ef2db47f3 ||
| Commit                                   : | 51c1564803a50999e6721f0a8bd1d26ef2db47f3 ||
| Tree Mode                                : | sha256-tree-v1 ||
| Tree Hash                                : | 64f3024a5d1a3f83371ae6aa0c1388de398cf7be6cee2cc6c560a50fab094963 ||
| Retrieved                                : | 2026-12-05T16:26:30Z ||

To update (git clone), run:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --repo-url https://github.com/paulgavrikov/visualkeras.git \
  --repo-ref 51c1564803a50999e6721f0a8bd1d26ef2db47f3 \
  --target-dir /home/claude/scikit-plots/third_party/visualkeras \
  --move-to /home/claude/scikit-plots/scikitplot/externals/_visualkeras \
  --nested-folder visualkeras \
  --src-subdirs visualkeras \
  --readme-name README.md
~~~

To update only the tree hash (no git clone):

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir /home/claude/scikit-plots/scikitplot/externals/_visualkeras \
  --update-hash
~~~

To add missing __init__.py files and/or future-annotations imports without re-cloning:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir /home/claude/scikit-plots/scikitplot/externals/_visualkeras \
  --ensure-init-py \
  --future-annotations
~~~

To verify in CI:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh --target-dir /home/claude/scikit-plots/scikitplot/externals/_visualkeras --check
~~~

~~~bash
# python ./tools/maint_tools/verify_vendor.py ./scikitplot/
python ./tools/maint_tools/verify_vendor.py "/home/claude/scikit-plots/scikitplot/externals/_visualkeras"  # --json --pretty
~~~
