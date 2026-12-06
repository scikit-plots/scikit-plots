Vendored repository information
===============================

|     |     |     |
| --: | :-- | --- |
| Repository (Remote Git repo URL)         : | https://github.com/astropy/astropy.git ||
| Version (Ref Branch, Tag, or Commit SHA) : | dbc384f3eeff4576b41a68486fcbb0a77789a8d8 ||
| Commit                                   : | dbc384f3eeff4576b41a68486fcbb0a77789a8d8 ||
| Tree Mode                                : | sha256-tree-v1 ||
| Tree Hash                                : | d4eff6960df19ade0c9b5e30989a19ee33c9c7e77d5e28763e19a7e5752bba83 ||
| Retrieved                                : | 2026-12-06T00:05:35Z ||

To update (git clone), run:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --repo-url https://github.com/astropy/astropy.git \
  --repo-ref dbc384f3eeff4576b41a68486fcbb0a77789a8d8 \
  --target-dir /home/claude/scikit-plots/third_party/astropy \
  --move-to /home/claude/scikit-plots/scikitplot/cexternals/_astropy \
  --nested-folder astropy \
  --src-subdirs astropy/extern astropy/stats astropy/utils/__init__.py astropy/utils/compat astropy/utils/codegen.py astropy/utils/collections.py astropy/utils/decorators.py astropy/utils/diff.py astropy/utils/exceptions.py astropy/utils/introspection.py astropy/utils/misc.py astropy/utils/parsing.py astropy/utils/shapes.py astropy/utils/state.py astropy/utils/system_info.py \
  --readme-name README.md
~~~

To update only the tree hash (no git clone):

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir /home/claude/scikit-plots/scikitplot/cexternals/_astropy \
  --update-hash
~~~

To add missing __init__.py files and/or future-annotations imports without re-cloning:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir /home/claude/scikit-plots/scikitplot/cexternals/_astropy \
  --ensure-init-py \
  --future-annotations
~~~

To verify in CI:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh --target-dir /home/claude/scikit-plots/scikitplot/cexternals/_astropy --check
~~~

~~~bash
# python ./tools/maint_tools/verify_vendor.py ./scikitplot/
python ./tools/maint_tools/verify_vendor.py "/home/claude/scikit-plots/scikitplot/cexternals/_astropy"  # --json --pretty
~~~
