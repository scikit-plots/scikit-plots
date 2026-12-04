Vendored repository information
===============================

|     |     |     |
| --: | :-- | --- |
| Repository (Remote Git repo URL)         : | https://github.com/mwaskom/seaborn.git ||
| Version (Ref Branch, Tag, or Commit SHA) : | 03d80c1dc2d3551f99ae7d595b07aeb1c42c7576 ||
| Commit                                   : | 03d80c1dc2d3551f99ae7d595b07aeb1c42c7576 ||
| Tree Mode                                : | sha256-tree-v1 ||
| Tree Hash                                : | 16ebd26527e4c461ba89d9019a2c54c58e17ceb065b8753de59159b9169147da ||
| Retrieved                                : | 2026-12-04T21:21:06Z ||

To update (git clone), run:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --repo-url https://github.com/mwaskom/seaborn.git \
  --repo-ref 03d80c1dc2d3551f99ae7d595b07aeb1c42c7576 \
  --target-dir /work/third_party/seaborn \
  --move-to /work/scikitplot/externals/_seaborn \
  --nested-folder seaborn \
  --src-subdirs seaborn \
  --readme-name README.md
~~~

To update only the tree hash (no git clone):

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir /work/scikitplot/externals/_seaborn \
  --update-hash
~~~

To verify in CI:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh --target-dir /work/scikitplot/externals/_seaborn --check
~~~

~~~bash
# python ./tools/maint_tools/verify_vendor.py ./scikitplot/
python ./tools/maint_tools/verify_vendor.py "/work/scikitplot/externals/_seaborn"  # --json --pretty
~~~
