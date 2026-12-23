Vendored repository information
===============================

|     |     |     |
| --: | :-- | --- |
| Repository (Remote Git repo URL)         : | https://github.com/sphinx-contrib/youtube.git ||
| Version (Ref Branch, Tag, or Commit SHA) : | 5238c057730f953ed7c38316aad692a5231294f1 ||
| Commit                                   : | 5238c057730f953ed7c38316aad692a5231294f1 ||
| Tree Mode                                : | sha256-tree-v1 ||
| Tree Hash                                : | 846030960763d492b24266c4b8fdc365402e933461aacab98171f2bc3a9e0cb5 ||
| Retrieved                                : | 2026-12-23T20:03:05Z ||

To update (git clone), run:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --repo-url https://github.com/sphinx-contrib/youtube.git \
  --repo-ref 5238c057730f953ed7c38316aad692a5231294f1 \
  --target-dir ./third_party/sphinxcontrib_youtube \
  --move-to ./scikitplot/_externals/_sphinx_ext/_sphinxcontrib_youtube \
  --nested-folder sphinxcontrib/youtube \
  --import-name sphinxcontrib.youtube \
  --src-subdirs sphinxcontrib/youtube tests \
  --readme-name README.md
~~~

To update only the tree hash (no git clone):

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir ./scikitplot/_externals/_sphinx_ext/_sphinxcontrib_youtube \
  --update-hash
~~~

To add missing __init__.py files and/or future-annotations imports without re-cloning:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir ./scikitplot/_externals/_sphinx_ext/_sphinxcontrib_youtube \
  --ensure-init-py \
  --future-annotations
~~~

To verify in CI:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh --target-dir ./scikitplot/_externals/_sphinx_ext/_sphinxcontrib_youtube --check
~~~

~~~bash
# python ./tools/maint_tools/verify_vendor.py ./scikitplot/
python ./tools/maint_tools/verify_vendor.py "./scikitplot/_externals/_sphinx_ext/_sphinxcontrib_youtube"  # --json --pretty
~~~
