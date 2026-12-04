Vendored repository information
===============================

|     |     |     |
| --: | :-- | --- |
| Repository (Remote Git repo URL)         : | https://github.com/data-apis/array-api-compat.git ||
| Version (Ref Branch, Tag, or Commit SHA) : | 1.16 ||
| Commit                                   : | f95b0f8b79427649e442875e9566a1a53a4a9ce1 ||
| Tree Mode                                : | sha256-tree-v1 ||
| Tree Hash                                : | 96189f9b1dc0be9b9f42cefe6fe72ed202fff229fb6755d9cc001f9527ab06e2 ||
| Retrieved                                : | 2026-12-04T22:46:30Z ||

To update (git clone), run:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --repo-url https://github.com/data-apis/array-api-compat.git \
  --repo-ref 1.16 \
  --target-dir ./third_party/array_api_compat \
  --move-to ./scikitplot/externals/array_api_compat \
  --nested-folder src/array_api_compat \
  --src-subdirs src/array_api_compat \
  --readme-name README.md
~~~

To update only the tree hash (no git clone):

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir ./scikitplot/externals/array_api_compat \
  --update-hash
~~~

To add missing __init__.py files and/or future-annotations imports without re-cloning:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir ./scikitplot/externals/array_api_compat \
  --ensure-init-py \
  --future-annotations
~~~

To verify in CI:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh --target-dir ./scikitplot/externals/array_api_compat --check
~~~

~~~bash
# python ./tools/maint_tools/verify_vendor.py ./scikitplot/
python ./tools/maint_tools/verify_vendor.py "./scikitplot/externals/array_api_compat"  # --json --pretty
~~~
