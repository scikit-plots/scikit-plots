Vendored repository information
===============================

|     |     |     |
| --: | :-- | --- |
| Repository (Remote Git repo URL)         : | https://github.com/data-apis/array-api-extra.git ||
| Version (Ref Branch, Tag, or Commit SHA) : | v0.11.5 ||
| Commit                                   : | d4473a7dec2b197ea9973ac547cbc0ae996ebcfd ||
| Tree Mode                                : | sha256-tree-v1 ||
| Tree Hash                                : | 7c1607a33036939853ae70dc460a3be73ed571a410f21d24f028d523cdceb545 ||
| Retrieved                                : | 2026-12-04T21:21:06Z ||

To update (git clone), run:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --repo-url https://github.com/data-apis/array-api-extra.git \
  --repo-ref v0.11.5 \
  --target-dir ./third_party/array_api_extra \
  --move-to ./scikitplot/externals/array_api_extra \
  --nested-folder src/array_api_extra \
  --src-subdirs src/array_api_extra \
  --readme-name README.md
~~~

To update only the tree hash (no git clone):

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir ./scikitplot/externals/array_api_extra \
  --update-hash
~~~

To add missing __init__.py files and/or future-annotations imports without re-cloning:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir ./scikitplot/externals/array_api_extra \
  --ensure-init-py \
  --future-annotations
~~~

To verify in CI:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh --target-dir ./scikitplot/externals/array_api_extra --check
~~~

~~~bash
# python ./tools/maint_tools/verify_vendor.py ./scikitplot/
python ./tools/maint_tools/verify_vendor.py "./scikitplot/externals/array_api_extra"  # --json --pretty
~~~
