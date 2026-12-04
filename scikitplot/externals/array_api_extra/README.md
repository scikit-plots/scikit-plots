Vendored repository information
===============================

|     |     |     |
| --: | :-- | --- |
| Repository (Remote Git repo URL)         : | https://github.com/data-apis/array-api-extra.git ||
| Version (Ref Branch, Tag, or Commit SHA) : | v0.11.5 ||
| Commit                                   : | d4473a7dec2b197ea9973ac547cbc0ae996ebcfd ||
| Tree Mode                                : | bash-sha256sum ||
| Tree Hash                                : | fde1c0f96b380ea9e9424ba6d7512f2d0564593cea14a542a5ea14055ad9dc43 ||
| Retrieved                                : | 2026-12-04T20:35:29Z ||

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
