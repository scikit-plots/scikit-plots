Vendored repository information
===============================

|     |     |     |
| --: | :-- | --- |
| Repository (Remote Git repo URL)         : | https://github.com/dpilger26/NumCpp.git ||
| Version (Ref Branch, Tag, or Commit SHA) : | Version_2.18.0 ||
| Commit                                   : | ffbb16380efe7e268039061c1de9e4ce7c9018cc ||
| Tree Mode                                : | sha256-tree-v1 ||
| Tree Hash                                : | 40623941822cb8aa356e505189f52aca90912d11ffa659f7217f3184cce9a72d ||
| Retrieved                                : | 2026-12-04T21:21:06Z ||

To update (git clone), run:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --repo-url https://github.com/dpilger26/NumCpp.git \
  --repo-ref Version_2.18.0 \
  --target-dir ./third_party/NumCpp \
  --move-to ./scikitplot/cexternals/_numcpp \
  --src-subdirs include \
  --readme-name README.md --lf-line-endings
~~~

To update only the tree hash (no git clone):

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir ./scikitplot/cexternals/_numcpp \
  --update-hash
~~~

To add missing __init__.py files and/or future-annotations imports without re-cloning:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh \
  --target-dir ./scikitplot/cexternals/_numcpp \
  --ensure-init-py \
  --future-annotations
~~~

To verify in CI:

~~~bash
bash ./tools/maint_tools/vendor_repo.sh --target-dir ./scikitplot/cexternals/_numcpp --check
~~~

~~~bash
# python ./tools/maint_tools/verify_vendor.py ./scikitplot/
python ./tools/maint_tools/verify_vendor.py "./scikitplot/cexternals/_numcpp"  # --json --pretty
~~~
