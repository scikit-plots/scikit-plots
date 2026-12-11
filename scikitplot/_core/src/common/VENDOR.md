# NumPy's run-time CPU detection and universal intrinsics

Vendored from NumPy, the same commit as `meson_cpu/` (its `vendor.lock.json`),
so the feature names that the build defines (`X86_V2`, `X86_V3`, `X86_V4`,
...) match the names that the run-time detection knows.

- Repository: https://github.com/numpy/numpy
- Commit: `adce933a83f0e6520d1f10769c18a921361063c1`
- Path: `numpy/_core/src/common/`
- License: NumPy's BSD-3-Clause (`meson_cpu/LICENSE.txt`, same project)

| File | Upstream SHA-256 | Change |
|---|---|---|
| `npy_cpu_features.c` | `2ba8da29c5d77a16340490aab1106ee418058906a4a1b68cc62f5d58eb23f40a` | `NPY_CPU_PROJECT_NAME` names the package in the three import-time messages (default `"NumPy"`; scikit-plots builds pass `"scikit-plots"`) |
| `npy_cpu_features.h` | `0f94b6cdddac788bee4e28ab50e8911f41662f48bdcbb8dff0ec61a6416e4b2a` | includes `numpy/utils.h` (`NPY_CAT`, `NPY_TOSTRING`), which NumPy's own sources reach through its build configuration |
| `npy_cpu_dispatch.c` | `e9d4dade98405813a76b6712b91899286d7c02f1bdef6e7228047f214b01b351` | the `__cpu_targets_info__` registry lives in a file-local pointer instead of NumPy's module state (one registry per extension module) |
| `npy_cpu_dispatch.h` | `79ff3924d600269b1944aba7a384d1d30707adfe5bcdf0ba43f560f98a60cda2` | none |
| `npy_cpuinfo_parser.h` | `1994b9bce98786f8764e20cac9bcce11c99d68ee9db791a16a5f2d123efff807` | none |
| `simd/` (all files, sorted by path, concatenated) | `b8567ba3bf53049773a545a5433586d7934aa6db328eb7e79345cc6dda991855` | none |

Every file was also tidied as the repository's text hooks require (no
trailing whitespace, one final newline); the hashes above are of the
upstream bytes.

`vendor.lock.json` pins the folder as it is here (`sha256-tree-v1` of every
file but this one, after the changes above): `tools/maint_tools/verify_vendor.py`
fails on any edit that does not also update the lock, as for every other
vendored folder.

## How scikit-plots uses them

The same way NumPy does, for every native extension that dispatches:

1. The module is compiled for the CPU baseline (`-Dcpu-baseline`, default
   `min`). A hot kernel is written once with the universal intrinsics
   (`simd/simd.h`, `npyv_*`) in a `*.dispatch.c` file and compiled again for
   every target of `-Dcpu-dispatch` (default `max`) by
   `mod_features.multi_targets()`.
2. `scikitplot/_core/meson.build` builds these two `.c` files once, as the
   static library `npy_cpu_lib`; each dispatching extension links it.
3. At import the module calls `npy_cpu_init()`: a CPU without the baseline
   gets NumPy's `RuntimeError` (not a SIGILL), and `NPY_ENABLE_CPU_FEATURES`
   / `NPY_DISABLE_CPU_FEATURES` apply exactly as for NumPy. Then
   `NPY_CPU_DISPATCH_CALL` picks the highest target this CPU supports, and
   the module publishes `__cpu_baseline__`, `__cpu_dispatch__`,
   `__cpu_features__` and `__cpu_targets_info__`.

First user: `scikitplot/cexternals/_annoy/src/annoy_kernels*.c`.

## Upgrading

`make cpu` (`tools/Makefile`) vendors this folder from the same NumPy commit
as `meson_cpu/` and `scikitplot/_core/src/_simd/checks/` (`NUMPY_CPU_REF`).
Its `numpy_cpu_common` part takes only the files in the table, tidies them,
applies the three changes from `tools/submodules/patches/numpy_cpu_common/`
and rewrites `vendor.lock.json`; this file and the lock are not upstream's.

```sh
cd tools
# set NUMPY_CPU_REF to the new commit, then:
make cpu
python maint_tools/vendor_check.py repro cpu    # make gives back the tree
python maint_tools/verify_vendor.py
```

Then update the commit and the upstream hashes in the table above, and
rebuild: a feature name that one side knows and the other does not fails to
compile (`'X86_V2' undeclared`), which is how a mismatch shows. A patch that
no longer applies stops `make`: redo the change on the new file and
regenerate the patch (`git diff --no-index` of the tidied upstream file and
the changed one). Never edit these files without a patch, or the next
`make cpu` drops the change.

Developer guide: `docs/source/devel/guide_cpu_dispatch.rst`.
