# Makefile for maintenance tools

# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

## to discarding any local uncommitted changes in tracked files.
## Warning: -f is destructive—any unsaved changes will be lost.
discard:
	# git checkout -f

req:
	@python ./requirements/generate_requirements.py

cite:
	@python ./citation/citation_ref.py sync --apply

cite-check:
	@python ./citation/citation_ref.py check

######################################################################
## docs
######################################################################

authors:
	@python ./docs/generate_authors_table.py

mail:
	@python ./docs/authors.py 7c9d1c2..400e7be

######################################################################
## simple submodules: (c)externals
######################################################################
# aapi:
# 	@bash ./maint_tools/vendor_array_api_compat.sh
# 	@bash ./maint_tools/vendor_array_api_extra.sh

# array-api-compat as xpc
aac:
	@bash ./maint_tools/vendor_repo.sh \
		--repo-url "https://github.com/data-apis/array-api-compat.git" \
		--repo-ref "1.16" \
		--target-dir "../third_party/array_api_compat" \
    	--move-to "../scikitplot/externals/array_api_compat" \
		--nested-folder "src/array_api_compat" \
		--src-subdir "src/array_api_compat" \
		--readme-name "README.md"

	@# scikit-plots' patches (NumPy 1.20/1.21 support), the text rules of this
	@# repository's hooks, then the lock over the tree that is committed.
	@python ./maint_tools/vendor_check.py patch ../scikitplot/externals/array_api_compat ./submodules/patches/array_api_compat
	@python ./maint_tools/vendor_check.py tidy ../scikitplot/externals/array_api_compat
	@bash ./maint_tools/vendor_repo.sh \
		--target-dir "../scikitplot/externals/array_api_compat" \
		--update-hash

# array-api-extra as xpx
aae:
	@bash ./maint_tools/vendor_repo.sh \
		--repo-url "https://github.com/data-apis/array-api-extra.git" \
		--repo-ref "v0.11.5" \
		--target-dir "../third_party/array_api_extra" \
    	--move-to "../scikitplot/externals/array_api_extra" \
		--nested-folder "src/array_api_extra" \
		--src-subdir "src/array_api_extra" \
		--readme-name "README.md"

# Version_2.18.0 ffbb16380efe7e268039061c1de9e4ce7c9018cc
numcpp:
	@bash ./maint_tools/vendor_repo.sh \
		--repo-url "https://github.com/dpilger26/NumCpp.git" \
		--repo-ref "Version_2.18.0" \
		--target-dir "../third_party/NumCpp" \
    	--move-to "../scikitplot/cexternals/_numcpp" \
		--nested-folder "" \
		--src-subdirs include \
		--readme-name "README.md" \
		--lf-line-endings

	@# scikitplot installs _numcpp as a package: keep its empty __init__.py.
	@# tidy: the repository's text hooks forbid U+FFFD (two NumCpp comments)
	@# and want one final newline. Then hash again, so the lock covers the
	@# committed tree (git stores LF, hence -L above).
	@python -c "import pathlib; pathlib.Path('../scikitplot/cexternals/_numcpp/__init__.py').touch()"
	@python ./maint_tools/vendor_check.py tidy ../scikitplot/cexternals/_numcpp
	@bash ./maint_tools/vendor_repo.sh \
		--target-dir "../scikitplot/cexternals/_numcpp" \
		--update-hash

	@# overwrite NumCpp modified files
	@# python ../scikitplot/_build_utils/copyfiles.py './submodules/vendored_numcpp/' '../scikitplot/cexternals/_numcpp' -r --progress

# annoy:
# 	@bash ./maint_tools/vendor_repo.sh \
# 		--repo-url "https://github.com/spotify/annoy.git" \
# 		--repo-ref "379f744667aba6b40ba3db8a07678df173a88f74" \
# 		--target-dir "../third_party/annoy" \
#     	--move-to "../scikitplot/cexternals/_annoy" \
# 		--nested-folder "" \
# 		--src-subdirs "annoy src .gitignore annoy-dev-1.rockspec CMakeLists.txt LICENSE MANIFEST.in README.rst README_GO.rst README_Lua.md RELEASE.md setup.cfg setup.py tox.ini" \
# 		--readme-name "README.md"
# 	@# overwrite ANNoy modified files
# 	@python ../scikitplot/_build_utils/copyfiles.py './submodules/vendored_annoy/' '../scikitplot/cexternals/_annoy' -r --progress

######################################################################
## complex submodule: (c)externals
######################################################################

# 0.14.0.dev0 03d80c1dc2d3551f99ae7d595b07aeb1c42c7576
seaborn:
	@bash ./maint_tools/vendor_repo.sh \
		--repo-url "https://github.com/mwaskom/seaborn.git" \
		--repo-ref "03d80c1dc2d3551f99ae7d595b07aeb1c42c7576" \
		--target-dir "../third_party/seaborn" \
		--move-to "../scikitplot/externals/_seaborn" \
		--nested-folder "seaborn" \
		--src-subdir "seaborn" \
		--readme-name "README.md"
	@# AST-based (v2): every "seaborn" import, TYPE_CHECKING ones included (the default),
	@# becomes package-relative, so the copy works without seaborn installed;
	@# only the import heads change (comments, docstrings and layout are kept).
	@# Then scikit-plots' patches (tools/submodules/patches/seaborn, one per file).
	@python ../scikitplot/_build_utils/fix_submodule_import_v2.py \
		-m 'seaborn' \
		-r '../scikitplot/externals/_seaborn' \
		--mode ast --type-mode future
	@python ./maint_tools/vendor_check.py patch ../scikitplot/externals/_seaborn ./submodules/patches/seaborn
	@python ./maint_tools/vendor_check.py tidy ../scikitplot/externals/_seaborn
	@bash ./maint_tools/vendor_repo.sh \
		--target-dir "../scikitplot/externals/_seaborn" \
		--update-hash
	@python ./maint_tools/verify_vendor.py "../scikitplot/externals/_seaborn"
	@python ./maint_tools/vendor_check.py selfimports --root ../scikitplot/externals/_seaborn

# Former two-step spelling (fetch, then the regex rewriter): kept as an alias.
sns: seaborn

# visualkeras 0.3.0 (51c1564803a50999e6721f0a8bd1d26ef2db47f3, MIT).
# Fetched unchanged, then: package-relative imports (AST-based), scikit-plots' patches
# (one per upstream file, or a folder of numbered parts for a large one;
# applied in path order), the repository's text rules, and the lock.
# scikitplot/visualkeras is the public facade over this copy.
visualkeras:
	@bash ./maint_tools/vendor_repo.sh \
		--repo-url "https://github.com/paulgavrikov/visualkeras.git" \
		--repo-ref "51c1564803a50999e6721f0a8bd1d26ef2db47f3" \
		--target-dir "../third_party/visualkeras" \
		--move-to "../scikitplot/externals/_visualkeras" \
		--nested-folder "visualkeras" \
		--src-subdir "visualkeras" \
		--readme-name "README.md"
	@# AST-based (v2): docstring text such as "import visualkeras" stays as is;
	@# "from __future__ import annotations" keeps annotations lazy on 3.8.
	@python ../scikitplot/_build_utils/fix_submodule_import_v2.py \
		-m 'visualkeras' \
		-r '../scikitplot/externals/_visualkeras' \
		--mode ast --type-mode future
	@python ./maint_tools/vendor_check.py patch ../scikitplot/externals/_visualkeras ./submodules/patches/visualkeras
	@python ./maint_tools/vendor_check.py tidy ../scikitplot/externals/_visualkeras
	@bash ./maint_tools/vendor_repo.sh \
		--target-dir "../scikitplot/externals/_visualkeras" \
		--update-hash
	@python ./maint_tools/verify_vendor.py "../scikitplot/externals/_visualkeras"
	@python ./maint_tools/vendor_check.py selfimports --root ../scikitplot/externals/_visualkeras

######################################################################
## complex submodule: (c)externals
######################################################################

# 7.2.0 7dc44b6ec773e290cd85c845599a1bf3f13c3bbd
astropy_legacy:
	@bash ./maint_tools/vendor_repo.sh \
		--repo-url "https://github.com/astropy/astropy.git" \
		--repo-ref "7dc44b6ec773e290cd85c845599a1bf3f13c3bbd" \
		--target-dir "../third_party/astropy" \
		--src-subdir "." \
		--readme-name "README.md"

	@python ../scikitplot/_build_utils/copyfiles.py '../third_party/astropy/astropy/extern/' '../scikitplot/cexternals/_astropy/extern' -r --progress --clean
	@python ../scikitplot/_build_utils/copyfiles.py '../third_party/astropy/astropy/stats/' '../scikitplot/cexternals/_astropy/stats' -r --progress --clean
	@python ../scikitplot/_build_utils/copyfiles.py '../third_party/astropy/astropy/utils/__init__.py' '../scikitplot/cexternals/_astropy/utils/__init__.py' -r --progress
	@python ../scikitplot/_build_utils/copyfiles.py '../third_party/astropy/astropy/utils/compat' '../scikitplot/cexternals/_astropy/utils/compat' -r --progress
	@python ../scikitplot/_build_utils/copyfiles.py '../third_party/astropy/astropy/utils/codegen.py' '../scikitplot/cexternals/_astropy/utils/codegen.py' -r --progress
	@python ../scikitplot/_build_utils/copyfiles.py '../third_party/astropy/astropy/utils/collections.py' '../scikitplot/cexternals/_astropy/utils/collections.py' -r --progress
	@python ../scikitplot/_build_utils/copyfiles.py '../third_party/astropy/astropy/utils/decorators.py' '../scikitplot/cexternals/_astropy/utils/decorators.py' -r --progress
	@python ../scikitplot/_build_utils/copyfiles.py '../third_party/astropy/astropy/utils/diff.py' '../scikitplot/cexternals/_astropy/utils/diff.py' -r --progress
	@python ../scikitplot/_build_utils/copyfiles.py '../third_party/astropy/astropy/utils/exceptions.py' '../scikitplot/cexternals/_astropy/utils/exceptions.py' -r --progress
	@python ../scikitplot/_build_utils/copyfiles.py '../third_party/astropy/astropy/utils/introspection.py' '../scikitplot/cexternals/_astropy/utils/introspection.py' -r --progress
	@python ../scikitplot/_build_utils/copyfiles.py '../third_party/astropy/astropy/utils/misc.py' '../scikitplot/cexternals/_astropy/utils/misc.py' -r --progress
	@python ../scikitplot/_build_utils/copyfiles.py '../third_party/astropy/astropy/utils/parsing.py' '../scikitplot/cexternals/_astropy/utils/parsing.py' -r --progress
	@python ../scikitplot/_build_utils/copyfiles.py '../third_party/astropy/astropy/utils/shapes.py' '../scikitplot/cexternals/_astropy/utils/shapes.py' -r --progress
	@python ../scikitplot/_build_utils/copyfiles.py '../third_party/astropy/astropy/utils/state.py' '../scikitplot/cexternals/_astropy/utils/state.py' -r --progress
	@python ../scikitplot/_build_utils/copyfiles.py '../third_party/astropy/astropy/utils/system_info.py' '../scikitplot/cexternals/_astropy/utils/system_info.py' -r --progress

	@python ../scikitplot/_build_utils/copyfiles.py '../third_party/astropy/LICENSE.rst' '../scikitplot/cexternals/_astropy/LICENSE.rst' -r --progress
	@python ../scikitplot/_build_utils/copyfiles.py '../third_party/astropy/README.md' '../scikitplot/cexternals/_astropy/README.md' -r --progress
	@python ../scikitplot/_build_utils/copyfiles.py '../third_party/astropy/vendor.lock.json' '../scikitplot/cexternals/_astropy/vendor.lock.json' -r --progress

	@rm -rf ../third_party/astropy

	@# overwrite astropy modified files
	@python ../scikitplot/_build_utils/copyfiles.py './submodules/vendored_astropy/' '../scikitplot/cexternals/_astropy' -r --progress

# 7.2.0 7dc44b6ec773e290cd85c845599a1bf3f13c3bbd
astropy:
	@bash ./maint_tools/vendor_repo.sh \
		--repo-url "https://github.com/astropy/astropy.git" \
		--repo-ref "dbc384f3eeff4576b41a68486fcbb0a77789a8d8" \
		--target-dir "../third_party/astropy" \
    	--move-to "../scikitplot/cexternals/_astropy" \
		--nested-folder "astropy" \
		--src-subdir \
			"astropy/extern \
			astropy/stats \
			astropy/utils/__init__.py \
			astropy/utils/compat \
			astropy/utils/codegen.py \
			astropy/utils/collections.py \
			astropy/utils/decorators.py \
			astropy/utils/diff.py \
			astropy/utils/exceptions.py \
			astropy/utils/introspection.py \
			astropy/utils/misc.py \
			astropy/utils/parsing.py \
			astropy/utils/shapes.py \
			astropy/utils/state.py \
			astropy/utils/system_info.py" \
		--readme-name "README.md"

	@# overwrite astropy modified files
	@python ../scikitplot/_build_utils/copyfiles.py './submodules/vendored_astropy/' '../scikitplot/cexternals/_astropy' -r --progress

ast: astropy
	@# AST-based (v2): "astropy" imports become package-relative; only the
	@# import heads change. "from __future__ import annotations" keeps
	@# annotations such as "NDArray | Quantity" lazy (Cython files: imports
	@# only). --guard-typing: annotation-only imports newer than Python 3.8 /
	@# NumPy 1.20 (typing.Self, numpy.typing.NDArray) go under TYPE_CHECKING,
	@# so the copy imports on the floor. Then scikit-plots' patches
	@# (tools/submodules/patches/astropy).
	@python ../scikitplot/_build_utils/fix_submodule_import_v2.py \
		-m 'astropy' \
		-r '../scikitplot/cexternals/_astropy' \
		--mode ast --type-mode future --guard-typing
	@python ./maint_tools/vendor_check.py patch ../scikitplot/cexternals/_astropy ./submodules/patches/astropy
	@python ./maint_tools/vendor_check.py tidy ../scikitplot/cexternals/_astropy
	@bash ./maint_tools/vendor_repo.sh \
		--target-dir "../scikitplot/cexternals/_astropy" \
		--update-hash
	@python ./maint_tools/verify_vendor.py "../scikitplot/cexternals/_astropy"
	@python ./maint_tools/vendor_check.py selfimports --root ../scikitplot/cexternals/_astropy
	@python ./maint_tools/vendor_check.py floor ../scikitplot/cexternals/_astropy

######################################################################
## complex submodule: (c)externals
######################################################################

# gallery_directive
# v0.21.0 a52f5c9ebacdfc198cbe111e59dabd7cf83fc6f7
# main    9e7ca857cd7c06ca71b202d08fc733b9312386a3
# NumPy's Meson module `import('features')` (CPU feature detection and
# multi-target dispatch), main-numpymeson-1.11 at 136c5f5 (2026-09-29). It works
# with stock Meson >= 1.10 (maintenances/_build_utils/_maintenance/tools/
# meson_features_sweep.py); meson.build and pyproject.toml require that.
# Its imports stay relative: install_meson_features.py copies the folder into
# mesonbuild/modules/features at configure time, where they resolve. So no
# import rewriter; only scikit-plots' patches (header, typos, import guard,
# and _compat.py, which maps the argument decorators onto Meson 1.13's TypedArgs)
# and the license (override folder: the nested move keeps only the module).
meson_features:
	@bash ./maint_tools/vendor_repo.sh \
		--repo-url "https://github.com/numpy/meson.git" \
		--repo-ref "136c5f59983210f763f7fd37415b1c12c3be3e8f" \
		--target-dir "../third_party/numpy_meson" \
		--move-to "../scikitplot/_build_utils/_meson_features" \
		--nested-folder "mesonbuild/modules/features" \
		--src-subdir "mesonbuild/modules/features" \
		--readme-name "README.md"
	@python ../scikitplot/_build_utils/copyfiles.py './submodules/vendored_meson_features/' '../scikitplot/_build_utils/_meson_features' -r --progress
	@python ./maint_tools/vendor_check.py patch ../scikitplot/_build_utils/_meson_features ./submodules/patches/meson_features
	@python ./maint_tools/vendor_check.py tidy ../scikitplot/_build_utils/_meson_features
	@bash ./maint_tools/vendor_repo.sh \
		--target-dir "../scikitplot/_build_utils/_meson_features" \
		--update-hash
	@python ./maint_tools/verify_vendor.py "../scikitplot/_build_utils/_meson_features"

mf: meson_features

# NumPy's CPU feature definitions for import('features') (meson_cpu/) and the
# feature-test C sources they compile (scikitplot/_core/src/_simd/checks),
# from one numpy commit (main, 2026-12-11). Tidy runs before the patches, so
# they hold only scikit-plots' changes: paths (numpy/_core -> scikitplot/_core),
# a typo, and installing main_config.h into scikitplot/config. meson_cpu/
# keeps its own README.md (override); the provenance file is VENDOR.md.
NUMPY_CPU_REF := adce933a83f0e6520d1f10769c18a921361063c1
meson_cpu:
	@bash ./maint_tools/vendor_repo.sh \
		--repo-url "https://github.com/numpy/numpy.git" \
		--repo-ref "$(NUMPY_CPU_REF)" \
		--target-dir "../third_party/numpy_meson_cpu" \
		--move-to "../meson_cpu" \
		--nested-folder "meson_cpu" \
		--src-subdir "meson_cpu" \
		--readme-name "VENDOR.md"
	@python ./maint_tools/vendor_check.py tidy ../meson_cpu
	@python ../scikitplot/_build_utils/copyfiles.py './submodules/vendored_meson_cpu/' '../meson_cpu' -r --progress
	@python ./maint_tools/vendor_check.py patch ../meson_cpu ./submodules/patches/meson_cpu
	@bash ./maint_tools/vendor_repo.sh --target-dir "../meson_cpu" --update-hash
	@python ./maint_tools/verify_vendor.py "../meson_cpu"
	@bash ./maint_tools/vendor_repo.sh \
		--repo-url "https://github.com/numpy/numpy.git" \
		--repo-ref "$(NUMPY_CPU_REF)" \
		--target-dir "../third_party/numpy_simd_checks" \
		--move-to "../scikitplot/_core/src/_simd/checks" \
		--nested-folder "numpy/_core/src/_simd/checks" \
		--src-subdir "numpy/_core/src/_simd/checks" \
		--readme-name "VENDOR.md"
	@rm -rf ../third_party/numpy_meson_cpu ../third_party/numpy_simd_checks
	@python ./maint_tools/vendor_check.py tidy ../scikitplot/_core/src/_simd/checks
	@bash ./maint_tools/vendor_repo.sh --target-dir "../scikitplot/_core/src/_simd/checks" --update-hash
	@python ./maint_tools/verify_vendor.py "../scikitplot/_core/src/_simd/checks"

# NumPy's run-time CPU detection and universal intrinsics
# (scikitplot/_core/src/common, see its VENDOR.md), from the same commit, so
# the feature names the build defines are the names the run-time detection
# knows. Only these files are taken; VENDOR.md and vendor.lock.json in the
# folder are scikit-plots' own. The three changes are patches.
NUMPY_CPU_COMMON_FILES := npy_cpu_features.c npy_cpu_features.h npy_cpu_dispatch.c \
	npy_cpu_dispatch.h npy_cpuinfo_parser.h simd
NUMPY_CPU_COMMON := ../scikitplot/_core/src/common
numpy_cpu_common:
	@rm -rf ../third_party/numpy_cpu_common ../third_party/numpy_cpu_common_flat
	@bash ./maint_tools/vendor_repo.sh \
		--repo-url "https://github.com/numpy/numpy.git" \
		--repo-ref "$(NUMPY_CPU_REF)" \
		--target-dir "../third_party/numpy_cpu_common" \
		--move-to "../third_party/numpy_cpu_common_flat" \
		--nested-folder "numpy/_core/src/common" \
		--src-subdirs $(addprefix numpy/_core/src/common/,$(NUMPY_CPU_COMMON_FILES))
	@python ./maint_tools/vendor_check.py tidy ../third_party/numpy_cpu_common_flat
	@python ./maint_tools/vendor_check.py patch ../third_party/numpy_cpu_common_flat ./submodules/patches/numpy_cpu_common
	@rm -rf $(addprefix $(NUMPY_CPU_COMMON)/,$(NUMPY_CPU_COMMON_FILES))
	@cd ../third_party/numpy_cpu_common_flat && cp -a $(NUMPY_CPU_COMMON_FILES) ../$(NUMPY_CPU_COMMON)/
	@rm -rf ../third_party/numpy_cpu_common ../third_party/numpy_cpu_common_flat
	@bash ./maint_tools/vendor_repo.sh --target-dir "$(NUMPY_CPU_COMMON)" --update-hash
	@python ./maint_tools/verify_vendor.py "$(NUMPY_CPU_COMMON)"

cpu: meson_cpu numpy_cpu_common

pydata_sphinx:
	@bash ./maint_tools/vendor_repo.sh \
		--repo-url "https://github.com/pydata/pydata-sphinx-theme.git" \
		--repo-ref "9e7ca857cd7c06ca71b202d08fc733b9312386a3" \
		--target-dir "../third_party/pydata-sphinx-theme" \
    	--move-to "../scikitplot/_externals/_sphinx_ext/_pydata_sphinx_theme" \
		--nested-folder "docs/_extension" \
		--src-subdir "docs/_extension" \
		--ensure-init-py \
		--future-annotations \
		--readme-name "README.md"

# 	@bash ./maint_tools/vendor_repo.sh \
# 		--repo-url "https://github.com/pydata/pydata-sphinx-theme.git" \
# 		--repo-ref "9e7ca857cd7c06ca71b202d08fc733b9312386a3" \
# 		--target-dir "../third_party/pydata-sphinx-theme" \
#     	--move-to "../tools/docs/_pydata_sphinx_theme" \
# 		--nested-folder "docs/scripts" \
# 		--src-subdir "docs/scripts" \
# 		--ensure-init-py \
# 		--future-annotations \
# 		--readme-name "README.md"

######################################################################
## complex submodule: (c)externals
######################################################################

# v1.0.0 03d825b62d89c99f6213c430ca309ebadb13305b
# main   2a971d7da6a5d7df81f7bff3612ee1822a060c17
sphinx_llm:
	@bash ./maint_tools/vendor_repo.sh \
		--repo-url "https://github.com/NVIDIA/sphinx-llm.git" \
		--repo-ref "2a971d7da6a5d7df81f7bff3612ee1822a060c17" \
		--target-dir "../third_party/sphinx_llm" \
    	--move-to "../scikitplot/_externals/_sphinx_ext/_sphinx_llm/sphinx_llm" \
		--nested-folder "src/sphinx_llm" \
		--src-subdir "src/sphinx_llm" \
		--readme-name "README.md"

sllm: sphinx_llm
	@# AST-based (v2), then scikit-plots' patches and removals
	@# (tools/submodules/patches/sphinx_llm: remove.txt drops upstream tests/).
	@python ../scikitplot/_build_utils/fix_submodule_import_v2.py \
		-m 'sphinx_llm' \
		-r '../scikitplot/_externals/_sphinx_ext/_sphinx_llm/sphinx_llm' \
		--mode ast --type-mode future
	@python ./maint_tools/vendor_check.py patch ../scikitplot/_externals/_sphinx_ext/_sphinx_llm/sphinx_llm ./submodules/patches/sphinx_llm
	@python ./maint_tools/vendor_check.py tidy ../scikitplot/_externals/_sphinx_ext/_sphinx_llm/sphinx_llm
	@bash ./maint_tools/vendor_repo.sh \
		--target-dir "../scikitplot/_externals/_sphinx_ext/_sphinx_llm/sphinx_llm" \
		--update-hash
	@python ./maint_tools/verify_vendor.py "../scikitplot/_externals/_sphinx_ext/_sphinx_llm/sphinx_llm"
	@python ./maint_tools/vendor_check.py selfimports --root ../scikitplot/_externals/_sphinx_ext/_sphinx_llm/sphinx_llm

# sphinx-contrib/youtube v1.5.0 (5238c057730f953ed7c38316aad692a5231294f1, BSD-3-Clause).
# The package folder sphinxcontrib/youtube becomes _sphinxcontrib_youtube (its
# path is the extension name other extensions load); upstream's tests/ joins
# it. Then scikit-plots' patches (one per upstream file, under
# submodules/patches/sphinxcontrib_youtube; utils.py's are numbered parts in
# utils/, one change each, see its README), the repository's text rules and
# the lock. Imports are relative upstream: no import rewrite.
sphinxcontrib_youtube:
	@bash ./maint_tools/vendor_repo.sh \
		--repo-url "https://github.com/sphinx-contrib/youtube.git" \
		--repo-ref "5238c057730f953ed7c38316aad692a5231294f1" \
		--target-dir "../third_party/sphinxcontrib_youtube" \
		--move-to "../scikitplot/_externals/_sphinx_ext/_sphinxcontrib_youtube" \
		--nested-folder "sphinxcontrib/youtube" \
		--src-subdirs sphinxcontrib/youtube tests \
		--import-name "sphinxcontrib.youtube" \
		--readme-name "README.md"
	@mv ../third_party/sphinxcontrib_youtube/tests ../scikitplot/_externals/_sphinx_ext/_sphinxcontrib_youtube/tests
	@rm -rf ../third_party/sphinxcontrib_youtube
	@python ./maint_tools/vendor_check.py patch ../scikitplot/_externals/_sphinx_ext/_sphinxcontrib_youtube ./submodules/patches/sphinxcontrib_youtube
	@python ./maint_tools/vendor_check.py tidy ../scikitplot/_externals/_sphinx_ext/_sphinxcontrib_youtube
	@bash ./maint_tools/vendor_repo.sh \
		--target-dir "../scikitplot/_externals/_sphinx_ext/_sphinxcontrib_youtube" \
		--update-hash
	@python ./maint_tools/verify_vendor.py "../scikitplot/_externals/_sphinx_ext/_sphinxcontrib_youtube"
	@python ./maint_tools/vendor_check.py selfimports --root ../scikitplot/_externals/_sphinx_ext/_sphinxcontrib_youtube

ytb: sphinxcontrib_youtube

######################################################################
## verify test
######################################################################

verify:
	@python ./maint_tools/verify_vendor.py ..

upt:
	@bash ./maint_tools/vendor_repo.sh \
		--target-dir "/work/scikitplot/externals/array_api_compat" \
		--update-hash
	@bash ./maint_tools/vendor_repo.sh \
		--target-dir "/work/scikitplot/externals/array_api_extra" \
		--update-hash
	@bash ./maint_tools/vendor_repo.sh \
		--target-dir "/work/scikitplot/cexternals/annoy" \
		--update-hash
	@bash ./maint_tools/vendor_repo.sh \
		--target-dir "/work/scikitplot/cexternals/_numcpp" \
		--update-hash
	@bash ./maint_tools/vendor_repo.sh \
		--target-dir "/work/scikitplot/externals/_seaborn" \
		--update-hash
	@bash ./maint_tools/vendor_repo.sh \
		--target-dir "/work/scikitplot/cexternals/_astropy" \
		--update-hash
