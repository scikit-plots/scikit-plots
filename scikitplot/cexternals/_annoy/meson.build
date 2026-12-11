## scikitplot/cexternals/_annoy/meson.build

######################################################################
## cython tree
######################################################################

# Copy the main "__init__.py"|"*.pxd" files to the build dir (needed for Cython)
# Need for Cython cimports across subpackages to work, i.e. avoid errors like
# relative cimport from non-package directory is not allowed
_annoy_cython_tree = [
  _root_cython_tree,
  fs.copyfile('__init__.py'),  # Ensure __init__.py is copied early
  fs.copyfile('__init__.pyi'),  # Cython definition file for C/C++ code
  fs.copyfile('annoylib.pyi'),
]

# pkg_dir = join_paths(py.get_install_dir(), 'scikitplot', 'cexternals', '_annoy')
# install_subdir('_repr_html', install_dir: join_paths(pkg_dir, '_repr_html'))


######################################################################
## Include the headers directories
######################################################################

# include_directories for Specific Subfolders
_annoy_inc_dir = [
  # 'here/include',
  # 'include',
  'src',
]

######################################################################
## Define include_directories for Source and Header files
######################################################################

# Use the include directory in your build setup
# Specify Include directories where your headers are located
# include_directories(header) -> static_library(mix), library(mix), declare_dependency(mix)
inc_dir_annoy = include_directories(_annoy_inc_dir)

######################################################################
## Define dependencies and Compiler Flags
# meson introspect ./build/cp311/ --dependencies
# meson introspect ./build/cp311/ --buildoptions | grep python
######################################################################

_env = environment()

# --------------------------------------------------------------------
# Dependencies
# --------------------------------------------------------------------

dep_list = dep_all
# dep_list += [dep_annoy]

if host_machine.system() != 'windows'
  readline_dep = cc.find_library('readline', required: false)
  if readline_dep.found()
    dep_list += [readline_dep]
  endif
endif

# https://mesonbuild.com/Release-notes-for-0-62-0.html#d-features-in-declare_dependency
foreach name : ['lua', 'lua53', 'lua5.3', 'lua-5.3']
  dep_lua = dependency(name, version: '>=5.1', required: false)
  if dep_lua.found()
	  dep_list += [dep_lua]
    break
  # else
  #   dep_lua = disabler()
  endif
endforeach

if not dep_lua.found()
  # error('Lua could not be found!')
  message(
    '\n' +
    BLUE + '[INFO]' + RESET +
    'Lua could not be found!'
  )
endif

# --------------------------------------------------------------------
# Threads: option `annoy-threads` (meson.options), default false
#
# What it does
#   Defines ANNOYLIB_MULTITHREADED_BUILD for the Annoy sources and links the
#   platform's thread library. annoylib.h then selects
#   AnnoyIndexMultiThreadedBuildPolicy, and build(n_trees, n_jobs=N) builds
#   the trees on N threads. Without the macro the single-threaded policy is
#   selected and n_jobs is accepted and has no effect.
#
# How a user chooses at run time (one binary serves all three)
#   SKPLT_ANNOY_THREADS=auto    N threads when n_jobs=N > 1 is asked for and
#                               this option was on; otherwise one (default)
#   SKPLT_ANNOY_THREADS=single  always one thread
#   SKPLT_ANNOY_THREADS=multi   n_jobs honoured, -1 is every CPU; an error
#                               when this option was off
#   The rule lives in scikitplot/annoy/_threads.py. With one thread the index
#   and its saved file are the same whether this option was on or off.
#
# How to turn it on
#   pip install . -Csetup-args=-Dannoy-threads=true
#   meson setup build -Dannoy-threads=true
#   The partial distribution scikit-plots-annoy (libs/annoy) has the same
#   switch as the environment variable SKPLT_BUILD_THREADS=1. Keep the two
#   defaults equal: libs/_tools/tests/test_generate.py checks that they are.
#
# Emscripten (Pyodide, JupyterLite) has one thread; starting a second one
# fails at run time, so the option is refused there at configure time.
#
# The two variables below are also used by scikitplot/annoy/_annoy/meson.build
# (the Cython binding), which is configured after this file.
# --------------------------------------------------------------------
annoy_threads_cpp_args = []
annoy_threads_deps = []
if get_option('annoy-threads')
  if host_machine.system() == 'emscripten'
    error('-Dannoy-threads=true cannot be honoured for Emscripten: the target has one thread. Leave the option at false.')
  endif
  annoy_threads_cpp_args += ['-DANNOYLIB_MULTITHREADED_BUILD']
  annoy_threads_deps += [dependency('threads')]
  message('scikitplot.annoy: multithreaded build compiled in (annoy-threads=true)')
endif

## ⚠️ Automatically handle internally
## AVX, AVX2, AVX-512, and a generic fallback.
## annoy-simd-cp313-win_amd64.whl → AVX baseline
## annoy-simd-cp313-win_amd64_avx512.whl → HPC optimized
## Optional AVX/AVX512 optimizations
## Check AVX512 first: if the CPU supports it, only the AVX512 block runs.
## Use elif: ensures AVX block is skipped if AVX512 was already applied.
## This avoids duplicate template instantiations, fixing the redefinition errors.
# if cc.has_argument('-mavx512f')
#   extra_compile_args += [
#     '-mavx512f',
#     '-DANNOYLIB_USE_AVX512',
#   ]
# elif cc.has_argument('-mavx2')
#   extra_compile_args += [
#     '-mavx2',
#     '-DANNOYLIB_USE_AVX',
#   ]
# elif cc.has_argument('-mavx')
#   extra_compile_args += [
#     '-mavx',
#     '-DANNOYLIB_USE_AVX',
#   ]
# else
#   message('⚠️ No SIMD acceleration available, falling back to scalar mode')
# endif

# Make sure we have the right definition when compiling as a shared library on Windows.
# if get_option('default_library') != 'static' and host_machine.system() == 'windows'
# 	add_project_arguments('-DLUA_BUILD_AS_DLL', language: 'c')
# 	extra_compile_args += [ '-DLUA_BUILD_AS_DLL' ]
# endif

# --------------------------------------------------------------------
# Distance kernels: NumPy's run-time CPU dispatch
# --------------------------------------------------------------------
# NumPy's model, end to end. The module itself is compiled for the CPU
# baseline (meson_cpu -Dcpu-baseline, default min). The float32 distance
# kernels (src/annoy_kernels.dispatch.c, NumPy's universal intrinsics) are
# compiled once more for every dispatch target below that -Dcpu-dispatch
# (default max) enables and the compiler supports, and the module picks the
# best one for the running CPU at import (src/annoy_kernels.c). Targets of
# another architecture, or already in the baseline, are skipped by
# multi_targets(), so one list serves every host; per architecture it runs
# from the highest interest down, as multi_targets() requires.
#   x86_64: X86_V4 (AVX-512), X86_V3 (AVX2+FMA)     ppc64le: VSX4..VSX2
#   s390x: VXE2..VX                                  arm: ASIMD, NEON
# The meson log lists the enabled targets ("Generating multi-targets for
# annoy_kernels.dispatch.h"); the module reports the chosen one in
# __cpu_targets_info__. ANNOYLIB_RUNTIME_DISPATCH routes annoylib.h's float32
# specializations through them (see annoylib.h, "Run-time dispatch").
annoy_kernels_mtargets = mod_features.multi_targets(
  'annoy_kernels.dispatch.h',
  'src/annoy_kernels.dispatch.c',
  dispatch: [
    X86_V4, X86_V3,
    VSX4, VSX3, VSX2,
    VXE2, VXE, VX,
    ASIMD, NEON,
  ],
  baseline: CPU_BASELINE,
  prefix: 'NPY_',
  include_directories: [inc_dir_annoy, npy_cpu_inc],
  dependencies: [dep_py, dep_np],
)
annoy_kernels_lib = static_library(
  'skplt_annoy_kernels',
  'src/annoy_kernels.c',
  include_directories: [inc_dir_annoy, npy_cpu_inc, include_directories('.')],
  dependencies: [dep_py, dep_np],
  link_with: [
    annoy_kernels_mtargets.static_lib('skplt_annoy_kernels_mtargets'),
    npy_cpu_lib,
  ],
  gnu_symbol_visibility: 'hidden',
  install: false,
)
annoy_dispatch_cpp_args = ['-DANNOYLIB_RUNTIME_DISPATCH']

annoy_core_sources = [
  # 'src/annoyluamodule.cc',  # (Lua binding)
  'src/annoymodule.cc',  # (Python binding)
]

# Linking static target scikitplot/cexternals/_annoy/libannoycore.a
# Installed for C++ consumers; self-contained, so it keeps the compile-time
# kernel choice (no ANNOYLIB_RUNTIME_DISPATCH, which would need the
# uninstalled kernels library). Not linked into the Python extension.
# https://github.com/numpy/numpy/blob/27b26e9e3f95e8af3611891ccd0ff53f3169cde2/numpy/random/meson.build#L11
annoy_static_lib = static_library(
  'annoycore',
  annoy_core_sources,
  include_directories: inc_dir_annoy,
  dependencies: dep_list + annoy_threads_deps,
  cpp_args: cython_cpp_flags + extra_compile_args + annoy_threads_cpp_args,
  link_args: extra_link_args,
  install: true,
  install_dir: py.get_install_dir() / 'scikitplot/cexternals/_annoy/lib',
  name_prefix: name_prefix_staticlib,
  name_suffix: name_suffix_staticlib,
  # gnu_symbol_visibility: 'hidden',
)

######################################################################
## extension metadata
######################################################################

## Define metadata for shared Cython files '.pyx' extensions targeting both C and C++
## C library, the extension is `.c`, for C++ `.cc`, `.cpp` or `.cxx` are accepted.
## .c → plain C
## .cpp or .cc → C++
## .cxx or .C → also C++ (less common)
annoy_extension_metadata = {
  ## Define Python Module Name
  ## Check: ELF 64-bit LSB shared object, dynamically linked
  # file builddir/scikitplot/cexternals/_annoy/annoylib.so
  'annoylib':  ## Build static `annoylib` Annoy core library (C++)
  {
    # Only module your actual C++/Python/Pybind11 binding sources
    'sources': [                                  # C++ source file with Python/Pybind11 bindings entrypoint
      # 'src/annoyluamodule.cc',  # (Lua binding)
      'src/annoymodule.cc',  # (Python binding)
    ],
    'include_directories': [                      # Include dirs for compilation
      inc_dir_annoy,
      inc_dir_py,
    ],
    'dependencies': dep_list + annoy_threads_deps,  # External libraries and dependencies
    'link_with': [
      # Not annoy_static_lib: it is a second build of this module's own
      # source (src/annoymodule.cc, for C++ consumers of lib/), compiled
      # without ANNOYLIB_RUNTIME_DISPATCH. Linked here it is an ODR hazard,
      # and wasm-ld (Pyodide) pulls its object in: "duplicate symbol:
      # PyInit_annoylib". Every symbol the module needs is in its own object.
      annoy_kernels_lib,                          # run-time dispatched kernels
    ],
    'override_options': [
      # 'cython_language=c',                        # Ensure Cython knows to generate C code
      'cython_language=cpp',                        # Ensure Cython knows to generate C code
      'optimization=3',                           # Optimization level '-O3'
    ],
    'cython_args': cython_cpp_args,
    'c_args': cython_c_flags,                     # Additional C arguments
    'cpp_args': cython_cpp_flags + extra_compile_args + annoy_threads_cpp_args + annoy_dispatch_cpp_args,  # Flat list: nested lists silently drop flags
    'link_args': cython_link_flags + extra_link_args,   # Flat list: same reason
    'install': true,                              # Whether to install the .so file executable after building
    'subdir': 'scikitplot/cexternals/_annoy',     # Path where the module is located
  },
}
# https://mesonbuild.com/Syntax.html#foreach-with-a-dictionary
# Loop over each defined extension and create the corresponding module
foreach ext_name, ext_dict : annoy_extension_metadata
  pyext_module = py.extension_module(
    ext_name,                                                      # The name of the extension module
    ext_dict.get('sources') + _annoy_cython_tree,                   # Sources and dependencies
    include_directories: ext_dict.get('include_directories', []),  # Include directories
    dependencies: ext_dict.get('dependencies', []),                # Additional dependencies if any
    link_with: ext_dict.get('link_with', []),                      # Libraries to link with
    override_options : ext_dict.get('override_options', []),       # Options to override defaults
    cython_args: ext_dict.get('cython_args', []),                  # Use Cython specific arguments if any
    c_args: ext_dict.get('c_args', []),                            # Additional C compilation arguments
    cpp_args: ext_dict.get('cpp_args', []),                        # Additional C++ compilation arguments
    install: ext_dict.get('install', true),                        # Install the .so file this extension module
    subdir: ext_dict.get('subdir', '.'),                           # Subdirectory where the .so file module will be placed
    # install_dir: ext_dict.get('install_dir', '.'),                 # Subdirectory where the .so file module will be installed
  )
endforeach

######################################################################
## Load submodule files
######################################################################

## Load submodule files
# install_subdir(
#   '../',
#   install_dir: py.get_install_dir() / 'scikitplot/cexternals/_annoy',
#   install_tag: 'python-runtime',
# )

######################################################################
## Next
######################################################################

# submodules
# subdir('_memmap')
