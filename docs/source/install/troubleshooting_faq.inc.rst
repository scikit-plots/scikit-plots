:orphan:

..
  # This file is included. So it needs to be marked as orphan to suppress warnings.

..
  _troubleshooting-install:

Troubleshooting
===============

..
  _cpu-baseline:

``Illegal instruction`` on import, and the CPU a build needs
------------------------------------------------------------

A Python process (or a notebook kernel) that ends with ``Illegal
instruction`` (``SIGILL``, return code ``-4`` in Python, ``132`` in a shell)
while importing scikit-plots ran compiled code built for a newer CPU than
the one it runs on. Wheel tags name the operating system and Python, never
the CPU instructions.

What each build needs:

* **Wheels** need what NumPy's own wheels need: on x86_64 the
  ``x86-64-v2`` level (SSE4.2 and POPCNT, every CPU since about 2009), on
  aarch64 ASIMD, on ppc64le VSX2. Older releases were compiled with
  ``-march=native`` and could need the build machine's AVX-512; upgrade, or
  build from source.
* **A source build** compiles for the same baseline by default, so it can be
  copied to another machine (a Docker image, a cluster node).
* **The fastest local build** uses every feature of the machine that builds
  it. It must only run on that machine, or on one with the same CPU::

      pip install . -Csetup-args=-Dcpu-baseline=native
      # or, for the exact -march=native of GCC and Clang:
      pip install . -Csetup-args=-Dc_args=-march=native -Csetup-args=-Dcpp_args=-march=native

* **A known fleet** of machines can share a fixed level, for example
  x86-64-v3 (AVX2, FMA; Intel Haswell, AMD Zen and newer)::

      pip install . -Csetup-args=-Dcpu-baseline=x86_v3

The build log prints the result as ``CPU Optimization Options`` (the
baseline requested and the features enabled).

To confirm that a crash is this, run the import under an emulated older
CPU; ``132`` is ``SIGILL``, ``0`` is a healthy import::

    sudo apt-get install -y qemu-user
    OPENBLAS_CORETYPE=Nehalem qemu-x86_64 -cpu Nehalem "$(which python)" \
        -c "import scikitplot.cexternals._annoy.annoylib"; echo $?

..
  _matplotlib-version:

Obtaining Matplotlib version
----------------------------

To find out your Matplotlib version number, import it and print the
``__version__`` attribute::

    >>> import matplotlib
    >>> matplotlib.__version__
    '0.98.0'


..
  _locating-matplotlib-install:

:file:`matplotlib` install location
-----------------------------------

You can find what directory Matplotlib is installed in by importing it
and printing the ``__file__`` attribute::

    >>> import matplotlib
    >>> matplotlib.__file__
    '/home/jdhunter/dev/lib64/python2.5/site-packages/matplotlib/__init__.pyc'


..
  _locating-matplotlib-config-dir:

:file:`matplotlib` configuration and cache directory locations
--------------------------------------------------------------

Each user has a Matplotlib configuration directory which may contain a
:external+matplotlib:ref:`matplotlibrc <customizing-with-matplotlibrc-files>` file. To
locate your :file:`matplotlib/` configuration directory, use
:func:`matplotlib.get_configdir`::

    >>> import matplotlib as mpl
    >>> mpl.get_configdir()
    '/home/darren/.config/matplotlib'

On Unix-like systems, this directory is generally located in your
:envvar:`HOME` directory under the :file:`.config/` directory.

In addition, users have a cache directory. On Unix-like systems, this is
separate from the configuration directory by default. To locate your
:file:`.cache/` directory, use :func:`matplotlib.get_cachedir`::

    >>> import matplotlib as mpl
    >>> mpl.get_cachedir()
    '/home/darren/.cache/matplotlib'

On Windows, both the config directory and the cache directory are
the same and are in your :file:`Documents and Settings` or :file:`Users`
directory by default::

    >>> import matplotlib as mpl
    >>> mpl.get_configdir()
    'C:\\Documents and Settings\\jdhunter\\.matplotlib'
    >>> mpl.get_cachedir()
    'C:\\Documents and Settings\\jdhunter\\.matplotlib'

If you would like to use a different configuration directory, you can
do so by specifying the location in your :envvar:`MPLCONFIGDIR`
environment variable -- see
:external+matplotlib:ref:`setting-linux-macos-environment-variables`.  Note that
:envvar:`MPLCONFIGDIR` sets the location of both the configuration
directory and the cache directory.
