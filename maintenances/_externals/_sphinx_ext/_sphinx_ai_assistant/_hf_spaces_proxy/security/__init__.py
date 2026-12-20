# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Release gates of the HF Spaces proxy.

Each module is a release gate or one of its stages; the modules import each
other relatively. Run a gate through the proxy's bootstrap, never as a file::

    python -I maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/gate.py security.verify_release_gate --help

Notes
-----
**Developer.** These modules are maintainer tooling: the library does not
install them and the Space image does not copy them; they run from a source
checkout. The bootstrap ``../gate.py`` registers the runtime proxy folder
(``scikitplot/.../_hf_spaces_proxy``, which holds ``_space``) and this
maintenance folder as one package, ``_hf_spaces_proxy``, and starts the gate
by module name, so ``python -I`` stays hermetic (nothing is added to
``sys.path``). ``_runtime.py`` is where a gate finds either folder.

``README.md`` beside these modules maps every gate to its guide; the gates'
tests are in ``../../_maintenance/tests/security/``.
"""
