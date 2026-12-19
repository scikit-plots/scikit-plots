# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Release gates of the HF Spaces proxy.

Each module is a release gate or one of its stages; the modules import each
other relatively. Run a gate through the proxy's bootstrap, never as a file::

    python -I _hf_spaces_proxy/gate.py security.verify_release_gate --help

Notes
-----
**Developer.** These modules are not copied into the Docker image; they run
from a checkout or an installed copy. ``gate.py`` registers the proxy folder
as the package ``_hf_spaces_proxy`` by its path and starts the gate by module
name, so ``python -I`` stays hermetic (nothing is added to ``sys.path``).
"""
