# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
CI runners of the HF Spaces proxy (the live Redis chaos suite).

Run a runner through the proxy's bootstrap, never as a file::

    python -I maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/gate.py ci.run_redis_chaos --help

See :mod:`_hf_spaces_proxy.security` for why. The runner's guide, with its
container images and CI fragments, is the maintainer document
``maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/ci/README.md``.
"""
