# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
CI runners of the HF Spaces proxy (the live Redis chaos suite).

Run a runner through the proxy's bootstrap, never as a file::

    python -I _hf_spaces_proxy/gate.py ci.run_redis_chaos --help

See :mod:`_hf_spaces_proxy.security` for why.
"""
