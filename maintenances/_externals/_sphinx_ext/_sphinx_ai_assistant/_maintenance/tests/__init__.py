# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Tests of the HF Spaces proxy's release tooling (``../../_hf_spaces_proxy/``).

Importing this package registers the tooling as the package
``_hf_spaces_proxy``, the way ``python -I gate.py <gate>`` does for a release
operator: the runtime proxy folder and its maintenance mirror as one package.
It is done here rather than in a ``conftest.py`` because Python imports a
package before any of its modules, so it holds under ``--noconftest`` and when
a run also collects other trees' tests.
"""

from ._paths import TOOLING_ROOT, bootstrap

bootstrap().register(TOOLING_ROOT)
