"""
Synchronize the standalone HF proxy page-feedback runtime mirror.

The authoritative generic feedback backend lives in ``_sphinx_feedback``.
The HF Space proxy is deployed as a standalone Docker context, so it carries a
byte-identical mirror of the server-only contracts/service package.  This helper
is deterministic and idempotent; CI compares the mirror against the source.
"""

from __future__ import annotations

import shutil
from pathlib import Path

HERE = Path(__file__).resolve()
#: ``_hf_spaces_proxy/_space``: the server package the image copies.
SPACE = HERE.parents[1]
#: ``_sphinx_ext``: where the authoritative ``_sphinx_feedback`` lives.
SPHINX_EXT = SPACE.parents[2]
SOURCE = SPHINX_EXT / "_sphinx_feedback"
DEST = SPACE / "_page_feedback"
TOP_LEVEL_FILES = (
    "__init__.py",
    "_contracts.py",
    "_credentials.py",
    "_network.py",
    "_places.py",
    "_routes.py",
    "_stores.py",
)
SERVICE_FILES = (
    "__init__.py",
    "_bitbucket.py",
    "_bitbucket_dc.py",
    "_config.py",
    "_core.py",
    "_custom.py",
    "_forge.py",
    "_git.py",
    "_github.py",
    "_gitlab.py",
    "_sqlite.py",
    "_webhook.py",
    "app.py",
)


#: Also carried by AI Learn, which a site may use without page feedback.
LEARN = SPHINX_EXT / "_sphinx_ai_learn"
LEARN_FILES = ("_credentials.py", "_stores.py")


def sync(source: Path = SOURCE, dest: Path = DEST) -> None:
    """
    Copy the server-only feedback files from ``source`` into ``dest``.

    Parameters
    ----------
    source : pathlib.Path, default=SOURCE
        The authoritative ``_sphinx_feedback`` package.
    dest : pathlib.Path, default=DEST
        The mirror the Space image ships (``_space/_page_feedback``).

    Raises
    ------
    FileNotFoundError
        If ``source`` lacks one of the mirrored files.
    """
    (dest / "_service").mkdir(parents=True, exist_ok=True)
    for name in TOP_LEVEL_FILES:
        shutil.copyfile(source / name, dest / name)
    for name in SERVICE_FILES:
        shutil.copyfile(source / "_service" / name, dest / "_service" / name)


def sync_learn(source: Path = SOURCE, dest: Path = LEARN) -> None:
    """Copy the files that AI Learn shares with page feedback."""
    for name in LEARN_FILES:
        shutil.copyfile(source / name, dest / name)


if __name__ == "__main__":
    sync()
    sync_learn()
