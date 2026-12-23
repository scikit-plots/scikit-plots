"""
Where answers are kept, written as words: ``github``, ``sqlite``, ``/srv/feedback``.

One word is enough for a usual site. The rule for names, and the platforms, are in
:mod:`._stores`; this module turns a word into the storage target that the service
reads. A target can still be written out as an object, for what a word cannot say.

Notes
-----
**User notes.** The first place is the main one. An answer is accepted when it is
there. What comes after it depends on what it is:

- A **Git platform** is a copy of the main repository. The service does not write to
  it: each answer is a proposal that a person merges, and nobody wants to merge it
  twice. The main repository fills its copies itself, with ``git push``:
  https://github.com/scikit-plots/scikit-plots/blob/main/maintenances/_externals/_sphinx_ext/_notes/STORAGE.md
- A **database, a folder or another service** gets each answer along with the main
  place, within a few seconds or not at all.

Examples
--------
>>> places = read_places("github, gitlab", site="https://github.com/lab/course")
>>> [target["repo"] for target in places.targets]
['lab/course-feedback']
>>> [store.label for store in places.repositories]
['GitHub: lab/course-feedback', 'GitLab: lab/course-feedback-backup']
"""

from __future__ import annotations

import re
from collections import Counter
from typing import NamedTuple

from ._stores import PLATFORMS, SITE, Store, StoreError, stores

#: Where each API begins on a server of one's own, after the address of the server.
_OWN_API = {"github": "/api/v3", "gitlab": "/api/v4"}
#: A word for the platforms, or for the repository of the site.
_GIT_RE = re.compile(rf"(?:{'|'.join([*PLATFORMS, SITE])})(?=[:@]|\Z)")
#: Platforms that the service can open a proposal on.
_WRITTEN = frozenset({"github", "gitlab", "bitbucket"})


class Places(NamedTuple):
    """
    What the words of one site say.

    Attributes
    ----------
    targets : list of dict
        What the service writes to, the main place first.
    repositories : tuple of Store
        The main repository and its copies, when the main place is one on a Git
        platform.
    """

    targets: list
    repositories: tuple[Store, ...]


def read_places(places=None, *, site="") -> Places:
    """
    Read where the answers of one site are kept.

    Parameters
    ----------
    places : str or list, optional
        Words, or one text with commas between them. The first is the main place.

        - ``github``, ``gitlab``, ``bitbucket``: the repository
          ``<owner>/<site>-feedback`` there, with a folder for each channel;
        - ``github:lab``, ``github:lab/answers``,
          ``gitlab:https://git.example.org/lab/answers``: another owner, this
          repository, this repository on a server of one's own;
        - ``site@main:docs/_feedback/{channel}``: a folder in the repository of the
          site. Any repository can have a branch and a folder like this;
        - ``sqlite``, ``sqlite:/srv/feedback.sqlite3``: a database file;
        - ``/srv/feedback``: a folder on this server, under Git;
        - ``https://ingest.example.org/v1/events``: another service;
        - a dictionary: a target that is written out.

        By default the platform of the site.
    site : str, optional
        The address of the repository of the site, ``https://github.com/lab/course``.
        A place that is named after the site needs it.

    Returns
    -------
    Places

    Raises
    ------
    StoreError
        When a word is none of these, or a copy has nothing that it could copy.

    See Also
    --------
    _stores.stores : The rule for names.
    """
    if isinstance(places, str):
        places = [place.strip() for place in places.split(",")]
    if places is None:
        places = [store.platform for store in stores("feedback", site=site)]
    if not isinstance(places, (list, tuple)) or not places:
        raise StoreError("name at least one place")
    words = [place for place in places if _is_git(place)]
    repositories = stores("feedback", words, site=site) if words else ()
    if len(repositories) > _is_git(places[0]):
        _check_copies(places[0], repositories)
    targets, numbers = [], Counter()
    for index, place in enumerate(places):
        if isinstance(place, dict):
            targets.append(place)
            continue
        if _is_git(place) and index:
            continue
        target = (
            _of_store(repositories[0], place.startswith(SITE))
            if _is_git(place)
            else _elsewhere(place)
        )
        target["role"] = "mirror" if index else "primary"
        numbers[target["id"]] += 1
        if numbers[target["id"]] > 1:
            target["id"] += f"-{numbers[target['id']]}"
        targets.append(target)
    return Places(targets, repositories)


def _check_copies(main, repositories):
    """Refuse copies of something that Git cannot copy as a whole."""
    copy = repositories[-1].label
    if not _is_git(main):
        raise StoreError(
            f"{copy} is a copy that the main place fills with Git, and the main place "
            "is no repository on a Git platform"
        )
    if main.startswith(SITE):
        raise StoreError(
            "a folder in the repository of the site is copied with that repository; "
            f"for {copy}, feedback needs a repository of its own"
        )


def _is_git(place) -> bool:
    """Tell whether a word names a repository on a Git platform."""
    return isinstance(place, str) and bool(_GIT_RE.match(place.strip()))


def _of_store(store, of_the_site) -> dict:
    """Return the target for a repository, or for a folder in the one of the site."""
    if store.platform not in _WRITTEN:
        raise StoreError(
            f"answers cannot be proposed on {PLATFORMS[store.platform].label}; it can "
            "be a copy, after the main place"
        )
    if of_the_site and not store.folder:
        raise StoreError(
            f"say in which folder of the site, for example {SITE}@main:docs/_feedback/"
            "{channel}"
        )
    target = {
        "id": store.platform,
        "label": store.label,
        "provider": store.platform,
        "repo": store.repository,
        "branch": store.branch,
        "paths": {"feedback": store.folder or "{channel}"},
    }
    if store.server:
        target["api_url"] = store.server + _OWN_API[store.platform]
    return target


def _elsewhere(place) -> dict:
    """Return the target for a database, a folder or another service."""
    text = place.strip() if isinstance(place, str) else ""
    if re.match(r"https?://", text):
        # Without encryption only inside a network, and only when it is written so.
        plain = {"allow_http": True} if text.startswith("http://") else {}
        return {"id": "webhook", "provider": "webhook", "url": text, **plain}
    if text == "sqlite" or text.startswith("sqlite:"):
        database = text.partition(":")[2] or "feedback.sqlite3"
        return {"id": "sqlite", "provider": "sqlite", "database": database}
    if text.startswith("/") or re.match(r"[A-Za-z]:[\\/]", text):
        return {
            "id": "git",
            "provider": "git",
            "repository_path": text,
            "paths": {"feedback": "{channel}"},
        }
    raise StoreError(
        f"{place!r} is not a place; write one of {', '.join(sorted(_WRITTEN))}, "
        f"{SITE}@main:<folder>, sqlite:<file>, a folder that begins with /, or an "
        "https:// address"
    )
