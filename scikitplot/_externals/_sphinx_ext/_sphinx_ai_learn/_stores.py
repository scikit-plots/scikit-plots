# scikitplot/_externals/_sphinx_ext/_sphinx_feedback/_stores.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Where the files of a documentation site are kept: names, defaults and copies.

The repository of a site holds its texts and records. Files that would make it
grow for ever have a repository of their own for each kind, named after the
site::

    scikit-plots/learn                  the site
    scikit-plots/learn-feedback         what its readers answered
    scikit-plots/learn-audio            its recordings
    scikit-plots/learn-audio-backup     a copy, on this platform or on another

Notes
-----
**User notes.** A place is one word, such as ``"github"``; the name of the
repository follows from the site. Two or more places are a list: the first one
is the main place, the others are copies. :func:`stores` lists every way to
write a place.

**Developer notes.** Pure functions: no network, no files, nothing guessed. The
rules, and what they were made from:
https://github.com/scikit-plots/scikit-plots/blob/main/maintenances/_externals/_sphinx_ext/_notes/STORAGE.md

This is the file to change. AI Learn and the proxy, which are used without page
feedback, carry equal copies; ``_space/_utils/sync_page_feedback_runtime.py`` of the
proxy writes them, and a test compares them.

Examples
--------
>>> main, copy = stores(
...     "audio", ["github", "huggingface"], site="https://github.com/lab/course"
... )
>>> main.repository, copy.repository
('lab/course-audio', 'lab/course-audio-backup')
>>> main.address("audio/ab/talk.mp3")
'https://raw.githubusercontent.com/lab/course-audio/main/audio/ab/talk.mp3'
"""

from __future__ import annotations

import ipaddress
import re
from collections import Counter
from dataclasses import dataclass, replace
from typing import NamedTuple
from urllib.parse import urlsplit

#: The kinds of files, and what their endings say about them.
KINDS = {
    "document": {
        "pdf": "application/pdf",
        "md": "text/markdown",
        "rst": "text/x-rst",
        "txt": "text/plain",
    },
    "image": {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "webp": "image/webp",
        "svg": "image/svg+xml",
    },
    "audio": {
        "mp3": "audio/mpeg",
        "m4a": "audio/mp4",
        "ogg": "audio/ogg",
        "flac": "audio/flac",
        "wav": "audio/wav",
    },
    "video": {"mp4": "video/mp4", "webm": "video/webm"},
}


class Platform(NamedTuple):
    """
    A platform with repositories.

    ``raw`` is the address of a file, ``web`` of the page of a repository. ``own`` is
    the address of a file on a server of one's own, or "" when there are none.
    """

    label: str
    host: str
    raw: str
    web: str
    own: str = ""


#: Platforms that have a short name. Each one was tried with a sound and a film
#: from a page of another site; the results stand beside the rules.
PLATFORMS = {
    "github": Platform(
        "GitHub",
        "github.com",
        "https://raw.githubusercontent.com/{repository}/{branch}/{path}",
        "https://github.com/{repository}",
        "{server}/{repository}/raw/{branch}/{path}",
    ),
    "gitlab": Platform(
        "GitLab",
        "gitlab.com",
        "https://gitlab.com/{repository}/-/raw/{branch}/{path}",
        "https://gitlab.com/{repository}",
        "{server}/{repository}/-/raw/{branch}/{path}",
    ),
    "codeberg": Platform(
        "Codeberg",
        "codeberg.org",
        "https://codeberg.org/{repository}/raw/branch/{branch}/{path}",
        "https://codeberg.org/{repository}",
    ),
    "bitbucket": Platform(
        "Bitbucket",
        "bitbucket.org",
        "https://bitbucket.org/{repository}/raw/{branch}/{path}",
        "https://bitbucket.org/{repository}",
    ),
    "huggingface": Platform(
        "Hugging Face",
        "huggingface.co",
        "https://huggingface.co/datasets/{repository}/resolve/{branch}/{path}",
        "https://huggingface.co/datasets/{repository}",
    ),
}
#: Shows films, and gives no file back: a film on it needs a store as well.
PLAYER = "youtube"
#: The repository of the site itself, for a few small things.
SITE = "site"
#: Platforms whose free accounts have room for many recordings.
_ROOM_FOR_AUDIO = frozenset({"github", "gitlab", "huggingface"})

#: The strictest of the platforms, Hugging Face, takes no longer name.
_MAX_NAME = 96
_NAME_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?\Z")
_BRANCH_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,127}\Z")
_FOLDER_RE = re.compile(r"(?:/|\.\.?/)[A-Za-z0-9._/-]*\Z")
_PLACE_RE = re.compile(r"([a-z]+)(?::([^@\s]+))?(?:@([^\s:]+)(?::(\S+))?)?\Z")
#: A folder in a repository; ``{channel}`` and ``{site_id}`` are filled in later.
_INNER_FOLDER_RE = re.compile(
    r"(?!.*(?:/|\A)\.\.?(?:/|\Z))[A-Za-z0-9._{][A-Za-z0-9._/{}-]*(?<!/)\Z"
)
_PATH_RE = re.compile(r"([a-z]+)/([0-9a-f]{2})/(\2[0-9a-f]{62})\.([a-z0-9]+)\Z")


class StoreError(ValueError):
    """A place or a path that cannot be used, with what to write instead."""


@dataclass(frozen=True)
class Store:
    """
    One place for the files of one kind.

    Attributes
    ----------
    kind : str
        A key of :data:`KINDS`, or another word that names a repository.
    role : str
        ``"main"``, ``"copy"``, or ``"player"`` for a place that shows films
        and keeps no file for the site.
    platform : str
        A key of :data:`PLATFORMS`, :data:`PLAYER`, ``"address"`` or
        ``"folder"``.
    template : str
        The address of a file, with ``{path}``. A folder is relative to the
        root of the site. Empty for a player.
    repository : str
        ``owner/name``; empty when the place is not a repository.
    branch, folder : str
        Where in the repository. Both are empty when the place is none; the folder
        is empty when the files are at the top.
    server : str
        ``https://host`` when the repository is on a server of one's own.
    """

    kind: str
    role: str
    platform: str
    template: str = ""
    repository: str = ""
    branch: str = ""
    folder: str = ""
    server: str = ""

    def address(self, path: str) -> str:
        """Return where the file at *path* is; see :func:`file_path`."""
        return self.template.replace("{path}", path)

    @property
    def label(self) -> str:
        """The place in words, for a message or a link."""
        if self.server:
            return self.web
        if self.platform in PLATFORMS:
            return f"{PLATFORMS[self.platform].label}: {self.repository}"
        if self.platform == PLAYER:
            return "YouTube"
        return self.template.replace("{path}", "")

    @property
    def web(self) -> str:
        """The page of the repository, or ""."""
        known = PLATFORMS.get(self.platform)
        if self.server:
            return f"{self.server}/{self.repository}"
        return known.web.format(repository=self.repository) if known else ""


def file_path(kind: str, digest: str, ending: str) -> str:
    """
    Return the path of a file, made from its content.

    Parameters
    ----------
    kind : str
        A key of :data:`KINDS`.
    digest : str
        The SHA-256 of the content, 64 lower-case hexadecimal digits.
    ending : str
        One of the endings of the kind, without a dot.

    Returns
    -------
    str
        ``<kind>/<first two digits>/<digest>.<ending>``

    Raises
    ------
    StoreError
        When the parts do not make a path.

    Notes
    -----
    The same content has the same path in every place. So storing it twice
    changes nothing, a copy can be compared by name, and a changed file is a new
    one: nothing that a page names is ever replaced.

    Examples
    --------
    >>> file_path("audio", "ab" * 32, "mp3")[:16]
    'audio/ab/abababa'
    """
    path = f"{kind}/{digest[:2]}/{digest}.{ending}"
    split_path(path)
    return path


def split_path(path: str) -> tuple[str, str, str]:
    """
    Return the kind, the SHA-256 and the ending of a path of :func:`file_path`.

    Raises
    ------
    StoreError
        For any other text, also one that leads out of the store.
    """
    match = _PATH_RE.match(path) if isinstance(path, str) else None
    if not match or match.group(4) not in KINDS.get(match.group(1), {}):
        raise StoreError(
            "a file in a store is named <kind>/<two digits>/<sha256>.<ending>, "
            "for example audio/ab/ab12….mp3"
        )
    kind, _short, digest, ending = match.groups()
    return kind, digest, ending


def site_repository(site: str) -> tuple[str, str]:
    """
    Return the platform and the repository that the address of a site names.

    Parameters
    ----------
    site : str
        The page of the repository, ``https://github.com/lab/course``, or
        ``lab/course`` when the platform does not matter.

    Returns
    -------
    platform, repository : str
        The platform is "" when the address names none, or an own server.

    Raises
    ------
    StoreError
        When the text names no repository.

    Examples
    --------
    >>> site_repository("https://gitlab.com/lab/group/course.git")
    ('gitlab', 'lab/group/course')
    """
    text = str(site or "").strip().rstrip("/")
    platform = ""
    if "://" in text:
        parts = urlsplit(text)
        text = parts.path.strip("/")
        for key, known in PLATFORMS.items():
            if parts.hostname == known.host:
                platform = key
        if platform == "huggingface":
            text = re.sub(r"\A(?:spaces|datasets)/", "", text)
    text = text[: -len(".git")] if text.endswith(".git") else text
    try:
        return platform, _repository(platform, text)
    except StoreError as exc:
        raise StoreError(
            "site: write the address of the repository of the site, for example "
            "https://github.com/lab/course"
        ) from exc


def _repository(platform: str, text: str) -> str:
    """Return ``owner/name`` when every platform would accept it."""
    parts = text.split("/")
    # Only GitLab has groups in groups. An own server may be one.
    slashes = range(1, 8 if platform in {"gitlab", ""} else 2)
    if text.count("/") not in slashes or any(
        len(part) > _MAX_NAME
        or not _NAME_RE.match(part)
        or "--" in part
        or ".." in part
        for part in parts
    ):
        raise StoreError(f"{text!r} is not the name of a repository")
    return text


def default_places(kind: str, platform: str) -> tuple[str, ...]:
    """
    Return the places of *kind* for a site on *platform* that names none.

    Notes
    -----
    Everything stays on the platform of the site, where its people have an
    account already, with two exceptions. A film needs a player and more room
    than a Git repository has. Recordings go to Hugging Face when the platform
    gives a free account less than a few gigabytes.
    """
    if kind == "video":
        return (PLAYER, "huggingface")
    if kind == "audio" and platform and platform not in _ROOM_FOR_AUDIO:
        return ("huggingface",)
    return (platform,) if platform else ()


def _is_near(host: str) -> bool:
    """Tell whether *host* is this computer or an address of a local network."""
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_private
    except ValueError:
        return False


def _is_safe(text: str) -> bool:
    """Tell whether nobody can read along on the way to an address."""
    try:
        parts = urlsplit(text)
        port_is_a_number = parts.port is None or parts.port > 0
    except ValueError:
        return False
    secure = parts.scheme == "https" or (
        parts.scheme == "http" and _is_near(parts.hostname or "")
    )
    return bool(
        secure
        and port_is_a_number
        and parts.hostname
        and parts.username is None
        and not parts.fragment
        and not re.search(r"[{}\s\"'<>\\]", text)
    )


def _address(text: str) -> str:
    """Return the address of a store on any other server."""
    if text.count("{path}") != 1 or not _is_safe(text.replace("{path}", "")):
        raise StoreError(
            f"{text!r}: write an https:// address with {{path}} where the name of "
            "the file belongs, for example https://media.example.org/{path}"
        )
    return text


def _own_server(platform: str, address: str) -> tuple[str, str]:
    """Return the server and the repository that an address names."""
    known, parts = PLATFORMS[platform], urlsplit(address)
    if not known.own:
        raise StoreError(f"there is one {known.label}; write {platform}:<owner>/<name>")
    if not _is_safe(address) or parts.query:
        raise StoreError(
            f"{address!r}: write the https:// address of the page of the repository"
        )
    server = "" if parts.hostname == known.host else f"{parts.scheme}://{parts.netloc}"
    return server, parts.path.strip("/")


def stores(kind: str, places=None, *, site: str = "") -> tuple[Store, ...]:
    """
    Return where the files of one kind are, the main place first.

    Parameters
    ----------
    kind : str
        ``"audio"``; the name of the repository ends in it.
    places : str or sequence of str, optional
        One or more of

        - ``"github"``, ``"gitlab"``, ``"codeberg"``, ``"bitbucket"``,
          ``"huggingface"``: the repository is named after the site;
        - ``"huggingface:lab"``: the same name, but of the owner ``lab``;
        - ``"github:lab/sounds"``: this repository;
        - ``"gitlab:https://git.example.org/lab/sounds"``: this repository on a
          server of one's own, GitLab or GitHub Enterprise;
        - ``"site"``: the repository of the site itself;
        - any of these with a branch, ``"github@files"``, and a folder,
          ``"site@main:docs/_feedback"``; the default is ``main``;
        - ``"youtube"``, for films;
        - ``"https://media.example.org/{path}"``: any other server or cloud;
        - ``"/_static/media/"`` or ``"../media/"``: a folder, from the root of the
          site; for a site that is read from a disk or without a network.

        By default :func:`default_places`.
    site : str, optional
        See :func:`site_repository`. Needed when a name follows from it.

    Returns
    -------
    tuple of Store
        A player if there is one, the main place, and its copies, in the order
        given.

    Raises
    ------
    StoreError
        When a place cannot be read, is not possible for the kind, or is there
        twice.

    Examples
    --------
    The second word is the copy, on the same platform or on another one:

    >>> [s.repository for s in stores("image", ["gitlab", "gitlab"], site="lab/a")]
    ['lab/a-image', 'lab/a-image-backup']
    """
    platform = site_repository(site)[0] if site else ""
    if places is None:
        places = default_places(kind, platform)
        if not places:
            raise StoreError(
                f"{kind}: name a place; there is no default for a site on an own server"
            )
    if isinstance(places, str):
        places = [places]
    result, copies = [], Counter()
    for text in places:
        if not isinstance(text, str) or not text.strip():
            raise StoreError(f"{kind}: a place is a text such as 'github'")
        role = "copy" if any(store.role == "main" for store in result) else "main"
        try:
            store = _place(kind, role, text.strip(), site, copies)
        except StoreError as exc:
            raise StoreError(f"{kind}: {exc}") from None
        same = {(other.platform, other.template) for other in result}
        if (store.platform, store.template) in same:
            raise StoreError(
                f"{kind}: {store.label} is there twice; a copy is somewhere else"
            )
        result.append(store)
    if not result:
        raise StoreError(f"{kind}: name at least one place")
    return tuple(result)


def _place(kind: str, role: str, text: str, site: str, copies: Counter) -> Store:
    """Read one place. *copies* counts the copies that were named after the site."""
    if re.search(r"://[^/\s]*@", text):
        # Without the address: a message may end in a log.
        raise StoreError("an address must not hold a name or a password")
    if re.match(r"[a-z]+://", text):
        return Store(kind, role, "address", _address(text))
    if _FOLDER_RE.match(text):
        return Store(kind, role, "folder", text.rstrip("/") + "/{path}")
    if text == PLAYER:
        if kind != "video":
            raise StoreError("YouTube keeps films only")
        return Store(kind, "player", PLAYER)
    match = _PLACE_RE.match(text)
    platform, name, branch, folder = match.groups() if match else ("", *[None] * 3)
    if platform not in PLATFORMS and (platform, name) != (SITE, None):
        raise StoreError(
            f"{text!r} is not a place; write one of {', '.join(PLATFORMS)}, {SITE}, "
            "an address with {path}, or a folder that begins with / or ../"
        )
    server = ""
    if platform == SITE:
        platform, name = site_repository(site) if site else ("", "")
        if not platform:
            raise StoreError(
                f"{text!r} is the repository of the site; give its address as 'site'"
            )
    elif name and "://" in name:
        server, name = _own_server(platform, name)
    elif not name or "/" not in name:
        name = _named_after(site, kind, platform, name)
        if role == "copy":
            copies[platform, name] += 1
            number = copies[platform, name]
            name += "-backup" if number == 1 else f"-backup-{number}"
    return _in_repository(
        Store(kind, role, platform, "", name, branch or "main", folder or "", server)
    )


def _in_repository(store: Store) -> Store:
    """Check a repository, its branch and its folder. Add the address of its files."""
    _repository(store.platform, store.repository)
    branch, folder = store.branch, store.folder
    if not _BRANCH_RE.match(branch) or ".." in branch or branch.endswith("/"):
        raise StoreError(f"{branch!r} is not the name of a branch")
    if folder and not _INNER_FOLDER_RE.match(folder):
        raise StoreError(f"{folder!r} is not a folder in a repository")
    known = PLATFORMS[store.platform]
    template = known.own if store.server else known.raw
    for word, value in (
        ("{server}", store.server),
        ("{repository}", store.repository),
        ("{branch}", branch),
        ("{path}", f"{folder}/{{path}}" if folder else "{path}"),
    ):
        template = template.replace(word, value)
    return replace(store, template=template)


def _named_after(site, kind, platform, owner):
    """Return the name of a repository that follows from the one of the site."""
    if not site:
        raise StoreError(
            f"{platform!r} is named after the site; give its address as 'site', or "
            f"write {platform}:<owner>/<name>"
        )
    own, _slash, short = site_repository(site)[1].rpartition("/")
    owner = owner or own
    if "/" in owner and platform != "gitlab":
        raise StoreError(f"only GitLab has groups in groups; write {platform}:<owner>")
    return f"{owner}/{short}-{kind}"


def media_stores(setting) -> dict[str, tuple[Store, ...]]:
    """
    Read the setting ``ai_learn_media_store``.

    Parameters
    ----------
    setting : dict
        ``site``, and for each kind of :data:`KINDS` its places. With a site,
        a kind that is not named has its default places.

    Returns
    -------
    dict
        The stores of each kind that has some.

    Raises
    ------
    StoreError
        When the setting cannot be used.

    Examples
    --------
    >>> found = media_stores({"site": "https://github.com/lab/course"})
    >>> [store.label for store in found["video"]]
    ['YouTube', 'Hugging Face: lab/course-video']
    """
    if not isinstance(setting, dict):
        raise StoreError("write a dictionary, for example {'audio': 'github'}")
    unknown = sorted(str(key) for key in set(setting) - {"site", *KINDS})
    if unknown:
        raise StoreError(
            f"{', '.join(unknown)}: write site, or one of {', '.join(KINDS)}"
        )
    site = setting.get("site", "")
    if site and not site_repository(site)[0]:
        # The defaults need a platform; without one, only what is named counts.
        return {
            kind: stores(kind, setting[kind], site=site)
            for kind in KINDS
            if kind in setting
        }
    return {
        kind: stores(kind, setting.get(kind), site=site)
        for kind in KINDS
        if site or kind in setting
    }
