"""
What every extension of the private stack does first: one root, no wrong setting.

:func:`check_namespace` keeps one import root per Sphinx application, and
:func:`watch_settings` has the build tell a setting that no extension knows.

The stack is importable under two roots that hold the same code:

- ``scikitplot._externals._sphinx_ext`` -- the copy installed with scikit-plots;
- ``_sphinx_ext`` -- a copy placed on ``sys.path`` by a documentation checkout
  (for example ``docs/source/_sphinx_ext``) for quick local testing.

Loading children from both roots in one application gives two module objects
for one extension: two directive registrations, two config values, two asset
sets. :func:`check_namespace` refuses that before an extension registers
anything.

Notes
-----
**User notes.** Pick one root and use it for every stack entry in
``extensions`` (and for every dotted path you hand to another tool, such as
sphinx-gallery's ``reset_modules``). Other packages that happen to be called
``_sphinx_ext`` -- the documentation's own ``_sphinx_ext.mpl_ext``,
``_sphinx_ext.sklearn_ext`` and ``_sphinx_ext.skplt_ext`` helpers -- are not
part of the stack and are ignored.

**Developer notes.** A dotted name counts as a stack entry only when the
component right after a ``_sphinx_ext`` component is a name the stack declares
(:data:`STACK_MEMBERS`) or used to declare (:data:`RETIRED_MEMBERS`). Matching
the bare ``_sphinx_ext.`` prefix instead treats the documentation's unrelated
helper package as a second root and refuses every build that also uses the
installed stack. The member list is the package's declared registry, not a
directory listing, so the answer does not depend on which optional packages a
given copy happens to contain.

Sphinx passes over a name in ``conf.py`` that nobody registered, and says
nothing. A name that begins like the settings of a loaded extension of the stack
(:data:`SETTING_PREFIXES`) is therefore looked at once, when every extension has
registered its own (:func:`unknown_settings`).
"""

from __future__ import annotations

from difflib import get_close_matches
from types import ModuleType

from sphinx.errors import ExtensionError
from sphinx.util import logging

from . import _CORE_PRIVATE_SUBMODULES, _OPTIONAL_PRIVATE_SUBMODULES

#: Name of the package component that marks a stack root.
NAMESPACE_COMPONENT = "_sphinx_ext"

#: Child packages the stack declares, present on disk or not.
STACK_MEMBERS: frozenset[str] = _CORE_PRIVATE_SUBMODULES | _OPTIONAL_PRIVATE_SUBMODULES

#: Former child packages, mapped to the message that names their replacement.
RETIRED_MEMBERS: dict[str, str] = {
    "youtube_catalog": (
        "youtube_catalog was renamed to _sphinx_youtube_gallery. "
        "Update this extension entry, remove the obsolete youtube_catalog "
        "and collection directories after installing the replacement, "
        "and rebuild with -E."
    ),
    "collection": (
        "collection was renamed to _sphinx_collection. Update this "
        "private extension/import entry, remove the obsolete collection "
        "directory after installing the replacement, and rebuild with -E."
    ),
    "_pydata_sphinx_theme": (
        "The private _pydata_sphinx_theme extension bucket was split by "
        "responsibility: use _sphinx_gallery_grid for gallery-grid and "
        "_pydata_component_list for component-list, remove the obsolete "
        "_pydata_sphinx_theme directory, and rebuild with -E."
    ),
}

#: Attribute on the Sphinx application that records the accepted root.
ROOT_ATTRIBUTE = "_scikitplot_sphinx_extension_root"

#: How the settings of an extension begin, by its module below the stack root.
#: A new setting begins like one of these, or its extension gets a line here.
#: Left out: ``rawfiles``, which is one word and has no beginning to go by.
SETTING_PREFIXES: dict[str, tuple[str, ...]] = {
    "_sphinx_ai_assistant": ("ai_assistant_",),
    "_sphinx_ai_learn": ("ai_learn_",),
    "_sphinx_feedback": ("feedback_",),
    "_sphinx_gallery_grid": ("collection_",),
    "_sphinx_jinja_render": ("index_template_",),
    "_sphinx_llm": ("llms_txt_",),
    "_sphinx_llm.sphinx_llm.docref": ("llms_txt_docref_", "sphinx_llm_"),
    "_sphinx_youtube_gallery": ("youtube_catalog_",),
    "_sphinxcontrib_youtube": ("video_download_",),
}

#: Attribute on the Sphinx application: its settings are already watched.
WATCH_ATTRIBUTE = "_scikitplot_sphinx_settings_watched"

logger = logging.getLogger(__name__)


def split_stack_name(name):
    """
    Split a dotted module name into its stack root and stack member.

    Parameters
    ----------
    name : str
        Dotted module name, for example an entry of ``extensions``.

    Returns
    -------
    tuple of (str, str) or None
        ``(root, member)`` when *name* addresses a declared or retired stack
        member, for example ``("_sphinx_ext", "_sphinx_collection")`` for
        ``"_sphinx_ext._sphinx_collection.setup"``; ``None`` otherwise.

    See Also
    --------
    check_namespace : Uses this split to find the roots in use.

    Notes
    -----
    **Developer notes.** The first ``_sphinx_ext`` component followed by a
    known member wins, so ``a._sphinx_ext.mpl_ext`` is not a stack name while
    ``a._sphinx_ext._sphinx_collection`` is, with root ``a._sphinx_ext``.

    Examples
    --------
    >>> split_stack_name("scikitplot._externals._sphinx_ext._sphinx_gallery_grid")
    ('scikitplot._externals._sphinx_ext', '_sphinx_gallery_grid')
    >>> split_stack_name("_sphinx_ext.mpl_ext.redirect_from") is None
    True
    """
    if not isinstance(name, str):
        return None
    parts = name.split(".")
    for index in range(len(parts) - 1):
        member = parts[index + 1]
        if parts[index] == NAMESPACE_COMPONENT and (
            member in STACK_MEMBERS or member in RETIRED_MEMBERS
        ):
            return ".".join(parts[: index + 1]), member
    return None


def check_namespace(app, root):
    """
    Refuse a second stack root, or a retired member, before registration.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        The application being set up. ``app.config.extensions``,
        ``app.extensions`` and the :data:`ROOT_ATTRIBUTE` attribute are used
        here, and what :func:`watch_settings` uses.
    root : str
        Root of the calling extension, for example
        ``"scikitplot._externals._sphinx_ext"`` or ``"_sphinx_ext"``.

    Returns
    -------
    None
        On success *root* is recorded on *app* as :data:`ROOT_ATTRIBUTE`.

    Raises
    ------
    sphinx.errors.ExtensionError
        If a configured or loaded entry names a retired member (the message
        names its replacement), or if the entries, the recorded root and
        *root* do not all share one root (the message names every root found).
        A refused call leaves the recorded root unchanged.

    See Also
    --------
    split_stack_name : Decides which names belong to the stack.
    watch_settings : Called for an accepted root.

    Notes
    -----
    **User notes.** Calling it again with the same root is harmless.

    **Developer notes.** The settings are watched from here, so an extension
    that checks its root needs no second call.

    Examples
    --------
    >>> import types
    >>> app = types.SimpleNamespace(
    ...     config=types.SimpleNamespace(extensions=["_sphinx_ext.mpl_ext.github"]),
    ...     extensions={},
    ...     connect=lambda event, handler, priority: None,
    ... )
    >>> check_namespace(app, "scikitplot._externals._sphinx_ext")
    >>> app._scikitplot_sphinx_extension_root
    'scikitplot._externals._sphinx_ext'
    """
    names = list(app.config.extensions) + list(app.extensions)
    roots = {root}
    for name in names:
        split = split_stack_name(name)
        if split is None:
            continue
        found_root, member = split
        if member in RETIRED_MEMBERS:
            raise ExtensionError(RETIRED_MEMBERS[member])
        roots.add(found_root)
    previous = getattr(app, ROOT_ATTRIBUTE, None)
    if previous:
        roots.add(previous)
    if len(roots) != 1:
        raise ExtensionError(
            "Mixed scikit-plots extension namespaces: "
            + ", ".join(sorted(roots))
            + ". Use one namespace consistently in extensions and setup_extension()."
        )
    setattr(app, ROOT_ATTRIBUTE, root)
    watch_settings(app)


def unknown_settings(written, registered, loaded):
    """
    Find the names in ``conf.py`` that look like settings of ours and are none.

    Parameters
    ----------
    written : iterable of str
        The names that ``conf.py`` defines.
    registered : collection of str
        Every setting that Sphinx or an extension registered.
    loaded : collection of str
        The loaded modules of the stack, as :data:`SETTING_PREFIXES` names them.

    Returns
    -------
    list of (str, str or None)
        Each unknown name in the order of *written*, with the registered name
        nearest to it, or ``None`` when none is similar.

    See Also
    --------
    watch_settings : Tells what this finds.

    Notes
    -----
    **User notes.** A value of your own in ``conf.py`` is left alone when its
    name begins with an underscore. So is a setting of an extension that this
    site does not load.

    **Developer notes.** The longest beginning says whose setting a name is.
    Only what follows it is compared: the common beginning would make any two
    names similar, and a removed setting would get a wrong hint.

    Examples
    --------
    >>> unknown_settings(
    ...     ["feedback_positon", "_feedback_helper"],
    ...     ["feedback_position", "feedback_endpoint"],
    ...     ["_sphinx_feedback"],
    ... )
    [('feedback_positon', 'feedback_position')]
    """
    owners = {
        prefix: module
        for module, prefixes in SETTING_PREFIXES.items()
        for prefix in prefixes
    }
    found = []
    for name in written:
        begins = [prefix for prefix in owners if name.startswith(prefix)]
        prefix = max(begins, key=len, default="")
        if not prefix or name in registered or owners[prefix] not in loaded:
            continue
        rests = sorted(
            other[len(prefix) :] for other in registered if other.startswith(prefix)
        )
        near = get_close_matches(name[len(prefix) :], rests, n=1)
        found.append((name, prefix + near[0] if near else None))
    return found


def watch_settings(app):
    """
    Have the build warn about a setting of the stack that no extension knows.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        The application being set up. Only ``app.connect`` and the
        :data:`WATCH_ATTRIBUTE` attribute are used.

    Returns
    -------
    None

    See Also
    --------
    unknown_settings : Decides which names are told.

    Notes
    -----
    **User notes.** To switch the warning off, put
    ``"scikitplot.unknown_setting"`` into ``suppress_warnings``. Sphinx itself
    tells an unknown name that was given with ``-D``.

    **Developer notes.** Call it from ``setup`` of an extension that has settings
    and does not call :func:`check_namespace`. Calling it again is harmless: an
    application is looked at once. Every ``setup`` has run by then, and the
    extensions have not read their settings yet (500 is the usual priority): one
    that stops the build because of a missing value would hide the misspelled
    name behind it.
    """
    if getattr(app, WATCH_ATTRIBUTE, False):
        return
    setattr(app, WATCH_ATTRIBUTE, True)
    app.connect("config-inited", _tell_unknown_settings, priority=100)


def _written_names(config):
    """
    Return the names in ``conf.py`` that can be settings.

    Notes
    -----
    **User notes.** A function, a class and an imported module are left out: no
    setting of the stack takes one, so they are helpers of the site.

    **Developer notes.** Sphinx keeps them in an attribute that is not public,
    the same from 5.0 to 9.2. It is read here and nowhere else in this file. A
    Sphinx without it gives no name and no error, and the tests that build a
    site fail with it.
    """
    written = getattr(config, "_raw_config", {})
    return [
        name
        for name, value in written.items()
        if not (callable(value) or isinstance(value, ModuleType))
    ]


def _tell_unknown_settings(app, config):
    """Warn once for each unknown setting; connected to ``config-inited``."""
    splits = ((name, split_stack_name(name)) for name in app.extensions)
    loaded = {name[len(split[0]) + 1 :] for name, split in splits if split}
    for name, nearest in unknown_settings(
        _written_names(config), config.values, loaded
    ):
        hint = (
            f"The nearest name is {nearest!r}."
            if nearest
            else "No setting has a similar name; it may have been removed."
        )
        logger.warning(
            "conf.py: no extension knows the setting %r, so it does nothing. %s",
            name,
            hint,
            type="scikitplot",
            subtype="unknown_setting",
        )
