"""
Search pages of other sites, which a site names for its readers.

Notes
-----
**User note** -- ``ai_learn_look_further`` in ``conf.py`` names them, in the order
of the page. ``{title}`` stands where the title of a page goes::

    ai_learn_look_further = {
        "Wikipedia": "https://en.wikipedia.org/w/index.php?search={title}",
    }

Without it, a page shows no such link. A site about films needs other pages than one
about papers, so none is built in.

**Developer note** -- The page makes each address from the title, and no model does:
a model invents addresses. ``look-further.js`` makes the same addresses for a draft,
and a test compares both.
"""

from __future__ import annotations

import re
from urllib.parse import quote, urlsplit

#: More links than this are a list that nobody reads.
MOST = 12
#: Characters of a name and of an address.
NAME, ADDRESS = 60, 1000

PLACE = "{title}"


def check_searches(value):
    """
    Return the search pages of a site as rows, or say what is wrong with them.

    Parameters
    ----------
    value : dict of str to str
        The address of each search page by its name, with :data:`PLACE` once.

    Returns
    -------
    list of dict
        ``name`` and ``url`` of each, in the same order.

    Raises
    ------
    ValueError
        With the name of the entry and what to change.
    """
    if not isinstance(value, dict):
        # One kind of error for each wrong setting: the caller names the setting.
        raise ValueError(  # ruff: ignore[type-check-without-type-error]
            'give a name and an address for each: {"Name": "https://..."}'
        )
    if len(value) > MOST:
        raise ValueError(f"names {len(value)} search pages, and {MOST} is the most")
    rows = []
    for name, url in value.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or len(name) > NAME
            or not name.isprintable()
        ):
            raise ValueError(f"{name!r} must be a name of 1 to {NAME} characters")
        wrong = _wrong(url)
        if wrong:
            raise ValueError(f"{name!r}: {wrong}")
        rows.append({"name": name.strip(), "url": url})
    return rows


def _wrong(url):
    """Return what is wrong with the address of a search page, or ""."""
    if not isinstance(url, str) or not re.fullmatch(r"[!-~]+", url):
        return "the address must be plain characters without a space"
    if len(url) > ADDRESS:
        return f"the address is longer than {ADDRESS} characters"
    if url.count(PLACE) != 1 or re.search(r"[{}]", url.replace(PLACE, "")):
        return f"the address needs {PLACE} once, and no other braces"
    try:
        parts = urlsplit(url)
    except ValueError:
        parts = urlsplit("")
    # A title in the name of the server would choose where the reader goes.
    if (
        parts.scheme != "https"
        or not parts.hostname
        or PLACE in parts.netloc
        or "\\" in url
    ):
        return f"the address must begin with https:// and a server, and {PLACE} comes after it"
    if "@" in parts.netloc:
        return "the address must not have a user name or a password"
    return ""


def search_links(rows, title):
    """
    Return the search pages of a site for one title.

    Parameters
    ----------
    rows : list of dict
        What :func:`check_searches` returned.
    title : str
        The title of a page or of a draft, in any language.

    Returns
    -------
    list of dict
        ``name`` and ``href`` of each.

    Examples
    --------
    >>> rows = check_searches({"Example": "https://example.org/?q={title}"})
    >>> search_links(rows, "Owls & mice")
    [{'name': 'Example', 'href': 'https://example.org/?q=Owls%20%26%20mice'}]
    """
    # Half of a letter, as a cut emoji leaves it, has no form in an address.
    words = quote(title.encode("utf-8", "ignore"), safe="")
    return [
        {"name": row["name"], "href": row["url"].replace(PLACE, words)} for row in rows
    ]
