"""The search pages that a site names (``_searches.py``), and the links that a page makes from them (``look-further.js``)."""

from __future__ import annotations

import json
import subprocess
from urllib.parse import parse_qs, urlsplit

import pytest

from .._searches import ADDRESS, MOST, NAME, check_searches, search_links
from .test_media_generation_js import HERE, NODE

GOOD = {"Example": "https://example.org/w/index.php?search={title}&go=1", "Films ": "https://films.example:8443/find/{title}", "Part": "https://example.org/#q={title}"}


def test_a_site_names_its_search_pages_in_its_order():
    rows = check_searches(GOOD)
    assert [row["name"] for row in rows] == ["Example", "Films", "Part"]
    assert check_searches({}) == []


@pytest.mark.parametrize(("value", "says"), [
    ([], "give a name and an address for each"),
    ("https://example.org/{title}", "give a name and an address for each"),
    ({f"n{n}": GOOD["Example"] for n in range(MOST + 1)}, f"{MOST} is the most"),
    ({"": GOOD["Example"]}, "must be a name"),
    ({"x" * (NAME + 1): GOOD["Example"]}, "must be a name"),
    ({"a\nb": GOOD["Example"]}, "must be a name"),
    ({3: GOOD["Example"]}, "must be a name"),
    ({"A": None}, "plain characters"),
    ({"A": "https://example.org/ {title}"}, "plain characters"),
    ({"A": "https://example.org/ö?q={title}"}, "plain characters"),
    ({"A": "https://example.org/" + "x" * ADDRESS + "{title}"}, "longer than"),
    ({"A": "https://example.org/"}, "once"),
    ({"A": "https://example.org/{title}/{title}"}, "once"),
    ({"A": "https://example.org/{title}?lang={lang}"}, "no other braces"),
    ({"A": "http://example.org/{title}"}, "must begin with https://"),
    ({"A": "javascript:alert('{title}')"}, "must begin with https://"),
    ({"A": "https:///{title}"}, "must begin with https://"),
    ({"A": "https://{title}.example.org/"}, "must begin with https://"),
    ({"A": "https://example.org\\@evil.example/{title}"}, "must begin with https://"),
    ({"A": "https://[::1/{title}"}, "must begin with https://"),
    ({"A": "https://[1:2]/{title}"}, "'A': "),  # newer versions of Python refuse it themselves
    ({"A": "https://user:key@example.org/{title}"}, "user name"),
    ({"Films": GOOD["Example"], "films ": GOOD["Part"]}, "'films' stands twice"),
    *(({"A": f"https://{server}/{{title}}"}, "no browser can open") for server in (
        "x.org:99999", "x.org:abc", "x.org:0", "x|y", "x^y", "x..org", "1.2.3.999", "1.2.3.4.5", "x.0x", "xn--a", "a.xn--99999999.org", "xn--", "a.xn--.org", "[fe80::1%eth0]", "[fe80::1%25eth0]")),
])
def test_what_is_wrong_is_named(value, says):
    with pytest.raises(ValueError, match=".") as error:
        check_searches(value)
    assert says in str(error.value)


@pytest.mark.parametrize("server", ["[v1.a]", "[1.2.3.4]", "[x.org]", "[]"])
def test_brackets_hold_only_a_new_kind_of_address(server):
    """Some versions of Python refuse these on their own, with other words."""
    with pytest.raises(ValueError, match="'A': the address must begin|'A': no browser can open"):
        check_searches({"A": f"https://{server}/{{title}}"})


@pytest.mark.parametrize("server", ["x.org", "x.org:8443", "x.org:", "X.org.", "a_b.x-y.org", "xn--bcher-kva.example", "xn--strae-oqa.xn--wgv71a119e", "192.0.2.7", "[2001:db8::1]:8443", "localhost", "4.example"])
def test_a_server_that_a_browser_opens_is_one(server):
    url = f"https://{server}/{{title}}"
    assert check_searches({"A": url}) == [{"name": "A", "url": url}]


TITLES = ["Owls", "Owls & mice = 100%? #1 / 2", "Baykuş \"gece\" 'av'", "梟", "a+b (c)! *", "{title} $& $1", "🦉", "../../x", "<b>"]


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_a_draft_and_a_page_have_the_same_links():
    """One is made while the site is built, the other one in the browser. A title comes back whole from both."""
    rows = check_searches(GOOD)
    code = ("const window = {}; new Function('window', require('fs').readFileSync(process.argv[2], 'utf8'))(window);"
            f"process.stdout.write(JSON.stringify({json.dumps([*TITLES, 'cut '])}.map((title, at) => window.AI_LEARN_LOOK_FURTHER.links({json.dumps(rows)}, at === {len(TITLES)} ? title + '\\ud83e' : title))));")
    done = subprocess.run([NODE, "-", str(HERE.parent / "_static" / "look-further.js")], input=code, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [search_links(rows, title) for title in (*TITLES, "cut \ud83e")]
    for title in TITLES:
        first, films, _ = (urlsplit(row["href"]) for row in search_links(rows, title))
        assert (first.hostname, films.hostname) == ("example.org", "films.example")
        assert parse_qs(first.query) == {"search": [title], "go": ["1"]}
