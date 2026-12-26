"""What a page says that it kept (``topic.js``), run in Node on the real templates.

A browser can refuse to store, or be full. Then a choice is gone on the next page, and
nothing may say that it was kept. How it looks and feels is tested in a real browser
(``catalogue.switch-not-kept`` and ``library.not-kept`` in
``tools/maint_tools/docs_stack_ui_data/cases``).
"""

from __future__ import annotations

import json
import re

import pytest

pytest.importorskip("jinja2")

from test_long_lists_js import cards, library, pytestmark, render, tell  # noqa: E402, F401

NOT_KEPT = "This browser does not store settings, so the choice was not kept."
NOTHING = "This browser does not store settings, so nothing can be kept here."
KEPT = "learn-user:v1:s:"
REFUSED = pytest.mark.parametrize("storage", ["full", "blocked"])


def switches(kind, where):
    """Two switches, the first one on, where a reader meets them."""
    rows = [{"id": f"{kind}-{n}", "title": f"A & \"B\" {n}", "author": "A", "href": f"{n}.html", "default_enabled": n == 1} for n in (1, 2)]
    if where == "cards":
        return cards(kind, 2).replace("Card ", "A &amp; &#34;B&#34; ")
    if where == "topic":
        return render(f"{kind}-group", **{f"{kind}s": rows, f"{kind}s_href": "all.html"})
    return "".join(render(f"{kind}-detail-start", **{kind: row}) + render(f"{kind}-detail-end", **{kind: row}) for row in rows)


#: Press the first switch. What it shows, what is said below its line, and what all others say.
PRESS = """
  const all = document.querySelectorAll('.learn-switch>input'), line = all[0].closest('.learn-switch').parentElement;
  const before = all.map(node => node.checked);
  all[0].click(); await wait();
  const says = document.querySelectorAll('[role="status"]').filter(node => node.textContent), near = line.nextElementSibling;
  return [before, all.map(node => node.checked), says.map(node => node.textContent), says[0] === near, kept];
"""
EVERYWHERE = pytest.mark.parametrize(("kind", "where"), [(kind, where) for kind in ("prompt", "skill") for where in ("cards", "topic", "detail")])


@EVERYWHERE
def test_a_switch_that_was_kept_says_so_beside_it(kind, where):
    before, after, says, near, kept = tell(PRESS, switches(kind, where))
    assert before[0] is True
    assert after == [False, *before[1:]]
    assert says == ['\u201cA & "B" 1\u201d is hidden on topic pages.']
    assert near is True
    assert json.loads(kept[f"learn-{kind}s:v1:s"])[f"{kind}-1"] is False


@REFUSED
@EVERYWHERE
def test_a_switch_that_was_not_kept_goes_back_and_says_so(kind, where, storage):
    before, after, says, near, kept = tell(PRESS, switches(kind, where), storage=storage)
    assert after == before
    assert says == [NOT_KEPT]
    assert near is True
    assert kept == {}


def test_a_switch_shows_what_the_next_page_will_find():
    """The storage became full after a choice: that choice counts, not the one of the site."""
    html, name = cards("prompt", 2), "learn-prompts:v1:s"
    stored = {name: json.dumps({"prompt-1": False, "prompt-2": True})}
    assert tell(PRESS, html, stored, storage="full")[:3] == [[False, True], [False, True], [NOT_KEPT]]
    shown = tell(PRESS, html, stored)
    assert shown[1:3] == [[True, True], ["\u201cCard 1\u201d is shown on topic pages."]]
    assert tell(PRESS, html, shown[4])[0] == [True, True]


@REFUSED
def test_a_part_of_a_topic_that_cannot_stay_switched_off_stays(storage):
    """The part and its line in the contents follow the switch, also on its way back."""
    page = ('<div data-learn-page data-site="s"><section id="part"><div class="learn-section" data-section="prompt-1"></div></section></div>'
            '<ul><li id="line"><a data-toc-section="prompt-1"></a></li></ul>')
    story = """
      const off = () => ['part', 'line'].map(id => document.getElementById(id).hidden), out = [off()];
      document.querySelector('.learn-switch>input').click(); await wait(); out.push(off()); return out;
    """
    assert tell(story, page + switches("prompt", "topic")) == [[False, False], [True, True]]
    assert tell(story, page + switches("prompt", "topic"), storage=storage) == [[False, False], [False, False]]


def record():
    """The marks of a reader on the page of a record."""
    actions = render("overview-actions", subject={"id": "r1", "kind": "problem", "title": "R"}, collections_href="c.html", bookmarks_href="b.html")
    data = json.dumps({"site_id": "s", "revision": "1", "subject": {"id": "r1"}, "sections": []})
    # The marks are the first part of the template. The rest is a studio with scripts of its own.
    marks = actions[: actions.index('<div class="learn-section-ai learn-overview-generation"')]
    return f'<div data-learn-page data-site="s">{marks}<script class="learn-page-data">{data}</script><p class="learn-message" role="status"></p></div>'


MARK = """
  const reading = document.querySelector('[data-reading]'), bookmark = document.querySelector('[data-bookmark]'), out = [];
  // The words stand in the row of the control, not at the end of a long page.
  const says = control => control.closest('.learn-overview-action-group').querySelector('.learn-said').textContent;
  const look = () => out.push([reading.value, bookmark.textContent, bookmark.getAttribute('aria-pressed'), says(reading), says(bookmark)]);
  look(); reading.value = 'Completed'; reading.dispatchEvent(new page.Event('change')); look();
  bookmark.click(); look(); return out;
"""


@REFUSED
def test_a_mark_that_was_not_kept_is_not_shown(storage):
    fresh = ["Unread", "Bookmark", "false"]
    assert tell(MARK, record(), storage=storage) == [[*fresh, "", ""], [*fresh, NOT_KEPT, ""], [*fresh, NOT_KEPT, NOT_KEPT]]


def test_a_mark_goes_back_to_the_one_that_is_stored():
    stored = {KEPT + "reading:r1": "Currently Reading", KEPT + "bookmark:r1": "true"}
    shown = ["Currently Reading", "Bookmarked", "true"]
    assert tell(MARK, record(), stored, storage="full") == [[*shown, "", ""], [*shown, NOT_KEPT, ""], [*shown, NOT_KEPT, NOT_KEPT]]


def test_a_mark_that_was_kept_takes_an_older_refusal_away():
    assert tell(MARK, record())[1:] == [["Completed", "Bookmark", "false", "", ""], ["Completed", "Bookmarked", "true", "", ""]]
    assert tell("""
      const reading = document.querySelector('[data-reading]'), choose = value => {
        reading.value = value; reading.dispatchEvent(new page.Event('change')); return [reading.value, page.words('.learn-said')];
      }, press = () => { document.querySelector('[data-bookmark]').click(); return document.querySelectorAll('.learn-said')[1].textContent; };
      input.storage = 'full'; const out = [choose('Completed'), press()]; input.storage = ''; return [...out, choose('Completed'), press()];
    """, record()) == [["Unread", NOT_KEPT], NOT_KEPT, ["Completed", ""], ""]


def collections():
    return render("user-library", mode="collections", bookmarks_href="b.html", payload=json.dumps({
        "mode": "collections", "site_id": "s", "revision": "1", "records": [{"id": "r1", "title": "R"}, {"id": "r2", "title": "S"}],
    }), collection_links=[{"title": name, "href": "c.html", "description": ""} for name in ("Want to Read", "Completed")])


COUNTS = "return [document.querySelectorAll('.learn-count').map(node => node.textContent), page.words('[data-library-status]')];"


def test_collections_count_only_what_they_can_read():
    stored = {KEPT + "reading:r2": "Completed"}
    counted = [["0", "1", "0"], "Collection counts reflect this browser only."]
    assert tell(COUNTS, collections(), stored) == counted
    assert tell(COUNTS, collections(), stored, storage="full") == counted
    assert tell(COUNTS, collections(), stored, storage="blocked") == [["\u2013"] * 3, NOTHING]


@pytest.mark.parametrize(("mode", "name"), [("bookmarks", ""), ("completed", "Completed")])
def test_a_list_is_called_empty_only_when_it_is(mode, name):
    story = "return [page.words('.learn-library-empty') !== null, page.words('[data-library-status]')];"
    assert tell(story, library(mode, name, 2), storage="blocked") == [False, NOTHING]
    assert tell(story, library(mode, name, 2))[0] is True


@pytest.mark.parametrize("html", [collections(), library("bookmarks", "", 2), library("completed", "Completed", 2)])
def test_without_scripts_nothing_is_counted(html):
    """The page as it is written: what a browser without scripts shows."""
    assert not re.search(r'class="learn-count"[^>]*>\s*\d', html)
    assert all("hidden" in tag for tag in re.findall(r'<div class="learn-library-empty"[^>]*>', html))
    assert html.count("<noscript>") == 1


@pytest.mark.parametrize("act", [
    "select.value = 'Completed'; select.dispatchEvent(new page.Event('change'));",
    "document.querySelector('.learn-library-item button').click();",
])
def test_a_mark_in_a_list_that_was_not_kept_goes_back(act):
    story = """
      const select = document.querySelector('.learn-library-item select'); ACT
      return [select.value, page.words('.learn-library-item .learn-said'), cards('.learn-library-item').length, page.words('[data-library-status]')];
    """.replace("ACT", act)
    stored = {KEPT + "bookmark:r1": "true"}
    assert tell(story, library("bookmarks", "", 2), stored, storage="full") == ["Unread", NOT_KEPT, 1, "1 bookmark in this browser."]
