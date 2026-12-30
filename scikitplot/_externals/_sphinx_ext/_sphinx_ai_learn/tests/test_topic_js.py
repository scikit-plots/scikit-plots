"""What a page says that it kept (``topic.js``), run in Node on the real templates.

A browser can refuse to store, or be full. Then a choice is gone on the next page, and
nothing may say that it was kept. Another tab can change it, and then every control says
so. How it looks and feels is tested in a real browser (``catalogue.switch-not-kept``,
``catalogue.switch-other-page``, ``library.not-kept`` and ``library.other-tab`` in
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
    return "".join(detail(kind, row) for row in rows)


def detail(kind, row):
    """The page of one prompt or one skill."""
    return render(f"{kind}-detail-start", **{kind: row}) + render(f"{kind}-detail-end", **{kind: row})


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


def test_a_medium_is_switched_on_all_pages_at_once():
    """One choice for a kind of medium, on topics, on sources and on the page of all media."""
    rows = [{"id": "video", "title": "Topic to Video (Beta)", "count": 0, "href": "v.html", "make": "n.html", "all": "All videos", "description": "To watch."}]
    page = '<div data-learn-page data-site="s"><section id="part"><div class="learn-section" data-section="video"></div></section></div>'
    for menu in (render("media-group", made_from="topic", media=rows, media_href="m.html"), render("media-library", media=rows)):
        out = tell("""
          const input = document.querySelector('[data-media-toggle]'), part = document.getElementById('part'), out = [[input.checked, part.hidden]];
          input.click(); await wait(); out.push([input.checked, part.hidden, page.words('.learn-said')]); return out;
        """, page + menu)
        assert out == [[True, False], [False, True, "\u201cTopic to Video (Beta)\u201d is hidden on the pages of this site."]]
        assert tell("return [document.querySelector('[data-media-toggle]').checked, document.getElementById('part').hidden];", page + menu, {"learn-media:v1:s": '{"video":false}'}) == [False, True]


def record():
    """The marks of a reader on the page of a record."""
    actions = render("page-tools")
    data = json.dumps({"site_id": "s", "revision": "1", "subject": {"id": "r1", "title": "R"}, "sections": []})
    return f'<div data-learn-page data-site="s">{actions}<script class="learn-page-data">{data}</script><p class="learn-message" role="status"></p></div>'


MARK = """
  const reading = document.querySelector('[data-reading]'), bookmark = document.querySelector('[data-bookmark]'), out = [];
  // The words stand in the row of the control, not at the end of a long page.
  const said = [...document.querySelectorAll('[data-page-tools] .learn-said')], says = control => said[control === reading ? 1 : 0].textContent;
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
        reading.value = value; reading.dispatchEvent(new page.Event('change')); return [reading.value, document.querySelectorAll('.learn-said')[1].textContent];
      }, press = () => { document.querySelector('[data-bookmark]').click(); return document.querySelectorAll('.learn-said')[0].textContent; };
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


@pytest.mark.parametrize(("mode", "name", "mark"), [("bookmarks", "", "bookmark:r1"), ("completed", "Completed", "reading:r1")])
def test_in_a_list_of_the_reader_the_letters_say_where_a_text_starts(mode, name, mark):
    """``dir="auto"``: the browser takes the direction of the text and not that of the site."""
    html = library(mode, name, 1).replace('"summary": ""', '"summary": "S"')
    story = "return ['title', 'summary'].map(part => document.querySelector(`.learn-library-${part}`).dir);"
    assert tell(story, html, {KEPT + mark: name or "true"}) == ["auto", "auto"]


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


# Another tab ------------------------------------------------------------------------------------

#: The marks on the page of a record, and what stands below them.
LOOK = """
  const reading = document.querySelector('[data-reading]'), bookmark = document.querySelector('[data-bookmark]'), out = [];
  const look = () => out.push([reading.value, bookmark.textContent, bookmark.getAttribute('aria-pressed'), document.querySelectorAll('[data-learn-page] .learn-said').map(node => node.textContent).join('')]);
"""
FRESH, MARKED = ["Unread", "Bookmark", "false", ""], ["Completed", "Bookmarked", "true", ""]


def test_a_record_follows_another_tab():
    assert tell(LOOK + """
      look();
      elsewhere('learn-user:v1:s:bookmark:r1', 'true'); elsewhere('learn-user:v1:s:reading:r1', 'Completed'); look();
      elsewhere('learn-user:v1:s:bookmark:r1', 'false'); elsewhere('learn-user:v1:s:reading:r1', 'no such status'); look();
      return out;
    """, record()) == [FRESH, MARKED, FRESH]


def test_a_record_is_unmarked_when_another_tab_cleared_everything():
    stored = {KEPT + "bookmark:r1": "true", KEPT + "reading:r1": "Completed"}
    assert tell(LOOK + "look(); elsewhere(null); look(); return out;", record(), stored) == [MARKED, FRESH]


def test_the_first_press_does_what_the_button_says():
    """A bookmark that another tab removed is set again with one press, and not with two."""
    story = LOOK + "elsewhere('learn-user:v1:s:bookmark:r1', 'false'); bookmark.click(); look(); return [...out, kept['learn-user:v1:s:bookmark:r1']];"
    assert tell(story, record(), {KEPT + "bookmark:r1": "true"}) == [["Unread", "Bookmarked", "true", ""], "true"]


def test_marks_of_another_record_or_site_change_nothing():
    """What stands below the marks of this record stays, too."""
    assert tell(LOOK + """
      input.storage = 'full'; bookmark.click();
      for (const name of ['s:bookmark:r2', 't:bookmark:r1', 's:answer:r1:Why?']) elsewhere(`learn-user:v1:${name}`, 'true'); look(); return out;
    """, record()) == [["Unread", "Bookmark", "false", NOT_KEPT]]


def test_a_refusal_goes_when_another_tab_could_store():
    assert tell(LOOK + """
      input.storage = 'full'; bookmark.click(); reading.value = 'Completed'; reading.dispatchEvent(new page.Event('change')); look();
      elsewhere('learn-user:v1:s:bookmark:r1', 'true'); elsewhere('learn-user:v1:s:reading:r1', 'Completed'); look(); return out;
    """, record()) == [["Unread", "Bookmark", "false", NOT_KEPT * 2], MARKED]


def test_a_press_is_told_to_everything_on_the_page():
    """Two places of one page show the same record: its own marks and a list."""
    assert tell(LOOK + """
      const count = () => cards('.learn-library-item').length; out.push(count()); bookmark.click(); out.push(count());
      document.querySelector('.learn-library-item button').click(); out.push(count()); look(); return out;
    """, record() + library("bookmarks", "", 2)) == [0, 1, 0, FRESH]


def test_the_lists_follow_another_tab():
    story = """
      const out = [], look = () => out.push(cards('.learn-library-item').length);
      elsewhere('learn-user:v1:s:bookmark:r1', 'true'); look(); elsewhere(null); look(); return out;
    """
    assert tell(story, library("bookmarks", "", 2)) == [1, 0]


@pytest.mark.parametrize(("storage", "left", "words"), [("", 0, "0 bookmarks in this browser."), ("full", 1, "1 bookmark in this browser.")])
def test_a_marked_answer_is_taken_from_the_list(storage, left, words):
    stored = {KEPT + "answer:r1:Why?": json.dumps({"title": "Why?", "about": "R", "href": "https://learn.example/r.html#ask=Why%3F"})}
    story = "document.querySelector('.learn-library-item button').click(); return [cards('.learn-library-item').length, Object.keys(kept).length, page.words('[data-library-status]')];"
    assert tell(story, library("bookmarks", "", 2), stored, storage=storage) == [left, left, words]


@EVERYWHERE
def test_a_switch_follows_another_tab(kind, where):
    """Its line goes when it is no longer true. The line of a switch that nobody changed stays."""
    story = """
      const all = document.querySelectorAll('.learn-switch>input'), says = () => document.querySelectorAll('[role="status"]').map(node => node.textContent).filter(Boolean), out = [];
      const look = () => out.push([all.map(node => node.checked), says().length]);
      look(); all[0].click(); all[1].click(); look();
      elsewhere('learn-KINDs:v1:s', JSON.stringify({'KIND-1': true, 'KIND-2': all[1].checked})); look(); elsewhere(null); look(); return out;
    """.replace("KIND", kind)
    first, second = tell("return document.querySelectorAll('.learn-switch>input').map(node => node.checked);", switches(kind, where))
    assert first is True
    assert tell(story, switches(kind, where)) == [[[True, second], 0], [[False, not second], 2], [[True, not second], 1], [[True, second], 0]]


@pytest.mark.parametrize("kind", ["prompt", "skill"])
def test_a_switch_keeps_the_choices_that_its_page_does_not_show(kind):
    """The page of one prompt has one switch. What was chosen on another page, or in another tab, stays."""
    name, alone = f"learn-{kind}s:v1:s", detail(kind, {"id": f"{kind}-1", "title": "A", "author": "A", "href": "1.html", "default_enabled": True})
    story = "document.querySelector('.learn-switch>input').click(); return JSON.parse(kept[NAME]);".replace("NAME", json.dumps(name))
    assert tell(story, alone, {name: json.dumps({f"{kind}-7": False})}) == {f"{kind}-7": False, f"{kind}-1": False}
    told_late = "kept[NAME] = JSON.stringify({'KIND-7': false}); ".replace("NAME", json.dumps(name)).replace("KIND", kind)
    assert tell(told_late + story, alone) == {f"{kind}-7": False, f"{kind}-1": False}
    # The same for a switch that this page shows, when the browser has not told it yet.
    second = told_late.replace(f"{kind}-7", f"{kind}-2")
    assert tell(second + story, switches(kind, "cards")) == {f"{kind}-1": False, f"{kind}-2": False}


@pytest.mark.parametrize("damaged", ["{", "[true]", "null", '"text"', json.dumps({"prompt-7": "x", "prompt-8": {"a": 1}}), json.dumps({f"prompt-{n}": False for n in range(7, 999)})])
def test_a_damaged_choice_is_not_carried_on(damaged):
    """No JSON, no choices, or far more than a site can have."""
    story = "document.querySelector('.learn-switch>input').click(); return JSON.parse(kept['learn-prompts:v1:s']);"
    assert tell(story, switches("prompt", "cards"), {"learn-prompts:v1:s": damaged}) == {"prompt-1": False, "prompt-2": True}


def test_a_part_that_a_link_opened_stays_open():
    """A link leads to a part that is switched off. Another tab changes another switch: nothing goes away below the reader."""
    parts = "".join(f'<section id="part-{n}"><div class="learn-section" data-section="prompt-{n}"></div></section>' for n in (1, 2))
    data = json.dumps({"site_id": "s", "revision": "1", "subject": {"id": "r1"}, "sections": []})
    html = f'<div data-learn-page data-site="s">{parts}<script class="learn-page-data">{data}</script><p class="learn-message"></p></div>'
    story = """
      const off = () => [1, 2].map(n => document.getElementById(`part-${n}`).hidden), out = [off()];
      elsewhere('learn-prompts:v1:s', JSON.stringify({'prompt-1': false, 'prompt-2': true})); out.push(off()); return out;
    """
    assert tell(story, html + switches("prompt", "topic"), {"learn-prompts:v1:s": json.dumps({"prompt-1": False, "prompt-2": False})}, hash_="#part-1") == [[False, True], [False, False]]
