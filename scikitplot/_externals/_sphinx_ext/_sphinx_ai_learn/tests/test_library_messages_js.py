"""What a collection says about the last press (``topic.js``), run in Node on the real templates.

The message and the count have a place each. The count is written after every change, so a
message in the same place is gone before anybody can read or hear it. How it looks and feels
is tested in a real browser (``catalogue.reading-status-is-confirmed`` and ``library.undo`` in
``tools/maint_tools/docs_stack_ui_data/cases``).
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("jinja2")

from test_long_lists_js import library, pytestmark, render, tell  # noqa: E402, F401
from test_topic_js import KEPT, NOT_KEPT  # noqa: E402

READING, MARK = KEPT + "reading:r1", KEPT + "bookmark:r1"
#: The notes beside these marks: when they were set, and what the record was called.
NOTE = '{"at":"2026-12-01T12:00:00.000Z","title":"Record 01"}'
READ, MARKED = {READING: "Completed", KEPT + "about-reading:r1": NOTE}, {MARK: "true", KEPT + "about-bookmark:r1": NOTE}
ANSWER, WHY = KEPT + "answer:r1:Why?", json.dumps({"title": "Why?", "about": "R", "href": "https://learn.example/r.html#ask=Why%3F"})
NOTHING_SAID = [None, False]

#: `look()` notes the message, whether Undo is there, the count, and how many cards are shown.
LOOK = """
  const out = [], undo = document.querySelector('[data-library-undo]');
  const said = () => [page.words('[data-library-said]') || null, Boolean(undo) && !undo.hidden];
  const look = () => out.push([...said(), page.words('[data-library-status]'), cards('.learn-library-item').length]);
  const choose = value => { const select = document.querySelector('.learn-library-item select'); select.value = value; select.dispatchEvent(new page.Event('change')); };
  const mark = () => document.querySelector('.learn-library-item button').click();
"""


def run(story, mode, name, kept, storage=""):
    return tell(LOOK + story, library(mode, name, 2), kept, storage=storage)


def test_a_new_status_is_said_by_name_beside_the_count():
    assert run("look(); choose('Want to Read'); look(); return out;", "completed", "Completed", {READING: "Completed"}) == [
        [*NOTHING_SAID, "1 record in Completed.", 1],
        ["Record 01 is now in Want to Read.", True, "0 records in Completed.", 0],
    ]


def test_unread_is_no_collection():
    out = run("choose('Unread'); look(); return out;", "completed", "Completed", {READING: "Completed"})
    assert out[0][0] == "Record 01 is now Unread."


def test_a_bookmark_is_said_by_name_beside_the_count():
    assert run("mark(); look(); return out;", "bookmarks", "", {MARK: "true"}) == [
        ["Record 01 is no longer in your bookmarks.", True, "0 bookmarks in this browser.", 0]]
    assert run("mark(); look(); return out;", "completed", "Completed", {READING: "Completed"}) == [
        ["Record 01 is in your bookmarks.", True, "1 record in Completed.", 1]]


def test_an_answer_is_said_by_name_beside_the_count():
    assert run("mark(); look(); return [...out, kept];", "bookmarks", "", {ANSWER: WHY}) == [
        ["\u201cWhy?\u201d is no longer in your bookmarks.", True, "0 bookmarks in this browser.", 0], {}]


@pytest.mark.parametrize(("mode", "name", "stored", "act", "again"), [
    ("completed", "Completed", READ, "choose('Want to Read')", "Record 01 is now in Completed."),
    ("bookmarks", "", MARKED, "mark()", "Record 01 is in your bookmarks."),
    ("bookmarks", "", MARKED, "choose('Completed')", "Record 01 is now Unread."),
    ("bookmarks", "", {ANSWER: WHY}, "mark()", "\u201cWhy?\u201d is in your bookmarks."),
])
def test_undo_puts_back_exactly_what_was_there(mode, name, stored, act, again):
    """The storage is as before, letter for letter: a mark that was never set is not set to "Unread", and one that was keeps its day."""
    said, there, _, count, kept = run(f"{act}; undo.click(); look(); return [...out[0], kept];", mode, name, stored)
    assert (said, there, count, kept) == (again, True, 1, stored)


def test_undo_takes_only_the_last_change_back_and_can_be_taken_back():
    """The button stays, so the keyboard stays on it. The second press of a double click is no press of its own."""
    story = """
      choose('Want to Read'); choose('Unread'); undo.click(); look(); undo.click(); look();
      const twice = new page.Event('click'); twice.detail = 2; undo.dispatchEvent(twice); look();
      return [out.map(row => row[0]), ['r1', 'r2'].map(id => kept[`learn-user:v1:s:reading:${id}`]), Object.keys(kept).filter(name => name.includes(':about-'))];
    """
    stored = {READING: "Completed", KEPT + "reading:r2": "Completed"}
    assert run(story, "completed", "Completed", stored) == [
        ["Record 02 is now in Completed.", "Record 02 is now Unread.", "Record 02 is now Unread."],
        ["Want to Read", "Unread"], [KEPT + "about-reading:r1"],
    ]


def test_another_tab_ends_the_message_only_when_it_changed_the_same_mark():
    """Undo would take back what the other tab did."""
    story = """
      choose('Want to Read'); elsewhere(OTHER, 'Completed'); look(); elsewhere(SAME, 'Currently Reading'); look(); return out.map(row => row.slice(0, 2));
    """.replace("OTHER", json.dumps(KEPT + "reading:r2")).replace("SAME", json.dumps(READING))
    assert run(story, "completed", "Completed", {READING: "Completed"}) == [["Record 01 is now in Want to Read.", True], NOTHING_SAID]


@pytest.mark.parametrize(("stored", "act"), [({MARK: "true"}, "mark()"), ({MARK: "true"}, "choose('Completed')"), ({ANSWER: WHY}, "mark()")])
def test_a_refusal_stands_at_the_card_and_the_count_stays(stored, act):
    out = run(f"{act}; look(); return [out[0], page.words('.learn-library-item .learn-said')];", "bookmarks", "", stored, storage="full")
    assert out == [[*NOTHING_SAID, "1 bookmark in this browser.", 1], NOT_KEPT]


def test_an_undo_that_is_not_kept_says_so():
    story = "mark(); input.storage = 'full'; undo.click(); look(); input.storage = ''; undo.click(); look(); return out.map(row => [row[0], row[1], row[3]]);"
    assert run(story, "bookmarks", "", {MARK: "true"}) == [[NOT_KEPT, True, 0], ["Record 01 is in your bookmarks.", True, 1]]


@pytest.mark.parametrize(("title", "named"), [
    ("<img src=x onerror=alert(1)>", "<img src=x onerror=alert(1)>"),
    ("Which model fits?", "\u201cWhich model fits?\u201d"),
])
def test_a_title_is_text_and_a_question_is_quoted(title, named):
    records = [{"id": "r1", "kind": "topic", "title": title, "summary": "", "domains": [], "href": "1.html"}]
    payload = json.dumps({"mode": "bookmarks", "site_id": "s", "revision": "1", "records": records}).replace("<", "\\u003c")
    html = render("user-library", mode="bookmarks", payload=payload, collections_href="c.html")
    story = "choose('Completed'); const first = said()[0]; mark(); return [first, said()[0], document.querySelectorAll('img').length];"
    assert tell(LOOK + story, html, {MARK: "true"}) == [f"{named} is now in Completed.", f"{named} is no longer in your bookmarks.", 0]


def test_a_page_without_marks_has_no_place_for_a_message():
    html = render("user-library", mode="collections", payload="{}", bookmarks_href="b.html", collection_links=[])
    assert "data-library-said" not in html
    assert library("bookmarks", "", 1).index("data-library-said") < library("bookmarks", "", 1).index("data-library-status")
