"""What the library of a reader knows about a mark (``topic.js``), run in Node on the real templates.

A mark is one word: ``true``, or a reading status. Beside it stands a note with the time it was set and
the title that its record had then. So a record that the site no longer has can still be named, and the
newest one stands first. How it looks is tested in a real browser (``library.gone``,
``library.newest-first`` and ``library.gone-and-back`` in ``tools/maint_tools/docs_stack_ui_data/cases``).
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("jinja2")

from test_library_messages_js import LOOK  # noqa: E402
from test_long_lists_js import library, pytestmark, tell  # noqa: E402, F401
from test_topic_js import COUNTS, KEPT, NOT_KEPT, collections, record  # noqa: E402

#: `rows()` gives the text of each card, without the words of its controls.
ROWS = """
  const rows = () => cards('.learn-library-item').map(card => card.children.filter(part => part.tagName === 'P' || part.tagName === 'A')
    .map(part => part.textContent).filter(Boolean).join(' | '));
  const status = () => page.words('[data-library-status]');
"""
LISTS = [("bookmarks", "", "bookmark", "true"), ("completed", "Completed", "reading", "Completed")]


def note(at, title):
    return json.dumps({"at": at, "title": title}, separators=(",", ":"))


def marked(kind, value, **titles):
    """Marks with their notes: ``id=(time, title)``, or ``id=None`` for one from before there were notes."""
    kept = {}
    for name, given in titles.items():
        kept[f"{KEPT}{kind}:{name}"] = value
        if given:
            kept[f"{KEPT}about-{kind}:{name}"] = note(*given)
    return kept


@pytest.mark.parametrize(("mode", "name", "kind", "value"), LISTS)
def test_a_record_that_is_gone_is_named_and_counted(mode, name, kind, value):
    kept = marked(kind, value, r1=("2026-12-20T12:00:00Z", "Record 01"), ash=("2026-12-23T12:00:00Z", "Ash"))
    word = "Since" if name else "Saved"
    out = tell(ROWS + "return [rows(), status(), document.querySelectorAll('.learn-library-gone a').length];", library(mode, name, 2), kept)
    assert out == [
        [f"Ash. No longer on this site | {word} December 23, 2026", f"Record 01 | topic | {word} December 20, 2026"],
        ("2 records in Completed" if name else "2 bookmarks in this browser") + ", 1 of them is no longer on this site.", 0,
    ]


@pytest.mark.parametrize(("mode", "name", "kind", "value"), LISTS)
def test_the_newest_stands_first_and_one_without_a_day_last(mode, name, kind, value):
    """Those without a day keep the order of the site. Those that are gone as well follow by their name."""
    kept = marked(kind, value, oak=None, elm=None, r2=None, r1=None, r3=("2026-12-01T12:00:00Z", "x"), r4=("2026-12-23T12:00:00Z", "x"), ash=("2026-12-10T12:00:00Z", "Ash"))
    out = tell(ROWS + "return rows().map(row => row.split(/ \\| |\\. /)[0]);", library(mode, name, 5), kept)
    assert out == ["Record 04", "Ash", "Record 03", "Record 01", "Record 02", "elm", "oak"]


def test_a_marked_answer_stands_where_its_day_belongs():
    def answer(**more):
        return json.dumps({"title": "Why?", "about": "R", "href": "https://learn.example/r.html", **more})

    kept = marked("bookmark", "true", r1=("2026-12-01T12:00:00Z", "x"), r2=("2026-12-23T12:00:00Z", "x"))
    story = ROWS + "return rows();"
    first, middle, last = tell(story, library("bookmarks", "", 2), {**kept, KEPT + "answer:r1:Why?": answer(at="2026-12-10T12:00:00Z")})
    assert (first[:9], middle, last[:9]) == ("Record 02", "Why? | Answer \u00b7 R | Saved December 10, 2026", "Record 01")
    assert tell(story, library("bookmarks", "", 2), {**kept, KEPT + "answer:r1:Why?": answer()})[2] == "Why? | Answer \u00b7 R"


def test_a_long_list_is_sorted_before_it_is_cut():
    kept = marked("bookmark", "true", **{f"r{n}": (f"2026-12-{n:02d}T12:00:00Z", "x") for n in range(1, 21)})
    story = ROWS + "const titles = () => rows().map(row => row.slice(7, 9)), out = [titles()]; await press('[data-display-load-more]'); return [...out, titles()];"
    order = [f"{n:02d}" for n in range(20, 0, -1)]
    assert tell(story, library("bookmarks", "", 20), kept) == [order[:12], order]


@pytest.mark.parametrize(("zone", "day"), [("Pacific/Auckland", "December 24, 2026"), ("America/Los_Angeles", "December 23, 2026")])
def test_the_day_is_the_one_of_the_reader(zone, day):
    kept = marked("bookmark", "true", r1=("2026-12-23T22:30:00Z", "x"))
    story = f"process.env.TZ = '{zone}'; elsewhere('{KEPT}x', '1'); const time = document.querySelector('time'); return [time.textContent, time.dateTime];"
    assert tell(story, library("bookmarks", "", 1), kept) == [day, "2026-12-23T22:30:00.000Z"]


# Setting a mark ---------------------------------------------------------------------------------

#: `about(kind)` is the note of `r1`, with "now" for a time that is the one of the press.
PRESS = """
  const began = Date.now(), about = kind => {
    const row = JSON.parse(kept[`learn-user:v1:s:about-${kind}:r1`] ?? 'null'), at = Date.parse(row?.at);
    return row && {...row, at: at >= began && at <= Date.now() ? 'now' : row.at};
  };
  const choose = value => { const select = document.querySelector('select'); select.value = value; select.dispatchEvent(new page.Event('change')); };
  const mark = () => document.querySelector('[data-bookmark], .learn-library-item button').click();
"""


@pytest.mark.parametrize(("html", "stored"), [(record(), {}), (library("completed", "Completed", 1), marked("reading", "Completed", r1=("2026-12-01T12:00:00Z", "Old")))])
def test_a_press_notes_the_time_and_the_title_beside_the_mark(html, stored):
    """The mark stays the word that it was: an older page at the same address still finds it."""
    title = "R" if not stored else "Record 01"
    story = PRESS + f"mark(); const out = [kept['{KEPT}bookmark:r1'], about('bookmark')]; mark(); return [...out, kept['{KEPT}bookmark:r1'], about('bookmark')];"
    assert tell(story, html, stored) == ["true", {"at": "now", "title": title}, "false", None]


def test_a_reading_status_notes_the_time_too():
    story = PRESS + f"choose('Completed'); const out = [kept['{KEPT}reading:r1'], about('reading')]; choose('Unread'); return [...out, kept['{KEPT}reading:r1'], about('reading')];"
    assert tell(story, record()) == ["Completed", {"at": "now", "title": "R"}, "Unread", None]
    story = PRESS + f"choose('Want to Read'); return [kept['{KEPT}reading:r1'], about('reading')];"
    stored = {**marked("bookmark", "true", r1=None), **marked("reading", "Completed", r1=("2026-12-01T12:00:00Z", "Old"))}
    assert tell(story, library("bookmarks", "", 1), stored) == ["Want to Read", {"at": "now", "title": "Record 01"}]


@pytest.mark.parametrize("before", [{}, marked("reading", "Completed", r1=("2026-12-01T12:00:00Z", "R"))])
def test_a_note_that_finds_no_room_costs_neither_the_mark_nor_the_truth(before):
    """The mark is stored first. An older day does not stay beside a newer mark."""
    story = PRESS + f"""
      let old = kept['{KEPT}about-reading:r1'];
      Object.defineProperty(kept, '{KEPT}about-reading:r1', {{configurable: true, enumerable: true, get: () => old, set() {{ throw new Error('full'); }}}});
      choose('Want to Read'); return [kept['{KEPT}reading:r1'], about('reading'), document.querySelector('select').value, page.words('.learn-said')];
    """
    assert tell(story, record(), before) == ["Want to Read", None, "Want to Read", ""]


def test_a_full_browser_keeps_the_old_mark_and_its_note():
    stored = marked("bookmark", "true", r1=("2026-12-01T12:00:00Z", "R"), ash=("2026-12-02T12:00:00Z", "Ash"))
    story = "for (const button of cards('.learn-library-item button')) button.click(); return [cards('.learn-library-item .learn-said').map(line => line.textContent), kept];"
    assert tell(story, library("bookmarks", "", 1), stored, storage="full") == [[NOT_KEPT] * 2, stored]


# Taking it back ---------------------------------------------------------------------------------


@pytest.mark.parametrize(("mode", "name", "kind", "value", "gone", "back"), [
    ("bookmarks", "", "bookmark", "true", "Ash is no longer in your bookmarks.", "Ash is in your bookmarks."),
    ("completed", "Completed", "reading", "Completed", "Ash is no longer in Completed.", "Ash is now in Completed."),
])
def test_a_record_that_is_gone_can_be_removed_and_brought_back_with_its_day(mode, name, kind, value, gone, back):
    """Nothing of it stays in the browser, and Undo stores every letter again."""
    stored = marked(kind, value, ash=("2026-12-02T12:00:00Z", "Ash"))
    story = LOOK + "mark(); look(); const none = {...kept}; undo.click(); look(); return [out.map(row => [row[0], row[3]]), none, kept];"
    assert tell(story, library(mode, name, 1), stored) == [[[gone, 0], [back, 1]], {}, stored]


@pytest.mark.parametrize("act", ["mark()", "choose('Want to Read')"])
def test_undo_brings_the_old_day_back(act):
    stored = {**marked("bookmark", "true", r1=("2026-12-01T12:00:00Z", "R")), **marked("reading", "Completed", r1=("2026-12-02T12:00:00Z", "R"))}
    assert tell(LOOK + f"{act}; undo.click(); return kept;", library("bookmarks", "", 1), stored) == stored


# What else may stand in the storage ---------------------------------------------------------------


@pytest.mark.parametrize(("about", "row"), [
    (None, "ash. No longer on this site"), ("{broken", "ash. No longer on this site"), ("7", "ash. No longer on this site"), ("null", "ash. No longer on this site"),
    ('{"title": 7, "at": 7}', "ash. No longer on this site"), ('{"title": "", "at": "yesterday"}', "ash. No longer on this site"),
    ('{"title": "Ash", "at": "2026-99-99"}', "Ash. No longer on this site"), ('{"title": "Which tree?"}', "Which tree? No longer on this site"),
    ('{"title": "<img src=x onerror=alert(1)>"}', "<img src=x onerror=alert(1)>. No longer on this site"),
])
def test_a_note_that_is_damaged_or_hostile_is_no_more_than_text(about, row):
    """A name that nobody knows is not made up: then the identifier stands there."""
    kept = {KEPT + "bookmark:ash": "true", **({KEPT + "about-bookmark:ash": about} if about else {})}
    out = tell(ROWS + "return [rows(), status(), document.querySelectorAll('img').length];", library("bookmarks", "", 1), kept)
    assert out == [[row], "1 bookmark in this browser, and it is no longer on this site.", 0]


def test_what_is_no_mark_is_not_shown():
    kept = {KEPT + "bookmark:": "true", KEPT + "bookmark:ash": "false", KEPT + "bookmark:elm": "{}", KEPT + "about-bookmark:oak": note("2026-12-01T12:00:00Z", "Oak"),
            KEPT + "reading:ash": "Unread", KEPT + "reading:elm": "Done", KEPT + "reading:r1": "Done", "learn-user:v1:other:bookmark:fir": "true"}
    assert tell("return kept;", library("bookmarks", "", 1), kept) == kept
    assert tell(ROWS + "return [rows(), status()];", library("bookmarks", "", 1), kept) == [[], "0 bookmarks in this browser."]
    assert tell(ROWS + "return [rows(), status()];", library("completed", "Completed", 1), kept) == [[], "0 records in Completed."]


def test_a_mark_from_before_learns_its_title_and_gets_no_day():
    """Later its record may be gone. The mark itself is not touched."""
    stored = {**marked("bookmark", "true", r1=None, ash=None), **marked("reading", "Completed", r2=None)}
    learned = {KEPT + "about-bookmark:r1": '{"title":"Record 01"}', KEPT + "about-reading:r2": '{"title":"Record 02"}'}
    story = ROWS + "return [rows()[0], kept];"
    assert tell(story, library("bookmarks", "", 2), stored) == ["Record 01 | topic", {**stored, **learned}]
    assert tell(story, library("bookmarks", "", 2), stored, storage="full") == ["Record 01 | topic", stored]


def test_five_hundred_marks_are_counted_and_the_newest_twelve_are_shown():
    kept = marked("bookmark", "true", **{f"gone-{n}": (f"{2000 + n}-01-01T12:00:00Z", f"Gone {n}") for n in range(500)})
    out = tell(ROWS + "return [rows().length, rows()[0], status()];", library("bookmarks", "", 1), kept)
    assert out == [12, "Gone 499. No longer on this site | Saved January 1, 2499", "500 bookmarks in this browser, 500 of them are no longer on this site."]


def test_the_collections_count_a_record_that_is_gone():
    kept = {**marked("bookmark", "true", r1=None, ash=None), **marked("reading", "Completed", ash=None), **marked("reading", "Want to Read", r2=None)}
    assert tell(COUNTS, collections(), kept) == [["1", "1", "2"], "Collection counts reflect this browser only."]
