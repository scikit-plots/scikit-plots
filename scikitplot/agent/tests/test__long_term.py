"""
The long-term memory: facts with source, time and expiry, and real forgetting.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import multiprocessing
import os
import random
import threading
from datetime import datetime, timedelta, timezone

import pytest

from .. import (
    Agent,
    Decision,
    FileLongTermMemory,
    JsonFileStore,
    JsonlAuditSink,
    LongTermMemory,
    LongTermRecord,
    Policy,
    StateError,
    Tool,
)
from .. import _long_term as module

DAY = timedelta(days=1)
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
SPAWN = multiprocessing.get_context("spawn")


class Clock:
    """The time of the memory, moved by the test."""

    def __init__(self, time=T0):
        self.time = time

    def __call__(self):
        return self.time


@pytest.fixture(params=["memory", "file"])
def make(request, tmp_path):
    """Return a function that makes a memory of one kind, for one namespace."""

    def build(namespace="ada", **kwargs):
        if request.param == "memory":
            return LongTermMemory(namespace=namespace, **kwargs)
        return FileLongTermMemory(tmp_path / "facts", namespace=namespace, **kwargs)

    return build


def put(memory, text, *, happened=T0, kind="semantic", source="chat", **kwargs):
    return memory.remember(text, kind=kind, source=source, happened=happened, **kwargs)


def texts(records):
    return [record.text for record in records]


# -- the record ---------------------------------------------------------------


def record(**changes):
    values = {
        "kind": "semantic",
        "text": "likes tea",
        "source": "chat",
        "happened": T0,
        "written": T0,
    }
    values.update(changes)
    return LongTermRecord(**values)


def test_a_record_cannot_be_changed():
    with pytest.raises(dataclasses.FrozenInstanceError):
        record().text = "likes coffee"


def test_the_id_is_the_digest_of_the_content_and_stays_the_same():
    # Users have these ids in their files: the rule may not change unnoticed.
    content = (
        '{"happened":"2026-01-01T00:00:00+00:00","kind":"semantic",'
        '"made_from":[],"source":"chat","text":"likes tea"}'
    )
    assert record().id == hashlib.sha256(content.encode()).hexdigest()


@pytest.mark.parametrize(
    "changes",
    [
        {"kind": "episodic"},
        {"text": "likes tea."},
        {"source": "letter"},
        {"happened": T0 + DAY},
        {"made_from": ["a" * 64]},
    ],
)
def test_other_content_is_another_id(changes):
    assert record(**changes).id != record().id


@pytest.mark.parametrize(
    "changes", [{"written": T0 + DAY}, {"confidence": 0.5}, {"expires": T0 + DAY}]
)
def test_what_is_said_about_the_content_does_not_change_the_id(changes):
    assert record(**changes).id == record().id


def test_the_same_moment_in_another_time_zone_is_the_same_record():
    zone = timezone(timedelta(hours=9))
    moved = record(happened=T0.astimezone(zone), written=T0.astimezone(zone))
    assert moved == record()
    assert moved.happened.utcoffset() == timedelta(0)


@pytest.mark.parametrize("field", ["happened", "written", "expires"])
def test_a_time_without_a_time_zone_is_refused(field):
    with pytest.raises(ValueError, match=f"{field}.*time zone"):
        record(**{field: datetime(2026, 1, 1)})
    with pytest.raises(TypeError, match=field):
        record(**{field: "2026-01-01T00:00:00+00:00"})


def test_a_missing_time_of_pandas_is_refused_with_the_name_of_the_field():
    class NaT(datetime):  # pandas.NaT is a datetime, and has no offset to ask for
        def utcoffset(self):
            raise ValueError("NaTType does not support utcoffset")

    with pytest.raises(ValueError, match="happened has no time zone"):
        record(happened=NaT(2026, 1, 1))


def test_a_time_that_utc_cannot_hold_is_refused():
    late = datetime.max.replace(tzinfo=timezone(timedelta(hours=-1)))
    with pytest.raises(ValueError, match="expires"):
        record(expires=late)


def test_a_subclass_of_datetime_becomes_a_plain_one():
    # pandas.Timestamp is one, and writes nanoseconds that are not read back.
    class Stamp(datetime):
        def isoformat(self, *args, **kwargs):
            return "not a time"

    made = record(happened=Stamp(2026, 1, 1, tzinfo=timezone.utc))
    assert type(made.happened) is datetime
    assert made == record()


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"kind": "memory"}, ValueError),
        ({"kind": ["semantic"]}, ValueError),
        ({"text": ""}, ValueError),
        ({"text": " \n"}, ValueError),
        ({"text": "\ud800"}, ValueError),
        ({"text": b"likes tea"}, TypeError),
        ({"text": "x" * (module.MAX_TEXT + 1)}, ValueError),
        ({"source": ""}, ValueError),
        ({"source": None}, TypeError),
        ({"confidence": 1.1}, ValueError),
        ({"confidence": -0.1}, ValueError),
        ({"confidence": float("nan")}, ValueError),
        ({"confidence": True}, TypeError),
        ({"confidence": "0.5"}, TypeError),
        ({"made_from": "a" * 64}, TypeError),
        ({"made_from": ["a"]}, ValueError),
        ({"made_from": [1]}, ValueError),
    ],
)
def test_a_wrong_field_is_refused(changes, error):
    with pytest.raises(error):
        record(**changes)


def test_a_member_of_an_enum_becomes_plain_text():
    class Kind(str, enum.Enum):
        FACT = "semantic"

    made = record(kind=Kind.FACT)
    assert type(made.kind) is str
    assert made == record()


def test_a_record_survives_a_round_trip():
    full = record(
        confidence=1, expires=T0 + DAY, made_from=["b" * 64, "a" * 64, "a" * 64]
    )
    assert full.made_from == ("a" * 64, "b" * 64)
    data = json.loads(json.dumps(full.to_dict()))
    assert LongTermRecord.from_dict(data) == full


@pytest.mark.parametrize(
    "change", [{"text": "likes rum"}, {"id": "0" * 64}, {"extra": 1}, {"happened": 1}]
)
def test_a_changed_record_is_not_read(change):
    with pytest.raises(StateError):
        LongTermRecord.from_dict({**record().to_dict(), **change})


# -- remember -----------------------------------------------------------------


def test_what_is_remembered_is_found_with_its_source(make):
    memory = make(now=Clock())
    made = put(memory, "Ada likes short answers", source="chat 7", confidence=0.9)
    assert memory.recall("short") == (made,)
    assert (made.source, made.confidence, made.written) == ("chat 7", 0.9, T0)


def test_the_same_thing_twice_is_one_record_with_the_newest_time(make):
    clock = Clock()
    memory = make(now=clock)
    put(memory, "likes tea", confidence=0.2)
    clock.time += DAY
    again = put(memory, "likes tea", confidence=0.8, expires=T0 + 9 * DAY)
    assert memory.items() == (again,)
    assert (again.written, again.confidence) == (T0 + DAY, 0.8)
    clock.time -= 5 * DAY  # a clock that was set back does not make it older
    assert put(memory, "likes tea").written == T0 + DAY


def test_a_full_memory_says_so_and_loses_nothing(make):
    memory = make(max_records=2)
    put(memory, "one")
    put(memory, "two")
    with pytest.raises(RuntimeError, match="max_records"):
        put(memory, "three")
    put(memory, "two")  # known already: needs no place
    assert sorted(texts(memory.items())) == ["one", "two"]


def test_a_source_record_that_is_not_there_is_refused(make):
    memory = make()
    with pytest.raises(KeyError, match="c" * 64):
        put(memory, "a summary", made_from=["c" * 64])
    assert memory.items() == ()


def test_one_user_never_answers_another(make):
    ada, bob = make("ada"), make("bob")
    made = put(ada, "likes tea")
    assert bob.recall("tea") == bob.items() == ()
    with pytest.raises(KeyError):
        bob.forget(made.id)
    assert ada.items() == (made,)


@pytest.mark.parametrize(
    "options",
    [
        {"namespace": ""},
        {"namespace": None},
        {"namespace": "ada", "max_records": 0},
        {"namespace": "ada", "max_records": True},
        {"namespace": "ada", "clean": "x"},
        {"namespace": "ada", "now": 1},
    ],
)
def test_wrong_options_are_refused(options):
    with pytest.raises((TypeError, ValueError)):
        LongTermMemory(**options)


def test_the_namespace_has_to_be_given():
    with pytest.raises(TypeError, match="namespace"):
        LongTermMemory()


def test_a_clock_without_a_time_zone_is_refused(make):
    memory = make(now=lambda: datetime(2026, 1, 1))
    with pytest.raises(ValueError, match="time zone"):
        put(memory, "likes tea")
    with pytest.raises(ValueError, match="time zone"):
        memory.recall("tea")


# -- the hook -----------------------------------------------------------------


def test_the_hook_sees_text_and_source_before_the_id_is_made(make):
    seen = []

    def clean(text):
        seen.append(text)
        return text.replace("ada@example.com", "[EMAIL]")

    memory = make(clean=clean, now=Clock())
    made = put(memory, "mail ada@example.com", source="from ada@example.com")
    assert seen == ["mail ada@example.com", "from ada@example.com"]
    assert (made.text, made.source) == ("mail [EMAIL]", "from [EMAIL]")
    assert made.id == put(make("bob"), "mail [EMAIL]", source="from [EMAIL]").id


def test_a_hook_that_refuses_stores_nothing(make):
    def clean(text):
        raise PermissionError("private")

    memory = make(clean=clean)
    with pytest.raises(PermissionError, match="private"):
        put(memory, "mail ada@example.com")
    assert memory.items() == ()


@pytest.mark.parametrize("answer", [None, 1, b"x"])
def test_a_hook_must_return_text(make, answer):
    memory = make(clean=lambda text: answer)
    with pytest.raises(TypeError, match="clean") as caught:
        put(memory, "SECRET")
    assert "SECRET" not in str(caught.value)
    assert memory.items() == ()


# -- recall -------------------------------------------------------------------


def test_more_words_first_then_what_happened_later(make):
    memory = make(now=Clock())
    put(memory, "lives in Rome", happened=T0 - 3 * DAY)
    put(memory, "lives in Oslo", happened=T0 - DAY)
    put(memory, "Oslo is cold", happened=T0)
    assert texts(memory.recall("who lives in Oslo")) == [
        "lives in Oslo",
        "lives in Rome",
        "Oslo is cold",
    ]


def test_newer_means_when_it_happened_not_when_it_was_written(make):
    clock = Clock()
    memory = make(now=clock)
    put(memory, "lives in Oslo", happened=T0)
    clock.time += DAY
    put(memory, "lives in Rome", happened=T0 - 900 * DAY, source="old letter")
    assert texts(memory.recall("lives in")) == ["lives in Oslo", "lives in Rome"]
    assert texts(memory.items()) == ["lives in Oslo", "lives in Rome"]


def test_the_same_input_gives_the_same_order(make):
    clock = Clock()
    first, second = make("a", now=clock), make("b", now=clock)
    names = [f"note {n}" for n in range(8)]
    for name in names:
        put(first, name)
    for name in reversed(names):
        put(second, name)
    assert first.recall("note") == second.recall("note")
    assert first.items() == second.items()


def test_kinds_limit_and_confidence(make):
    memory = make()
    put(memory, "tea at noon", kind="episodic", confidence=0.9)
    put(memory, "tea is hot", kind="semantic", confidence=0.4)
    put(memory, "tea: boil water", kind="procedural")
    assert len(memory.recall("tea")) == 3
    assert texts(memory.recall("tea", kinds="episodic")) == ["tea at noon"]
    assert len(memory.recall("tea", kinds=("episodic", "procedural"))) == 2
    assert memory.recall("tea", kinds=()) == ()
    assert len(memory.recall("tea", limit=2)) == 2
    # Nobody said how sure the third one is: it does not reach any limit.
    assert len(memory.recall("tea", min_confidence=0.0)) == 2
    assert texts(memory.recall("tea", min_confidence=0.9)) == ["tea at noon"]


@pytest.mark.parametrize(
    "options",
    [
        {"kinds": "facts"},
        {"kinds": ["semantic", "facts"]},
        {"limit": 0},
        {"limit": True},
        {"limit": 1.5},
        {"min_confidence": 2},
        {"min_confidence": "high"},
    ],
)
def test_wrong_options_of_recall_are_refused(make, options):
    with pytest.raises((TypeError, ValueError)):
        make().recall("tea", **options)


def test_recall_needs_text(make):
    with pytest.raises(TypeError, match="query"):
        make().recall(None)


@pytest.mark.parametrize(
    ("text", "query"),
    [
        ("Likes TEA", "tea"),
        ("lives in \u0130stanbul", "istanbul"),  # a capital I with a dot
        ("a caf\u00e9", "cafe\u0301"),  # one letter, and a letter with its accent
        ("Stra\u00dfe 5", "STRASSE"),
        ("room \uff15", "5"),  # a full-width digit
        ("\u05e9\u05b8\u05c1\u05dc\u05d5\u05b9\u05dd", "\u05e9\u05dc\u05d5\u05dd"),  # Hebrew points
        ("\u0643\u064e\u062a\u064e\u0628\u064e", "\u0643\u062a\u0628"),  # Arabic points
        ("\uff76\uff9e\uff77", "\u30ac\u30ad"),  # half-width and full-width kana
        ("\u845b\U000e0100", "\u845b"),  # another drawing of the same character
        ("room 5\ufe0f\u20e3", "5"),  # a digit drawn as a key
    ],
)
def test_words_are_compared_without_case_and_accents(make, text, query):
    memory = make()
    made = put(memory, text)
    assert memory.recall(query) == (made,)
    assert made.text == text


@pytest.mark.parametrize(
    ("text", "query"),
    [
        ("\u0915\u093e", "\u0915\u0940"),  # Hindi: ka, ki
        ("\u0915\u094d\u092f\u093e", "\u0915"),  # Hindi: kya, and only its first letter
        ("\u0995\u09be", "\u0995\u09bf"),  # Bengali: ka, ki
        ("\u0b95\u0bbe", "\u0b95\u0bbf"),  # Tamil: ka, ki
        ("\u0e1b\u0e48\u0e32", "\u0e1b\u0e49\u0e32"),  # Thai: forest, aunt (the tone)
        ("\u0e01\u0e34\u0e19", "\u0e01\u0e31\u0e19"),  # Thai: eat, each other (the vowel)
        ("\u304c\u304d", "\u304b\u304d"),  # Japanese: gaki, kaki
        ("tea \u2615\ufe0f", "\u2600\ufe0f"),  # two pictures are no words
    ],
)
def test_a_sign_that_makes_another_word_is_compared(make, text, query):
    memory = make()
    made = put(memory, text)
    assert memory.recall(query) == ()
    assert memory.recall(text) == (made,)


def test_a_part_of_a_word_or_no_word_finds_nothing(make):
    memory = make()
    put(memory, "likes tea?")
    assert memory.recall("te") == memory.recall("?!") == memory.recall("") == ()


# -- expired is not forgotten -------------------------------------------------


def test_expired_is_not_found_but_still_there_until_forgotten(make):
    clock = Clock()
    memory = make(now=clock)
    short = put(memory, "door code", expires=T0 + DAY)
    keep = put(memory, "door is red")
    clock.time = T0 + DAY - timedelta(microseconds=1)
    assert len(memory.recall("door")) == 2
    assert memory.forget(expired=True) == ()
    clock.time = T0 + DAY  # the moment itself is too late
    assert memory.recall("door") == (keep,)
    assert short in memory.items()
    assert memory.forget(expired=True) == (short.id,)
    assert memory.items() == (keep,)


def test_what_was_made_from_an_expired_record_is_not_found_either(make):
    clock = Clock()
    memory = make(now=clock)
    code = put(memory, "door code 1234", expires=T0 + DAY)
    summary = put(memory, "opens the door with 1234", made_from=[code.id])
    clock.time += DAY
    assert memory.recall("1234") == ()
    assert memory.forget(expired=True) == (code.id, summary.id)


# -- forget -------------------------------------------------------------------


def test_forget_takes_everything_that_was_made_from_it(make):
    memory = make()
    tea, rum = put(memory, "likes tea"), put(memory, "likes rum")
    both = put(memory, "likes tea and rum", made_from=[tea.id, rum.id])
    short = put(memory, "drinks", made_from=[both.id])
    only_rum = put(memory, "drinks", made_from=[rum.id])
    assert memory.forget(tea.id) == (tea.id, both.id, short.id)
    assert set(memory.items()) == {rum, only_rum}


def test_a_source_that_is_written_again_still_takes_what_was_made_from_it(make):
    memory = make()
    tea = put(memory, "likes tea")
    both = put(memory, "drinks tea", made_from=[tea.id])
    put(memory, "likes tea")
    assert memory.forget(tea.id) == (tea.id, both.id)


def test_an_unknown_id_deletes_nothing_and_says_so(make):
    memory = make()
    made = put(memory, "likes tea")
    with pytest.raises(KeyError, match="0" * 64):
        memory.forget(made.id, "0" * 64)
    assert memory.items() == (made,)
    memory.forget(made.id)
    with pytest.raises(KeyError, match=made.id):
        memory.forget(made.id)


def test_forget_needs_an_id_and_not_a_record(make):
    memory = make()
    made = put(memory, "SECRET")
    with pytest.raises(ValueError, match="expired=True"):
        memory.forget()
    with pytest.raises(ValueError, match="id") as caught:
        memory.forget(made)
    assert "SECRET" not in str(caught.value)
    assert memory.items() == (made,)


# -- the file -----------------------------------------------------------------


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "facts"


def _read_in_another_process(folder, queue):
    found = FileLongTermMemory(folder, namespace="ada").recall("tea")
    queue.put([(r.text, r.source, r.happened) for r in found])


def test_written_in_one_process_found_in_the_next(folder):
    put(FileLongTermMemory(folder, namespace="ada"), "likes tea", source="chat 7")
    queue = SPAWN.Queue()
    other = SPAWN.Process(target=_read_in_another_process, args=(folder, queue))
    other.start()
    assert queue.get(timeout=60) == [("likes tea", "chat 7", T0)]
    other.join()


def _write_many(folder, name, start):
    memory = FileLongTermMemory(folder, namespace="ada", lock_timeout=60)
    start.wait()
    for number in range(20):
        put(memory, f"{name} {number}")


def test_processes_that_write_at_the_same_time_lose_nothing(folder):
    start = SPAWN.Barrier(3)
    writers = [
        SPAWN.Process(target=_write_many, args=(folder, name, start)) for name in "abc"
    ]
    for writer in writers:
        writer.start()
    for writer in writers:
        writer.join(timeout=120)
    assert [writer.exitcode for writer in writers] == [0, 0, 0]
    kept = FileLongTermMemory(folder, namespace="ada").items()
    assert sorted(texts(kept)) == sorted(f"{a} {n}" for a in "abc" for n in range(20))


def test_threads_that_write_at_the_same_time_lose_nothing(make):
    memory = make()

    def write(name):
        for number in range(20):
            put(memory, f"{name} {number}")

    threads = [threading.Thread(target=write, args=(name,)) for name in "abcd"]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(memory.items()) == 80


def test_a_change_does_not_disturb_somebody_who_is_reading(make):
    memory = make()
    put(memory, "tea at noon")

    def another_writes():
        memory.now = None
        put(memory, "tea at six")
        return datetime.now(timezone.utc)

    memory.now = another_writes  # is called in the middle of recall
    assert texts(memory.recall("tea")) == ["tea at noon"]
    assert len(memory.items()) == 2


def test_after_forget_the_text_is_in_no_file(folder):
    memory = FileLongTermMemory(folder, namespace="ada")
    made = put(memory, "code 1234-SECRET")
    keep = put(memory, "likes tea")
    assert b"1234-SECRET" in memory.path.read_bytes()
    memory.forget(made.id)
    for path in folder.iterdir():
        assert b"1234-SECRET" not in path.read_bytes()
    assert memory.items() == (keep,)


def test_forget_is_seen_by_everyone_who_has_the_file_open(folder):
    one = FileLongTermMemory(folder, namespace="ada")
    two = FileLongTermMemory(folder, namespace="ada")
    made = put(one, "likes tea")
    assert two.recall("tea") == (made,)
    one.forget(made.id)
    assert two.recall("tea") == ()


def test_a_stop_before_the_rename_keeps_the_old_file(folder, monkeypatch):
    memory = FileLongTermMemory(folder, namespace="ada")
    made = put(memory, "likes tea")
    before = memory.path.read_bytes()

    def refuse(*args):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(OSError, match="disk full"):
        memory.forget(made.id)
    monkeypatch.undo()
    assert memory.path.read_bytes() == before
    assert memory.items() == (made,)
    assert not list(folder.glob("*.tmp"))


def test_what_a_killed_writer_left_behind_goes_with_the_next_change(folder):
    memory = FileLongTermMemory(folder, namespace="ada")
    left = memory.path.with_suffix(".tmp")
    left.write_text("SECRET", encoding="utf-8")
    with pytest.raises(KeyError):
        memory.forget("0" * 64)
    assert not left.exists()


def test_a_name_of_a_user_cannot_leave_the_folder(folder):
    for name in ("../../ada", "/etc/ada", "con", "a:b", "x" * 5000):
        memory = FileLongTermMemory(folder, namespace=name)
        put(memory, "likes tea")
        assert memory.path.resolve().parent == folder.resolve()
    assert len(list(folder.glob("*.json"))) == 5


@pytest.mark.skipif(os.name != "posix", reason="only POSIX has permission bits")
def test_only_the_owner_can_read_the_file(folder):
    memory = FileLongTermMemory(folder, namespace="ada")
    put(memory, "likes tea")
    assert {path.stat().st_mode & 0o777 for path in folder.iterdir()} == {0o600}


def test_a_file_that_stays_locked_is_an_error_and_nothing_is_stored(folder):
    memory = FileLongTermMemory(folder, namespace="ada", lock_timeout=0.05)
    put(memory, "likes tea")
    with module._locked(memory.path.with_suffix(".lock"), 1):
        with pytest.raises(TimeoutError, match="nothing was changed"):
            put(memory, "likes rum")
        assert texts(memory.items()) == ["likes tea"]  # reading needs no lock
    put(memory, "likes rum")
    assert len(memory.items()) == 2


@pytest.mark.parametrize("timeout", [-1, float("nan"), float("inf"), True, "1"])
def test_a_wrong_wait_is_refused(folder, timeout):
    with pytest.raises((TypeError, ValueError), match="lock_timeout"):
        FileLongTermMemory(folder, namespace="ada", lock_timeout=timeout)


def _damaged(raw):
    data = json.loads(raw)
    first, second = data["records"]

    def file(**changes):
        return json.dumps({**data, **changes}).encode()

    yield "empty", b""
    yield "cut at the start", raw[:1]
    yield "cut in the middle", raw[: len(raw) // 2]
    yield "cut at the end", raw[:-1]
    yield "not text", b"\xff\xfe" + raw
    yield "a list", b"[]"
    yield "nested without end", b"[" * 200_000
    yield "a later format", file(schema_version=2)
    yield "another user", file(namespace="bob")
    yield "no records", file(records=None)
    yield "a record is no object", file(records=[1])
    yield "a text was changed", file(records=[{**first, "text": "x"}, second])
    yield "a record twice", file(records=[first, second, first])
    yield "the source of a record is gone", file(records=[second])
    yield "more in it", file(note="x")


def test_a_broken_file_is_an_error_with_its_name_and_stays_as_it_is(folder):
    memory = FileLongTermMemory(folder, namespace="ada")
    tea = put(memory, "likes tea")
    put(memory, "drinks tea", made_from=[tea.id])
    for label, raw in _damaged(memory.path.read_bytes()):
        memory.path.write_bytes(raw)
        fresh = FileLongTermMemory(folder, namespace="ada")
        for call in (
            fresh.items,
            lambda: fresh.recall("tea"),
            lambda: fresh.forget(expired=True),
            lambda: put(fresh, "likes rum"),
        ):
            with pytest.raises(StateError) as caught:
                call()
            assert str(memory.path) in str(caught.value), label
        assert memory.path.read_bytes() == raw, label


def test_the_id_does_not_protect_what_is_said_about_the_content(folder):
    # The docstring and the guide say so.
    memory = FileLongTermMemory(folder, namespace="ada")
    put(memory, "likes tea", confidence=0.2)
    data = json.loads(memory.path.read_text(encoding="utf-8"))
    data["records"][0]["confidence"] = 0.9
    memory.path.write_text(json.dumps(data), encoding="utf-8")
    assert memory.items()[0].confidence == 0.9


def test_a_file_over_the_limit_is_not_written_and_not_read(folder, monkeypatch):
    memory = FileLongTermMemory(folder, namespace="ada")
    made = put(memory, "likes tea")
    monkeypatch.setattr(module, "MAX_FILE_BYTES", memory.path.stat().st_size)
    assert memory.items() == (made,)
    with pytest.raises(RuntimeError, match="bytes"):
        put(memory, "likes rum")
    assert memory.items() == (made,)
    monkeypatch.setattr(module, "MAX_FILE_BYTES", memory.path.stat().st_size - 1)
    with pytest.raises(StateError, match="bytes"):
        FileLongTermMemory(folder, namespace="ada").items()


def test_no_change_does_not_write_the_file(folder):
    memory = FileLongTermMemory(folder, namespace="ada")
    put(memory, "likes tea")
    before = memory.path.stat().st_mtime_ns, memory.path.stat().st_ino
    assert memory.forget(expired=True) == ()
    assert (memory.path.stat().st_mtime_ns, memory.path.stat().st_ino) == before


# -- against a plain dictionary -----------------------------------------------


@pytest.mark.parametrize("seed", range(4))
def test_200_random_steps_agree_with_a_plain_dictionary(make, seed):
    rng = random.Random(seed)
    clock = Clock()
    memory = make(now=clock)
    plain = {}  # id -> [words, happened, expires, ids it was made from]

    def dead(key):
        words, happened, expires, parents = plain[key]
        return (expires is not None and expires <= clock.time) or any(
            dead(parent) for parent in parents
        )

    def depends(key, gone):
        return key in gone or any(depends(p, gone) for p in plain[key][3])

    for _ in range(200):
        clock.time += rng.random() * DAY
        step = rng.choice(["remember"] * 5 + ["forget", "expire"])
        if step == "remember":
            words = rng.sample(["tea", "rum", "red", "door", "Oslo"], 2)
            happened = T0 - rng.randrange(9) * DAY
            expires = rng.choice([None, clock.time + rng.randrange(-2, 30) * DAY])
            parents = rng.sample(sorted(plain), min(len(plain), rng.choice([0, 0, 2])))
            made = put(
                memory,
                " ".join(words),
                happened=happened,
                expires=expires,
                made_from=parents,
            )
            plain[made.id] = [set(words), happened, expires, parents]
        else:
            if step == "forget":
                if not plain:
                    continue
                key = rng.choice(sorted(plain))
                gone = {k for k in plain if depends(k, {key})}
                answer = memory.forget(key)
            else:
                gone = {k for k in plain if dead(k)}
                answer = memory.forget(expired=True)
            assert set(answer) == gone
            assert len(answer) == len(gone)
            plain = {k: v for k, v in plain.items() if k not in gone}
        assert {r.id for r in memory.items()} == set(plain)
        query = set(rng.sample(["tea", "rum", "red", "door", "Oslo"], 2))
        want = [
            (-len(v[0] & query), T0 - v[1])
            for k, v in plain.items()
            if v[0] & query and not dead(k)
        ]
        found = memory.recall(" ".join(query), limit=1000)
        got = [(-len(set(r.text.split()) & query), T0 - r.happened) for r in found]
        assert got == sorted(want)
    assert plain  # the run did something


# -- with an agent ------------------------------------------------------------


def _run_once(tmp_path, tool, text):
    """Run one call of ``tool`` with everything kept; return its state and its files."""

    def planner(state, tools):
        if not state.steps:
            return Decision.act(tool.name, {"text": text})
        return Decision.finish("done")

    runs = JsonFileStore(tmp_path / "runs")
    audit = JsonlAuditSink(tmp_path / f"{tool.name}.jsonl")
    policy = Policy(allow_effects={"read", "write"}, approval_effects=())
    state = Agent([tool], planner, store=runs, audit=audit, policy=policy).run("go")
    return state, runs.path(state.run_id).read_bytes(), audit.path.read_bytes()


def test_a_second_run_finds_what_the_first_one_stored_and_runs_keep_copies(
    folder, tmp_path
):
    memory = FileLongTermMemory(folder, namespace="ada")
    text = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
        "additionalProperties": False,
    }
    store = Tool(
        "remember",
        lambda text: put(memory, text, source="run 1").id,
        parameters=text,
        effect="write",
    )
    find = Tool(
        "recall",
        lambda text: [r.to_dict() for r in memory.recall(text)],
        parameters=text,
    )
    first, first_state, first_audit = _run_once(tmp_path, store, "likes tea")
    second, second_state, second_audit = _run_once(tmp_path, find, "tea?")
    found = second.steps[0].result[0]
    assert (found["text"], found["source"]) == ("likes tea", "run 1")
    # The guide says what forget does not reach: this is that list.
    memory.forget(first.steps[0].result)
    assert memory.items() == ()
    assert b"likes tea" in first_state
    assert b"likes tea" in first_audit  # the arguments of a call are audited
    assert b"likes tea" in second_state
    assert b"likes tea" not in second_audit  # of a result only the digest is
