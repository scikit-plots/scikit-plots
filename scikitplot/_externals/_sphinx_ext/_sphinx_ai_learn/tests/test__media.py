"""The files that records name, and where they are (``_media.py``)."""

from __future__ import annotations

import pytest

from _sphinx_ext._sphinx_ai_learn import _media
from _sphinx_ext._sphinx_ai_learn._stores import media_stores

from ._site import record

SHA, OTHER = "ab" * 32, "cd" * 32
SOUND = {"path": f"audio/ab/{SHA}.mp3", "bytes": 73421, "duration_seconds": 72.6}
FILM = {"path": f"video/ab/{SHA}.mp4", "bytes": 9_000_000}
SITE = {"site": "https://github.com/lab/course"}


def places(kind, media, setting):
    row = record(kind, "One", media=media)
    return [_media.addresses(media_stores(setting), row, file) for file in _media.files(row)]


def test_a_file_of_the_site_needs_no_store():
    assert places("audio", {"src": "/_static/a.mp3"}, {}) == [("_static/a.mp3",)]
    assert places("whiteboard", {"image": "/_static/a.svg", "alt": "A"}, SITE) == [("_static/a.svg",)]


def test_a_file_in_a_store_is_in_the_main_place_and_in_every_copy():
    setting = {**SITE, "audio": ["github", "huggingface", "/_static/media"]}
    assert places("audio", SOUND, setting) == [(
        f"https://raw.githubusercontent.com/lab/course-audio/main/{SOUND['path']}",
        f"https://huggingface.co/datasets/lab/course-audio-backup/resolve/main/{SOUND['path']}",
        f"_static/media/{SOUND['path']}")]
    assert places("audio", SOUND, {}) == [()]


def test_every_picture_of_a_whiteboard_counts():
    board = record("whiteboard", "One", media={"image": "/_static/a.svg", "alt": "A", "images": [
        {"path": f"image/ab/{SHA}.png", "bytes": 5, "alt": "B"}]})
    assert [row["alt"] for row in _media.whiteboard_images(board)] == ["A", "B"]
    assert [row.get("path", "") for row in _media.files(board)] == ["", f"image/ab/{SHA}.png"]
    assert _media.whiteboard_images(record("topic", "One")) == []
    assert _media.files(record("topic", "One")) == []


@pytest.mark.parametrize(("video", "media", "players", "shown"), [
    # Without a setting, as ever: YouTube.
    (None, {"youtube_id": "x"}, True, "youtube"),
    (["youtube", "huggingface"], {"youtube_id": "x", **FILM}, True, "youtube"),
    # The place that is named first shows the film.
    (["huggingface", "youtube"], {"youtube_id": "x", **FILM}, True, "file"),
    (["/_static/media"], {"youtube_id": "x", **FILM}, True, "file"),
    # What a site does not show, or a film does not have, is passed over.
    (["youtube", "huggingface"], {"youtube_id": "x", **FILM}, False, "file"),
    (["youtube", "huggingface"], FILM, True, "file"),
    (["huggingface"], {"youtube_id": "x"}, True, "youtube"),
    (["huggingface"], {"youtube_id": "x"}, False, ""),
    (None, {"src": "/_static/a.mp4"}, True, "file"),
    (None, {}, True, ""),
])
def test_what_shows_a_film(video, media, players, shown):
    stores = media_stores({**SITE, "video": video} if video else {})
    youtube, files = _media.film(stores, record("video", "One", media=media), players)
    assert (bool(youtube), bool(files)) == (shown == "youtube", shown == "file")


@pytest.mark.parametrize(("row", "words"), [
    (SOUND, "MP3 · 1 min 13 s · 73 KB"),
    ({"src": "/_static/a.ogg", "duration_seconds": 59.4}, "OGG · 59 s"),
    ({"path": f"document/ab/{SHA}.pdf", "bytes": 999}, "PDF · 999 bytes"),
    ({"path": f"document/ab/{SHA}.pdf", "bytes": 1_000_000}, "PDF · 1 MB"),
    ({"path": f"video/ab/{SHA}.mp4", "bytes": 2_340_000_000}, "MP4 · 2.3 GB"),
])
def test_a_file_in_words(row, words):
    assert _media.in_words(row) == words


@pytest.mark.parametrize(("name", "kind"), [("a.mp3", "audio/mpeg"), ("a.JPG", "image/jpeg"), ("a.md", "text/markdown"), ("a.zip", "")])
def test_the_ending_says_the_type(name, kind):
    assert _media.mime_type({"src": "/_static/" + name}) == kind


def test_a_store_that_is_missing_is_named_with_the_record():
    rows = [record("audio", "One", media=SOUND), record("audio", "Two", media={"src": "/_static/a.mp3"})]
    assert _media.without_a_store({}, rows) == [f"audio-one (audio): {SOUND['path']}"]
    assert _media.without_a_store(media_stores(SITE), rows) == []


def test_a_file_that_the_site_should_have(tmp_path):
    folder = tmp_path / "static"
    (folder / "media" / "audio" / "ab").mkdir(parents=True)
    stores = media_stores({"audio": ["github:lab/a", "/_static/media"]})
    rows = [record("audio", "One", media=SOUND), record("audio", "Two", media={"src": "/_static/two.mp3"})]
    assert _media.not_in_the_site(rows, stores, [tmp_path / "none", folder]) == [
        f"audio-one: there is no file /_static/media/{SOUND['path']}", "audio-two: there is no file /_static/two.mp3"]
    (folder / "two.mp3").write_bytes(b"x")
    (folder / "media" / SOUND["path"]).write_bytes(b"x")
    assert _media.not_in_the_site(rows, stores, [folder]) == [
        f"audio-one: /_static/media/{SOUND['path']} has 1 bytes, and the record says 73421"]


def test_the_list_of_files_says_what_should_be_where():
    rows = [
        record("audio", "One", media=SOUND), record("audio", "Two", media=SOUND),
        record("video", "Three", media={"youtube_id": "abcdefghijk", **FILM}),
        record("audio", "Four", media={"src": "/_static/four.mp3"}), record("topic", "Five")]
    found = _media.file_list(rows, media_stores({**SITE, "audio": ["github", "../media"]}))
    assert found["contract"] == "learn.media-files.v1"
    sound, film = found["files"]
    # Two records with the same file: it is there once.
    assert (sound["path"], sound["bytes"], sound["used_by"]) == (SOUND["path"], 73421, ["audio-one", "audio-two"])
    assert [(place["role"], place["name"]) for place in sound["places"]] == [("main", "GitHub: lab/course-audio"), ("copy", "../media/")]
    # A player keeps no file, so it is not a place of one.
    assert [place["name"] for place in film["places"]] == ["Hugging Face: lab/course-video"]
    assert found["films"] == [{"youtube_id": "abcdefghijk", "used_by": ["video-three"]}]
    assert _media.file_list([record("topic", "Five")], {}) == {}
