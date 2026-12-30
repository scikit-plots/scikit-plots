"""Bring files into a store, check every place, make copies (``_media_cli.py``)."""

from __future__ import annotations

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from _sphinx_ext._sphinx_ai_learn import _media, _media_cli
from _sphinx_ext._sphinx_ai_learn._materialize import canonical_record_json_files, load_content_tree
from _sphinx_ext._sphinx_ai_learn._stores import file_path, media_stores

from ._site import record

MP3 = b"ID3\x04" + b"sound" * 50
MP4 = b"\x00\x00\x00\x18ftypisom" + b"film" * 50
PNG = b"\x89PNG\r\n\x1a\n" + b"dots" * 50


def name_of(kind, data, ending):
    return file_path(kind, hashlib.sha256(data).hexdigest(), ending)


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(_media_cli.time, "sleep", lambda _seconds: None)


@pytest.fixture
def catalog(tmp_path):
    """A catalog with a topic and a source."""
    root = tmp_path / "docs" / "learn-ai"
    for row in (record("topic", "Ridge", domains=["statistics"]),
                record("source", "Hoerl", url="https://example.org/ridge.pdf")):
        for path, raw in canonical_record_json_files(row, ()).items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_bytes(raw)
    return root


@pytest.fixture
def server():
    """A web server. ``files`` holds what it has; ``answers`` what it says first."""
    class Handler(BaseHTTPRequestHandler):
        files, answers, asked, sent = {}, {}, [], {}

        def do_GET(self):
            self.asked.append(self.path)
            queue = self.answers.get(self.path, [])
            code = queue.pop(0) if queue else 200 if self.path in self.files else 404
            data = self.files.get(self.path, b"") if code == 200 else b""
            ranges = self.headers.get("Range") and code == 200 and "no-ranges" not in self.path
            self.send_response(206 if ranges else code)
            if ranges:
                self.send_header("Content-Range", f"bytes 0-0/{len(data)}")
                data = data[:1]
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            # First: whoever has the last byte may ask at once what was sent.
            self.sent[self.path] = self.sent.get(self.path, 0) + len(data)
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    web = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    Handler.address = f"http://127.0.0.1:{web.server_port}"
    yield Handler
    web.shutdown()
    web.server_close()


def run(capsys, *words):
    """Run the command. Return its exit code and its answer."""
    code = _media_cli.main([*map(str, words), "--json"])
    out, err = capsys.readouterr()
    return code, json.loads(out) if out else err


# -- what a file is ----------------------------------------------------------


@pytest.mark.parametrize(("name", "data", "expected"), [
    ("a.mp3", MP3, ("audio", "mp3")),
    # The content decides, not the name.
    ("a.mp3", b"RIFF\0\0\0\0WAVEfmt ", ("audio", "wav")),
    ("a", b"\xff\xfb\x90\x64", ("audio", "mp3")),
    ("a.m4a", b"\0\0\0\x20ftypM4A ", ("audio", "m4a")),
    ("a.ogg", b"OggS\0", ("audio", "ogg")),
    ("a.mp4", MP4, ("video", "mp4")),
    ("a.webm", b"\x1aE\xdf\xa3\x9fB\x86\x81\x01B\xf7\x81\x01B\x82\x84webm", ("video", "webm")),
    ("a.png", PNG, ("image", "png")),
    ("a.jpeg", b"\xff\xd8\xff\xe0", ("image", "jpg")),
    ("a.webp", b"RIFF\0\0\0\0WEBPVP8 ", ("image", "webp")),
    ("a.svg", b'<svg xmlns="http://www.w3.org/2000/svg"/>', ("image", "svg")),
    ("a.pdf", b"%PDF-1.7", ("document", "pdf")),
    ("a.MD", "# Überschrift".encode(), ("document", "md")),
])
def test_a_file_says_itself_what_it_is(name, data, expected):
    assert _media_cli.what_is(name, data) == expected


@pytest.mark.parametrize(("name", "data", "message"), [
    ("a.html", b"<script>alert(1)</script>", "not one of"),
    ("a.exe", b"MZ\x90\0", "not one of"),
    ("a.md", b"\xff\xfe\0", "not one of"),
    ("a.md", b"text\0", "not one of"),
    ("a.mp3", b"no sound", "not one of"),
    # Browsers do not play or show these everywhere.
    ("a.mkv", b"\x1aE\xdf\xa3\x9fB\x82\x88matroska", "not one of"),
    ("a.mov", b"\0\0\0\x14ftypqt  ", "not one of"),
    ("a.heic", b"\0\0\0\x18ftypheic", "not one of"),
    ("a.svg", b"no picture", "not one of"),
    ("a.svg", b"<svg><script>1</script></svg>", "holds a script"),
    ("a.svg", b'<svg onload="x()"/>', "holds a script"),
    ("a.svg", b'<svg><a href="JavaScript:x()"/></svg>', "holds a script"),
])
def test_what_a_page_cannot_show_or_should_not_run_is_refused(name, data, message):
    with pytest.raises(_media_cli.MediaError, match=message):
        _media_cli.what_is(name, data)


# -- add ---------------------------------------------------------------------


def test_a_file_gets_its_name_its_receipt_and_its_record(tmp_path, catalog, capsys):
    (tmp_path / "talk.mp3").write_bytes(MP3)
    main, backup = tmp_path / "course-audio", tmp_path / "course-audio-backup"
    words = ("add", tmp_path / "talk.mp3", "--root", catalog, "--to", main, "--to", backup, "--title", "Ridge in five minutes",
             "--about", "topic-ridge", "--from", "source-hoerl@p. 55", "--made-with", "lab/voice-1", "--seconds", "72.5",
             "--credit", "Ada", "--license", "CC-BY-4.0", "--summary", "A short talk.")
    path = name_of("audio", MP3, "mp3")
    code, done = run(capsys, *words)
    assert code == 0
    assert (done["path"], done["record"], done["new_record"]) == (path, "audio-ridge-in-five-minutes", True)
    for folder in (main, backup):
        assert (folder / path).read_bytes() == MP3
        note = json.loads((folder / path).with_suffix(".json").read_text(encoding="utf-8"))
        assert note["contract"] == "learn.file-receipt.v1"
        assert (note["path"], note["bytes"], note["made_with"], note["license"]) == (path, len(MP3), "lab/voice-1", "CC-BY-4.0")
        # It says what it was made from without the catalog, too.
        assert note["made_from"] == [{"id": "source-hoerl", "title": "Hoerl", "url": "https://example.org/ridge.pdf", "locator": "p. 55"}]
        assert note["about"] == [{"id": "topic-ridge", "title": "Ridge"}]
        assert note["catalog"].startswith("tree-")
    # The catalog is still valid, and it names the file.
    rows = {row["id"]: row for row in load_content_tree(catalog).catalog["subjects"]}
    row = rows["audio-ridge-in-five-minutes"]
    assert row["media"] == {"made_with": "lab/voice-1", "path": path, "bytes": len(MP3), "duration_seconds": 72.5}
    assert (row["related"], row["domains"], row["authors"]) == (["topic-ridge"], ["statistics"], ["Ada"])
    (sources,) = [section for section in row["sections"] if section["id"] == "evidence"]
    assert sources["citations"] == [{"source_id": "source-hoerl", "locator": "p. 55"}]

    # Again: nothing is new, and nothing is changed.
    before = {file: file.read_bytes() for file in tmp_path.rglob("*.json")}
    code, done = run(capsys, *words)
    assert code == 0 and not done["new_record"] and not any(row["new"] for row in done["folders"])
    assert {file: file.read_bytes() for file in tmp_path.rglob("*.json")} == before


def test_a_title_that_is_taken_gets_a_number(tmp_path, catalog, capsys):
    for data in (MP3, MP3 + b"!"):
        (tmp_path / "talk.mp3").write_bytes(data)
        _code, done = run(capsys, "add", tmp_path / "talk.mp3", "--root", catalog, "--to", tmp_path / "s", "--title", "Ridge")
    assert done["record"] == "audio-ridge-2"


def test_a_picture_becomes_a_whiteboard_and_a_film_knows_youtube(tmp_path, catalog, capsys):
    (tmp_path / "a.png").write_bytes(PNG)
    (tmp_path / "a.mp4").write_bytes(MP4)
    _code, one = run(capsys, "add", tmp_path / "a.png", "--root", catalog, "--to", tmp_path / "s", "--title", "Bias", "--alt", "Two curves")
    _code, two = run(capsys, "add", tmp_path / "a.mp4", "--root", catalog, "--to", tmp_path / "s", "--title", "Film", "--youtube", "abcdefghijk")
    rows = {row["id"]: row for row in load_content_tree(catalog).catalog["subjects"]}
    assert rows[one["record"]]["media"] == {"path": name_of("image", PNG, "png"), "bytes": len(PNG), "alt": "Two curves"}
    assert rows[two["record"]]["media"]["youtube_id"] == "abcdefghijk"


@pytest.mark.parametrize(("name", "data", "more", "message"), [
    ("a.png", PNG, (), "--alt"),
    ("a.mp3", MP3, ("--about", "topic-none"), "no such record"),
    ("a.mp3", MP3, ("--from", "topic-ridge"), "no such source"),
    ("a.mp4", MP4, ("--youtube", "short"), "11 characters"),
    ("a.zip", b"PK\3\4", (), "not one of"),
])
def test_a_mistake_changes_nothing(tmp_path, catalog, capsys, name, data, more, message):
    (tmp_path / name).write_bytes(data)
    before = sorted(catalog.rglob("*"))
    code, said = run(capsys, "add", tmp_path / name, "--root", catalog, "--to", tmp_path / "s", "--title", "T", *more)
    assert code == 2 and message in said
    assert sorted(catalog.rglob("*")) == before and not (tmp_path / "s").exists()


def test_a_trial_run_says_what_it_would_do(tmp_path, catalog, capsys, monkeypatch):
    monkeypatch.setattr(_media_cli, "GIT_LIMIT", 10)
    (tmp_path / "talk.mp3").write_bytes(MP3)
    before = sorted(catalog.rglob("*"))
    code, done = run(capsys, "add", tmp_path / "talk.mp3", "--root", catalog, "--to", tmp_path / "s", "--title", "T", "--dry-run")
    assert code == 0 and done["files"] and "over 100 MB" in done["warnings"][0]
    assert sorted(catalog.rglob("*")) == before and not (tmp_path / "s").exists()


# -- check and copy ----------------------------------------------------------


def list_of(folder, setting, *rows):
    """Write the list of a site into *folder*, as a build does."""
    target = folder / "html" / "_static" / _media.FILE_LIST
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(_media.file_list(rows, media_stores(setting))), encoding="utf-8")
    return target


def sound(name, data):
    return record("audio", name, media={"path": name_of("audio", data, "mp3"), "bytes": len(data)})


def test_every_place_is_asked(tmp_path, server, capsys):
    path = name_of("audio", MP3, "mp3")
    server.files = {f"/{place}/{path}": data for place, data in {
        "main": MP3, "no-ranges": MP3, "short": MP3[:-1], "changed": MP3[:-1] + b"X", "tired": MP3}.items()}
    server.answers = {f"/tired/{path}": [503], f"/closed/{path}": [403]}
    places = [f"{server.address}/{name}/{{path}}" for name in ("main", "no-ranges", "short", "changed", "tired", "gone", "closed")]
    site = list_of(tmp_path, {"audio": places}, sound("One", MP3))
    code, rows = run(capsys, "check", site)
    assert code == 1
    assert [row["problem"] for row in rows] == [
        "", "", f"{len(MP3) - 1} bytes instead of {len(MP3)}", "", "", "not there", "answers 403"]
    assert [row["role"] for row in rows] == ["main", *["copy"] * 6]
    assert server.sent[f"/main/{path}"] == 1, "a film is not fetched to learn its size"
    # Reading finds what the size does not show.
    _code, rows = run(capsys, "check", site, "--deep")
    assert "not the one that the name says" in rows[3]["problem"] and not rows[0]["problem"]
    assert run(capsys, "check", site, "--kind", "video") == (0, [])


def test_a_server_that_is_away_is_a_problem_and_no_crash(tmp_path, capsys):
    site = list_of(tmp_path, {"audio": "http://127.0.0.1:9/{path}"}, sound("One", MP3))
    code, rows = run(capsys, "check", site)
    assert code == 1 and rows[0]["problem"].startswith("no answer")


def test_the_list_of_a_published_site_leads_to_its_own_files(tmp_path, server, capsys):
    path = name_of("audio", MP3, "mp3")
    site = list_of(tmp_path, {"audio": ["/_static/media", "../media"]}, sound("One", MP3))
    server.files = {"/en/latest/_static/learn-media.json": site.read_bytes(),
                    f"/en/latest/_static/media/{path}": MP3, f"/en/media/{path}": MP3}
    assert run(capsys, "check", f"{server.address}/en/latest/_static/learn-media.json")[0] == 0
    # The same list on a disk leads to files on that disk.
    code, rows = run(capsys, "check", site)
    assert code == 1 and [row["problem"] for row in rows] == ["not there"] * 2
    for folder in (tmp_path / "html" / "_static" / "media", tmp_path / "media"):
        (folder / path).parent.mkdir(parents=True)
        (folder / path).write_bytes(MP3)
    assert run(capsys, "check", site, "--deep")[0] == 0


def test_a_film_that_youtube_no_longer_shows_is_found(tmp_path, server, capsys, monkeypatch):
    monkeypatch.setattr(_media_cli, "_YOUTUBE", server.address + "/oembed/")
    server.files = {"/oembed/abcdefghijk": b"{}"}
    site = list_of(tmp_path, {}, record("video", "One", media={"youtube_id": "abcdefghijk"}),
                   record("video", "Two", media={"youtube_id": "gone-gone-x"}))
    code, rows = run(capsys, "check", site)
    assert code == 1
    assert [(row["place"], row["problem"], row["used_by"]) for row in rows] == [
        ("YouTube", "", ["video-one"]), ("YouTube", "cannot be shown: not there", ["video-two"])]


def test_a_copy_is_filled_from_the_first_place_that_has_the_right_file(tmp_path, server, capsys):
    other = MP3 + b"other"
    first, second = name_of("audio", MP3, "mp3"), name_of("audio", other, "mp3")
    note = json.dumps({"contract": "learn.file-receipt.v1", "path": first}).encode()
    server.files = {f"/main/{first}": MP3[:-1] + b"X", f"/copy/{first}": MP3, f"/copy/{first[:-4]}.json": note, f"/main/{second}": other,
                    f"/main/{second[:-4]}.json": b"<html>not a receipt</html>"}
    site = list_of(tmp_path, {"audio": [f"{server.address}/{name}/{{path}}" for name in ("main", "copy")]}, sound("One", MP3), sound("Two", other))
    backup = tmp_path / "backup"
    code, rows = run(capsys, "copy", site, "--to", backup)
    assert code == 0 and [row["done"] for row in rows] == ["copied", "copied"]
    assert (backup / first).read_bytes() == MP3 and (backup / second).read_bytes() == other
    assert (backup / first).with_suffix(".json").read_bytes() == note
    assert not (backup / second).with_suffix(".json").exists()
    # Again: nothing is fetched. A damaged file is made good.
    server.asked.clear()
    assert [row["done"] for row in run(capsys, "copy", site, "--to", backup)[1]] == ["there", "there"]
    assert not server.asked
    (backup / first).write_bytes(b"damaged")
    assert run(capsys, "copy", site, "--to", backup)[0] == 0
    assert (backup / first).read_bytes() == MP3


def test_a_file_that_no_place_has_is_said(tmp_path, server, capsys):
    site = list_of(tmp_path, {"audio": f"{server.address}/{{path}}"}, sound("One", MP3))
    code, rows = run(capsys, "copy", site, "--to", tmp_path / "backup")
    assert code == 1 and "404" in rows[0]["problem"] and not list((tmp_path / "backup").rglob("*"))


@pytest.mark.parametrize("change", [
    lambda found: found.update(contract="other"),
    lambda found: found["files"][0].update(path="../../etc/passwd"),
    lambda found: found["files"][0].update(path="audio/ab/x.mp3"),
])
def test_a_list_that_leads_elsewhere_is_refused(tmp_path, capsys, change):
    site = list_of(tmp_path, {"audio": "../media"}, sound("One", MP3))
    found = json.loads(site.read_text(encoding="utf-8"))
    change(found)
    site.write_text(json.dumps(found), encoding="utf-8")
    assert run(capsys, "copy", site, "--to", tmp_path / "backup")[0] == 2
    assert not (tmp_path / "backup").exists()


@pytest.mark.parametrize("source", ["none.json", "file:///etc/passwd", "ftp://example.org/a.json"])
def test_a_list_that_cannot_be_read_is_said(tmp_path, capsys, source):
    code, said = run(capsys, "check", source)
    assert code == 2 and said.startswith("media: ")


def test_the_words_for_people(tmp_path, catalog, capsys):
    (tmp_path / "talk.mp3").write_bytes(MP3)
    store = tmp_path / "html" / "_static" / "media"
    assert _media_cli.main(["add", str(tmp_path / "talk.mp3"), "--root", str(catalog), "--to", str(store), "--title", "T"]) == 0
    assert "new record audio-t" in capsys.readouterr().out
    site = list_of(tmp_path, {"audio": ["/_static/media", "../none"]}, sound("One", MP3))
    assert _media_cli.main(["check", str(site)]) == 1
    said = capsys.readouterr().out
    # How much, then only what is wrong: a site may have a thousand files.
    assert said.splitlines() == ["main    /_static/media/: 1, all there", "copy    ../none/: 1, 1 with a problem",
                                 f"{name_of('audio', MP3, 'mp3')}  ../none/  not there  (used by audio-one)"]
    assert _media_cli.main(["copy", str(site), "--to", str(tmp_path / "none")]) == 0
    said = capsys.readouterr()
    assert said.out == "copied: 1\n" and said.err.startswith("1 of 1: audio/")
    assert _media_cli.main(["check", str(site)]) == 0
    assert _media_cli.main(["check", str(list_of(tmp_path, {}, record("video", "One", media={"youtube_id": "abcdefghijk"}))), "--kind", "audio"]) == 0
    assert "names no file" in capsys.readouterr().out


def test_a_film_is_never_held_in_memory(tmp_path, catalog, capsys, monkeypatch):
    """A film may have five gigabytes: no more than one piece of it is read at a time."""
    monkeypatch.setattr(_media_cli, "_CHUNK", 1000)
    data = b"\0\0\0\x18ftypmp42" + bytes(range(256)) * 40
    (tmp_path / "film.mp4").write_bytes(data)
    asked, pour = [], _media_cli._pour

    class Counted:
        def __init__(self, source):
            self.source = source

        def read(self, size):
            asked.append(size)
            return self.source.read(size)

    monkeypatch.setattr(_media_cli, "_pour", lambda source, out=None, most=float("inf"): pour(Counted(source), out, most))
    code, result = run(capsys, "add", tmp_path / "film.mp4", "--root", catalog, "--to", tmp_path / "s", "--title", "T")
    assert code == 0 and (tmp_path / "s" / result["path"]).read_bytes() == data
    assert max(asked) <= 1000 and len(asked) > 20


def test_a_server_that_never_stops_is_left(tmp_path):
    class Endless:
        read_so_far = 0

        def read(self, size):
            Endless.read_so_far += size
            assert Endless.read_so_far < 10 * _media_cli._CHUNK, "read for ever"
            return b"x" * size

    with pytest.raises(_media_cli.MediaError, match="not the one"):
        _media_cli._compare(Endless(), name_of("audio", MP3, "mp3"), len(MP3))
    assert Endless.read_so_far == len(MP3) + 1


def test_a_text_is_looked_at_as_a_whole(tmp_path, catalog, capsys, monkeypatch):
    monkeypatch.setattr(_media_cli, "TEXT_LIMIT", 100)
    (tmp_path / "notes.md").write_text("# Notes\n" + "a" * 200, encoding="utf-8")
    assert _media_cli.main(["add", str(tmp_path / "notes.md"), "--root", str(catalog), "--to", str(tmp_path / "s"), "--title", "T"]) == 2
    assert "too long for a text" in capsys.readouterr().err and not (tmp_path / "s").exists()


def test_a_run_that_was_stopped_begins_again(tmp_path, server, capsys, monkeypatch):
    """The receipt is there before the file has its name, so neither is missing for good."""
    path = name_of("audio", MP3, "mp3")
    note = json.dumps({"contract": "learn.file-receipt.v1", "path": path}).encode()
    server.files = {f"/{path}": MP3, f"/{path[:-4]}.json": note}
    site, backup = list_of(tmp_path, {"audio": f"{server.address}/{{path}}"}, sound("One", MP3)), tmp_path / "backup"

    def stop(*_args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(_media_cli, "_put_receipt", stop)
        with pytest.raises(KeyboardInterrupt):
            _media_cli.main(["copy", str(site), "--to", str(backup)])
    assert not [found for found in backup.rglob("*") if found.is_file()]
    assert run(capsys, "copy", site, "--to", backup)[0] == 0
    assert (backup / path).read_bytes() == MP3 and (backup / path).with_suffix(".json").read_bytes() == note
