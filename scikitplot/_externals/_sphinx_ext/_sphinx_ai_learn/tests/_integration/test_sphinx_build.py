"""Real Sphinx builds for the JSON materializer lifecycle."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

from _sphinx_ext._sphinx_ai_learn._materialize import canonical_prompt_json_files, canonical_record_json_files, record_docpath

EXT = Path(__file__).resolve().parents[4]


def _write_record_tree(root, subjects, prompts=()):
    root.mkdir(parents=True, exist_ok=True)
    for subject in subjects:
        for relative, raw in canonical_record_json_files(subject, prompts).items():
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)


def _topic(title="Custom topic"):
    return {
        "id": "topic-a",
        "kind": "topic",
        "title": title,
        "summary": "</script><script>window.INJECTED=true</script>",
        "created_at": "2026-09-19T12:10:00Z",
        "domains": [],
        "related": [],
        "sections": [
            {
                "id": "summary",
                "title": "Summary",
                "body": ".. raw:: html\n\n   <img src=x onerror=alert(1)>",
                "citations": [],
                "links": [],
            }
        ],
    }


def build(tmp_path, theme="pydata_sphinx_theme", namespace="_sphinx_ext", extra="", subjects=(), prompts=(), files=(), builder="html"):
    source = tmp_path / "source"
    source.mkdir()
    for name, content in dict(files).items():
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_bytes(content)
    _write_record_tree(source / "learn-ai", [_topic(), *subjects], prompts)
    root = str(EXT)
    config = "import sys\nsys.path.insert(0, " + repr(root) + ")\n"
    if namespace.startswith("scikitplot"):
        config += (
            "import types\n"
            "for name, path in [('scikitplot', " + repr(str(EXT.parent)) + "), "
            "('scikitplot._externals', " + repr(root) + ")]:\n"
            "    module = types.ModuleType(name); module.__path__ = [path]; sys.modules[name] = module\n"
        )
    config += (
        "project = 'Learn test'\n"
        "extensions = [" + repr(namespace + "._sphinx_ai_learn") + "]\n"
        "html_theme = " + repr(theme) + "\n"
        "ai_learn_content_root = 'learn-ai'\n"
    ) + extra
    (source / "conf.py").write_text(config, encoding="utf-8")
    (source / "index.rst").write_text("Home\n====\n\n.. toctree::\n\n   hub\n", encoding="utf-8")
    (source / "hub.rst").write_text(
        "Hub\n===\n\n.. ai-learn::\n\n.. ai-learn::\n   :subject: topic-a\n", encoding="utf-8"
    )
    out = tmp_path / "html"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "sphinx",
            "-b",
            builder,
            "-j",
            "2",
            "-W",
            str(source),
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    return result, source, out


def _installed_html_themes() -> frozenset:
    """
    Return the names of the HTML themes Sphinx can load in this environment.

    Sphinx finds a theme in two places: the themes it ships in its own
    ``themes`` directory, and distributions that register an entry point in
    the ``sphinx.html_themes`` group. This reads the same two places, so the
    answer is Sphinx's own rather than a guess from an import name.
    """
    import sphinx
    from importlib import metadata

    builtin = {
        path.name
        for path in (Path(sphinx.__file__).resolve().parent / "themes").iterdir()
        if path.is_dir()
    }
    points = metadata.entry_points()
    if hasattr(points, "select"):  # Python 3.10+
        registered = {point.name for point in points.select(group="sphinx.html_themes")}
    else:  # Python 3.8 and 3.9 return a mapping of group to entry points
        registered = {point.name for point in points.get("sphinx.html_themes", ())}
    return frozenset(builtin | registered)


#: The theme Sphinx itself depends on. It is present wherever Sphinx is, so the
#: non-PyData path of the extension is always exercised and never skipped.
_BUNDLED_THEME = "alabaster"


@pytest.mark.parametrize("theme", ["pydata_sphinx_theme", "furo", _BUNDLED_THEME])
def test_theme_build_static_fallback_and_page_scoped_assets(tmp_path, theme):
    # A third-party theme is an optional package. Where it is not installed
    # the build cannot start, which says nothing about the extension, so that
    # one parameter is reported as skipped with the reason. The bundled theme
    # has no such excuse: its absence is a broken Sphinx and must fail.
    if theme != _BUNDLED_THEME and theme not in _installed_html_themes():
        pytest.skip(f"the {theme!r} HTML theme is not installed in this environment")
    result, source, out = build(tmp_path, theme)
    assert result.returncode == 0, result.stdout + result.stderr
    hub = (out / "hub.html").read_text(encoding="utf-8")
    assert hub.count("data-skplt-learn-ai-mount") == 2
    assert "ai-learn.js" in hub
    assert "ai-learn.js" not in (out / "index.html").read_text(encoding="utf-8")
    assert "<script>window.INJECTED" not in hub
    assert "<img src=x" not in hub
    assert "Custom topic" in hub and "raw:: html" in hub
    assert (out / "_static" / "ai-learn.css").is_file()
    assert list((source / "learn-ai").rglob("*.rst"))


#: The smallest PNG.
PIXEL = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
#: One published record of every medium, all about the topic of :func:`_topic`.
MEDIA = {
    "audio": {"media": {"src": "/_static/learn/one.mp3"}},
    "document": {"media": {"src": "/_static/learn/one.md"}},
    "whiteboard": {"url": "https://example.org/board", "media": {"image": "/_static/learn/one.png", "alt": "A board"}},
    "video": {"url": "https://example.org/film", "media": {"youtube_id": "abcdefghijk"}},
}


@pytest.mark.parametrize("builder", ["html", "dirhtml"])
@pytest.mark.parametrize("kind", sorted(MEDIA))
def test_a_topic_shows_its_media_and_every_address_works(tmp_path, kind, builder):
    record = {"id": f"{kind}-a", "kind": kind, "title": f"First {kind}", "created_at": "2026-09-20T12:10:00Z",
              "related": ["topic-a"], "sections": [], **MEDIA[kind]}
    result, _, out = build(tmp_path, theme=_BUNDLED_THEME, subjects=[record], builder=builder,
                           files={f"_static/learn/one.{end}": PIXEL for end in ("mp3", "md", "png")},
                           extra="extensions.append('_sphinx_ext._sphinxcontrib_youtube')\nhtml_static_path = ['_static']\n")
    assert result.returncode == 0, result.stderr
    (topic,) = (out / "learn-ai" / "topics").glob("*/index.html")
    (detail,) = (out / "learn-ai" / f"{kind}s").glob("*/index.html")
    pages = {page: _Addresses(page) for page in (topic, detail)}
    named = [href for href, text in pages[topic].links if text == f"First {kind}"]
    assert named, "the topic does not name it"
    for href in named:
        target = topic.parent / href.split("#")[0]
        assert (target / "index.html" if target.is_dir() else target).read_text(encoding="utf-8").count(f"First {kind}") > 1, href
    # A site can be below any path, so an address of its own never starts with "/".
    own = [address for page in pages.values() for address in page.all if "learn/one." in address]
    assert not [address for address in own if address.startswith("/")]
    if kind in ("audio", "document"):
        files = [page.parent / address for page, found in pages.items() for address in found.all if "learn/one." in address]
        assert files
        assert all(file.is_file() for file in files)


SHA = "ab" * 32
#: One record of every medium whose file is in a store.
STORED = {
    "audio": {"media": {"path": f"audio/ab/{SHA}.mp3", "bytes": 73421, "duration_seconds": 72.6}},
    "document": {"media": {"path": f"document/ab/{SHA}.pdf", "bytes": 1_200_000}},
    "whiteboard": {"media": {"path": f"image/ab/{SHA}.png", "bytes": len(PIXEL), "alt": "A board"}},
    "video": {"media": {"youtube_id": "abcdefghijk", "path": f"video/ab/{SHA}.mp4", "bytes": len(PIXEL)}},
}
STORES = {
    "site": "https://github.com/lab/course",
    "audio": ["github", "huggingface"],
    "image": ["../media", "/_static/media"],
    "video": ["/_static/media", "youtube"],
}
RAW = "https://raw.githubusercontent.com/lab"


def stored(**more):
    return [{"id": f"{kind}-a", "kind": kind, "title": f"First {kind}", "created_at": "2026-09-20T12:10:00Z",
             "related": ["topic-a"], "sections": [], **STORED[kind], **more} for kind in STORED]


@pytest.mark.parametrize("builder", ["html", "dirhtml"])
def test_a_file_in_a_store_is_shown_from_every_page_that_names_it(tmp_path, builder):
    files = {f"_static/media/{row['media']['path']}": PIXEL for row in stored() if row["kind"] in ("whiteboard", "video")}
    lists = {f"learn-ai/{kind}s/index.json": json.dumps({
        "contract": "learn.page.v1", "view": "media-gallery", "kind": kind, "title": f"All {kind}s"}).encode() for kind in ("video", "whiteboard")}
    files["all.rst"] = b":orphan:\n\nAll\n===\n\n.. toctree::\n\n   learn-ai/videos/index\n   learn-ai/whiteboards/index\n"
    result, _, out = build(tmp_path, theme=_BUNDLED_THEME, subjects=stored(), builder=builder, files={**files, **lists},
                           extra=f"html_static_path = ['_static']\nai_learn_media_store = {STORES!r}\nsuppress_warnings = ['toc']\n")
    assert result.returncode == 0, result.stderr
    (topic,) = (out / "learn-ai" / "topics").glob("*/index.html")
    pages = {kind: next((out / "learn-ai" / f"{kind}s").glob("*/index.html")) for kind in STORED}
    root = "../../.."  # From learn-ai/audios/<record>/index.html to the root of the site.

    # A recording: every place, the main one first, and nothing is fetched before it is played.
    sound = STORED["audio"]["media"]["path"]
    sources = [f"{RAW}/course-audio/main/{sound}", f"https://huggingface.co/datasets/lab/course-audio-backup/resolve/main/{sound}"]
    for page in (topic, pages["audio"]):
        html = page.read_text(encoding="utf-8")
        assert re.findall(r'<source src="([^"]+)" type="audio/mpeg">', html) == sources
        assert '<audio controls preload="none"' in html and "MP3 · 1 min 13 s · 73 KB" in html

    # A film: the first place of the setting shows it, here a folder of the site itself.
    film = f"{root}/_static/media/{STORED['video']['media']['path']}"
    for page in (topic, pages["video"]):
        html = page.read_text(encoding="utf-8")
        assert re.findall(r'<source src="([^"]+)" type="video/mp4">', html) == [film]
        assert (page.parent / film).is_file()
        assert "youtube-nocookie" not in html

    # A document of another server is opened; a browser would not save it.
    html = pages["document"].read_text(encoding="utf-8")
    assert f'href="{RAW}/course-document/main/{STORED["document"]["media"]["path"]}"' in html
    assert "PDF · 1.2 MB" in html and ">Download<" not in html

    # A picture: its other places are beside it, seen from the page.
    picture = STORED["whiteboard"]["media"]["path"]
    copy = f"{root}/_static/media/{picture}"
    for page in (topic, pages["whiteboard"]):
        html = page.read_text(encoding="utf-8")
        assert re.findall(r'data-copies="([^"]+)">\s*(?:<a [^>]*>)?\s*<img[^>]*src="([^"]+)"', html) == [(copy, f"{root}/../media/{picture}")]
        assert (page.parent / copy).is_file()

    # The lists show them too, and so does what a browser adds to a list.
    html = (out / "learn-ai" / "videos" / "index.html").read_text(encoding="utf-8")
    assert f'<source src="../../_static/media/{STORED["video"]["media"]["path"]}">' in html
    html = (out / "learn-ai" / "whiteboards" / "index.html").read_text(encoding="utf-8")
    assert f'data-copies="../../_static/media/{picture}"' in html and f'src="../../../media/{picture}"' in html
    rows = json.loads((out / "_static" / "learn-catalog.js").read_text(encoding="utf-8").split("=", 1)[1].rstrip(";\n"))
    by_kind = {row["kind"]: row for row in rows}
    assert by_kind["video"]["film"] == [f"_static/media/{STORED['video']['media']['path']}"]
    assert (by_kind["whiteboard"]["image"], by_kind["whiteboard"]["copies"]) == (f"../media/{picture}", [f"_static/media/{picture}"])

    # The script that takes a copy is on these pages, and on no other.
    named = {page for page in out.rglob("*.html") if "media-player.js" in page.read_text(encoding="utf-8")}
    assert named >= {topic, *pages.values()} and out / "index.html" not in named

    # What anybody can check from outside.
    found = json.loads((out / "_static" / "learn-media.json").read_text(encoding="utf-8"))
    assert [row["path"].split("/")[0] for row in found["files"]] == ["audio", "document", "image", "video"]
    assert [place["address"] for place in found["files"][0]["places"]] == sources


@pytest.mark.parametrize(("extra", "message"), [
    ("", "does not say where these files are kept: audio-a (audio): audio/ab/"),
    ("ai_learn_media_store = {'audio': 'githup'}\n", "ai_learn_media_store: audio: 'githup' is not a place"),
    ("ai_learn_media_store = {'site': 'https://github.com/lab/course', 'audio': '/_static/media'}\n", "there is no file /_static/media/audio/ab/"),
])
def test_a_file_that_nobody_can_find_stops_the_build(tmp_path, extra, message):
    record = next(row for row in stored() if row["kind"] == "audio")
    result, _, _ = build(tmp_path, theme=_BUNDLED_THEME, subjects=[record], extra="html_static_path = ['_static']\n" + extra,
                         files={"_static/a.txt": b"x"})
    assert result.returncode != 0
    assert message in result.stderr


def _prompt(identity, order, **more):
    return {"id": identity, "title": identity.title(), "author": "Ada", "authors": ["Ada"], "description": f"What {identity} adds.", "instruction": "Write it.",
            "empty_message": f"No {identity} yet.", "default_enabled": True, "order": order, **more}


def _text(identity, title):
    return {"id": identity, "title": title, "body": f"About {title}.", "citations": [], "links": []}


@pytest.mark.parametrize("builder", ["html", "text"])
def test_every_part_of_a_topic_is_a_card_and_all_topics_have_one_order(tmp_path, builder):
    topic = {**_topic("Step size"), "id": "topic-b", "sections": [
        _text("glossary", "Glossary"), _text("simple", "Simple"), _text("continue-learning", "Continue Learning"), _text("what-it-is", "What it is"),
        _text("summary", "Summary")]}
    problem = {"id": "problem-a", "kind": "problem", "title": "An open question", "summary": "Unknown.", "created_at": "2026-09-20T12:10:00Z",
               "domains": [], "related": ["topic-b"], "sections": []}
    old = [_prompt("simple", 10), _prompt("glossary", 20)]
    # The author added these when the topic was written already: its JSON does not list them.
    new = [_prompt("later", 30), _prompt("rare", 40, default_enabled=False)]
    files = {f"learn-ai/{name}": raw for name, raw in canonical_prompt_json_files([*old, *new]).items()}
    files["learn-ai/whiteboards/new.json"] = json.dumps({
        "contract": "learn.page.v1", "view": "media-create", "kind": "whiteboard", "title": "Create a Whiteboard", "hide_secondary_sidebar": True}).encode()
    files["whiteboards.rst"] = b":orphan:\n\nMake\n====\n\n.. toctree::\n\n   learn-ai/whiteboards/new\n"
    # An author can place a part without a heading of its own, and link to it.
    files["by-hand.rst"] = b":orphan:\n\nBy hand\n=======\n\n.. ai-topic-page:: topic-b\n\n.. _its-head:\n\n.. ai-topic-overview:: topic-b\n"
    result, _, out = build(tmp_path, theme=_BUNDLED_THEME, subjects=[topic, problem], prompts=old, files=files, builder=builder)
    assert result.returncode == 0, result.stderr
    (page,) = [path for path in (out / "learn-ai" / "topics").glob(f"*/index.{'html' if builder == 'html' else 'txt'}")
               if "About What it is." in path.read_text(encoding="utf-8")]
    html = page.read_text(encoding="utf-8")
    if builder == "text":
        # Paper has what somebody wrote, and nothing to press.
        assert re.findall(r"^(.+)\n[*=~-]{4,}$", html, re.MULTILINE) == [
            "Step size", "Overview", "What it is", "Topic Prompts", "Simple", "Glossary", "Open Problems", "Continue Learning"]
        assert not re.search("Whiteboard|Later|Rare|No one has|Published|Community", html)
        (other,) = [text for text in (path.read_text(encoding="utf-8") for path in page.parent.parent.glob("*/index.txt")) if text != html]
        assert re.findall(r"^(.+)\n[*=~-]{4,}$", other, re.MULTILINE) == ["Custom topic", "Overview"]
        return
    # The headings of its parts; a card inside a part has one too.
    heads = re.findall(r"<section[^>]*>(?:\s*<span[^>]*></span>)*\s*<(h[123])[^>]*>(.*?)<", html)
    assert heads == [("h1", "Step size"), ("h2", "Overview"), ("h2", "What it is"), ("h2", "Media"), ("h3", "Whiteboard"),
                     ("h2", "Topic Prompts"), ("h3", "Simple"), ("h3", "Glossary"), ("h3", "Later"), ("h3", "Rare"),
                     ("h2", "Open Problems"), ("h2", "Continue Learning"), ("h2", "Tweets"), ("h2", "HackerNews")]
    # This site can make whiteboards. Of a film, audio and a document it has neither a studio nor a list, and so no empty part.
    order = ["topic", "summary", "what-it-is", "page-media", "whiteboard", "topic-prompts", "simple", "glossary", "later", "rare",
             "open-problems", "continue-learning", "tweets", "hackernews"]
    cards = re.findall(r'<div class="learn-section" data-section="([a-z-]+)" data-state="(\w+)">(.*?)<div class="learn-actions"', html, re.DOTALL)
    assert [name for name, _, _ in cards] == [name for name in order if name not in {"topic", "page-media", "topic-prompts"}]
    states = {name: re.sub("<[^>]+>", "", bar).strip() for name, _, bar in cards}
    assert [name for name, state, _ in cards if state == "ready"] == ["summary", "what-it-is", "simple", "glossary", "open-problems", "continue-learning"]
    assert (states["summary"], states["later"], states["whiteboard"]) == ("Published", "AI draft not generated", "None yet")
    # Every part has one address, the contents lead to all of them, and the script knows the same order.
    # The head of a topic was a part of its own. Its addresses still lead to the overview.
    for name in order:
        assert html.count(f'id="learn-topic-b-{name}"') == 1, name
    contents = html.split('<details class="learn-contents">', 1)[1].split("</details>", 1)[0]
    assert re.findall(r'<li[^>]*><a href="#learn-topic-b-([a-z-]+)" data-toc-section="\1">', contents) == order[1:]
    overview = html.split('<div class="learn-section" data-section="summary"')[0].rsplit("<section", 1)[1]
    assert all(f'id="{old}"' in overview for old in ("topic", "summary", "learn-topic-b-topic", "learn-topic-b-summary"))
    assert html.count("data-bookmark") == html.count("data-reading") == 1
    payload = json.loads(re.search(r'<script type="application/json" class="learn-page-data">(.*?)</script>', html, re.DOTALL)[1])
    assert [row["id"] for row in payload["sections"] if row["id"] in order] == order
    # What is off until a reader wants it does not flash up: the server says so, in the page and in its contents.
    assert re.findall(r'<section class="learn-off" id="([a-z-]+)"', html) == ["rare"]
    assert re.findall(r'<li class="learn-off"><a[^>]*data-toc-section="([a-z-]+)"', contents) == ["rare"]
    # A medium is made in its studio, and this site has only one of them.
    makes = re.findall(r'<a class="learn-button learn-primary" href="([^"]+)">Create Whiteboard</a>', html)
    assert [address.replace("&amp;", "&") for address in makes] == ["../../whiteboards/new.html?mode=topic&id=topic-b"]
    assert "No later yet." in html
    assert (out / "by-hand.html").read_text(encoding="utf-8").count('id="its-head"') == 1


@pytest.mark.parametrize("builder", ["html", "text"])
def test_an_author_can_write_a_line_below_the_title(tmp_path, builder):
    """Without it a page begins with its first part. With it nothing else on the page changes."""
    base = {"kind": "topic", "title": "Step size", "summary": "The text of the lists.", "domains": [], "related": [], "sections": [_text("summary", "Summary")]}
    leads = {"no-field": {}, "empty": {"lead": ""}, "line": {"lead": "Read **this** first: `<script>alert(1)</script>`"}, "hebrew": {"lead": "דבורים הן חרקים"}}
    topics = [{**base, **more, "id": f"topic-{name}", "created_at": f"2026-10-0{day}T12:10:00Z"} for day, (name, more) in enumerate(leads.items(), 1)]
    paper = {**base, "id": "paper", "kind": "source", "title": "Hoerl", "url": "https://example.org/a.pdf", "created_at": "2026-10-05T12:10:00Z", "lead": "The first paper on it.", "sections": []}
    # An author can place the line on a page of their own, too. Without a line nothing stands there.
    own = {"own.rst": b":orphan:\n\nOwn\n===\n\n.. ai-record-lead:: topic-empty\n\n.. ai-record-lead:: paper\n"}
    result, source, out = build(tmp_path, theme=_BUNDLED_THEME, subjects=[*topics, paper], builder=builder, files=own)
    assert result.returncode == 0, result.stderr
    assert sum("ai-record-lead" in path.read_text(encoding="utf-8") for path in (source / "learn-ai").rglob("*.rst")) == 3
    end = "html" if builder == "html" else "txt"
    pages = {name: next((out / "learn-ai" / folder).glob(f"2026100{day}T*/index.{end}")).read_text(encoding="utf-8")
             for day, (name, folder) in enumerate([*((name, "topics") for name in leads), ("paper", "sources")], 1)}
    if builder == "text":
        assert re.search(r"^Step size\n\*+\n+Read \*\*this\*\* first", pages["line"], re.MULTILINE)
        assert re.search(r"^Step size\n\*+\n+Overview\n", pages["empty"], re.MULTILINE)
        return
    assert [html.count("learn-lead") for html in pages.values()] == [0, 0, 1, 1, 1]
    assert re.findall('<p class="learn-lead">(.*?)</p>', (out / "own.html").read_text(encoding="utf-8")) == ["The first paper on it."]
    line = re.search(r'</h1>\s*<p class="learn-lead">(.*?)</p>', pages["line"], re.DOTALL)[1]
    assert line.startswith("Read <strong>this</strong> first: <code")
    assert "<script>" not in line
    assert "&lt;script&gt;" in line
    assert re.search(r'</h1>\s*<p class="learn-lead">The first paper on it\.</p>', pages["paper"])
    # A page of one part has the title of that part, so the line is not there.
    parts = [path for path in (out / "learn-ai").glob("*/*/*.html") if path.name != "index.html"]
    assert parts
    assert not [path for path in parts if "learn-lead" in path.read_text(encoding="utf-8")]


def test_a_site_that_merged_two_drafts_of_one_topic_is_built(tmp_path):
    drafts = [{**_topic("Step size"), "id": "topic-b", "created_at": f"2026-09-{day}T12:10:00Z",
               "authors": [name], "provenance": {"authorship": "ai-generated", "model": f"lab/{name}-model"}, "recipe": {"audiences": [reader]},
               "sections": [{"id": "summary", "title": "Summary", "body": f"Of day {day}.", "citations": [], "links": [], "contributors": [name], "active_generation_id": f"generation-{day}",
                             "generations": [{"id": f"generation-{day}", "created_at": f"2026-09-{day}T12:10:00Z", "body": f"Of day {day}.", "citations": [], "links": [], "contributors": [name],
                                              "provenance": {"authorship": "ai-generated", "model": f"lab/{name}-model"}}]}]} for day, name, reader in ((21, "Bo", "expert"), (20, "Lin", "general"))]
    result, source, out = build(tmp_path, theme=_BUNDLED_THEME, subjects=drafts)
    assert result.returncode == 0, result.stderr
    assert "topic-b stands in several folders and is shown as one record." in result.stdout
    assert "Left out: nothing." in result.stdout
    # The topic has one page, at the place of the older draft.
    assert sorted(path.parent.name[:8] for path in (out / "learn-ai" / "topics").glob("*/index.html")) == ["20260919", "20260920"]
    (page,) = (out / "learn-ai" / "topics").glob("20260920T*/index.html")
    html = page.read_text(encoding="utf-8")
    # The newer text is on the page, and the older one is an earlier version of it.
    assert re.search(r'<div class="learn-prose[^"]*">\s*<p>Of day 21\.</p>', html)
    assert "Of day 20." in html
    assert "Of day 20." not in re.search(r'<div class="learn-prose[^"]*">(.*?)</div>', html, re.DOTALL)[1]
    # Each text says who made it and how. The record names both people beside no model.
    says = re.sub(r"\s+", " ", re.sub("<[^>]+>", " ", html))
    assert "This topic: Written by AI" not in says
    assert "lab/Bo-model" in says
    assert "lab/Lin-model" not in says.split("Versions")[0]
    # The files of both authors are as they were.
    assert len(list((source / "learn-ai" / "topics").glob("*/index.json"))) == 3


def test_another_record_has_the_same_cards_and_a_source_leads_to_its_source(tmp_path):
    source = {"id": "source-hoerl", "kind": "source", "title": "Hoerl 1970", "url": "https://example.org/ridge.pdf?a=1&b=2", "summary": "", "publisher": "Technometrics",
              "format": "paper", "created_at": "2026-09-20T12:10:00Z", "domains": [], "related": ["topic-b"], "sections": [_text("overview", "Overview")]}
    problem = {"id": "problem-a", "kind": "problem", "title": "An open question", "summary": "Unknown.", "created_at": "2026-09-20T12:10:00Z",
               "domains": [], "related": [], "sections": [_text("statement", "Statement")]}
    result, _, out = build(tmp_path, theme=_BUNDLED_THEME, subjects=[{**_topic("Step size"), "id": "topic-b"}, source, problem])
    assert result.returncode == 0, result.stderr

    def cards(folder):
        ((path),) = (out / "learn-ai" / folder).glob("*/index.html")
        html = path.read_text(encoding="utf-8")
        return html, re.findall(r'<div class="learn-section" data-section="([a-z-]+)" data-state="(\w+)">', html)

    html, found = cards("sources")
    assert found == [("overview", "ready"), ("scope", "empty"), ("key-points", "empty"), ("related", "ready")]
    line = re.search(r'<p class="learn-original">(.*?)</p>', html, re.DOTALL)[1]
    assert 'href="https://example.org/ridge.pdf?a=1&amp;b=2" target="_blank" rel="noopener noreferrer"' in line
    assert re.sub("<[^>]+>", "", line) == "Open original source ↗ Technometrics · paper"
    html, found = cards("open-problems")
    assert found == [("statement", "ready"), ("background", "empty"), ("references", "empty"), ("related", "empty")]
    # Nobody can write the related topics here, so nobody is asked to.
    assert "No related topics are linked yet." in html
    assert "learn-original" not in html
    # The related topics have a card of their own, so the page does not list them again below it.
    assert "learn-related-mobile" not in cards("sources")[0]


def test_a_short_text_stands_where_a_draft_replaces_it_and_old_addresses_lead_to_their_parts(tmp_path):
    entry = {"summary": "Only a short text.", "created_at": "2026-09-20T12:10:00Z", "domains": [], "related": [], "sections": []}
    subjects = [{**entry, "id": "topic-b", "kind": "topic", "title": "Step size"}, {**entry, "id": "problem-a", "kind": "problem", "title": "An open question"},
                {**entry, "id": "source-a", "kind": "source", "title": "A paper", "url": "https://example.org/ridge.pdf"},
                *({"id": f"{kind}-a", "kind": kind, "title": f"First {kind}", "created_at": "2026-09-20T12:10:00Z", "related": ["topic-b"], "sections": [], **MEDIA[kind]} for kind in ("audio", "document"))]
    result, _, out = build(tmp_path, theme=_BUNDLED_THEME, subjects=subjects, files={f"_static/learn/one.{end}": PIXEL for end in ("mp3", "md")}, extra="html_static_path = ['_static']\n")
    assert result.returncode == 0, result.stderr
    pages = {folder: [html for html in (path.read_text(encoding="utf-8") for path in (out / "learn-ai" / folder).glob("*/index.html")) if "Only a short text." in html] for folder in ("topics", "open-problems", "sources")}
    for folder, (html,) in pages.items():
        body = html.split('<div class="learn-section"', 1)[1]
        prose = re.search(r'<div class="learn-prose[^"]*">(.*?)</div>', body, re.DOTALL)[1]
        assert re.sub("<[^>]+>", "", prose).strip() == "Only a short text.", folder
        assert body.split('class="learn-empty', 1)[0].count("Only a short text.") == 1, folder
    (topic,) = pages["topics"]
    for old, part in (("topic", "summary"), ("summary", "summary"), ("audio-explanation", "audio"), ("document", "document")):
        assert topic.count(f'id="{old}"') == 1, old
        assert f'data-section="{part}"' in topic.split(f'id="{old}"', 1)[1].split("</section>", 1)[0], old
    # The line below the button repeats the words of the reader, so Copy page leaves it out.
    lines = re.findall(r"<p[^>]* data-section-gets[^>]*>", topic)
    assert lines and all("data-ai-assistant-skip" in line for line in lines)


@pytest.mark.parametrize("builder", ["html", "text"])
def test_a_text_shows_its_sources_who_wrote_it_and_its_earlier_versions(tmp_path, builder):
    def version(number, body, *citations):
        return {"id": f"g{number}", "created_at": f"2026-12-0{number}T08:00:00Z", "body": body, "citations": list(citations),
                "links": [], "contributors": ["Anonymous"], "provenance": {"authorship": "ai-generated", "model": "lab/Small-1"}}

    def text(identity, *versions):
        now = versions[-1]
        return {"id": identity, "title": identity.title(), **{name: now[name] for name in ("body", "citations", "links", "contributors")},
                "generations": list(versions), "active_generation_id": now["id"]}

    source = {"id": "source-hoerl", "kind": "source", "title": "Hoerl <1970>", "url": "https://example.org/ridge.pdf", "summary": "",
              "created_at": "2026-09-20T12:10:00Z", "domains": [], "related": [], "sections": []}
    cited = {"source_id": "source-hoerl", "locator": "p. 55"}
    topic = {**_topic("Step size"), "id": "topic-b", "created_at": "2026-12-01T08:00:00Z", "related": ["source-hoerl"],
             "authors": ["Ada"], "provenance": {"authorship": "ai-generated", "model": "lab/Small-1"}, "sections": [
        text("summary", version(1, "The first words."), version(2, "The words now.", cited)),
        # The older one of two texts is published.
        text("what-it-is", version(5, "A later try."), version(3, "A claim.")), text("continue-learning", version(4, "- Why?"))]}

    def rating(section, generation, number, value):
        name = f"feedback-{number:048x}"
        return (f"learn-ai/{record_docpath(topic).rsplit('/', 1)[0]}/feedback/{section}/{generation}/{name}.json", json.dumps({
            "contract": "learn.generation-feedback.v1", "record_id": "topic-b", "section_id": section, "generation_id": generation,
            "feedback": {"id": name, "rating": value, "contributor": "Anonymous", "mode": "detailed"}}).encode())

    ratings = [rating("summary", "g1", 1, -3), rating("summary", "g2", 2, 5), rating("summary", "g2", 3, 1), rating("summary", "g2", 4, 0)]
    result, _, out = build(tmp_path, theme=_BUNDLED_THEME, subjects=[topic, source], files=ratings, builder=builder)
    assert result.returncode == 0, result.stderr
    if builder == "text":
        # A page without scripts and styles has the sources, too.
        (page,) = [path.read_text(encoding="utf-8") for path in (out / "learn-ai" / "topics").glob("*/index.txt")
                   if "The words now." in path.read_text(encoding="utf-8")]
        assert re.search(r"The words now\.\s+1\. Hoerl <1970>, p\. 55\s", page)
        (page,) = [path.read_text(encoding="utf-8") for path in (out / "learn-ai" / "sources").glob("*/index.txt")]
        assert "Open the original source" in page
        return
    (html,) = [path.read_text(encoding="utf-8") for path in (out / "learn-ai" / "topics").glob("*/index.html")
               if 'data-subject="topic-b"' in path.read_text(encoding="utf-8")]
    parts = {name: rest.split('<div class="learn-section"', 1)[0]
             for name, rest in re.findall(r'<div class="learn-section" data-section="([a-z-]+)"(.*?)(?=<div class="learn-section"|\Z)', html, re.DOTALL)}

    def said(name, pattern):
        return [" ".join(re.sub("<[^>]+>", " ", found).split()) for found in re.findall(pattern, parts[name], re.DOTALL)]

    line = r'<p class="learn-meta learn-byline">(.*?)</p>'
    # A record that a model wrote says so below its first text, too.
    # Where nobody knows, the page claims nothing.
    pages = [path.read_text(encoding="utf-8") for path in (out / "learn-ai" / "topics").glob("*/index.html")]
    cards = [page.split('<div class="learn-page-facts">')[1] for page in pages]
    lines = [[re.sub("<[^>]+>", "", row) for row in re.findall(line, card.split("</details>")[0])] for card in cards]
    assert sorted(lines) == [[], ["This topic: Written by AI (Small-1), proposed by Ada · 2026-12-01"]]
    assert said("summary", line)[0] == "Written by AI ( Small-1 ) · 2026-12-02"
    review = r'<p class="learn-meta" data-review>(.*?)</p>'
    assert said("summary", review) == ["Evidence review pending · 1 reference attached."]
    assert said("what-it-is", review) == ["No references attached · check this text before you rely on it."]
    # A question needs no source.
    assert said("continue-learning", review) == ["No references attached · evidence review not applicable."]
    # The sources are in the page once, closed.
    assert said("summary", r'<details class="learn-evidence">(.*?)</details>') == ["Evidence · 1 reference Hoerl &lt;1970&gt; , p. 55"]
    assert 'href="https://example.org/ridge.pdf"' in parts["summary"]
    # The earlier text can be read, and it says when it was written.
    history = r'<details class="learn-generations">(.*?)</ol>'
    assert said("summary", history) == [
        "Versions · 2 Written by AI ( Small-1 ) · 2026-12-02 · 2 ratings · published Written by AI ( Small-1 ) · 2026-12-01 · 1 rating The first words."]
    assert said("what-it-is", history) == [
        "Versions · 2 Written by AI ( Small-1 ) · 2026-12-03 · published Written by AI ( Small-1 ) · 2026-12-05 A later try."]
    assert "learn-generations" not in parts["continue-learning"]


def test_a_page_says_how_its_texts_were_made(tmp_path):
    choices = {"audiences": ["general"], "purposes": ["understand"], "depth": "balanced"}

    def version(number, **more):
        return {"id": f"g{number}", "created_at": f"2026-12-0{number}T08:00:00Z", "body": f"Text {number}." if number != 3 else "", "contributors": ["Bo"], **more}

    source = {"id": "source-hoerl", "kind": "source", "title": "Hoerl <1970>", "url": "https://example.org/ridge.pdf", "summary": "",
              "created_at": "2026-09-20T12:10:00Z", "domains": [], "related": [], "sections": []}
    versions = [version(1), version(2, recipe={"from": [{"id": "topic-b", "generation": "g1"}, {"id": "source-hoerl"}], **choices}), version(3),
                version(4, recipe={"from": [{"id": "source-gone"}], "skills": ["explain"], "instruction": "Say <b>why</b>.\nBriefly.", "instruction_edited": True})]
    topic = {**_topic("Step size"), "id": "topic-b", "created_at": "2026-12-01T08:00:00Z", "provenance": {"authorship": "ai-generated"},
             "recipe": {"from": [{"id": "source-hoerl"}], **choices},
             "sections": [{"id": "summary", "title": "Summary", "body": "Text 4.", "contributors": ["Bo"], "generations": versions, "active_generation_id": "g4"}]}
    prompt = _prompt("eli14", 10, recipe={"from": [{"id": "source-hoerl"}], "roles": ["explainer"]})
    files = {f"learn-ai/{name}": raw for name, raw in canonical_prompt_json_files([prompt]).items()}
    result, _, out = build(tmp_path, theme=_BUNDLED_THEME, subjects=[topic, source], prompts=[prompt], files=files)
    assert result.returncode == 0, result.stderr
    page = next(path for path in (out / "learn-ai" / "topics").glob("*/index.html") if 'data-subject="topic-b"' in path.read_text(encoding="utf-8"))
    whole = re.compile('<details class="learn-how">(.*?)</details>', re.DOTALL)

    def made(html):
        """Return the rows of each "How this was made" of a page."""
        return [[tuple(" ".join(re.sub("<[^>]+>", " ", cell).split()) for cell in row) for row in re.findall("<dt>(.*?)</dt><dd[^>]*>(.*?)</dd>", part, re.DOTALL)]
                for part in whole.findall(html)]

    html = page.read_text(encoding="utf-8")
    book, general = "Hoerl &lt;1970&gt; (source)", ("Written for", "General readers, to understand · some detail")
    assert made(html) == [
        # The published text, then an earlier one, then the topic as a whole. The first text says nothing.
        [("Made from", "source-gone"), ("Skills and roles", "explain"), ("Instruction", "“Say &lt;b&gt;why&lt;/b&gt;. Briefly.” changed by its author after the text was made"),
         ("Replaces", "the text of 2026-12-02 , which is kept")],
        [("Made from", "Step size (this topic, text of 2026-12-01) " + book), general, ("Replaces", "the text of 2026-12-01 , which is kept")],
        [("Made from", book), general]]
    # Every address in it leads somewhere.
    links = [link for part in whole.findall(html) for link in re.findall('href="([^"]*)"', part)]
    assert len(links) == 4
    for link in links:
        assert html.count(f'id="{link[1:]}"') == 1 if link.startswith("#") else (page.parent / link).resolve().is_file(), link
    (detail,) = made((out / "learn-ai" / "topic-prompts" / "eli14" / "index.html").read_text(encoding="utf-8"))
    assert detail == [("Made from", book), ("Skills and roles", "explainer")]


@pytest.mark.parametrize("builder", ["html", "dirhtml"])
def test_a_text_can_have_any_number_of_versions(tmp_path, builder):
    def topic(name, count):
        versions = [{"id": f"g{number}", "created_at": f"2026-10-01T08:{number // 60:02d}:{number % 60:02d}Z", "body": f"Text {number}.", "contributors": ["Bo"],
                     "recipe": {"from": [{"id": "source-hoerl"}]}} for number in range(1, count + 1)]
        return {**_topic(name), "id": f"topic-{name.lower()}", "title": f"{name} <img src=x>", "sections": [
            {"id": "summary", "title": "Summary", "body": f"Text {count}.", "contributors": ["Bo"], "generations": versions, "active_generation_id": f"g{count}"}]}

    source = {"id": "source-hoerl", "kind": "source", "title": "Hoerl 1970", "url": "https://example.org/ridge.pdf", "summary": "",
              "created_at": "2026-09-20T12:10:00Z", "domains": [], "related": [], "sections": []}
    result, _, out = build(tmp_path, theme=_BUNDLED_THEME, subjects=[topic("Few", 6), topic("Many", 130), source], builder=builder)
    assert result.returncode == 0, result.stderr
    pages = sorted(path.relative_to(out).as_posix() for path in out.rglob("*.html") if "/versions/" in path.as_posix())
    # The theme prints the title of a record in the head of a page and in the way back. It is no markup.
    assert not [page for page in pages if "<img src=x" in (out / page).read_text(encoding="utf-8")]
    leaf = "{}/index.html" if builder == "dirhtml" else "{}.html"
    # A link to a version opens it: that is topic.js, and these pages have no document that could name it.
    assert all(re.findall(r"_static/([\w-]+\.js)", (out / page).read_text(encoding="utf-8")).count("topic.js") == 1 for page in pages)
    names = {page.split("/versions/")[1] for page in pages}
    assert names == {("summary/index.html" if name == "index" else "summary/" + leaf.format(name)) for name in ("index", "page-2", "page-3")}
    assert len(pages) == 4

    def of(name):
        (path,) = (path for path in (out / "learn-ai" / "topics").glob("*/index.html") if f'data-subject="topic-{name}"' in path.read_text(encoding="utf-8"))
        return path, path.read_text(encoding="utf-8")

    # The page of a topic does not grow with the versions of its text, and neither does what a script reads.
    (few, few_html), (many, many_html) = of("few"), of("many")
    assert abs(len(many_html) - len(few_html)) < 200
    for html in (few_html, many_html, (out / leaf.format("hub")).read_text(encoding="utf-8")):
        assert '"generations"' not in html
    # Every address below a text and on the pages with all versions leads to a file, and each version is on one of them.
    listed = [path for path in out.rglob("*.html") if "learn-generations" in path.read_text(encoding="utf-8")]
    assert {few, many} < set(listed)
    assert len(listed) == 4 + len(pages)  # The page of a topic, and the one of its text alone.
    shown = []
    for path in listed:
        html = path.read_text(encoding="utf-8")
        body = html.split('<section class="learn-versions">')[-1]
        for link in re.findall(r'href="([^"#]+)', body if "/versions/" in path.as_posix() else html.split('<details class="learn-generations">')[1]):
            target = (path.parent / link).resolve()
            assert "://" in link or (target / "index.html" if target.is_dir() else target).is_file(), (path, link)
        if "/versions/" in path.as_posix() and many.parent in path.parents:
            shown += re.findall('<details id="text-g([0-9]+)">', body)
    assert sorted(map(int, shown)) == list(range(1, 131))
    # A text that was replaced is in no search.
    index = (out / "searchindex.js").read_text(encoding="utf-8")
    assert "learn-ai" in index
    assert "versions/summary" not in index


@pytest.mark.parametrize("builder", ["html", "text", "latex"])
def test_a_table_and_check_boxes_are_shown_in_every_format(tmp_path, builder):
    """An inventory with a list of what to order: on a page, as plain text and in the source of a PDF."""
    body = "All on **Shelf A**.\n\n| Item | In stock |\n|---|--:|\n| Drill <b> | 2 |\n\n- [x] six clamps\n- [ ] glasses\n\n```\n# x\n```"
    topic = {**_topic("Workshop"), "id": "topic-b", "sections": [
        {"id": "summary", "title": "Summary", "body": body, "citations": [], "links": [], "contributors": ["Anonymous"]}]}
    result, _, out = build(tmp_path, theme=_BUNDLED_THEME, subjects=[topic], builder=builder)
    assert result.returncode == 0, result.stderr
    if builder == "latex":
        page = "\n".join(path.read_text(encoding="utf-8") for path in out.glob("*.tex"))
        assert re.search(r"\\sphinxstylestrong\{Shelf A\}|\\textbf\{Shelf A\}", page)
        assert re.search(r"\\(boxtimes)\$\s*six clamps[\s\S]+\\(Box)\$\s*glasses", page)
        assert re.search(r"Drill \\textless\{\}b\\textgreater\{\}[^&]{0,60}&[^&]{0,60}2", page)
        return
    suffix = "txt" if builder == "text" else "html"
    (page,) = [text for text in (path.read_text(encoding="utf-8") for path in (out / "learn-ai" / "topics").glob(f"*/index.{suffix}"))
               if "Shelf A" in text]
    if builder == "text":
        assert re.search(r"\| Drill <b>\s+\| 2\s+\|", page)
        assert re.search(r"\* \[x\] six clamps\s+\* \[ \] glasses", page)
        return
    assert "<strong>Shelf A</strong>" in page
    table = re.search(r'<div class="learn-table[^"]*">.*?</table>', page, re.DOTALL)[0]
    assert re.findall(r"<p>(.*?)</p>", table) == ["Item", "In stock", "Drill &lt;b&gt;", "2"]
    assert len(re.findall(r'<t[hd][^>]*class="[^"]*learn-right', table)) == 2
    assert re.findall(r'<li class="learn-task"><p><span class="learn-check" role="img" aria-label="([^"]+)">(.*?)</span> (.*?)</p>', page) == [
        ("Done", "[x]", "six clamps"), ("Not done", "[ ]", "glasses")]


class _Addresses(HTMLParser):
    """The addresses of a page (``all``) and its links with their text (``links``)."""

    def __init__(self, page):
        super().__init__()
        self.all, self.links = [], []
        self._link = None
        self.feed(page.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        found = [value for name, value in attrs if name in ("href", "src") and value]
        self.all += found
        if tag == "a" and found:
            self._link = [found[0], ""]

    def handle_data(self, data):
        if self._link:
            self._link[1] += data

    def handle_endtag(self, tag):
        if tag == "a" and self._link:
            self.links.append((self._link[0], self._link[1].strip()))
            self._link = None


def test_one_studio_serves_every_medium(tmp_path):
    record = {"id": "audio-a", "kind": "audio", "title": "Older audio", "created_at": "2026-09-20T12:10:00Z",
              "related": ["topic-a"], "sections": [], **MEDIA["audio"]}
    kinds = ("document", "audio", "whiteboard", "video")
    pages = {f"{kind}.rst": f":orphan:\n\n{kind}\n{'=' * len(kind)}\n\n.. AI-{kind}-generation::\n".encode() for kind in kinds}
    result, _, out = build(tmp_path, theme=_BUNDLED_THEME, subjects=[record], extra="html_static_path = ['_static']\n",
                           files={**pages, "_static/learn/one.mp3": PIXEL})
    assert result.returncode == 0, result.stderr
    for kind in kinds:
        html = (out / f"{kind}.html").read_text(encoding="utf-8")
        assert html.count(f'data-media-generation="{kind}"') == 1
        assert "_static/media-generation.js" in html
        # Text of a record stays data: it cannot end the script element that holds it.
        data = json.loads(html.split("data-media-payload>", 1)[1].split("</script>", 1)[0])
        assert data["contract"] == "learn.media-generation-page.v1"
        assert [row["summary"] for row in data["topics"]] == ["</script><script>window.INJECTED=true</script>"]
        assert data["sources"] == []
        # Earlier results of the same kind, for "a new version of".
        assert [(row["id"], row["related"]) for row in data["made"]] == ([("audio-a", ["topic-a"])] if kind == "audio" else [])
        assert all((out / row["href"]).is_file() for row in data["made"])


def _media_pages(*kinds, root=("media/index",)):
    """The pages of a site that has these media, and one page for all of them."""
    leaf = {"video": "videos", "whiteboard": "whiteboards", "document": "documents", "audio": "audios"}
    page = {"contract": "learn.page.v1", "hide_secondary_sidebar": True}
    files = {"learn-ai/index.json": {**page, "view": "root", "title": "Learn", "children": ["topics/index", "sources/index", *root]},
             "learn-ai/topics/index.json": {**page, "view": "explorer", "kind": "topic", "title": "Topics"}, "learn-ai/topics/new.json": {**page, "view": "record-create", "kind": "topic", "title": "New"},
             "learn-ai/sources/index.json": {**page, "view": "explorer", "kind": "source", "title": "Sources"}, "learn-ai/sources/new.json": {**page, "view": "record-create", "kind": "source", "title": "New"},
             "learn-ai/media/index.json": {**page, "view": "media-library", "title": "Media", "description": "All of them."}}
    for kind in kinds:
        files[f"learn-ai/{leaf[kind]}/index.json"] = {**page, "view": "media-gallery", "kind": kind, "title": leaf[kind].capitalize()}
        files[f"learn-ai/{leaf[kind]}/new.json"] = {**page, "view": "media-create", "kind": kind, "title": "New"}
    return {name: json.dumps(value).encode() for name, value in files.items()} | {"start.rst": b":orphan:\n\nStart\n=====\n\n.. toctree::\n\n   learn-ai/index\n"}


@pytest.mark.parametrize("builder", ["html", "dirhtml"])
def test_only_a_topic_has_the_media_menu_and_one_page_shows_all_media(tmp_path, builder):
    source = {"id": "source-hoerl", "kind": "source", "title": "Hoerl <1970>", "url": "https://example.org/ridge.pdf", "summary": "On ridges.",
              "created_at": "2026-09-20T12:10:00Z", "domains": [], "related": [], "sections": []}
    topic = {"id": "topic-ridge", "kind": "topic", "title": "Ridge <a>", "summary": "Ridges.", "created_at": "2026-09-20T12:10:00Z", "domains": [], "related": ["source-hoerl"], "sections": []}
    film = {"id": "video-ridge", "kind": "video", "title": "Ridges", "summary": "A film.", "url": "https://example.org/film", "created_at": "2026-10-20T12:10:00Z", "domains": [], "related": ["source-hoerl", "topic-ridge"], "sections": []}
    result, _, out = build(tmp_path, theme=_BUNDLED_THEME, subjects=[source, topic, film], files=_media_pages("video", "whiteboard"), builder=builder)
    # No warning about a list that no page leads to: the page of all media does.
    assert result.returncode == 0, result.stderr
    assert "WARNING" not in result.stderr
    pages = {}
    for kind in ("sources", "topics"):
        texts = [path.read_text(encoding="utf-8") for path in (out / "learn-ai" / kind).glob("20*/index.html")]
        (pages[kind],) = (text for text in texts if re.search("<h1>(Hoerl|Ridge) &lt;", text))
        # The marks of a reader, and what belongs to the record, stand on both.
        assert [pages[kind].count(mark) for mark in ("data-bookmark", "data-reading", 'class="learn-page-facts"')] == [1, 1, 1], kind
    # A source is there to track the real work: the way to it, the texts about it, and the topics that use it.
    assert not re.search("data-media-toggle|View All Media|to Video", pages["sources"])
    assert 'href="https://example.org/ridge.pdf"' in pages["sources"]
    html = pages["topics"]
    heads = [re.sub("<.*", "", head) for head in re.findall(r"<h[23]>(.*?)<", html + "<")]
    # Of audio and documents this site has nothing, so nobody is sent to nothing.
    assert [head for head in heads if head in {"Overview", "Media", "Whiteboard"} or " to " in head] == ["Overview", "Media", "Whiteboard", "Topic to Video (Beta)"]
    assert re.findall(r'data-media-toggle="(\w+)"', html) == ["whiteboard", "video"]
    menu = html.split("data-media-controls", 1)[1].split("View All Media", 1)[0]
    assert re.findall(r'learn-media-count">([^<]+)<', menu) == ["None yet", "1 here"]
    # Each medium is made in its studio, and this topic is chosen there already.
    makes = [address.replace("&amp;", "&") for address in re.findall(r'<a class="learn-button learn-primary" href="([^"]+)">Create', html)]
    assert [address.split("?")[1] for address in makes] == ["mode=topic&id=topic-ridge"] * 2
    library = out / "learn-ai" / "media" / "index.html"
    assert f'href="../../media/{"" if builder == "dirhtml" else "index.html"}">View All Media' in html
    text = library.read_text(encoding="utf-8")
    assert re.findall(r'data-media-toggle="(\w+)"', text) == ["whiteboard", "video"]
    assert "1 on this site" in text
    for link in re.findall(r'<a class="learn-(?:button|prompt-link)[^"]*" href="([^"]+)"', text):
        target = (library.parent / link).resolve()
        assert (target / "index.html" if link.endswith("/") else target).is_file(), link


def test_the_lists_stay_where_the_first_page_put_them(tmp_path):
    """A site that is there already gets the page of all media without a change of its menu."""
    result, _, out = build(tmp_path, theme=_BUNDLED_THEME, files=_media_pages("video", root=("media/index", "videos/index")))
    assert result.returncode == 0, result.stderr
    assert "WARNING" not in result.stderr
    assert "toctree" not in (tmp_path / "source" / "learn-ai" / "media" / "index.rst").read_text(encoding="utf-8")


def test_a_site_chooses_where_its_readers_look_further(tmp_path):
    """Without a choice no other site is named: a site about owls does not look into papers. A wrong address stops the build."""
    new = {"learn-ai/topics/new.json": json.dumps({"contract": "learn.page.v1", "view": "record-create", "kind": "topic", "title": "New"}).encode()}
    def pages(name, extra=""):
        folder = tmp_path / name
        folder.mkdir()
        result, _, out = build(folder, theme=_BUNDLED_THEME, files={**new, "all.rst": b":orphan:\n\nAll\n===\n\n.. toctree::\n\n   learn-ai/topics/new\n"}, extra=extra)
        return result, *("".join(path.read_text(encoding="utf-8") for path in sorted(out.glob(where))) for where in ("learn-ai/topics/new.html", "learn-ai/topics/2*/*.html"))
    result, form, topic = pages("without")
    assert result.returncode == 0, result.stderr
    assert "Look further</summary>" not in topic
    assert "semanticscholar" not in topic + form
    assert re.search(r'data-look-further data-records="[^"]*learn-records\.js\?v=\w+" data-look-searches="\[\]" hidden', form)
    result, form, topic = pages("with", "ai_learn_look_further = {'Films & more': 'https://films.example/?a=1&q={title}'}\n")
    assert result.returncode == 0, result.stderr
    assert 'href="https://films.example/?a=1&amp;q=Custom%20topic" rel="noopener noreferrer" target="_blank"><bdi>Films &amp; more</bdi>' in topic
    assert "&#34;url&#34;: &#34;https://films.example/?a=1&amp;q={title}&#34;" in form
    result, *_ = pages("wrong", "ai_learn_look_further = {'Films': 'http://films.example/{title}'}\n")
    assert result.returncode != 0
    assert "ai_learn_look_further: 'Films': the address must begin with https://" in result.stderr


#: What AI Learn gives a page by what stands on it, on a site with an endpoint. The order is the one of the page.
_WRITES = ["endpoint-runtime.js", "generation-ui.js", "text-generation-ui.js", "draft-store.js", "publication-box.js"]
PAGE_SCRIPTS = {
    "index": [],
    "search": [],
    "start": ["draft-store.js", "explore.js"],
    "learn-ai/topics/index": ["draft-store.js", "explore.js", "topic.js", "explorer.js"],
    "record": ["readable.js", "text.js", *_WRITES, "create-form.js", "evidence-review.js", "section-request.js", "section-generation.js", "explore.js", "topic.js",
               "rating.js", "studio-status.js", "answer.js", "questions.js"],
    "audio": ["readable.js", "endpoint-runtime.js", "generation-ui.js", "draft-store.js", "create-form.js", "generation-context.js", "studio-status.js",
              "media-generation.js"],
    "learn-ai/topics/new": ["readable.js", "text.js", *_WRITES, "create-form.js", "section-request.js", "explore.js", "generation-context.js", "studio-status.js", "entry-draft.js", "look-further.js", "draft-parts.js", "record-generation.js"],
    "models": ["endpoint-runtime.js", "models-page.js"],
    "hub": ["readable.js", "text.js", "ai-learn.js"],
}


@pytest.mark.parametrize("runtime", ["none", "endpoint"])
@pytest.mark.parametrize("builder", ["html", "dirhtml"])
def test_a_page_names_the_scripts_of_what_stands_on_it_and_no_other(tmp_path, builder, runtime):
    files = {f"learn-ai/topics/{name}.json": json.dumps({"contract": "learn.page.v1", "view": view, "kind": "topic", "title": name}).encode()
             for name, view in (("index", "explorer"), ("new", "record-create"))}
    for name, directive in (("start", "ai-topic-search"), ("audio", "ai-audio-generation"), ("models", "ai-learn-models")):
        files[f"{name}.rst"] = f":orphan:\n\n{name}\n{'=' * len(name)}\n\n.. {directive}::\n".encode()
    files["all.rst"] = b":orphan:\n\nAll\n===\n\n.. toctree::\n\n   learn-ai/topics/index\n   learn-ai/topics/new\n"
    result, _, out = build(tmp_path, theme=_BUNDLED_THEME, files=files, builder=builder,
                           extra={"none": "", "endpoint": "ai_learn_runtime = 'endpoint'\nai_learn_endpoint = {'base': 'https://p.example.org'}\n"}[runtime])
    assert result.returncode == 0, result.stderr
    own = {path.name for path in (EXT / "_sphinx_ext/_sphinx_ai_learn/_static").glob("*.js")}
    for name, scripts in PAGE_SCRIPTS.items():
        if name == "record":
            (page,) = (out / "learn-ai" / "topics").glob("20*/index.html")
        else:
            page = out / f"{name}.html" if builder == "html" or name.endswith("index") else out / name / "index.html"
        html = page.read_text(encoding="utf-8")
        named = [found for found in re.findall(r'<script[^>]* src="[^"]*_static/([\w-]+\.js)', html) if found in own]
        wanted = list(scripts)
        if runtime == "none":  # The site asks no proxy, and so the page of its models has no live table.
            wanted = [script for script in scripts if script not in ("endpoint-runtime.js", "models-page.js")]
        assert named == wanted, name
        # Only the name of the service: a list offers Research with it, and asks nobody.
        assert ("AI_LEARN_ENDPOINT_CONFIG=" in html) == (runtime == "endpoint" and not {"endpoint-runtime.js", "explore.js"}.isdisjoint(scripts)), name


@pytest.mark.parametrize("builder", ["html", "dirhtml"])
def test_a_list_leads_to_every_record_and_so_does_its_catalog(tmp_path, builder):
    topics = [{"id": f"topic-{number}", "kind": "topic", "title": f"Topic {number}", "created_at": f"2026-10-{number:02d}T08:00:00Z",
               "domains": ["mlops"], "sections": []} for number in range(1, 20)]
    pages = {f"learn-ai/topics/{name}.json": json.dumps({"contract": "learn.page.v1", "view": view, "kind": "topic", "title": name,
             "hide_secondary_sidebar": True}).encode() for name, view in (("index", "explorer"), ("new", "record-create"))}
    pages["all.rst"] = b":orphan:\n\nAll\n===\n\n.. toctree::\n\n   learn-ai/topics/index\n"
    result, _, out = build(tmp_path, theme=_BUNDLED_THEME, subjects=topics, files=pages, builder=builder,
                                extra="ai_learn_domains = ['mlops']\n"
                                      "ai_learn_show_more = {'topic': 'scroll', '*': 'press'}\n")
    assert result.returncode == 0, result.stderr

    def words(page, tag):
        return re.findall(rf'<{tag} class="learn-topic-link"[^>]* href="([^"]+)">(Topic \d+)</{tag}>', page.read_text(encoding="utf-8"))

    first = out / "learn-ai" / "topics" / "index.html"
    second = first.with_name("page-2.html") if builder == "html" else first.parent / "page-2" / "index.html"
    # The newest is first, and the page after it holds the rest, also the topic of build().
    assert [title for _, title in words(first, "a")] == [f"Topic {number}" for number in range(19, 7, -1)]
    assert [title for _, title in words(second, "a")] == [f"Topic {number}" for number in range(7, 0, -1)]
    for page in (first, second):
        assert all((page.parent / href / ("" if href.endswith(".html") else "index.html")).is_file() for href, _ in words(page, "a"))
        html = page.read_text(encoding="utf-8")
        assert html.count('data-topic-search') == 1 and 'data-show-more="scroll"' in html
        assert html.index("sk-show-more.js") < html.index("topic.js") < html.index("explorer.js") and html.count("sk-show-more.js") == 1
        assert html.index("/explore.js") < html.index("/explorer.js"), "a list asks explore.js at once when its address has a question"
        address = re.search(r'data-catalog="([^"?]+)\?v=([0-9a-f]{8})"', html)
        raw = (page.parent / address[1]).resolve().read_bytes()
        assert hashlib.sha256(raw).hexdigest()[:8] == address[2]
    rows = json.loads(raw.split(b"=", 1)[1].rstrip(b";\n"))
    assert (out / "_static" / "sk-show-more.js").is_file()
    assert len(rows) == 20 and all((out / row["href"] / ("" if row["href"].endswith(".html") else "index.html")).is_file() for row in rows)
    assert 'href="' + ("page-2.html" if builder == "html" else "page-2/") + '">Next page' in first.read_text(encoding="utf-8")

    # Explore a topic, above every record: its file, and the page where a new topic starts.
    record = first.parent / words(first, "a")[0][0]
    record = record if builder == "html" else record / "index.html"
    html = record.read_text(encoding="utf-8")
    address = re.search(r'data-records="([^"?]+)\?v=([0-9a-f]{8})"', html)
    raw = (record.parent / address[1]).resolve().read_bytes()
    assert hashlib.sha256(raw).hexdigest()[:8] == address[2]
    found = json.loads(raw.split(b"=", 1)[1].rstrip(b";\n"))["rows"]
    assert len(found) == 20 and all(row["page"] and row["href"] in {row["href"] for row in rows} for row in found)
    new = re.search(r'data-new-topic="([^"]+)"', html)[1]
    assert (record.parent / new / ("" if builder == "html" else "index.html")).resolve().is_file()
    assert 'data-new-source="#"' in html, "this site has no page that makes a source"
    # A page holds the records that it names, not all of them.
    assert json.loads(html.split('class="learn-page-data">', 1)[1].split("</script>", 1)[0])["records"] == []


def test_vendored_namespace_fixture(tmp_path):
    result, _, _ = build(tmp_path, namespace="scikitplot._externals._sphinx_ext")
    assert result.returncode == 0, result.stdout + result.stderr


def test_invalid_runtime_stops_build(tmp_path):
    result, _, _ = build(tmp_path, extra="ai_learn_runtime = 'arbitrary'\n")
    assert result.returncode != 0
    assert "ai_learn_runtime" in result.stderr


def test_endpoint_runtime_publishes_its_configuration_and_script(tmp_path):
    extra = (
        "ai_learn_runtime = 'endpoint'\n"
        "ai_learn_endpoint = {'base': 'https://Me-Proxy.hf.space/', 'models': ['org/m']}\n"
    )
    result, _, out = build(tmp_path, extra=extra)
    assert result.returncode == 0, result.stdout + result.stderr
    (topic,) = (out / "learn-ai" / "topics").glob("*/index.html")
    page = topic.read_text(encoding="utf-8")
    config = page.index("window.AI_LEARN_ENDPOINT_CONFIG=")
    script = page.index("endpoint-runtime.js")
    assert config < script < page.index("generation-ui.js")
    assert '"base":"https://me-proxy.hf.space"' in page and '"models":["org/m"]' in page
    assert (out / "_static" / "endpoint-runtime.js").is_file()
    assert "ai-assistant.js" not in page


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("ai_learn_runtime = 'endpoint'\n", "needs ai_learn_endpoint"),
        ("ai_learn_endpoint = {'base': 'https://p.example.org'}\n", "ai_learn_runtime = 'none'"),
        (
            "ai_learn_runtime = 'endpoint'\n"
            "ai_learn_endpoint = {'base': 'https://u:SECRET@p.example.org'}\n",
            "must not carry credentials",
        ),
        (
            "extensions.append('_sphinx_ext._sphinx_ai_assistant')\n"
            "ai_learn_runtime = 'endpoint'\n"
            "ai_learn_endpoint = {'base': 'https://p.example.org'}\n",
            "cannot be combined with _sphinx_ext._sphinx_ai_assistant",
        ),
    ],
    ids=["no-base", "unused-endpoint", "credentials", "two-authorities"],
)
def test_invalid_endpoint_stops_the_build_without_echoing_it(tmp_path, extra, message):
    result, _, _ = build(tmp_path, extra=extra)
    assert result.returncode != 0
    assert message in result.stderr and "SECRET" not in result.stderr


def _models_page(tmp_path, extra):
    """Build with an ai-learn-models page; return (result, models.html text)."""
    source = tmp_path / "source"
    result, source, out = build(tmp_path, extra=extra + "\n")
    if result.returncode:
        return result, ""
    (source / "models.rst").write_text("Models\n======\n\n.. ai-learn-models::\n", encoding="utf-8")
    (source / "index.rst").write_text(
        "Home\n====\n\n.. toctree::\n\n   hub\n   models\n", encoding="utf-8"
    )
    result = subprocess.run(
        [sys.executable, "-m", "sphinx", "-b", "html", "-W", str(source), str(out)],
        capture_output=True,
        text=True,
    )
    page = out / "models.html"
    return result, page.read_text(encoding="utf-8") if page.is_file() else ""


class _ConfigTable(HTMLParser):
    """Collect the cell texts of the ``learn-models-config`` table, row by row."""

    def __init__(self):
        super().__init__()
        self.rows, self._inside, self._cell = [], False, None

    def handle_starttag(self, tag, attrs):
        if tag == "table" and "learn-models-config" in (dict(attrs).get("class") or ""):
            self._inside = True
        elif self._inside and tag == "tr":
            self.rows.append([])
        elif self._inside and tag in ("td", "th"):
            self._cell = []

    def handle_endtag(self, tag):
        if tag == "table":
            self._inside = False
        elif self._inside and tag in ("td", "th") and self._cell is not None:
            self.rows[-1].append("".join(self._cell).strip())
            self._cell = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def _config_rows(page):
    """Return the configuration table as ``{setting: value}`` (exact cell text)."""
    parser = _ConfigTable()
    parser.feed(page)
    return {row[0]: row[1] for row in parser.rows[1:] if len(row) == 2}


def test_models_page_without_a_runtime(tmp_path):
    result, page = _models_page(tmp_path, "")
    assert result.returncode == 0, result.stdout + result.stderr
    assert _config_rows(page) == {"Runtime": "none: this site makes no AI requests"}
    assert "data-learn-models-live" not in page


def test_models_page_with_the_endpoint_runtime(tmp_path):
    result, page = _models_page(
        tmp_path,
        "ai_learn_runtime = 'endpoint'\n"
        "ai_learn_endpoint = {'base': 'https://p.example.org', 'models': ['org/a']}",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    rows = _config_rows(page)
    assert rows["Proxy"] == "https://p.example.org"
    assert rows["Models"] == "org/a"
    assert rows["Stub models"] == "offered (test backends: no provider call)"
    assert 'data-learn-models-live=""' in page and "models-page.js" in page


def test_json_change_invalidates_existing_doctree(tmp_path):
    result, source, out = build(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    index_json = next((source / "learn-ai/topics").glob("*/index.json"))
    data = json.loads(index_json.read_text(encoding="utf-8"))
    data["record"]["title"] = "Updated custom title"
    index_json.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "sphinx", "-b", "html", "-W", str(source), str(out)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Updated custom title" in (out / "hub.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("builder", ["html", "dirhtml"])
def test_materialized_record_routes_and_generic_resources(tmp_path, builder):
    source = tmp_path / "source"
    source.mkdir()
    subjects = []
    for kind in ("topic", "source", "problem", "audio", "document", "whiteboard", "video"):
        record = {
            "id": "record-" + kind,
            "kind": kind,
            "title": kind.capitalize(),
            "created_at": "2026-09-16T00:00:00Z",
            "domains": ["astronomy"],
            "related": [],
            "sections": [],
        }
        if kind in ("source", "whiteboard", "video"):
            record["url"] = "https://example.org/" + kind
        if kind == "audio":
            record["media"] = {"src": "/_static/integration-audio.mp3"}
        elif kind == "document":
            record["media"] = {"src": "/_static/integration-document.txt"}
        elif kind == "whiteboard":
            record["media"] = {
                "image": "/_static/integration-whiteboard.svg",
                "alt": "Integration whiteboard diagram",
            }
        subjects.append(record)
    static = source / "_static"
    static.mkdir()
    (static / "integration-whiteboard.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="180" '
        'viewBox="0 0 320 180"><rect width="320" height="180" fill="white"/>'
        '<text x="20" y="90">integration whiteboard</text></svg>', encoding="utf-8"
    )
    (static / "integration-audio.mp3").write_bytes(b"ID3")
    (static / "integration-document.txt").write_text("integration document\n", encoding="utf-8")
    _write_record_tree(source / "learn-ai", subjects)
    # The explorer under test is a page of its own, defined in canonical JSON
    # like every index page. Records alone produce detail pages and no
    # explorer, so a records-only tree built cleanly and never reached the
    # media-card branch this test exists to cover.
    whiteboards = source / "learn-ai" / "whiteboards"
    (whiteboards / "index.json").write_text(
        json.dumps(
            {
                "contract": "learn.page.v1",
                "view": "media-gallery",
                "kind": "whiteboard",
                "title": "Whiteboards",
                "hide_secondary_sidebar": True,
            },
            sort_keys=True,
        ), encoding="utf-8"
    )
    (whiteboards / "new.json").write_text(
        json.dumps(
            {
                "contract": "learn.page.v1",
                "view": "media-create",
                "kind": "whiteboard",
                "title": "Create a Whiteboard",
                "hide_secondary_sidebar": True,
            },
            sort_keys=True,
        ), encoding="utf-8"
    )
    # Routes are deterministic and can be referenced before Sphinx materializes RST.
    from _sphinx_ext._sphinx_ai_learn._materialize import record_docpath

    topic_route = record_docpath(subjects[0])
    (source / "index.rst").write_text(
        "Home\n====\n\n.. toctree::\n\n   learn-ai/"
        + topic_route
        + "\n   learn-ai/whiteboards/index\n", encoding="utf-8"
    )
    (source / "conf.py").write_text(
        "import sys\nsys.path.insert(0, "
        + repr(str(EXT))
        + ")\nextensions = ['_sphinx_ext._sphinx_ai_learn']\n"
        + "ai_learn_content_root = 'learn-ai'\n"
        + "html_static_path = ['_static']\n"
        + "ai_learn_domains = ['astronomy']\n", encoding="utf-8"
    )
    out = tmp_path / builder
    result = subprocess.run(
        [sys.executable, "-m", "sphinx", "-b", builder, "-j", "2", "-W", str(source), str(out)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    route = Path("learn-ai") / topic_route
    # A record's docname ends in ``/index``. The dirhtml builder writes such a
    # document to ``<dir>/index.html`` exactly as the html builder does; only a
    # docname with another last component becomes ``<name>/index.html``.
    if builder == "html" or route.name == "index":
        page = out / route.with_suffix(".html")
    else:
        page = out / route / "index.html"
    rendered = page.read_text(encoding="utf-8")
    assert "Topic" in rendered
    assert "astronomy" in rendered
    assert "<iframe" not in rendered

    # Regression: the Whiteboard explorer must execute its media-card branch in
    # a real Sphinx parse/build. V41 crashed here by calling an undefined
    # _rst_text helper while synthesizing an ``.. image::`` directive.
    whiteboard_pages = list((out / "learn-ai" / "whiteboards").rglob("*.html"))
    assert whiteboard_pages
    whiteboard_html = "\n".join(path.read_text(encoding="utf-8") for path in whiteboard_pages)
    assert "learn-whiteboard-card" in whiteboard_html
    assert "learn-whiteboard-index-image" in whiteboard_html
    assert "Integration whiteboard diagram" in whiteboard_html


def test_invalid_canonical_tree_fails_before_page_directives(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    root = source / "learn-ai"
    _write_record_tree(root, [_topic()])
    # An unowned section is an invalid canonical tree and must fail at config-inited.
    (root / "orphan.json").write_text(
        json.dumps(
            {
                "contract": "learn.section.v1",
                "record_id": "topic-a",
                "section": {
                    "id": "orphan",
                    "title": "Orphan",
                    "body": "",
                    "citations": [],
                    "links": [],
                },
            }
        ), encoding="utf-8"
    )
    (source / "index.rst").write_text("Home\n====\n\n.. ai-learn::\n", encoding="utf-8")
    (source / "conf.py").write_text(
        "import sys\nsys.path.insert(0, "
        + repr(str(EXT))
        + ")\nextensions = ['_sphinx_ext._sphinx_ai_learn']\n"
        + "ai_learn_content_root = 'learn-ai'\n", encoding="utf-8"
    )
    out = tmp_path / "html"
    result = subprocess.run(
        [sys.executable, "-m", "sphinx", "-b", "html", str(source), str(out)],
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert "Unable to materialize AI Learn canonical JSON" in output
    assert "Unknown topic/catalog identifier" not in output


def test_environment_signature_invalidates_only_owned_learn_tree():
    from types import SimpleNamespace

    from _sphinx_ext._sphinx_ai_learn._sphinx import (
        _outdated_learn_documents,
        _purge_feedback_consumer,
        _remember_environment_signature,
    )

    app = SimpleNamespace(
        config=SimpleNamespace(ai_learn_content_root="learn-ai"),
        _ai_learn_content_digest="abc123",
        _ai_learn_feedback_digests={"topic-example": "feedback-a"},
        _ai_learn_routes={"topic-example": "topics/example/index"},
    )
    env = SimpleNamespace(
        found_docs={
            "index",
            "examples/index",
            "learn-ai/index",
            "learn-ai/topics/example/index",
            "learn-ai/topics/example/summary",
        }
    )
    assert _outdated_learn_documents(app, env, set(), set(), set()) == [
        "learn-ai/index",
        "learn-ai/topics/example/index",
        "learn-ai/topics/example/summary",
    ]
    env._ai_learn_feedback_consumers = {"topic-example": {"examples/index"}}
    _remember_environment_signature(app, env)
    assert _outdated_learn_documents(app, env, set(), set(), set()) == []

    app._ai_learn_feedback_digests = {"topic-example": "feedback-b"}
    assert _outdated_learn_documents(app, env, set(), set(), set()) == [
        "examples/index",
        "learn-ai/topics/example/index",
        "learn-ai/topics/example/summary",
    ]

    _purge_feedback_consumer(app, env, "examples/index")
    assert env._ai_learn_feedback_consumers == {}
