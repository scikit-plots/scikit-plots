"""
Give a copy of the template many records, or none, for ``docs_stack_ui.py``.

::

    records.py many FOLDER     # 40 trees beside the template's own topics
    records.py empty FOLDER    # a site that its author has just begun
    records.py stores FOLDER   # one topic, and all its files in stores

A list is written in pages of twelve. With the template's two topics, *many* has
forty-two, on three pages. By identifier, the later pages hold what goes wrong
there: the newest topic, a category that no other topic has (``poisonous``), and a
title from right to left. The text of the topic *Maple* has 120 versions. Two videos and two whiteboards make the other kinds of
lists; one title is a word wider than a phone. The videos belong to the topic *Yew*.

*stores* has an inventory as the text of its topic, and one source. Both stand in this file, so what a form sends about them
stays the same when the template changes. It keeps its files outside the site, as ``ai_learn_media_store`` allows. The
first place of its recordings and its picture does not exist, so they can come only
from the copy; one recording is nowhere.

The records are written by the extension itself, so they are always valid.
Needs ``PYTHONPATH`` with the ``scikitplot`` package; FOLDER is changed.
"""

import hashlib
import importlib
import io
import re
import shutil
import sys
import wave
from datetime import date, timedelta
from pathlib import Path

#: From the oldest record to the newest, one a day.
TREES = (
    "Acacia", "Alder", "Almond", "Apple", "Ash", "Aspen", "Bay", "Beech", "Birch", "Cedar", "Cherry", "Chestnut", "Cypress", "Ebony",
    "Elder", "Elm", "Fig", "Fir", "Ginkgo", "Hazel", "Hickory", "Holly", "Hornbeam", "Juniper", "Larch", "Laurel", "Lime", "Maple",
    "Mulberry", "Oak", "Olive", "Pear", "Pine", "Plane", "Poplar", "Rowan", "Spruce", "Walnut", "Willow", "Yew",
)
NEWEST = date(2026, 10, 14)
OLIVE = {"title": "شجرة الزيتون", "summary": "شجرة دائمة الخضرة (Olea europaea) تعيش مئات السنين."}
#: Every case fails when content of a page runs as a script.
ASH = {"summary": "How to know the ash. </td></tr></table><img src=x onerror=\"window.__canary=1\">"}
#: As a topic is published that a model wrote, and a newer version of its first text. One record that it was made from is gone.
AI = {"authorship": "ai-generated", "model": "lab/Small-1"}
CHOICES = {"audiences": ["general"], "purposes": ["understand"], "skills": ["explain"], "roles": ["explainer"], "depth": "balanced"}
WALNUT = {
    "authors": ["Ada"], "provenance": AI, "recipe": {"from": [{"id": "topic-oak"}, {"id": "topic-gone"}], **CHOICES},
    "sections": [{
        "id": "summary", "title": "Summary", "body": "Rub a leaf: it smells of lemon.", "citations": [], "links": [], "contributors": ["Bo"], "active_generation_id": "text-2",
        "generations": [
            {"id": "text-1", "created_at": "2026-10-12T08:00:00Z", "body": "Its nuts are round.", "citations": [], "links": [], "contributors": ["Ada"], "provenance": AI},
            {"id": "text-2", "created_at": "2026-10-20T08:00:00Z", "body": "Rub a leaf: it smells of lemon.", "citations": [], "links": [], "contributors": ["Bo"], "provenance": AI,
             "recipe": {"from": [{"id": "topic-walnut", "generation": "text-1"}, {"id": "topic-oak"}], **CHOICES, "audiences": ["general", "young-learner"],
                        "instruction": "Say how it smells. <img src=x onerror=\"window.__canary=1\">"}}],
    }],
}
#: A text that was made again 119 times. Each version says what it replaced.
MAPLE = {
    "sections": [{
        "id": "summary", "title": "Summary", "body": "Leaf 120 has five points.", "citations": [], "links": [], "contributors": ["Bo"], "active_generation_id": "text-120",
        "generations": [
            {"id": f"text-{number}", "created_at": f"{date(2026, 6, 1) + timedelta(days=number)}T08:00:00Z", "body": f"Leaf {number} has five points.",
             "citations": [], "links": [], "contributors": [("Bo", "Ada")[number % 2]], "provenance": AI,
             "recipe": {"from": [{"id": "topic-maple", **({"generation": f"text-{number - 1}"} if number > 1 else {})}, {"id": "topic-oak"}], **CHOICES}}
            for number in range(1, 121)],
    }],
}
LONG = "Donaudampfschifffahrtselektrizitätenhauptbetriebswerkbauunterbeamtengesellschaft"
PICTURE = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 400"><rect width="600" height="400" fill="#486"/></svg>'


def records():
    """Return every record of *many*, in the shape of ``learn.record.v2``."""
    out = []
    for age, name in enumerate(reversed(TREES)):
        word, day = name.lower(), NEWEST - timedelta(days=age)
        text = {"title": name, "summary": f"How to know the {word} by its leaves, bark and fruit."}
        out.append({"kind": "topic", "id": f"topic-{word}", "created_at": f"{day}T08:00:00Z",
                    "domains": ["trees", "poisonous"] if name == "Yew" else ["trees"], "related": [],
                    "sections": [], **text, **{"Ash": ASH, "Maple": MAPLE, "Olive": OLIVE, "Walnut": WALNUT}.get(name, {})})
    for number, title in enumerate(("Planting a tree", "Reading the rings"), 1):
        out.append({"kind": "video", "id": f"video-tree-{number}", "created_at": f"2026-10-0{number}T09:00:00Z",
                    "title": title, "summary": "A short film.", "domains": ["trees"], "related": ["topic-yew"], "sections": [],
                    "url": f"https://example.org/film/{number}", "media": {"youtube_id": f"example-{number:03d}"}})
    for number, title in enumerate(("Tree rings", LONG), 1):
        out.append({"kind": "whiteboard", "id": f"whiteboard-tree-{number}", "created_at": f"2026-10-0{number}T10:00:00Z",
                    "title": title, "summary": "One drawing.", "domains": ["trees"], "related": [], "sections": [],
                    "url": f"https://example.org/board/{number}",
                    "media": {"image": f"/_static/board-{number}.svg", "alt": "A drawing of a trunk"}})
    return out


def _write(rows, folder):
    """Let the extension write *rows* into the site at *folder*."""
    write = importlib.import_module(
        "scikitplot._externals._sphinx_ext._sphinx_ai_learn._materialize").canonical_record_json_files
    for record in rows:
        for name, raw in write(record, ()).items():
            path = folder / "docs" / "learn-ai" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)


def fill(folder):
    """Write :func:`records` into the site at *folder* and switch videos on."""
    _write(records(), folder)
    for record in records():
        picture = record.get("media", {}).get("image")
        if picture:
            (folder / "docs" / picture[1:]).write_text(PICTURE, encoding="utf-8")
    toml = folder / "site.toml"
    toml.write_text(re.sub(r"(?m)^media = false$", "media = true", toml.read_text(encoding="utf-8")), encoding="utf-8")


def clear(folder):
    """Remove every record of the site at *folder*; its pages, prompts and skills stay."""
    for path in (folder / "docs" / "learn-ai").glob("*/2*Z-*/index.json"):
        shutil.rmtree(path.parent)


#: ``../nowhere`` does not exist.
STORES = {"audio": ["../nowhere", "/_static/media"], "video": ["/_static/media", "youtube"], "document": "/_static/media",
          "image": ["../nowhere", "/_static/media"]}


#: A text with every mark that a text can have, and a table that is wider than a phone.
STOCK = """Everything on **Shelf A**. Write the day into `last count`.

| Item | Number | In stock | Wanted | Place | Last count |
|---|---|--:|--:|---|---|
| Cordless drill | WS-014 | 2 | 2 | A1 | 2026-12-01 |
| Screw clamp, 300 mm | WS-022 | 14 | 20 | A3 | 2026-12-01 |
| <img src=x onerror="window.__canary=1"> | WS-031 | 5 | 12 | A4 | 2026-11-02 |

## To order

- [x] Six screw clamps
- [ ] Seven pairs of safety glasses

```
order --item WS-022  # a comment, no heading
```"""


def tone(seconds=3):
    """Return a sound that needs no file of anybody: a square wave."""
    out = io.BytesIO()
    with wave.open(out, "wb") as sound:
        sound.setnchannels(1)
        sound.setsampwidth(1)
        sound.setframerate(8000)
        sound.writeframes((b"\x60" * 9 + b"\xa0" * 9) * (8000 * seconds // 18))
    return out.getvalue()


def stored_files():
    """Return the files of *stores* by the identifier of their record: ending and content."""
    film = Path(__file__).with_name("clip.webm").read_bytes()
    return {"audio-knock": ("wav", tone()), "audio-lost": ("wav", b"nobody has this"), "video-saw": ("webm", film),
            "document-plank": ("md", b"# How to cut a plank\n\nMeasure twice.\n"), "whiteboard-grain": ("svg", PICTURE.encode())}


def stored(folder):
    """Give the site at *folder* one topic and one source, and keep the files of its records elsewhere."""
    clear(folder)
    path_of = importlib.import_module("scikitplot._externals._sphinx_ext._sphinx_ai_learn._stores").file_path
    titles = {"audio-knock": "Knock on wood", "audio-lost": "A lost recording", "video-saw": "Sawing", "document-plank": "How to cut a plank",
              "whiteboard-grain": "The grain"}
    rows = [{"kind": "topic", "id": "topic-wood", "title": "Wood", "summary": "What it is good for.", "created_at": "2026-10-01T08:00:00Z",
             "domains": ["trees"], "related": ["source-joints"], "sections": [
                 {"id": "stock", "title": "Stock", "body": STOCK, "citations": [{"source_id": "source-joints", "locator": "page 3"}], "links": [],
                  "contributors": ["Anonymous"]}]},
            {"kind": "source", "id": "source-joints", "title": "Wood joints", "summary": "How two pieces hold without a nail.",
             "created_at": "2026-10-01T07:00:00Z", "domains": ["trees"], "related": [], "url": "https://example.org/joints", "sections": [
                 {"id": "key-points", "title": "Key points", "body": "A dovetail holds against a pull.", "citations": [], "links": []}]}]
    for name, (ending, data) in stored_files().items():
        kind = name.partition("-")[0]
        path = path_of({"whiteboard": "image"}.get(kind, kind), hashlib.sha256(data).hexdigest(), ending)
        rows.append({"kind": kind, "id": name, "title": titles[name], "summary": "", "created_at": "2026-10-02T08:00:00Z", "domains": ["trees"],
                     "related": [] if name == "audio-lost" else ["topic-wood"], "sections": [],
                     "media": {"path": path, "bytes": len(data), "made_with": "lab/model-1",
                               **({"alt": "Lines in a plank"} if kind == "whiteboard" else {}), **({"duration_seconds": 3} if kind == "audio" else {})}})
        if name != "audio-lost":
            home = folder / "docs" / "_static" / "media" / path
            home.parent.mkdir(parents=True, exist_ok=True)
            home.write_bytes(data)
    _write(rows, folder)
    with (folder / "docs" / "conf.py").open("a", encoding="utf-8") as conf:
        conf.write(f"\nai_learn_media_store = {STORES!r}\n")


if __name__ == "__main__":
    {"many": fill, "empty": clear, "stores": stored}[sys.argv[1]](Path(sys.argv[2]))
