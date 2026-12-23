"""
Give a copy of the template many records, or none, for ``docs_stack_ui.py``.

::

    records.py many FOLDER     # 14 trees beside the template's own topics
    records.py empty FOLDER    # a site that its author has just begun

A list is written in pages of twelve. With the template's two topics, *many*
has sixteen: the last four, by identifier, are on the second page. They hold
what goes wrong there: the newest topic, a category that no other topic has
(``poisonous``), and a title from right to left. Two videos and two whiteboards
make the other kinds of lists; one title is a word wider than a phone. The videos
belong to the topic *Yew*.

The records are written by the extension itself, so they are always valid.
Needs ``PYTHONPATH`` with the ``scikitplot`` package; FOLDER is changed.
"""

import importlib
import re
import shutil
import sys
from pathlib import Path

TREES = ("Alder", "Ash", "Beech", "Birch", "Cedar", "Elm", "Fir", "Hazel", "Larch", "Maple", "Oak", "Olive", "Pine", "Yew")
OLIVE = {"title": "شجرة الزيتون", "summary": "شجرة دائمة الخضرة (Olea europaea) تعيش مئات السنين."}
#: Every case fails when content of a page runs as a script.
ASH = {"summary": "How to know the ash. </td></tr></table><img src=x onerror=\"window.__canary=1\">"}
LONG = "Donaudampfschifffahrtselektrizitätenhauptbetriebswerkbauunterbeamtengesellschaft"
PICTURE = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 400"><rect width="600" height="400" fill="#486"/></svg>'


def records():
    """Return every record of *many*, in the shape of ``learn.record.v2``."""
    out = []
    for day, name in enumerate(TREES, 1):
        word = name.lower()
        text = {"title": name, "summary": f"How to know the {word} by its leaves, bark and fruit."}
        out.append({"kind": "topic", "id": f"topic-{word}", "created_at": f"2026-10-{day:02d}T08:00:00Z",
                    "domains": ["trees", "poisonous"] if name == "Yew" else ["trees"], "related": [],
                    "sections": [], **text, **{"Ash": ASH, "Olive": OLIVE}.get(name, {})})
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


def fill(folder):
    """Write :func:`records` into the site at *folder* and switch videos on."""
    write = importlib.import_module(
        "scikitplot._externals._sphinx_ext._sphinx_ai_learn._materialize").canonical_record_json_files
    for record in records():
        for name, raw in write(record, ()).items():
            path = folder / "docs" / "learn-ai" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        picture = record.get("media", {}).get("image")
        if picture:
            (folder / "docs" / picture[1:]).write_text(PICTURE, encoding="utf-8")
    toml = folder / "site.toml"
    toml.write_text(re.sub(r"(?m)^media = false$", "media = true", toml.read_text(encoding="utf-8")), encoding="utf-8")


def clear(folder):
    """Remove every record of the site at *folder*; its pages, prompts and skills stay."""
    for path in (folder / "docs" / "learn-ai").glob("*/2*Z-*/index.json"):
        shutil.rmtree(path.parent)


if __name__ == "__main__":
    {"many": fill, "empty": clear}[sys.argv[1]](Path(sys.argv[2]))
