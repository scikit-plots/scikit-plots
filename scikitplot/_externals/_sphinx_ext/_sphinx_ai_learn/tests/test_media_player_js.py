"""What happens when a file does not load (``media-player.js``), run in Node on the real templates.

That a browser goes on to the next place by itself is tested in a real one
(``tools/maint_tools/docs_stack_ui_data/cases/learn-media.json``).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

jinja2 = pytest.importorskip("jinja2")
HERE = Path(__file__).resolve().parent
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def page(places=("main", "copy"), copies=("copy-1", "copy-2")):
    """A recording, a film and a picture, written by the real templates."""
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(HERE.parent / "_templates")), autoescape=False)  # noqa: S701 - as Sphinx does
    known = {"subject": {"id": "a", "title": "Ridge"}, "places": places, "type": "audio/mpeg", "words": "MP3"}
    picture = env.get_template("learn/picture-start.html").render(copies=copies) + '<img src="main" alt="A"/>' + env.get_template("learn/picture-end.html").render()
    return "".join([*(env.get_template(f"learn/{name}-player.html").render(**known) for name in ("audio", "video")), picture, '<img id="other" src="x" alt=""/>'])


def run(story, html=None, online=True):
    code = ((HERE / "_page.js").read_text(encoding="utf-8") + f"""
const page = new Page({json.dumps(html or page())}), {{document}} = page, all = selector => document.querySelectorAll(selector);
const fail = node => node.dispatchEvent(new page.Event('error')), says = kind => document.querySelector(`.learn-${{kind}}-player [data-player-problem]`).textContent;
const offers = kind => !document.querySelector(`.learn-${{kind}}-player [data-player-again]`).hidden;
const picture = document.querySelector('[data-copies] img');
function media(tag, state = {{}}) {{
  const calls = [];
  Object.assign(document.querySelector(tag), {{load: () => calls.push('load'), play: async () => {{ calls.push('play'); }}, ...state}});
  return calls;
}}
function start() {{ require('node:vm').runInNewContext(require('node:fs').readFileSync(process.argv[2], 'utf8'), {{document, navigator: {{onLine: {json.dumps(online)}}}}}); }}
process.stdout.write(JSON.stringify((() => {{ {story} }})()));""")
    done = subprocess.run([NODE, "-", str(HERE.parent / "_static" / "media-player.js")],
                          input=code, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_a_player_says_something_only_when_no_place_is_left():
    first, last, film, again = run("""start();
        const [main, copy] = all('.learn-audio-player source');
        fail(main); const first = [says('audio'), offers('audio')];
        fail(copy); const last = [says('audio'), offers('audio')];
        document.querySelector('audio').dispatchEvent(new page.Event('play'));
        return [first, last, says('video'), [says('audio'), offers('audio')]];""")
    assert first == ["", False]
    assert last == ["This file could not be loaded. Check your connection.", True]
    assert film == "" and again == ["", False]


def test_a_reader_without_a_network_is_told_so():
    assert "You are offline" in run("start(); all('.learn-video-player source').forEach(fail); return says('video');", online=False)


def test_try_again_looks_for_the_file_again():
    assert run("""const calls = media('audio'); start();
        all('.learn-audio-player source').forEach(fail);
        page.press('.learn-audio-player [data-player-again]');
        return calls;""") == ["load", "play"]


@pytest.mark.parametrize(("state", "calls"), [
    ({"paused": True, "readyState": 0}, ["play"]),
    # The browser does it itself: by its own button, and as soon as something is loaded.
    ({"paused": False, "readyState": 0}, []),
    ({"paused": True, "readyState": 1}, []),
])
def test_a_press_on_a_film_that_is_not_loaded_plays_it(state, calls):
    found, sign = run(f"""const calls = media('video', {json.dumps(state)}); start(); page.press('video');
        document.querySelector('video').dispatchEvent(new page.Event('play'));
        return [calls, document.querySelector('.learn-video-player').dataset.started === ''];""")
    assert found == calls and sign is True


def test_a_picture_takes_one_copy_after_the_other():
    assert run("""start(); const seen = [picture.src];
        for (let turn = 0; turn < 3; turn++) { fail(picture); seen.push(picture.src); }
        return seen;""") == ["main", "copy-1", "copy-2", "copy-2"]


@pytest.mark.parametrize(("complete", "width", "src"), [(True, 0, "copy-1"), (True, 40, "main"), (False, 0, "main")])
def test_a_picture_that_failed_before_the_script_ran(complete, width, src):
    assert run(f"Object.assign(picture, {{complete: {json.dumps(complete)}, naturalWidth: {width}}}); start(); return picture.src;") == src


def test_nothing_else_on_the_page_is_touched():
    assert run("start(); const other = document.getElementById('other'); fail(other); fail(document.body); return other.src;") == "x"
