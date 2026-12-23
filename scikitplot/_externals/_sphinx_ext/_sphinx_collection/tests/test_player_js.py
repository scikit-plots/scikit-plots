"""A video loads after a press (``_static/sk-player.js``), run in Node.

In a real browser it is tested by the cases ``video.*`` and ``gallery.*``
(``tools/maint_tools/docs_stack_ui_data``).
"""

from __future__ import annotations

import json
import subprocess

import pytest

from _sphinx_ext._sphinx_collection import player as M

from .test_show_more_js import HERE, NODE, PAGE, pytestmark  # noqa: F401

HARNESS = r"""
const observers = new Set();
class ResizeObserver { constructor(act) { this.act = act; } observe() { observers.add(this); } disconnect() { observers.delete(this); } }
Element.prototype.checkVisibility = function () { return this.ownerDocument.contains(this) && !this.closest('[hidden]'); };
Element.prototype.blur = function () { this.ownerDocument.activeElement = this.ownerDocument.body; };
const page = new Page(input.html), {document} = page, window = {}, location = {protocol: input.protocol};
document.baseURI = `${input.protocol}//site.example/page.html`;
vm.runInContext(input.script, vm.createContext({window, document, location, ResizeObserver, URL}));
const all = selector => document.querySelectorAll(selector), one = selector => document.querySelector(selector);
// What the browser reports after something was hidden or shown.
const look = () => [...observers].forEach(observer => observer.act());
const frames = () => all('iframe').map(frame => [frame.title, frame.src]);
const names = () => all('a.sk-player').map(link => link.querySelector('.sk-player-title').textContent);
const press = (selector, how = {}) => { const event = Object.assign(new page.Event('click', {bubbles: true}), {button: 0}, how); one(selector).dispatchEvent(event); return event.defaultPrevented; };
const tree = node => node instanceof Element ? [node.tagName, Object.entries(node.attributes).sort(), node.childNodes.map(tree)] : node.textContent;
process.stdout.write(JSON.stringify((() => { STORY })()));
"""


def link(name, style="", player=None):
    """Return the link of a video as the build writes it; its address ends with the name."""
    return f'<p id="{name}">{M.player_link(player or f"https://www.youtube.com/embed/{name}", f"https://youtu.be/{name}", name, style)}</p>'


def tell(story, html=None, protocol="https:"):
    """Run a story on a page and return what it returns."""
    given = {"html": html or link("one", "width: 9px") + link("two"), "protocol": protocol,
             "script": (HERE.parent / "_static" / M.SCRIPT).read_text(encoding="utf-8")}
    script = f"const vm = require('vm'), input = {json.dumps(given)};\n" + PAGE.read_text(encoding="utf-8")
    done = subprocess.run([NODE, "-"], input=script + HARNESS.replace("STORY", story), capture_output=True, text=True,
                          encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_nothing_is_asked_before_a_press_and_one_press_starts_the_video():
    assert tell("""
      const before = frames(), taken = press('#one svg'), {attributes} = one('iframe');
      return [before, taken, frames(), names(), document.activeElement === one('iframe'), attributes.style, attributes.allow.split('; '),
              'allowfullscreen' in attributes, attributes.referrerpolicy];
    """) == [
        [], True, [["one", "https://www.youtube.com/embed/one?autoplay=1"]], ["two"], True, "width: 9px",
        # Safari reads only the older word for the whole screen.
        ["autoplay", "encrypted-media", "fullscreen", "picture-in-picture"], True, "strict-origin-when-cross-origin",
    ]


def test_what_the_author_asked_of_the_player_stays():
    html = link("a", player="https://video.example/embed/a?start=5&autoplay=0&x=%C3%A9#t")
    assert tell("press('a'); return frames()[0][1];", html) == "https://video.example/embed/a?start=5&autoplay=1&x=%C3%A9#t"


def test_one_player_at_a_time_and_the_one_before_is_a_link_again():
    assert tell("""
      const first = one('#one a'), out = [];
      press('#one a'); out.push(frames().length, names());
      press('#two a'); out.push(frames(), names(), one('#one').firstElementChild === first, observers.size);
      press('#one a'); out.push(frames()[0][0], names(), observers.size);
      return out;
    """) == [1, ["two"], [["two", "https://www.youtube.com/embed/two?autoplay=1"]], ["one"], True, 1, "one", ["two"], 1]


def test_a_player_that_nobody_can_see_ends():
    """A filter and a tab change its size; a closed box only says that it was closed."""
    assert tell("""
      const out = [];
      press('#one a'); look(); out.push(frames().length);
      one('#one').hidden = true; look(); out.push(frames().length, observers.size);
      one('#one').hidden = false; press('#one a'); out.push(frames().length);
      one('#two').dispatchEvent(new page.Event('toggle', {bubbles: true})); out.push(frames().length);
      one('#one').hidden = true; one('#one').dispatchEvent(new page.Event('toggle', {bubbles: true})); out.push(frames().length, names());
      return out;
    """) == [1, 0, 0, 1, 1, 0, ["one", "two"]]


def test_whoever_moves_a_card_ends_its_video_first():
    assert tell("""
      const out = [], {stop} = window.SK_PLAYER;
      stop(one('#one')); press('#one a');
      stop(one('#two')); out.push(frames().length);
      stop(one('#one')); out.push(frames().length, names());
      stop(one('#one')); out.push(names());
      return out;
    """) == [1, 0, ["one", "two"], ["one", "two"]]


def test_the_keyboard_is_brought_into_a_player_that_has_loaded():
    """Chrome keeps it outside of a frame that had it before its page was there."""
    assert tell("""
      let turns = 0;
      press('#one a');
      const frame = one('iframe'), blur = frame.blur;
      frame.blur = function () { turns += 1; blur.call(this); };
      frame.dispatchEvent(new page.Event('load')); const first = [turns, document.activeElement === frame];
      one('#two a').focus(); frame.dispatchEvent(new page.Event('load'));
      return [first, turns, document.activeElement === frame];
    """) == [[1, True], 1, False]


@pytest.mark.parametrize("how", ["{ctrlKey: true}", "{metaKey: true}", "{shiftKey: true}", "{altKey: true}", "{button: 1}", "{defaultPrevented: true}"])
def test_a_new_tab_stays_a_new_tab(how):
    taken, players = tell(f"const how = {how}, taken = press('#one a', how); return [taken && !how.defaultPrevented, frames().length];")
    assert (taken, players) == (False, 0)


def test_a_page_on_a_disk_keeps_its_links():
    """YouTube refuses a page that does not say where it is."""
    assert tell("return [press('#one a'), frames().length];", protocol="file:") == [False, 0]


@pytest.mark.parametrize("player", ["javascript:alert(1)", "http://www.youtube.com/embed/one", "data:text/html,x", "embed/one"])
def test_only_a_player_from_a_safe_address_is_put_into_the_page(player):
    protocol = "http:" if player == "embed/one" else "https:"
    assert tell("return [press('a'), frames().length];", link("one", player=player), protocol) == [False, 0]


def test_a_press_beside_a_link_is_nothing():
    assert tell("return [press('#one'), frames().length];") == [False, 0]


@pytest.mark.parametrize("told", [False, True])
def test_a_script_writes_the_same_link_as_the_build(told):
    built = M.player_link("https://www.youtube.com/embed/x", "https://youtu.be/x", "Trees & <b>", told=told)
    same, unnamed = tell("""
      const made = window.SK_PLAYER.link({player: 'https://www.youtube.com/embed/x', href: 'https://youtu.be/x', title: 'Trees & <b>', source: 'YouTube', told: TOLD});
      const other = window.SK_PLAYER.link({player: 'https://a.example/', href: 'https://a.example/', title: '', source: 'A'});
      return [JSON.stringify(tree(made)) === JSON.stringify(tree(one('a'))), other.textContent];
    """.replace("TOLD", str(told).lower()), built)
    assert same
    assert unnamed == " Video Plays from A"
