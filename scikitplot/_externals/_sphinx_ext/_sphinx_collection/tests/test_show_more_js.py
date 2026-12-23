"""How a long list goes on (``_static/sk-show-more.js``), run in Node.

The small page is that of the AI Learn tests. In a real browser it is tested by the
cases ``gallery.*`` and ``catalogue.*`` (``tools/maint_tools/docs_stack_ui_data``).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PAGE = HERE.parents[1] / "_sphinx_ai_learn" / "tests" / "_page.js"
NODE = shutil.which("node")
pytestmark = [
    pytest.mark.skipif(NODE is None, reason="Node.js is not installed"),
    pytest.mark.skipif(not PAGE.is_file(), reason="the tests of AI Learn are not in this copy"),
]

HARNESS = r"""
const wait = (ms = 20) => new Promise(done => setTimeout(done, ms));
/* One visit of a page with a list of `total` rows. A window shows ten rows, and the end is near when it is
   not more than ten further down. `visit.read(n)` scrolls until row n is the last one in the window. */
function visit({way, total = 60, size = 12, history = {state: null, replaceState(state) { this.state = state; }}, answer = null, lists = 1}) {
  const row = n => `<li hidden><a href="#${n}">Row ${n}</a></li>`;
  const page = new Page('<input>' + Array(lists).fill(`<div><ol>${Array.from({length: total}, (_, n) => row(n + 1)).join('')}</ol><p></p><button type="button" hidden></button></div>`).join(''));
  const {document} = page, window = {};
  const ctx = {window, document, history, IntersectionObserver: page.IntersectionObserver, innerHeight: 10, addEventListener: page.addEventListener};
  vm.createContext(ctx);
  vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx);
  const made = document.querySelectorAll('div').map(part => {
    const rows = part.querySelectorAll('li'), [button, count] = [part.querySelector('button'), part.querySelector('p')];
    const list = {rows, button, count, draws: 0, last: 10, found: total, answer};
    list.shown = () => rows.filter(node => !node.hidden).length;
    list.end = () => [list.shown(), button.hidden ? null : button.textContent, count.textContent];
    list.draw = pressed => {
      list.draws += 1;
      const show = () => {
        const shown = list.more.of(list.found), fresh = rows.slice(0, shown).find(node => node.hidden);
        rows.forEach((node, index) => { node.hidden = index >= shown; });
        list.more.drawn(shown, list.found);
        return fresh || null;
      };
      return list.answer ? list.answer(show, list, pressed) : show();
    };
    list.more = window.SK_SHOW_MORE({button, count, row: 'li', way, size, draw: list.draw});
    list.read = async last => { list.last = last; page.scrolled(); await wait(); };
    list.press = async () => { button.focus(); button.click(); await wait(); };
    list.focus = () => document.activeElement.textContent.trim();
    list.draw();
    return list;
  });
  page.near = button => { const list = made.find(one => one.button === button); return list.shown() - list.last <= 10; };
  // Row n is in the window when it is one of the ten that end with `last`; the button stands below the last row.
  document.place = node => { if (node.tagName === 'INPUT') return {top: 0, bottom: 1}; const list = made[0], at = list.rows.indexOf(node.closest('li')) + 1 || list.shown() + 1; return {top: at - list.last + 9, bottom: at - list.last + 10}; };
  return Object.assign(made[0], {page, document, history, made});
}
(async () => { const out = await (async () => { STORY })(); process.stdout.write(JSON.stringify(out)); })().catch(error => { console.error(error); process.exit(1); });
"""


def tell(story):
    """Run a story and return what it returns."""
    script = "const fs = require('fs'), vm = require('vm');\n" + PAGE.read_text(encoding="utf-8")
    done = subprocess.run([NODE, "-", str(HERE.parent / "_static" / "sk-show-more.js")],
                          input=script + HARNESS.replace("STORY", story), capture_output=True, text=True,
                          encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_press_goes_on_at_each_press_and_never_by_itself():
    assert tell("""
      const list = visit({way: 'press', total: 42}), out = [];
      await wait(); out.push(list.end());
      await list.read(12); out.push(list.shown());
      await list.press(); await list.read(24); out.push(list.end(), list.focus());
      await list.press(); await list.read(42); out.push(list.end(), list.draws);
      return out;
    """) == [
        [12, "Show 12 more", "12 of 42 shown"], 12, [24, "Show 18 more", "24 of 42 shown"], "Row 13",
        [42, None, "42 of 42 shown"], 3,
    ]


def test_scroll_goes_on_by_itself_one_window_ahead():
    assert tell("""
      const list = visit({way: 'scroll', total: 60}), out = [];
      await wait(); out.push(list.shown());
      for (const last of [12, 14, 30, 60, 60]) { await list.read(last); out.push(list.shown()); }
      return [...out, list.end(), list.document.activeElement.tagName];
    """) == [24, 24, 36, 48, 60, 60, [60, None, "60 of 60 shown"], "BODY"]


def test_one_press_and_then_by_itself():
    assert tell("""
      const list = visit({way: 'press-then-scroll', total: 100}), out = [];
      await list.read(12); out.push(list.shown());
      await list.press(); out.push(list.shown(), list.focus());
      for (const last of [20, 40, 100, 100, 100, 100]) { await list.read(last); out.push(list.shown()); }
      return out;
    """) == [12, 24, "Row 13", 36, 60, 100, 100, 100, 100]


def test_a_short_rest_comes_along():
    """Nobody presses for one more row. A list that was never long says nothing about its end."""
    assert tell("""
      const out = {};
      for (const total of [0, 1, 12, 13, 18, 19, 30, 31]) out[total] = visit({way: 'press', total}).end();
      return out;
    """) == {
        "0": [0, None, ""], "1": [1, None, ""], "12": [12, None, ""], "13": [13, None, ""], "18": [18, None, ""],
        "19": [12, "Show 7 more", "12 of 19 shown"], "30": [12, "Show 18 more", "12 of 30 shown"], "31": [12, "Show 12 more", "12 of 31 shown"],
    }


@pytest.mark.parametrize("way", ["scroll", "press-then-scroll"])
def test_nobody_who_walks_with_the_keyboard_is_overtaken(way):
    """The button stays the next stop after the last row, and what follows it can be reached."""
    first = 24 if way == "scroll" else 12
    assert tell("""
      const list = visit({way: 'WAY', total: 100}), out = [];
      const walk = async (from, to) => { for (let n = from; n <= to; n += 1) { list.rows[n - 1].querySelector('a').focus(); await list.read(Math.max(n, 10)); } };
      await wait(); out.push(list.shown());
      list.document.keyboard = true;
      await walk(1, FIRST); list.button.focus(); await list.read(FIRST + 1); out.push(list.shown());
      await list.press(); out.push(list.shown(), list.focus());
      await walk(FIRST + 1, FIRST + 12); list.button.focus(); await list.read(FIRST + 13); out.push(list.shown());
      return out;
    """.replace("WAY", way).replace("FIRST", str(first))) == [first, first, first + 12, f"Row {first + 1}", first + 12]


def test_whoever_scrolls_on_with_the_keys_leaves_the_focus_behind():
    """After any key a browser shows the focus, also when the button was pressed with the mouse."""
    assert tell("""
      const list = visit({way: 'press-then-scroll', total: 100}), out = [];
      await list.press(); list.document.keyboard = true;
      await list.read(20); out.push(list.shown(), list.focus());  // Row 13 is still in the window.
      await list.read(24); out.push(list.shown() > 24);
      return out;
    """) == [24, "Row 13", True]


def test_a_reader_who_is_still_in_the_search_field_scrolls_on():
    assert tell("""
      const list = visit({way: 'scroll', total: 100}); await wait();
      list.document.keyboard = true; list.document.querySelector('input').focus();
      await list.read(20); return list.shown();
    """) == 36


def test_a_row_without_a_link_gets_the_focus_itself():
    assert tell("""
      const list = visit({way: 'press'});
      list.rows[12].replaceChildren('Only text');
      await list.press(); return [list.focus(), list.rows[12].tabIndex];
    """) == ["Only text", -1]


def test_what_failed_is_not_counted_and_not_tried_again_and_again():
    assert tell("""
      const list = visit({way: 'press-then-scroll'}), out = [];
      list.answer = async () => { list.more.drawn(list.shown(), list.found); return false; };
      await list.press(); await list.read(12); await wait(60); out.push(list.shown(), list.draws, list.focus());
      list.answer = null;
      await list.press(); out.push(list.shown());
      return out;
    """) == [12, 2, "Show 12 more", 24]


def test_an_error_does_not_stop_the_list_for_good():
    assert tell("""
      process.on('unhandledRejection', () => {});
      const list = visit({way: 'press'});
      list.answer = () => { throw new Error('broken'); };
      await list.press(); list.answer = null; await list.press(); return list.shown();
    """) == 24


def test_a_second_press_waits_and_another_search_wins():
    assert tell("""
      const list = visit({way: 'press'}), out = [];
      let arrive; list.answer = show => new Promise(done => { arrive = () => done(show()); });
      await list.press(); await list.press(); out.push(list.draws);
      list.found = 30; list.more.first(); arrive(); await wait(); out.push(list.end());
      return out;
    """) == [2, [12, "Show 18 more", "12 of 30 shown"]]


def test_a_step_that_fails_late_does_not_touch_the_new_search():
    assert tell("""
      const list = visit({way: 'press'}); await list.press();
      let fail; list.answer = () => new Promise(done => { fail = () => done(false); });
      await list.press(); list.more.first(); fail(); await wait();
      list.answer = null; list.draw(); return list.shown();
    """) == 12


def test_back_leads_to_the_row_that_was_left():
    assert tell("""
      const one = visit({way: 'press-then-scroll', lists: 2}), out = [], {history} = one;
      history.state = {other: 1};
      await one.press(); await one.read(20); out.push(one.shown(), history.state);
      const back = visit({way: 'press-then-scroll', lists: 2, history}); out.push(back.made.map(list => list.shown()));
      await back.read(36); out.push(back.shown());
      back.more.first(); back.draw(); out.push(history.state.skShown['list-0'], visit({way: 'press', history}).shown());
      return out;
    """) == [36, {"other": 1, "skShown": {"list-0": 36}}, [36, 12], 48, 12, 12]


@pytest.mark.parametrize("state", ["null", "5", "'x'", "{skShown: 7}", "{skShown: {'list-0': 'many'}}", "{skShown: {'list-0': -3}}"])
def test_a_history_that_somebody_else_wrote_is_no_place(state):
    assert tell("return visit({way: 'press', history: {state: " + state + ", replaceState() {}}}).shown();") == 12


def test_a_browser_that_refuses_to_remember_goes_on():
    assert tell("""
      const list = visit({way: 'press', history: {state: null, replaceState() { throw new Error('SecurityError'); }}});
      await list.press(); await list.press(); return list.shown();
    """) == 36


def test_searching_does_not_call_the_history_at_every_letter():
    assert tell("""
      let calls = 0;
      const list = visit({way: 'press', history: {state: null, replaceState(state) { calls += 1; this.state = state; }}});
      for (let n = 0; n < 5; n += 1) list.more.first();
      await list.press(); list.more.first(); list.more.first();
      return calls;
    """) == 2
