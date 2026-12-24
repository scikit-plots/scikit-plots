"""The time of ``_page.js``, the page on which the scripts of AI Learn are tested.

With the time of the computer a test waited ten milliseconds for a list that a busy
computer had not drawn yet, and failed there and nowhere else.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().with_name("_page.js")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def tell(story, page=None):
    """Run a story in Node behind ``_page.js`` and return what it returns."""
    script = (PAGE.read_text(encoding="utf-8") if page is None else page) + """
const said = [], say = word => () => said.push(word), wait = ms => new Promise(done => setTimeout(done, ms));
const work = ms => { for (const end = process.hrtime.bigint() + BigInt(ms) * 1000000n; process.hrtime.bigint() < end;); };
(async () => { STORY })().then(out => process.stdout.write(JSON.stringify(out)));
""".replace("STORY", story)
    done = subprocess.run([NODE, "-"], input=script, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


SLOW = """
  setTimeout(() => { work(30); setTimeout(() => { work(30); said.push('drawn'); }, 1); }, 1);
  await wait(10); said.push('looked'); return said;
"""


def test_a_look_after_ten_milliseconds_sees_what_a_slow_computer_draws():
    assert tell(SLOW) == ["drawn", "looked"]
    assert tell(SLOW, page="") == ["looked"]  # With the time of the computer it is not there yet.


def test_the_earliest_comes_first_and_equal_ones_as_they_were_asked_for():
    assert tell("""
      setTimeout(say('b'), 20); setTimeout(say('a'), 5); setTimeout(say('c'), 20); setTimeout(say('now')); setTimeout(say('gone'), 7);
      clearTimeout(setTimeout(say('never'), 6)); clearTimeout(undefined); clearTimeout(99);
      setTimeout((...words) => said.push(...words), 21, 'with', 'words');
      await wait(30); return said;
    """) == ["now", "a", "gone", "b", "c", "with", "words"]


def test_a_timer_counts_from_the_moment_it_is_asked_for():
    assert tell("""
      setTimeout(() => setTimeout(say('at 25'), 10), 15); setTimeout(say('at 20'), 20);
      await wait(30); return said;
    """) == ["at 20", "at 25"]


def test_promises_come_before_the_next_timer():
    assert tell("""
      setTimeout(say('later'), 2);
      setTimeout(async () => { for (let n = 0; n < 50; n += 1) await null; said.push('settled'); }, 1);
      await wait(3); return said;
    """) == ["settled", "later"]


def test_an_hour_takes_no_time_and_the_clock_goes_on_after_a_rest():
    assert tell("""
      const start = process.hrtime.bigint(); await wait(3600000); await new Promise(setImmediate); await new Promise(setImmediate);
      await wait(5); return Number(process.hrtime.bigint() - start) < 5e9;
    """) is True
