"""The lists of AI Learn (``explorer.js``), run in Node on the real templates.

``_page.js`` is the page. How a list looks and feels is tested in a real browser
(``tools/maint_tools/docs_stack_ui_data/cases/learn-catalogue.json``).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("jinja2")
pytest.importorskip("sphinx")

from _sphinx_ext._sphinx_ai_learn import _explorer as E  # noqa: E402

from _site import app, record  # noqa: E402
from test__explorer import rendered  # noqa: E402

HERE = Path(__file__).resolve().parent
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

HARNESS = r"""
const wait = ms => new Promise(done => setTimeout(done, ms));
/* One visit. `network.answer` says what happens to the catalog; `asked` counts how often it was wanted. */
function visit(name, {address = '', network = {answer: 'here'}, history = null} = {}) {
  const page = new Page(input.pages[name]), {document} = page, moves = [], opened = [];
  const window = {}, site = 'https://learn.example/en/latest/';
  const location = new URL(site + input.path[name] + address);
  document.baseURI = location.href;
  network.asked = 0;
  document.head = {append(script) {
    network.asked += 1; opened.push(new URL(script.getAttribute('src'), document.baseURI).href);
    const deliver = () => {
      if (network.answer === 'here') { vm.runInContext(input.catalog, ctx); script.onload(); }
      else if (network.answer === 'never') network.later = () => { network.answer = 'here'; deliver(); };
      else script.onerror();
    };
    setTimeout(deliver, 1);
  }};
  function Option(text, value) { const node = document.createElement('option'); node.textContent = text; node.setAttribute('value', value); return node; }
  const ctx = {
    window, document, location, URL, URLSearchParams, Option, CustomEvent: page.CustomEvent, setTimeout, clearTimeout, console, Intl, Date, WeakMap, Map, Set,
    IntersectionObserver: page.IntersectionObserver, ResizeObserver: class { observe() {} disconnect() {} }, innerHeight: 10, addEventListener: page.addEventListener, localStorage: {getItem: () => null, setItem() {}}, HTMLImageElement: {[Symbol.hasInstance]: node => node?.tagName === 'IMG'},
    history: history || {state: null, replaceState(state, _title, url) { this.state = state; if (url) location.href = String(url); }},
  };
  vm.createContext(ctx);
  const host = document.querySelector('[data-explorer-items]');
  const insert = host.insertBefore; host.insertBefore = function (...all) { moves.push(all[0].dataset.id); return insert.apply(this, all); };
  for (const name of ['../../_sphinx_collection/_static/sk-show-more', '../../_sphinx_collection/_static/sk-player', 'topic', 'explorer']) vm.runInContext(fs.readFileSync(`${process.argv[2]}/${name}.js`, 'utf8'), ctx);
  const one = selector => document.querySelector(selector);
  const list = {
    page, one, host, moves, opened, network, location, history: ctx.history, lists: window.AI_LEARN_LISTS,
    rows: () => host.children.filter(node => !node.hidden).map(node => node.querySelector('[data-text="title"]').textContent),
    count: () => page.words('[data-display-summary]'), says: () => page.words('[data-explorer-status]'), problem: () => page.words('[data-explorer-problem]'), more: () => page.words('[data-display-load-more]'),
    query: () => decodeURIComponent(location.search.replaceAll('+', ' ')),
    async type(text) { const field = one('input'); field.focus(); field.value = text; field.dispatchEvent(new page.Event('input', {bubbles: true})); await wait(10); },
    async choose(name, value) { const field = one(`select[name=${name}]`); field.value = value; field.dispatchEvent(new page.Event('input', {bubbles: true})); await wait(10); },
    async press(selector) { page.press(selector); await wait(10); },
    focus: () => { const at = document.activeElement; return at === document.body ? 'body' : at.textContent.trim() || at.getAttribute('name'); },
  };
  return list;
}
/* An element as text, with full addresses and without what only the script needs. */
function plain(node, base) {
  if (!node.tagName) return node.textContent.replace(/\s+/g, ' ');
  const names = Object.keys(node.attributes).filter(name => !/^data-(?!id$)/.test(name)).sort();
  const shown = names.map(name => ` ${name}="${['href', 'src'].includes(name) ? new URL(node.attributes[name], base).href : node.attributes[name]}"`).join('');
  return `<${node.tagName}${shown}>${node.childNodes.map(child => plain(child, base)).join('').replace(/\s+/g, ' ').replace(/> | </g, tag => tag.trim())}</>`;
}
(async () => { const out = await (async () => { STORY })(); process.stdout.write(JSON.stringify(out)); })().catch(error => { console.error(error); process.exit(1); });
"""


def tell(story, records, kind="topic", offsets=(0,)):
    """Run a story on the pages of one list; ``visit(0)`` opens the first."""
    site = app(records)
    names = {offset: "index" if not offset else f"page-{offset // 12 + 1}" for offset in offsets}
    folder = {"topic": "topics", "source": "sources", "video": "videos", "whiteboard": "whiteboards", "problem": "open-problems",
              "audio": "audios", "document": "documents"}[kind]
    data = {
        "pages": {offset: rendered(site, kind, offset) for offset in offsets},
        "path": {offset: f"learn-ai/{folder}/{name}.html" for offset, name in names.items()},
        "catalog": E.catalog(site).text,
    }
    script = f"const fs = require('fs'), vm = require('vm'), input = {json.dumps(data)};\n"
    script += (HERE / "_page.js").read_text(encoding="utf-8") + HARNESS.replace("STORY", story)
    done = subprocess.run([NODE, "-", str(HERE.parent / "_static")], input=script,
                          capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


TREES = [record("topic", name, day + 1, summary=f"How to know the {name.lower()}.", domains=["trees"])
         for day, name in enumerate(["Alder", "Ash", "Beech", "Birch", "Cedar", "Cherry", "Cypress", "Elm", "Fig", "Fir", "Hazel", "Larch",
                                     "Lime", "Maple", "Oak", "Olive", "Pear", "Pine", "Willow", "Yew"])]
TREES[-1]["domains"] = ["trees", "poisonous-plants"]


def test_a_search_knows_every_record_and_loads_the_catalog_once():
    assert tell("""
      const list = visit(0), out = [list.network.asked, list.rows().length, list.says(), list.more()];
      await list.type('alder');
      out.push(list.rows(), list.says(), list.query(), list.opened);
      await list.type(''); await list.type('YEW  know');
      return [...out, list.rows(), list.query(), list.network.asked];
    """, TREES) == [
        0, 12, "20 topics", "Show 8 more",
        ["Alder"], "1 topic matches “alder”", "?find=alder",
        ["https://learn.example/en/latest/_static/learn-catalog.js?v=" + E.catalog(app(TREES)).version],
        ["Yew"], "?find=YEW  know", 1,
    ]


def test_words_count_wherever_they_stand_and_labels_do_not():
    rows = [
        record("source", "Régression linéaire", 1, publisher="Éditions Dunod", format="HD video", domains=["machine-learning"]),
        record("source", "شجرة الزيتون", 2, summary="Olea europaea"), record("source", "Plain", 3, url="https://example.org/plain"),
    ]
    assert tell("""
      const list = visit(0), out = {};
      for (const text of ['regression LINEAIRE', 'lineaire regression', 'dunod', 'hd', 'machine learning', 'machine-learning', 'الزيتون شجرة', 'original', 'publisher', 'example.org', '   '])
        { await list.type(text); out[text] = list.rows().length; }
      return out;
    """, rows, "source") == {
        "regression LINEAIRE": 1, "lineaire regression": 1, "dunod": 1, "hd": 1, "machine learning": 1, "machine-learning": 1,
        "الزيتون شجرة": 1, "original": 0, "publisher": 0, "example.org": 0, "   ": 3,
    }


def test_the_time_and_an_order_that_only_some_records_have():
    rows = [record("topic", name, day, **more) for name, day, more in (
        ("Old", 1, {"metrics": {"citations": 5}}), ("New", 20, {}), ("Edge", 13, {"metrics": {"citations": 40}}))]
    assert tell("""
      const {find} = visit(0).lists, now = Date.parse('2026-10-20T08:00:00Z');
      vm.runInNewContext(input.catalog, {window: globalThis});
      const names = wanted => find(AI_LEARN_CATALOG, wanted, now).map(record => record.title);
      return [names({days: 7}), names({days: 6}), names({days: 365}).length, names({sort: 'citations'}), names({sort: 'citations', descending: false}), names({})];
    """, rows) == [["New", "Edge"], ["New"], 3, ["Edge", "Old", "New"], ["Old", "Edge", "New"], ["New", "Edge", "Old"]]


def test_filters_orders_and_the_way_back():
    assert tell("""
      const list = visit(0), out = [];
      await list.choose('category', 'poisonous-plants'); out.push(list.says(), list.rows(), list.query());
      await list.type('zzz'); out.push(list.says(), list.rows());
      await list.press('[data-explorer-clear]'); out.push(list.says(), list.rows().length, list.query(), list.focus(), list.one('[data-explorer-clear]').hidden);
      await list.press('[data-sort-key="title"]'); out.push(list.rows()[0], list.query());
      await list.press('[data-sort-key="title"]'); out.push(list.rows()[0], list.query(), list.one('th[aria-sort]').getAttribute('aria-sort'));
      await list.choose('order', 'created:asc'); out.push(list.rows()[0]);
      await list.press('[data-sort-key="created"]'); out.push(list.rows()[0], list.query());
      return out;
    """, TREES) == [
        "1 topic in Poisonous Plants", ["Yew"], "?category=poisonous-plants",
        "No topic matches “zzz” in Poisonous Plants.", [],
        "20 topics", 12, "", "find", True,
        "Alder", "?sort=title&dir=asc", "Yew", "?sort=title&dir=desc", "descending",
        "Alder", "Yew", "",
    ]


def test_an_address_opens_what_it_says():
    assert tell("""
      const out = [];
      for (const address of ['?find=yew', '?q=yew&limit=150', '?category=poisonous-plants', '?category=gone', '?sort=title&dir=desc', '?sort=title',
                             '?sort=constructor&dir=asc', '?timeframe=1d', '?find=%3Cimg src=x%3E']) {
        const list = visit(0, {address}); await wait(10);
        out.push([list.says(), list.rows()[0] || '', list.query(), list.one('[data-explorer-filter-options]').hidden]);
      }
      return out;
    """, TREES) == [
        ["1 topic matches “yew”", "Yew", "?find=yew", True],
        ["1 topic matches “yew”", "Yew", "?find=yew", True],
        ["1 topic in Poisonous Plants", "Yew", "?category=poisonous-plants", False],
        ["No topic in gone.", "", "?category=gone", False],
        ["20 topics", "Yew", "?sort=title&dir=desc", False],
        ["20 topics", "Alder", "?sort=title&dir=asc", False],
        ["20 topics", "Yew", "", True],
        ["20 topics", "Yew", "", True],
        ["No topic matches “<img src=x>”.", "", "?find=<img src=x>", True],
    ]


def test_a_press_shows_twelve_more_and_goes_on_there():
    assert tell("""
      const list = visit(0), out = [];
      await list.press('[data-display-load-more]'); out.push(list.rows().length, list.focus(), list.more(), list.says());
      await list.type('e'); out.push(list.more(), list.count());
      return out;
    """, [*TREES, *(record("topic", f"T{number:02d}", 1, summary="tree") for number in range(40))]) == [
        24, "Elm", "Show 12 more", "60 topics", "Show 12 more", "12 of 60 shown",
    ]


def test_the_rest_comes_by_itself_after_one_press():
    """The catalog is loaded when somebody wants more than the page holds, and once."""
    many = [record("topic", f"T{number:02d}", 28 - number // 3) for number in range(60)]
    assert tell("""
      const list = visit(0), out = []; let last = 12;
      list.page.near = () => list.rows().length - last <= 10;
      list.page.scrolled(); await wait(10); out.push(list.rows().length, list.network.asked);
      await list.press('[data-display-load-more]'); out.push(list.rows().length);
      for (last of [30, 48, 60]) { list.page.scrolled(); await wait(10); out.push(list.rows().length); }
      return [...out, list.more(), list.count(), list.network.asked];
    """, many) == [12, 0, 24, 48, 60, 60, None, "60 of 60 shown", 1]


def test_back_leads_to_the_row_that_was_left():
    many = [record("topic", f"T{number:02d}", 28 - number // 3) for number in range(60)]
    assert tell("""
      const list = visit(0), {history} = list, out = [];
      history.state = {theirs: 1};
      await list.press('[data-display-load-more]'); await list.press('[data-display-load-more]');
      await list.type('t'); await list.press('[data-display-load-more]'); out.push(list.query(), list.rows().length);
      const back = visit(0, {address: list.query(), history}); await wait(10); out.push(back.rows().length, back.query());
      await back.type('t0'); out.push(back.rows().length, visit(0, {address: '', history}).rows().length);
      return [...out, history.state.theirs];
    """, many) == ["?find=t", 24, 24, "?find=t", 10, 12, 1]


def test_without_a_connection_the_reader_is_told_beside_the_button():
    assert tell("""
      const network = {answer: 'offline'}, list = visit(0, {network}), out = [];
      const place = () => list.one('[data-explorer-problem]').nextElementSibling.className;
      await list.press('[data-display-load-more]');
      out.push(list.problem(), list.rows().length, list.says(), list.page.words('[data-explorer-pages]'), list.focus(), place());
      await list.press('[data-display-load-more]'); out.push(list.problem() === out[0], list.focus());
      network.answer = 'here';
      await list.press('[data-display-load-more]'); out.push(list.problem(), list.rows().length, list.focus());
      return out;
    """, TREES) == [
        "The list of all 20 topics could not be loaded, so nothing was changed. Check your connection.",
        12, "20 topics", "Next page →", "Try again", "learn-display-pager", True, "Try again", None, 20, "Elm",
    ]


def test_a_press_that_failed_is_not_counted():
    many = [record("topic", f"T{number:02d}", 28 - number // 3) for number in range(60)]
    assert tell("""
      const network = {answer: 'offline'}, list = visit(0, {network}); list.page.near = () => true;
      await list.press('[data-display-load-more]'); await wait(60);
      const asked = network.asked; network.answer = 'here'; list.page.near = () => false;
      await list.press('[data-display-load-more]'); return [asked, list.rows().length];
    """, many) == [1, 24]


def test_without_a_connection_a_search_is_told_above_the_list():
    assert tell("""
      const network = {answer: 'offline'}, list = visit(0, {network}), out = [];
      await list.press('[data-display-load-more]');
      await list.type('yew'); out.push(list.problem(), list.one('[data-explorer-problem]').previousElementSibling.className, list.more());
      await list.press('[data-explorer-retry]'); out.push(list.problem() === out[0], list.focus());
      network.answer = 'here';
      await list.press('[data-explorer-retry]'); out.push(list.problem(), list.rows(), list.focus());
      return out;
    """, TREES) == [
        "The list of all 20 topics could not be loaded, so nothing was changed. Check your connection. Try again",
        "learn-list-status", "Show 8 more", True, "find", None, ["Yew"], "find",
    ]


def test_while_the_catalog_is_on_its_way():
    assert tell("""
      const network = {answer: 'never'}, list = visit(0, {network}), out = [];
      await list.press('[data-display-load-more]'); out.push(list.says(), list.more(), list.focus(), list.rows().length);
      await list.press('[data-display-load-more]');  // A second press asks for nothing more.
      await list.type('ash'); out.push(list.says());
      network.later(); await wait(10);
      out.push(list.rows(), list.says(), network.asked, list.focus());  // The reader is still typing.
      return out;
    """, TREES) == ["20 topics", "Loading…", "Loading…", 12, "Loading…", ["Ash"], "1 topic matches “ash”", 1, "find"]


def test_a_later_page_keeps_its_records_until_something_is_asked():
    rest = ["Elm", "Cypress", "Cherry", "Cedar", "Birch", "Beech", "Ash", "Alder"]
    assert tell("""
      const list = visit(12), out = [list.says(), list.rows(), list.more(), list.count(), list.page.words('[data-explorer-pages]')];
      await list.type('yew'); out.push(list.rows(), list.page.words('[data-explorer-pages]'));
      await list.press('[data-explorer-clear]'); out.push(list.rows(), list.page.words('[data-explorer-pages]'));
      return out;
    """, TREES, offsets=(12,)) == [
        "Topics 13 to 20 of 20", rest, None, "", "← Previous page", ["Yew"], None, rest, "← Previous page",
    ]


def test_a_row_that_stays_is_not_moved():
    """A player that is moved loads again."""
    films = [record("video", name, day, media={"youtube_id": f"abcdefghij{day}"}) for day, name in enumerate(["Tree rings", "Tree bark", "Oak"], 1)]
    assert tell("""
      const list = visit(0), out = [];
      await list.type('tr'); await list.type('tree'); out.push(list.rows(), list.moves.length);
      await list.type(''); out.push(list.rows(), list.moves.length);
      await list.choose('order', 'created:asc'); out.push(list.rows());
      return out;
    """, films, "video") == [["Tree bark", "Tree rings"], 0, ["Oak", "Tree bark", "Tree rings"], 0, ["Tree rings", "Tree bark", "Oak"]]


FILMS = [record("video", name, day + 1, media={"youtube_id": name.lower().ljust(11, "-")}) for day, name in enumerate(["Fig", "Alder", "Oak"])]


def test_a_video_waits_for_a_press_also_in_a_row_that_the_browser_made():
    more = [record("video", f"Tree {number:02d}", number + 4, media={"youtube_id": f"tree{number:07d}"}) for number in range(20)]
    assert tell("""
      const list = visit(0), frames = () => list.host.querySelectorAll('iframe').map(frame => [frame.title, frame.src]);
      list.host.moveBefore = moveBefore;
      await list.press('[data-display-load-more]');
      const link = list.host.querySelectorAll('a.sk-player').find(node => node.textContent.includes('Fig')), out = [frames(), new URL(link.href, list.location).pathname];
      link.click();
      return [...out, frames(), list.host.querySelectorAll('a.sk-player').length];
    """, [*FILMS, *more], "video") == [
        [], "/en/latest/learn-ai/videos/video-fig/index.html",
        [["Fig", "https://www.youtube-nocookie.com/embed/fig--------?autoplay=1"]], 22,
    ]


@pytest.mark.parametrize(("moves", "after"), [("true", ["Fig"]), ("false", [])])
def test_a_video_runs_on_where_the_browser_can_move_its_row(moves, after):
    """Any other move would load it again, so there it ends."""
    assert tell("""
      const list = visit(0), playing = () => list.host.querySelectorAll('iframe').map(frame => frame.title);
      if (MOVES) list.host.moveBefore = moveBefore;
      const start = list.rows();
      list.host.querySelectorAll('a.sk-player').find(node => node.textContent.includes('Fig')).click();
      await list.type('i'); const found = [list.rows(), playing()];
      await list.type(''); await list.choose('order', 'created:asc');
      return [start, found, list.rows(), playing()];
    """.replace("MOVES", moves), FILMS, "video") == [["Oak", "Alder", "Fig"], [["Fig"], ["Fig"]], ["Fig", "Alder", "Oak"], after]


def test_a_whiteboard_that_came_later_opens_the_viewer_too():
    boards = [record("whiteboard", f"B{number:02d}", 21 - number, media={"image": f"/_static/{number}.svg", "alt": ""}) for number in range(20)]
    assert tell("""
      const list = visit(0), names = () => list.host.querySelectorAll('img[role="button"]').map(image => image.getAttribute('aria-label')), before = names().length;
      await list.press('[data-display-load-more]'); return [before, names().length, names()[12]];
    """, boards, "whiteboard") == [12, 20, "Open whiteboard image viewer: B12"]


def test_a_browser_that_refuses_to_change_the_address_shows_the_list_all_the_same():
    assert tell("""
      const list = visit(0, {history: {replaceState() { throw new Error('SecurityError'); }}});
      await list.type('yew'); return [list.rows(), list.query()];
    """, TREES) == [["Yew"], ""]


LINK = {"url": "https://example.org/x?a=1&b=2"}
FULL = {
    "topic": {"metrics": {"citations": 12, "x": 3}, "related": ["source-s"]}, "problem": {"status": "open"},
    "source": {"publisher": "A & B", "format": "HD video", **LINK}, "audio": {"format": "Talk"}, "document": {"format": "PDF"},
    "video": {"format": "4K video", "media": {"youtube_id": "abcdefghijk"}},
    "whiteboard": {"media": {"image": "/_static/x.svg", "alt": 'A "board"'}},
}


@pytest.mark.parametrize("kind", sorted(FULL))
def test_the_browser_makes_the_rows_of_the_build(kind):
    """Rows 13 to 26 are written by the template on page 2, and made by the script on page 1."""
    texts = {"summary": "Two <b>words</b> & a “quote”.", "domains": ["machine-learning", "art"]}
    rows = [record(kind, f"R{number:02d}", 27 - number, **(FULL[kind] if number % 2 else {}), **(texts if number % 3 else {}))
            for number in range(26)]
    made, written = tell("""
      const first = visit(0), base = first.location.href;
      await first.press('[data-display-load-more]');
      return [first.host.children.slice(12).map(node => plain(node, base)), visit(12).host.children.map(node => plain(node, base))];
    """, [*rows, *([record("source", "S")] if kind == "topic" else [])], kind, (0, 12))
    assert len(made) == len(written) == 14
    for one, other in zip(made, written):
        assert one == other


def test_no_script_of_sphinx_takes_the_search_field_for_its_own():
    """``searchtools.js`` empties every field named ``q`` when a page opens."""
    assert 'name="q"' not in rendered(app(TREES), "topic")


def test_an_address_that_is_no_link_makes_none():
    assert tell("""
      const list = visit(0);
      input.catalog = input.catalog.replace('learn-ai/topics/topic-alder/index.html', 'javascript:alert(1)');
      await list.type('alder');
      return [list.rows(), list.host.children.filter(node => !node.hidden)[0].querySelector('a').hasAttribute('href')];
    """, TREES) == [["Alder"], False]
