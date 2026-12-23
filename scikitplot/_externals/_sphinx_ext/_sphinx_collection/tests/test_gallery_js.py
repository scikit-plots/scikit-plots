"""The script of the galleries (``assets.ASSET_JS``), run in Node on a small gallery.

What the browser gets from the build is made by ``_browser.py``, as in a real page.
How a gallery looks and feels is tested in a real browser
(``tools/maint_tools/docs_stack_ui_data/cases/galleries.json``).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from _sphinx_ext._sphinx_collection import _browser as B
from _sphinx_ext._sphinx_collection import player
from _sphinx_ext._sphinx_collection.assets import ASSET_JS

from .test_show_more_js import HERE, NODE, PAGE, pytestmark  # noqa: F401

TREES = ("Acacia", "Alder", "Almond", "Apple", "Ash", "Aspen", "Bay", "Beech", "Birch", "Cedar", "Cherry", "Chestnut", "Cypress",
         "Ebony", "Elder", "Elm", "Fig", "Fir", "Ginkgo", "Hazel", "Hickory", "Holly", "Hornbeam", "Juniper", "Larch", "Laurel", "Lime",
         "Maple", "Mulberry", "Oak", "Olive", "Pear", "Pine", "Plane", "Poplar", "Rowan", "Spruce", "Walnut", "Willow", "Yew")
NEEDLES = {"Cedar", "Cypress", "Fir", "Juniper", "Larch", "Pine", "Spruce", "Yew"}

HARNESS = r"""
const wait = (ms = 20) => new Promise(done => setTimeout(done, ms));
const page = new Page(input.html), {document} = page, window = {addEventListener() {}};
const history = {state: null, replaceState(state) { this.state = state; }};
const ctx = {window, document, history, IntersectionObserver: page.IntersectionObserver, innerHeight: 10, addEventListener: page.addEventListener, console, location: {pathname: '/g.html'}, setTimeout,
             localStorage: {getItem: () => null, setItem() {}, removeItem() {}}, URL, ResizeObserver: class { observe() {} disconnect() {} }};
vm.createContext(ctx);
for (const script of input.scripts) vm.runInContext(script, ctx);
const one = selector => document.querySelector(selector), all = selector => document.querySelectorAll(selector);
const seen = node => !node.closest('[hidden]') && !node.closest('.sk-collection-hidden');
const cards = () => all('.sd-card').filter(seen).map(card => card.querySelector('.sd-card-title').textContent);
const says = () => page.words('.sk-collection-status'), end = () => page.words('.sk-collection-pager');
const chips = () => all('.sk-collection-chip').map(chip => chip.textContent);
const type = async text => { const field = one('input'); field.focus(); field.value = text; field.dispatchEvent(new page.Event('input', {bubbles: true})); await wait(); };
const choose = async (label, value) => { const field = one(`select[aria-label="${label}"]`); field.value = value; field.dispatchEvent(new page.Event('change', {bubbles: true})); await wait(); };
const press = async selector => { page.press(selector); await wait(); };
(async () => { const out = await (async () => { STORY })(); process.stdout.write(JSON.stringify(out)); })().catch(error => { console.error(error); process.exit(1); });
"""


def gallery(names, groups=None, **options):
    """Return the page of a gallery as the build writes it: metadata, status and one grid for each group."""
    groups = groups or {"": names}
    options = {"interactive": None, "filter-fields": ("leaves",), **options}
    records, grids = {}, []
    for title, members in groups.items():
        cards = []
        for name in members:
            token = f"sk-collection-item-{len(records)}"
            records[token] = B.record_for_browser({"title": name, "leaves": "needles" if name in NEEDLES else "broad"}, options)
            cards.append(f'<div class="sd-col"><div class="sd-card {token}"><div class="sd-card-title">{name}</div>'
                         f'<a href="https://example.org/{name}">open</a></div></div>')
        grids.append(f'<section><h3>{title}</h3><div class="sd-row">{"".join(cards)}</div></section>')
    return ('<div class="sk-collection sk-collection-searchable"><div class="sk-collection-label"><p>Search trees</p></div>'
            f'{B.metadata_node(records, options).astext()}{B.status_node(len(records)).astext()}{"".join(grids)}</div>')


def videos(*names):
    """Return the page of a gallery of YouTube; the id of a video is its name, filled up with a dash."""
    page = gallery(names, **{"sort-fields": ("title",)})
    for name in names:
        video = name.ljust(11, "-")
        page = page.replace(f'<a href="https://example.org/{name}">open</a>',
                            player.player_link(f"https://www.youtube.com/embed/{video}", f"https://youtu.be/{video}", name))
    return page


def tell(story, html):
    """Run a story on a page and return what it returns."""
    scripts = [*((HERE.parent / "_static" / name).read_text(encoding="utf-8") for name in ("sk-show-more.js", player.SCRIPT)), ASSET_JS]
    script = f"const vm = require('vm'), input = {json.dumps({'html': html, 'scripts': scripts})};\n"
    script += Path(PAGE).read_text(encoding="utf-8") + HARNESS.replace("STORY", story)
    done = subprocess.run([NODE, "-"], input=script, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_a_long_gallery_shows_twelve_and_goes_on_after_one_press():
    assert tell("""
      const out = [cards().length, says(), end()];
      let last = 12; page.near = () => cards().length - last <= 10;
      await press('.sk-collection-load-more'); out.push(cards().length, document.activeElement.getAttribute('href'));
      last = 24; page.scrolled(); await wait(); out.push(cards().length);
      last = 40; page.scrolled(); await wait(); out.push(cards().length, says(), end());
      return out;
    """, gallery(TREES)) == [12, "40 cards", "12 of 40 shown Show 12 more", 24, "https://example.org/Cypress", 40, 40, "40 cards", "40 of 40 shown"]


@pytest.mark.parametrize(("way", "rows"), [("press", [12, 12, 24]), ("scroll", [24, 40, 40]), ("press-then-scroll", [12, 12, 40])])
def test_an_author_chooses_the_way(way, rows):
    """The numbers are: with the first cards in the window, at the end, and after a press."""
    assert tell("""
      const out = []; let last = 12; page.near = () => cards().length - last <= 10;
      page.scrolled(); await wait(); out.push(cards().length);
      last = 24; page.scrolled(); await wait(); out.push(cards().length);
      if (one('.sk-collection-load-more').hidden) out.push(cards().length);
      else { await press('.sk-collection-load-more'); page.scrolled(); await wait(); out.push(cards().length); }
      return out;
    """, gallery(TREES, **{"show-more": way})) == rows


def test_a_gallery_that_is_not_long_has_no_button():
    assert tell("return [cards().length, says(), end()];", gallery(TREES[:18])) == [18, "18 cards", None]
    assert tell("return [cards().length, says(), end()];", gallery(TREES[:1])) == [1, "1 card", None]


def test_a_search_says_what_it_found_and_begins_with_its_first_cards():
    assert tell("""
      const out = [];
      await press('.sk-collection-load-more'); out.push(cards().length);
      await type('broad'); out.push(cards().length, says(), end());
      await type('ACACIA'); out.push(cards(), says(), end(), chips());
      await type('zzz'); out.push(cards(), says(), end());
      await press('.sk-collection-chip'); out.push(cards().length, says(), chips());
      return out;
    """, gallery(TREES)) == [
        24, 12, "32 of 40 cards", "12 of 32 shown Show 12 more", ["Acacia"], "1 of 40 cards", None, ["Search: ACACIA ×"],
        [], "0 of 40 cards", None, 12, "40 cards", [],
    ]


def test_filters_orders_and_reset_begin_with_the_first_cards():
    assert tell("""
      const out = [];
      await press('.sk-collection-load-more');
      await choose('Leaves', 'broad'); out.push(cards().length, says());
      await choose('Leaves', 'needles'); out.push(cards().length, says(), chips());
      await press('.sk-collection-disclosure'); await press('.sk-collection-reset'); out.push(cards().length, one('.sk-collection-reset').disabled);
      await press('.sk-collection-load-more'); await choose('Sort', 'title:desc'); out.push(cards().length, cards()[0], chips());
      return out;
    """, gallery(TREES)) == [
        12, "32 of 40 cards", 8, "8 of 40 cards", ["Leaves: needles ×"], 12, True, 12, "Yew", ["Title Z–A ×"],
    ]


def test_a_group_without_a_shown_card_has_no_heading():
    groups = {"A to B": TREES[:9], "C to E": TREES[9:16], "F to Y": TREES[16:]}
    assert tell("""
      const titles = () => all('h3').filter(title => !title.closest('.sk-collection-section-hidden')).map(title => title.textContent);
      const out = [titles()]; await press('.sk-collection-load-more'); out.push(titles()); return out;
    """, gallery(TREES, groups)) == [["A to B", "C to E"], ["A to B", "C to E", "F to Y"]]


def test_the_panel_asks_only_what_the_search_cannot_do():
    """How many cards are shown is no setting any more, and nothing calls itself an active filter for it."""
    assert tell("""
      await press('.sk-collection-load-more'); await press('.sk-collection-disclosure');
      return [all('.sk-collection-panel select').map(field => field.getAttribute('aria-label')), chips()];
    """, gallery(TREES)) == [["Leaves", "Sort"], []]


def test_a_video_that_a_reader_adds_waits_for_a_press_too():
    assert tell("""
      const add = one('.sk-collection-add-details'), [source, title] = add.querySelectorAll('input').filter(field => field.type !== 'radio');
      const enter = async (address, name) => { source.value = address; title.value = name; add.querySelector('form').requestSubmit(); await wait(); };
      await enter('https://www.youtube.com/watch?v=abcdefghijk', 'Mine');
      const link = one('.sk-collection-additions a.sk-player'), out = [all('iframe').length, link.getAttribute('data-frame'), link.href, link.textContent];
      await enter('Alder------', 'Again'); out.push(add.querySelectorAll('[role=status]').map(node => node.textContent).pop());
      link.click(); out.push(all('iframe').map(frame => [frame.title, frame.src]));
      return out;
    """, videos("Alder", "Fig")) == [
        0, "https://www.youtube.com/embed/abcdefghijk", "https://youtu.be/abcdefghijk", " Mine Plays from YouTube",
        "This item is already in the gallery.", [["Mine", "https://www.youtube.com/embed/abcdefghijk?autoplay=1"]],
    ]


def test_a_video_runs_on_when_the_browser_can_move_it_and_ends_when_it_would_load_again():
    story = """
      if (MOVES) Element.prototype.moveBefore = moveBefore;
      const out = [];
      for (const [name, order] of [['Alder', 'title:asc'], ['Alder', 'title:desc']]) {
        all('a.sk-player').find(link => link.textContent.includes(name)).click();
        await choose('Sort', order);
        out.push(cards(), all('iframe').map(frame => frame.title));
        window.SK_PLAYER.stop(document);
      }
      return out;
    """
    page = videos("Fig", "Alder")  # Sorting moves Alder before Fig, and then Fig before Alder.
    assert tell(story.replace("MOVES", "true"), page) == [["Alder", "Fig"], ["Alder"], ["Fig", "Alder"], ["Alder"]]
    assert tell(story.replace("MOVES", "false"), page) == [["Alder", "Fig"], [], ["Fig", "Alder"], ["Alder"]]
