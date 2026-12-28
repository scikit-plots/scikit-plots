"""Prompts, skills, bookmarks and collections that grow long, run in Node on the real templates.

They go on like every other list (``_sphinx_collection/_static/sk-show-more.js``).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

jinja2 = pytest.importorskip("jinja2")

from test__versions import pages_of, site, text, version  # noqa: E402

HERE = Path(__file__).resolve().parent
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

HARNESS = r"""
const wait = (ms = 20) => new Promise(done => setTimeout(done, ms));
const page = new Page(input.html), {document} = page, heard = {}, window = {addEventListener: (type, work) => (heard[type] = heard[type] || []).push(work)}, kept = {...input.kept};
document.addEventListener = () => {}; document.baseURI = 'https://learn.example/x/'; document.documentElement = {lang: 'en'};
function Option(text, value) { const node = document.createElement('option'); node.textContent = text; node.setAttribute('value', value); return node; }
const refused = new Error('This browser does not store.');
const ctx = {
  window, document, IntersectionObserver: page.IntersectionObserver, innerHeight: 10, addEventListener: page.addEventListener, Option, CustomEvent: page.CustomEvent, console, URL, URLSearchParams, setTimeout, clearTimeout,
  history: {state: null, replaceState(state) { this.state = state; }}, location: new URL(input.hash, 'https://learn.example/x/'),
  // `input.storage`: '' keeps what is stored, 'full' can only be read, and 'blocked' cannot be used at all.
  get localStorage() {
    if (input.storage === 'blocked') throw refused;
    return Object.defineProperties({...kept}, Object.fromEntries(Object.entries({
      getItem: key => kept[key] ?? null, setItem(key, value) { if (input.storage) throw refused; kept[key] = value; }, removeItem(key) { if (input.storage) throw refused; delete kept[key]; },
    }).map(([name, value]) => [name, {value}])));
  }, HTMLImageElement: class {},
};
vm.createContext(ctx);
for (const name of ['../../_sphinx_collection/_static/sk-show-more', 'topic', 'explorer']) vm.runInContext(fs.readFileSync(`${process.argv[2]}/${name}.js`, 'utf8'), ctx);
const cards = selector => document.querySelectorAll(selector).filter(node => !node.closest('[hidden]'));
const end = () => page.words('.learn-display-pager');
const press = async selector => { page.press(selector); await wait(); };
const focus = () => document.activeElement.textContent.trim();
// Another tab of the site: `elsewhere(name, value)` stores a value there, null takes it away, and `elsewhere(null)` clears everything.
const elsewhere = (key, value = null) => { if (key === null) for (const name of Object.keys(kept)) delete kept[name]; else if (value === null) delete kept[key]; else kept[key] = value; (heard.storage || []).forEach(work => work({key})); };
(async () => { const out = await (async () => { STORY })(); process.stdout.write(JSON.stringify(out)); })().catch(error => { console.error(error); process.exit(1); });
"""


def render(name, **values):
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(HERE.parent / "_templates")), autoescape=False)  # noqa: S701 - as Sphinx does
    return env.get_template(f"learn/{name}.html").render(site_id="s", size=12, show_more="press-then-scroll", **values)


def tell(story, html, kept=None, hash_="", storage=""):
    """Run a story on a page, opened at ``hash_`` in a browser with this ``storage``, and return what it returns."""
    given = {"html": html, "kept": kept or {}, "hash": hash_, "storage": storage}
    script = f"const fs = require('fs'), vm = require('vm'), input = {json.dumps(given)};\n"
    script += (HERE / "_page.js").read_text(encoding="utf-8") + HARNESS.replace("STORY", story)
    done = subprocess.run([NODE, "-", str(HERE.parent / "_static")], input=script, capture_output=True, text=True,
                          encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def cards(kind, count):
    """The page of all prompts or all skills, as the build writes it."""
    rows = [{"id": f"{kind}-{n}", "title": f"Card {n}", "author": "A", "href": f"{n}.html", "default_enabled": n < 3} for n in range(1, count + 1)]
    middle = "".join(render(f"{kind}-card-start", **{kind: row}) + render(f"{kind}-card-end", **{kind: row}) for row in rows)
    return render(f"{kind}-library-start", **{f"{kind}s": rows}) + middle + render(f"{kind}-library-end", **{f"{kind}s": rows})


@pytest.mark.parametrize("kind", ["prompt", "skill"])
def test_prompts_and_skills_go_on_like_every_list(kind):
    assert tell("""
      const shown = () => cards('.learn-prompt-card').length, out = [shown(), end()]; let last = 12;
      page.near = () => shown() - last <= 10;
      await press('[data-display-load-more]'); out.push(shown(), focus());
      last = 24; page.scrolled(); await wait(); out.push(shown());
      last = 40; page.scrolled(); await wait(); out.push(shown(), end());
      return out;
    """, cards(kind, 40)) == [12, "12 of 40 shown Show 12 more", 24, "Card 13", 40, 40, "40 of 40 shown"]


@pytest.mark.parametrize("count", [0, 12, 13, 18])
def test_a_few_prompts_are_all_shown(count):
    """The template begins with thirteen. Nobody presses a button for the last one."""
    assert tell("return [cards('.learn-prompt-card').length, end() || ''];", cards("prompt", count)) == [count, ""]


def library(mode, name, count):
    records = [{"id": f"r{n}", "kind": "topic", "title": f"Record {n:02d}", "summary": "", "domains": [], "href": f"{n}.html"} for n in range(1, count + 1)]
    payload = json.dumps({"mode": mode, "collection_name": name, "site_id": "s", "revision": "1", "records": records})
    return render("user-library", mode=mode, collection_name=name, payload=payload, collections_href="c.html", bookmarks_href="b.html")


@pytest.mark.parametrize(("mode", "name", "key", "value", "words"), [
    ("bookmarks", "", "bookmark", "true", "30 bookmarks in this browser."),
    ("completed", "Completed", "reading", "Completed", "30 records in Completed."),
])
def test_what_a_reader_marked_goes_on_too(mode, name, key, value, words):
    """The words above the list do not change when more cards come, so nobody hears them again and again."""
    kept = {f"learn-user:v1:s:{key}:r{n}": value for n in range(1, 31)}
    assert tell("""
      const shown = () => cards('.learn-library-item').length, says = () => page.words('[data-library-status]'), out = [shown(), end(), says()];
      await press('[data-display-load-more]'); out.push(shown(), focus(), end(), says());
      return out;
    """, library(mode, name, 40), kept) == [12, "12 of 30 shown Show 18 more", words, 30, "Record 13", "30 of 30 shown", words]


def test_an_old_choice_of_columns_changes_nothing():
    """Browsers still keep the number that a button of an older version stored."""
    kept = {"learn-user:v1:s:bookmark:r1": "true", "learn-user:v1:s:library-grid-columns": "5"}
    assert tell("""
      const grid = document.querySelector('.learn-library-grid');
      return [cards('.learn-library-item').length, grid.getAttribute('data-grid-columns'), grid.dataset.gridColumns ?? null, page.words('[data-library-status]')];
    """, library("bookmarks", "", 2), kept) == [1, None, None, "1 bookmark in this browser."]


def test_the_collections_themselves_have_no_end():
    html = render("user-library", mode="collections", payload="{}", bookmarks_href="b.html",
                  collection_links=[{"title": "Completed", "href": "c.html", "description": ""}])
    assert "learn-display-pager" not in html


def test_a_link_to_a_version_opens_it():
    ((_, context, _),) = pages_of(site(text([version(number) for number in range(1, 9)])))
    assert tell("""
      const all = document.querySelectorAll('details'), seen = [], open = () => all.filter(node => node.open).map(node => node.id), first = open();
      for (const node of all) node.scrollIntoView = () => seen.push(node.id);
      for (const hash of ['#text-v7', '#text-v99', '#%']) { ctx.location.hash = hash; heard.hashchange.forEach(work => work()); }
      return [first, open(), seen];
    """, context["body"], hash_="#text-v3") == [["text-v3"], ["text-v7", "text-v3"], ["text-v7"]]
