"""*Explore a topic* (``explore.js``), run in Node on the real template and the records that a build writes.

The records are about anything but machine learning: the search must not know a subject. How the
box looks is tested in a real browser (``tools/maint_tools/docs_stack_ui_data/cases/learn.json``).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

jinja2 = pytest.importorskip("jinja2")
pytest.importorskip("sphinx")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _site import app, record  # noqa: E402
from _sphinx_ext._sphinx_ai_learn import _explorer as E  # noqa: E402

HERE = Path(__file__).resolve().parent
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def written(kind, name, summary, body="", related=(), cites=(), **more):
    parts = [{"id": "summary", "title": "Summary", "body": body, "citations": [{"source_id": source} for source in cites]}]
    return {**record(kind, name, summary=summary, sections=parts, related=list(related), **more), "id": f"{kind}-{name.lower().replace(' ', '-')}"}


RECORDS = [
    written("topic", "Barn owl", "Hunts mice and voles at night by hearing.", "It swallows its prey whole. The nest is in a barn.", cites=["source-field-guide"], domains=["birds"]),
    written("topic", "Tawny owl", "Calls in the woods in autumn.", domains=["birds"], related=["topic-barn-owl"]),
    written("topic", "Blue whale", "The largest animal lives in the sea and eats krill."),
    written("topic", "Sea turtle", "Lives in the sea, comes to the beach for its eggs."),
    written("topic", "Fire drill checklist", "Steps to leave the building.", "How to know which door is safe."),
    written("topic", "Garden inventory", "Tools, seeds and pots."),
    written("topic", "Baykuş", "Gece avlanır, fare yer."),
    written("topic", "Işık", "Işık göze girer."),
    written("topic", "フクロウ", "フクロウは夜にネズミを食べます。"),
    written("problem", "Why do owls leave a nest", "Nobody has counted it yet.", related=["topic-barn-owl"]),
    written("source", "Field guide", "Birds of the north.", url="https://www.birds.example/guide/"),
    written("video", "An owl in flight", "Slow motion of a barn owl.", related=["topic-barn-owl"]),
]

HARNESS = r"""
const wait = ms => new Promise(done => setTimeout(done, ms));
// It is always noon: "5 minutes ago" is on another day just after midnight.
const noon = new Date(2026, 11, 25, 12).getTime();
class Noon extends Date { constructor(...a) { super(...(a.length ? a : [noon])); } static now() { return noon; } }
function visit({answer = 'here', service = true, kept = [], at = 'learn-ai/topics/topic-sea-turtle/index.html', stored = {}, answers = true, only = null} = {}) {
  const page = new Page(input.html), {document} = page, network = {answer, asked: 0}, went = [], asked = [], heard = {};
  const location = new URL('https://learn.example/en/latest/' + at);
  location.assign = url => went.push(url);
  document.baseURI = location.href; document.documentElement = {lang: 'en'};
  document.head = {append(script) {
    network.asked += 1; network.address = script.getAttribute('src');
    setTimeout(() => { if (network.answer === 'here') { vm.runInContext(input.records, ctx); script.onload(); } else script.onerror(); }, 1);
  }};
  const window = {location, addEventListener: (type, act) => { heard[type] = act; },
    AI_LEARN_TEXT_GENERATION_API: {chatEndpoint: () => network.service}, AI_LEARN_ANSWERS: answers ? {ask: question => asked.push(question)} : undefined,
    AI_LEARN_DRAFTS: {across: async (site, sort) => { network.wanted = [site, sort]; if (kept === null) throw new Error('blocked'); return kept.map(row => ({...row})); }}};
  network.service = service ? 'https://ai.example/v1/chat/completions' : '';
  if (only) { delete window.AI_LEARN_TEXT_GENERATION_API; Object.assign(window, only); }  // A page without the scripts that write.
  const ctx = {window, document, location, URL, Intl, Date: Noon, WeakMap, Map, Set, setTimeout, clearTimeout, console, sessionStorage: stored === null
    ? new Proxy({}, {get() { throw new Error('blocked'); }}) : {getItem: name => stored[name] ?? null, setItem(name, value) { stored[name] = value; }, removeItem(name) { delete stored[name]; }}};
  vm.createContext(ctx); vm.runInContext(fs.readFileSync(`${process.argv[2]}/explore.js`, 'utf8'), ctx);
  const one = selector => document.querySelector(selector), all = selector => document.querySelectorAll(selector), field = one('#learn-query');
  field.reportValidity = () => { network.told = true; }; field.closest('form').reportValidity = field.reportValidity;
  const box = {page, network, went, asked, stored, window, one, all, field, heard, explore: window.AI_LEARN_EXPLORE,
    says: () => page.words('[data-explore-says]'), titles: () => all('.learn-explore-title').map(node => node.textContent),
    offers: () => all('.learn-explore-offer strong').map(node => node.textContent), way: text => all('.learn-explore-go').find(node => node.textContent === text)?.getAttribute('href'),
    async ask(text, mode = 'search') { field.value = text; one('select').value = mode; field.closest('form').requestSubmit(); await wait(15); },
    async open() { field.focus(); field.dispatchEvent(new page.Event('focus')); await wait(15); },
    async type(text) { field.value = text; field.dispatchEvent(new page.Event('input', {bubbles: true})); await wait(15); },
    async press(text) { all('button').find(node => node.textContent === text).click(); await wait(15); },
    recent: () => one('[data-recent]').hidden ? null : all('.learn-recent-question').map(node => node.textContent)};
  return box;
}
(async () => { const out = await (async () => { STORY })(); process.stdout.write(JSON.stringify(out)); })().catch(error => { console.error(error); process.exit(1); });
"""


def tell(story, records=RECORDS, twice=False, **settings):
    site = app(records, **settings)
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(HERE.parent / "_templates")), autoescape=False)  # noqa: S701 - as Sphinx does
    html = env.get_template("learn/search-box.html").render(learn_explore=E.explore_box(site, "learn-ai/topics/topic-sea-turtle/index")) * (1 + twice)
    data = {"html": html, "records": E.search_records(site).text}
    script = f"const fs = require('fs'), vm = require('vm'), input = {json.dumps(data)};\n"
    script += (HERE / "_page.js").read_text(encoding="utf-8") + HARNESS.replace("STORY", story)
    done = subprocess.run([NODE, "-", str(HERE.parent / "_static")], input=script, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def found(question, **settings):
    return tell(f"""
      const box = visit(), {{rows, small}} = await box.explore.load(), it = box.explore.find(rows, {json.dumps(question)}, small);
      return {{strong: it.matches.filter(m => m.strong).map(m => m.record.title), weak: it.matches.filter(m => !m.strong).map(m => m.record.title), linked: it.linked.map(r => r.title), missing: it.missing}};
    """, **settings)


@pytest.mark.parametrize(
    ("question", "first"),
    [
        ("What do owls eat at night?", "Barn owl"),
        ("Which animals live in the sea?", "Blue whale"),
        ("a checklist for a fire drill", "Fire drill checklist"),
        ("turtles", "Sea turtle"),
        ("KRILL", "Blue whale"),
        ("IŞIK", "Işık"),
        ("isik", "Işık"),
        ("baykus", "Baykuş"),
        ("フクロウは夜に何を食べますか", "フクロウ"),
        ("https://birds.example/guide#owls", "Field guide"),
        ("http://www.birds.example/guide/", "Field guide"),
    ],
)
def test_a_question_finds_the_record_that_is_about_it(question, first):
    assert found(question)["strong"][0] == first


@pytest.mark.parametrize("question", ["dinosaurs", "What is a volcano?", "https://birds.example/other", "how do I know which", "?!", "   "])
def test_what_no_record_is_about_finds_nothing_strong(question):
    out = found(question)
    assert not out["strong"] or question == "how do I know which"


@pytest.mark.parametrize("number", [1, 2, 3])
def test_a_new_site_with_few_records_answers_about_them(number):
    """The first record of a site is in *most* of its records, and it must be found all the same."""
    records = [written("topic", "Barn owl", "Hunts mice at night."), written("topic", "Sea turtle", "Lives in the sea."), written("topic", "Fire drill", "Leave the building.")][:number]
    assert found("What do owls eat at night?", records=records)["strong"] == ["Barn owl"]
    assert found("What is a volcano?", records=records) == {"strong": [], "weak": [], "linked": [], "missing": ["volcano"]}


def test_a_long_list_of_records_is_searched_without_reading_it_again():
    """The time of a computer that is busy says nothing, so the words that are read are counted."""
    out = tell("""
      const box = visit(), {rows} = await box.explore.load(), many = Array.from({length: 2000}, (_, at) => ({...rows[at % rows.length], id: String(at)}));
      let reads = 0; many.forEach(row => { const {title} = row; Object.defineProperty(row, 'title', {get() { reads += 1; return title; }}); });
      box.explore.find(many, 'owl', []); const first = reads; const it = box.explore.find(many, 'whale', []); return [first, reads, it.matches[0].record.title === 'Blue whale'];
    """)
    assert out == [2000, 2000, True]


def test_a_word_that_most_records_have_tells_only_in_a_title():
    """*data* stands in every record of a site about data. An owl in the title is an owl, also on a site about owls."""
    records = [written("topic", f"Lake {n}", "Data about the water.") for n in range(40)] + [written("topic", "Big data", "Many numbers.")]
    out = found("how much data do I need", records=records)
    assert (out["strong"], out["weak"]) == (["Big data"], [])
    assert found("how much data do I need", records=records[:-1])["strong"] == []
    owls = [written("topic", f"Owl {n}", "It hunts at night.") for n in range(40)]
    assert len(found("owls", records=owls)["strong"]) == 8


def test_a_list_gets_all_records_of_its_kind_and_no_others():
    records = [written("topic", f"Owl {n}", "It hunts at night.") for n in range(12)] + [written("source", "Owl book", "Owls.", url="https://x.example/")]
    assert tell("""
      const {explore} = visit(), {rows, small} = await explore.load(), of = kind => explore.find(rows, 'owls', small, kind);
      return ['topic', 'source', 'video', ''].map(kind => [of(kind).matches.length, of(kind).matches.every(match => match.record.kind === kind), of(kind).linked.length]);
    """, records) == [[12, True, 0], [1, True, 0], [0, True, 0], [8, False, 0]]


GUIDES = [
    written("source", "Trees", "Guide.", url="https://www.docs.example/1.9/modules/tree.html"), written("source", "Paper", "Study.", url="https://papers.example/abs/2101.00001v2"),
    written("source", "Owls", "Guide.", url="https://birds.example/12345/"), written("topic", "Oak", "A tree.", cites=["source-trees"]),
    written("whiteboard", "Rings", "A drawing.", url="https://www.docs.example/1.9/modules/tree.html"),
]


@pytest.mark.parametrize(("address", "strong", "weak"), [
    ("https://docs.example/1.9/modules/tree.html", ["Trees"], []),
    ("http://docs.example/stable/modules/tree.html#leaf", [], ["Trees"]),
    ("https://docs.example/modules/tree.html", [], ["Trees"]),
    ("https://docs.example/v2/modules/tree.html", [], ["Trees"]),
    ("https://docs.example/1.9/modules/bush.html", [], []),
    ("https://papers.example/abs/2101.00001", [], ["Paper"]),
    ("https://papers.example/abs/2101.00002", [], []),
    ("https://birds.example/12346/", [], []),
])
def test_the_same_page_in_another_version_is_named_and_a_number_is_no_version(address, strong, weak):
    out = tell(f"""
      const {{explore}} = visit(), {{rows}} = await explore.load(), {{matches}} = explore.find(rows, {json.dumps(address)}, [], 'source');
      return [true, false].map(strong => matches.filter(match => match.strong === strong).map(match => match.record.title));
    """, GUIDES)
    assert out == [strong, weak]


def test_the_address_of_a_source_finds_what_belongs_to_it():
    assert tell("""
      const {explore} = visit(), {rows} = await explore.load(), of = kind => explore.find(rows, 'https://docs.example/1.9/modules/tree.html', [], kind).matches.map(match => match.record.title);
      return ['topic', 'whiteboard', 'video'].map(of);
    """, GUIDES) == [["Oak"], ["Rings"], []]


def test_words_that_no_record_has_are_named_as_they_were_typed():
    assert found("Do Volcanoes harm the owl?")["missing"] == ["Volcanoes", "harm"]


def test_a_record_with_a_small_part_of_the_question_is_only_near():
    out = found("volcano ash and lava beside a turtle")
    assert (out["strong"], out["weak"], out["linked"]) == ([], ["Sea turtle"], [])
    assert found("volcano ash and lava beside a barn")["linked"] == []


def test_a_record_with_almost_nothing_of_the_question_is_not_near():
    """*curve* stands in the text of every record here and in the title of none, so it says next to nothing."""
    records = [written("topic", title, "Notes.", "A curve goes up.") for title in ("Lakes", "Hills", "Roads", "Clouds")]
    out = found("ROC curve or precision recall", records=records)
    assert (out["strong"], out["weak"], out["missing"]) == ([], [], ["ROC", "precision", "recall"])
    assert len(found("curve", records=records)["strong"]) == 4


def test_a_word_that_is_only_similar_does_not_decide_alone():
    """*gardener* has the stem of *garden*, and no record is about a gardener."""
    records = [written("topic", "Decorating", "Paint a room."), written("topic", "Fishing", "Rivers and lakes.")]
    assert found("decoration", records=records)["strong"] == []
    assert found("decorating", records=records)["strong"] == ["Decorating"]


def test_the_best_match_brings_what_it_is_linked_to_from_both_sides_the_sources_first():
    out = found("barn owl hunts by hearing")
    assert out["strong"][0] == "Barn owl"
    assert out["linked"] == ["Field guide", "Tawny owl", "Why do owls leave a nest", "An owl in flight"]


def test_a_record_that_was_found_is_not_shown_again_as_linked():
    out = found("owl")
    assert len(out["strong"]) == 4
    assert not set(out["strong"]) & set(out["linked"])


def test_the_records_file_has_the_texts_and_nothing_that_ends_a_script():
    site = app([written("topic", "Trap", "x", "</script><b>" + "y" * 9000)])
    site._ai_learn_catalog["subjects"].append(written("skill", "Hidden", "no list shows it"))
    text = E.search_records(site).text
    assert "</script" not in text and '"skill' not in text
    assert [len(body) for row in E.search_records(site).rows for _title, body in row["parts"]] == [E.MAX_PART]


def test_small_words_come_from_the_language_of_the_site():
    config = app([], language="de").config
    words = E.small_words(config, app([]).env)
    assert {"und", "nicht", "how", "which"} <= set(words)
    assert "how" in E.small_words(app([], language="xx_YY").config, app([]).env)


def test_a_search_shows_matches_and_linked_records_and_reads_the_records_once():
    out = tell("""
      const box = visit(); await box.ask('barn owl hearing'); const first = [box.says(), box.titles(), box.offers(), box.one('.learn-explore-title').getAttribute('href')];
      await box.ask('whale'); return [first, box.titles(), box.network.asked, box.network.address.replace(/v=.*/, 'v='), Object.keys(box.stored)];
    """)
    assert out == [["2 records found.", ["Barn owl", "An owl in flight", "Field guide", "Tawny owl", "Why do owls leave a nest"], ["Want an answer instead of a list?"],
                    "https://learn.example/en/latest/learn-ai/topics/topic-barn-owl/index.html"],
                   ["Blue whale"], 1, "https://learn.example/en/latest/_static/learn-records.js?v=", []]


def test_an_empty_field_is_refused_in_the_words_of_the_browser():
    assert tell("const box = visit(); await box.ask('   '); return [box.network.told, box.network.asked, box.field.value, box.titles()];") == [True, 0, "", []]


def test_nothing_found_starts_a_topic_with_the_question_and_offers_the_whole_site():
    out = tell("""
      const box = visit(); await box.ask('Why do volcanoes erupt?', 'research'); return [box.says(), box.offers(), box.way('Create a topic'), box.way('Search the site'), box.went, box.asked];
    """)
    assert out == ["AI Learn has nothing about this yet, so there is no answer to give.", ["Start this topic", "Search the whole site"],
                   "https://learn.example/en/latest/learn-ai/topics/new.html#idea=Why%20do%20volcanoes%20erupt%3F",
                   "https://learn.example/en/latest/search.html?q=Why%20do%20volcanoes%20erupt%3F", [], []]


def test_an_unknown_address_starts_a_source():
    out = tell("const box = visit(); await box.ask('https://new.example/a?b=1'); return [box.says(), box.offers(), box.way('Create a source')];")
    assert out == ["This address is not one of the sources yet.", ["Add this source"], "https://learn.example/en/latest/learn-ai/sources/new.html#address=https%3A%2F%2Fnew.example%2Fa%3Fb%3D1"]


def test_an_address_that_is_nearly_one_of_a_source_is_asked_about():
    out = tell("const box = visit(); await box.ask('https://docs.example/stable/modules/tree.html'); return [box.says(), box.titles(), box.offers()];", GUIDES)
    assert out == ["This address is new. 2 records are nearly the same:", ["Trees", "Rings"], ["Is yours another page?"]]


def test_every_box_of_a_page_answers_for_itself():
    out = tell("""
      const box = visit(), fields = box.all('input'); fields[1].value = 'whale'; fields[1].closest('form').requestSubmit(); await wait(15);
      return [fields.length, box.titles(), box.all('form').map(form => form.querySelectorAll('.learn-explore-title').length), box.network.asked];
    """, twice=True)
    assert out == [2, ["Blue whale"], [0, 1], 1]


def test_research_asks_on_the_page_of_the_best_record_and_only_once():
    out = tell("""
      const box = visit(); await box.ask('barn owl hearing', 'research'); const next = visit({stored: box.stored});
      return [box.went, box.asked, next.explore.handedOver('another'), visit({stored: {...box.stored, 'learn-ask:v1': 'barn owl hearing'}}).explore.handedOver('barn owl hearing'), Object.keys(box.stored)];
    """)
    assert out == [["https://learn.example/en/latest/learn-ai/topics/topic-barn-owl/index.html#ask=barn%20owl%20hearing"], [], False, True, []]


def test_research_on_the_page_of_the_best_record_does_not_leave_it():
    assert tell("const box = visit(); await box.ask('sea turtle eggs', 'research'); return [box.went, box.asked];") == [[], ["sea turtle eggs"]]


def test_the_answer_about_a_film_opens_on_the_topic_that_it_belongs_to():
    out = tell("const box = visit(); await box.ask('owl in flight', 'search'); await box.press('Research this question'); return [box.titles()[0], box.went];")
    assert out[0] == "An owl in flight"
    assert out[1][0].endswith("topic-barn-owl/index.html#ask=owl%20in%20flight")


@pytest.mark.parametrize(
    ("only", "offered"),
    [
        ("{AI_LEARN_ENDPOINT_CONFIG: {base: 'https://ai.example'}}", True),
        ("{AI_ASSISTANT_ENDPOINT_API: {resolveEndpoint: feature => feature === 'chat' ? 'https://ai.example/v1/chat/completions' : ''}}", True),
        ("{AI_ASSISTANT_CONFIG: {panelApiModels: [{id: 'a', endpoint: 'https://ai.example/v1/chat/completions'}]}}", True),
        ("{AI_LEARN_ENDPOINT_CONFIG: {}}", False),
        ("{AI_ASSISTANT_ENDPOINT_API: {resolveEndpoint: () => ''}, AI_ASSISTANT_CONFIG: {panelApiModels: []}}", False),
        ("{}", False),
    ],
)
def test_a_page_that_writes_nothing_still_offers_research(only, offered):
    """A list and the start page do not load the scripts that write. The page of the record does."""
    hidden, went, stored = tell(f"""
      const box = visit({{only: {only}, answers: false, at: 'learn-ai/topics/index.html'}}), hidden = box.one('[data-explore-mode]').hidden;
      await box.ask('barn owl', 'research'); return [hidden, box.went, box.stored];
    """)
    assert hidden is not offered and len(went) == offered
    assert not offered or ("topic-barn-owl" in went[0] and went[0].endswith("#ask=barn%20owl") and stored == {"learn-ask:v1": "barn owl"})


def test_without_a_service_there_is_only_the_search():
    out = tell("""
      const box = visit({service: false}), hidden = box.one('[data-explore-mode]').hidden; await box.ask('barn owl', 'research'); const shown = [box.titles().length > 0, box.offers(), box.went];
      box.network.service = 'https://ai.example'; box.heard.load(); return [hidden, ...shown, box.one('[data-explore-mode]').hidden];
    """)
    assert out == [True, True, [], [], False]


def test_blocked_storage_does_not_stop_research():
    out = tell("const box = visit({stored: null}); await box.ask('barn owl hearing', 'research'); return [box.went.length, box.explore.handedOver('barn owl hearing')];")
    assert out == [1, False]


def test_records_that_do_not_arrive_can_be_asked_for_again():
    out = tell("""
      const box = visit({answer: 'gone'}); await box.ask('barn owl'); const before = [box.says(), box.titles()]; box.network.answer = 'here'; await box.press('Try again'); return [before, box.titles()[0], box.network.asked];
    """)
    assert out == [["The records could not be loaded. Check your connection.", []], "Barn owl", 2]


KEPT = """
  const row = (question, about, minutes) => ({request: question, about, created_at: new Date(noon - minutes * 60000).toISOString()});
  const kept = [row('What does it eat?', 'topic-barn-owl', 5), row('What does it eat?', 'topic-barn-owl', 9), row('Gone?', 'topic-deleted', 10), row('What does it eat?', 'topic-blue-whale', 60 * 24 * 2),
    ...[1, 2, 3, 4, 5].map(n => row(`Question ${n}`, 'topic-sea-turtle', 60 * 24 * 3 + n))];
"""


def test_recent_shows_each_answered_question_once_and_leads_to_its_answer():
    out = tell(KEPT + """
      const box = visit({kept}); await box.open(); const few = box.recent(), first = box.one('[data-recent] a'), at = first.getAttribute('href'), words = first.textContent;
      await box.press('Show all 7'); return [few, at, words, box.recent().length, box.all('.learn-recent-day').length, box.network.wanted];
    """)
    assert out == [["What does it eat?", "What does it eat?", "Question 1", "Question 2", "Question 3", "Question 4"],
                   "https://learn.example/en/latest/learn-ai/topics/topic-barn-owl/index.html#ask=What%20does%20it%20eat%3F", "What does it eat?Barn owl5 minutes ago", 7, 3, ["farm", "answers"]]


def test_recent_goes_with_the_first_letter_and_comes_back_with_the_empty_field():
    out = tell(KEPT + """
      const box = visit({kept}), out = []; await box.open(); out.push(box.recent() !== null); await box.type('o'); out.push(box.recent()); await box.type(''); out.push(box.recent() !== null);
      const key = new box.page.Event('keydown', {bubbles: true}); key.key = 'Escape'; box.field.dispatchEvent(key); await wait(15); out.push(box.recent()); return out;
    """)
    assert out == [True, None, True, None]


def test_recent_stays_away_when_there_is_nothing_or_the_browser_keeps_nothing():
    assert tell("const one = visit({kept: []}), two = visit({kept: null}); await one.open(); await two.open(); return [one.recent(), two.recent(), one.network.asked];") == [None, None, 0]
