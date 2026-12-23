"""The answer to "Was this text helpful?" (``rating.js``), run in Node on the real templates.

``_page.js`` is the page, all tabs share one ``localStorage``, and the AI service is a
function of the test. How it looks and feels is tested in a real browser
(``tools/maint_tools/docs_stack_ui_data/cases/learn.json``).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

jinja2 = pytest.importorskip("jinja2")
HERE = Path(__file__).resolve().parent
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

SUBJECT = {"id": "topic-step", "kind": "topic", "title": "Step size", "sections": []}
SPECS = [{"id": name, "title": name.title(), "generation": {"mode": "chat"}} for name in ("summary", "pitfalls")]
SIDES = {"left_button_rating": "left", "right_button_rating": "right"}


def page(votes=("", ""), sides=SIDES, can_send=True):
    """The end of two sections, written by the real templates."""
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(HERE.parent / "_templates")), autoescape=False)  # noqa: S701 - as Sphinx does
    html = ['<div class="learn-page" data-learn-page>']
    for spec in SPECS:
        # `section-end.html` closes what `section-start.html` opens: the section and its text.
        html += [f'<section><div class="learn-section" data-section="{spec["id"]}"><div>', env.get_template("learn/section-end.html").render(
            subject=SUBJECT, spec=spec, content={}, citations=[], review=None, filled=True, state="ready", can_send=can_send,
            generation_id=f"generation-{spec['id']}", feedback_section_id=spec["id"], ai_learn_buttons_ratings=sides,
            votes={"not_helpful": votes[0], "helpful": votes[1]}), "</section>"]
    payload = json.dumps({"site_id": "site", "revision": "tree-0123456789abcdef", "subject": SUBJECT, "sections": SPECS})
    return "".join([*html, env.get_template("learn/page-data.html").render(payload=payload, has_desk=False, can_send=can_send), "</div>"])


HARNESS = r"""
const fs = require('node:fs'), vm = require('node:vm'), dir = process.argv[2], stored = {}, sent = [];
const scripts = ['generation-ui', 'studio-status', 'rating'].map(name => fs.readFileSync(`${dir}/${name}.js`, 'utf8'));
const tick = () => new Promise(done => setTimeout(done, 15));
const reply = (body, status = 200) => new Response(JSON.stringify(body), {status, headers: {'Content-Type': 'application/json'}});
const OPEN = {contract: 'learn.publication-capability.v2', enabled: true, ready: true, mode: 'github', repository: 'lab/site', draft_pull_requests: true};
const QUEUED = {contract: 'learn.publication-receipt.v1', action: 'feedback', mode: 'github', state: 'queued', message: 'Queued.'};
// What the service says. A test changes it.
let place = OPEN, service = async () => reply(QUEUED), storage = true;
async function tab(endpoint = 'https://ai.example/v1/learn') {
  const page = new Page(html), {document} = page;
  const may = work => { if (!storage) throw new Error('blocked'); return work(); };
  const localStorage = {getItem: k => may(() => stored[k] ?? null), setItem: (k, v) => may(() => { stored[k] = v; }), removeItem: k => may(() => { delete stored[k]; })};
  const window = {AI_ASSISTANT_ENDPOINT_API: {resolveEndpoint: () => endpoint}, addEventListener() {}, removeEventListener() {}, setTimeout, clearTimeout, location: {href: 'https://site.example/topic.html'}};
  const ctx = {window, document, localStorage, console, crypto: globalThis.crypto, URL, Response, AbortController, TextDecoder, CustomEvent: page.CustomEvent,
    fetch: async (url, init) => { const body = init.body && JSON.parse(init.body); sent.push(body || 'asks'); return body ? service(body) : place ? reply(place) : reply({detail: 'Starting.'}, 503); }};
  ctx.globalThis = ctx; vm.createContext(ctx); for (const code of scripts) vm.runInContext(code, ctx);
  await tick();
  const inside = (id, part) => `[data-section="${id}"] ${part}`, find = (id, part) => document.querySelector(inside(id, part));
  return {
    find, document,
    rate: async (rating, id = 'summary') => { page.press(inside(id, `[data-rate="${rating}"]`)); await tick(); },
    press: async (part, id = 'summary') => { page.press(inside(id, part)); await tick(); },
    write: (text, id = 'summary') => { const field = find(id, '[name=reason]'); field.value = text; field.dispatchEvent(new page.Event('input', {bubbles: true})); },
    says: (id = 'summary') => page.words(inside(id, '[data-rating-status]')), words: (part, id = 'summary') => page.words(inside(id, part)),
    chosen: (id = 'summary') => [-1, 1].find(rating => find(id, `[data-rate="${rating}"]`).getAttribute('aria-pressed') === 'true') ?? 0,
    form: (id = 'summary') => { const form = find(id, 'form'); return Boolean(form) && !form.hidden; },
  };
}
const posts = () => sent.filter(row => row !== 'asks'), SEND = '[type=submit]', LATER = '[data-rating-later]';
"""


def run(story):
    code = ((HERE / "_page.js").read_text(encoding="utf-8") + f"const html = {json.dumps(page())};" + HARNESS + "(async () => { const out = await (async () => {" + story +
            "})(); process.stdout.write(JSON.stringify(out)); process.exit(0); })().catch(e => { console.error(e); process.exit(1); });")
    done = subprocess.run([NODE, "-", str(HERE.parent / "_static")],
                          input=code, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_a_press_keeps_the_answer_in_the_browser_and_sends_nothing():
    out = run("""
      const t = await tab(), before = [t.chosen(), t.form(), sent.length]; await t.rate(-1); const first = [t.chosen(), t.form(), t.words('[data-rating-question]'), t.words('[data-rating-place]')];
      await t.rate(1); const other = [t.chosen(), t.words('[data-rating-question]')]; await t.rate(1, 'pitfalls'); const asked = sent.length;
      await t.press(LATER); const later = [t.form(), t.chosen(), t.says(), t.document.activeElement === t.find('summary', '[data-rate="1"]')];
      const again = await tab(); return {before, first, other, asked, later, again: [again.chosen(), again.form(), again.chosen('pitfalls')], posts: posts().length, requests: sent.length};
    """)
    # Reading a page asks nothing, and the place is asked once for a page.
    assert out["before"] == [0, False, 0]
    assert out["first"][:3] == [-1, True, "What was missing or wrong?"]
    assert out["first"][3].startswith("What you send becomes public in lab/site after a review, without your name.")
    assert out["other"] == [1, "What helped you?"]
    assert out["asked"] == out["requests"] == 1
    assert out["later"] == [False, 1, "Your answer stays in this browser. Nothing was sent.", True]
    assert out["again"] == [1, False, 1]
    assert out["posts"] == 0


def test_the_second_press_sends_and_the_answer_is_final():
    out = run("""
      const t = await tab(); await t.rate(-1); t.write('  The unit is missing.\\u0000 '); await t.press(SEND); const says = [t.says(), t.form(), t.chosen(), t.document.activeElement === t.find('summary', '[data-rate="-1"]')], kept = Object.values(stored);
      await t.rate(1); const again = [t.says(), t.chosen(), t.form()], other = await tab(); await other.rate(1); await t.rate(1, 'pitfalls'); await t.press(SEND, 'pitfalls');
      return {posts: posts(), says, kept, again, other: [other.says(), other.chosen()]};
    """)
    first, second = out["posts"]
    ids = [first.pop("feedback_id"), second.pop("feedback_id")]
    assert all(re.fullmatch("feedback-[0-9a-f]{48}", item) for item in ids)
    assert ids[0] != ids[1]
    assert first == {"contract": "learn.publication-request.v1", "action": "feedback", "base_revision": "tree-0123456789abcdef", "subject_id": "topic-step",
                     "section_id": "summary", "generation_id": "generation-summary", "rating": -1, "feedback_mode": "quick", "comment": "The unit is missing."}
    assert second["section_id"] == "pitfalls"
    assert "comment" not in second
    assert out["says"] == ["Sent. The maintainers read it before it becomes public. Thank you.", False, -1, True]
    # What stays says that there was an answer, and neither its text nor its ID.
    assert [sorted(json.loads(row)) for row in out["kept"]] == [["rating", "sent", "stored"]]
    assert out["again"] == ["You have already answered this text. Thank you.", -1, False]
    assert out["other"] == ["You have already answered this text. Thank you.", -1]


def test_an_answer_counts_once_when_a_reply_was_lost():
    out = run("""
      service = async () => { throw new TypeError('no connection'); };
      const t = await tab(); await t.rate(1); t.write('The picture.'); await t.press(SEND); const says = [t.says(), t.form(), t.find('summary', '[name=reason]').value];
      const later = await tab(); await later.rate(-1); await later.press(SEND); await later.rate(-1); const back = [later.says(), later.chosen()];
      service = async () => reply(QUEUED); await later.rate(1); const text = later.find('summary', '[name=reason]').value; await later.press(SEND);
      return {says, back, text, ids: posts().map(row => row.feedback_id), ratings: posts().map(row => row.rating), end: later.says(), kept: stored};
    """)
    assert out["says"] == ["It is not certain that your answer arrived. Send it again: it counts once.", True, "The picture."]
    # A changed answer, one that was taken back and a new page: still the same file in the repository.
    assert out["ratings"] == [1, -1, 1]
    assert len(set(out["ids"])) == 1
    assert out["back"] == ["Your answer is removed.", 0]
    assert out["text"] == "The picture."
    assert out["end"].startswith("Sent.")
    assert "feedback-" not in json.dumps(out["kept"])


def test_a_refusal_says_why_and_keeps_the_text():
    out = run("""
      service = async () => reply({detail: 'comment looks like it holds a GitHub token. Nothing was published.'}, 422);
      const t = await tab(); await t.rate(-1); t.write('My key'); await t.press(SEND); const secret = [t.says(), t.form(), t.find('summary', '[name=reason]').value];
      service = async () => { place = {...OPEN, ready: false, reason: 'destination-refused'}; return reply({detail: 'GitHub answered 403.'}, 502); }; await t.press(SEND);
      return {secret, broken: [t.says(), t.form(), t.chosen()], kept: JSON.parse(Object.values(stored)[0]).reason};
    """)
    assert out["secret"] == ["Not sent. comment looks like it holds a GitHub token. Nothing was published.", True, "My key"]
    assert out["broken"] == ["Thank you. This site cannot receive answers at the moment, so yours stays in this browser.", False, -1]
    assert out["kept"] == "My key"


@pytest.mark.parametrize(("doc", "endpoint", "says", "is_open"), [
    ("{...OPEN, enabled: false}", "'https://ai.example/v1/learn'", "Thank you. This site cannot receive answers at the moment, so yours stays in this browser.", False),
    ("OPEN", "''", "Thank you. This site cannot receive answers at the moment, so yours stays in this browser.", False),
    # The service does not know, or it is just starting: the reader may try.
    ("{}", "'https://ai.example/v1/learn'", "", True),
    ("null", "'https://ai.example/v1/learn'", "", True),
    ("{...OPEN, mode: 'stub'}", "'https://ai.example/v1/learn'", "", True),
])
def test_the_form_opens_only_where_somebody_can_receive_the_answer(doc, endpoint, says, is_open):
    out = run(f"place = {doc}; service = async () => reply({{...QUEUED, mode: 'stub'}}); const t = await tab({endpoint}); await t.rate(1); const first = [t.says(), t.form(), t.chosen()];"
              " if (t.form()) await t.press(SEND); return {first, place: t.words('[data-rating-place]'), then: t.says(), sent: 'sent' in JSON.parse(Object.values(stored)[0])};")
    assert out["first"] == [says, is_open, 1]
    assert out["sent"] is False
    if "stub" in doc:
        assert [out["place"], out["then"]] == ["This site is in test mode: nothing is sent.", "This site is in test mode: nothing was sent."]


def test_an_answer_can_be_taken_back():
    out = run("""
      const t = await tab(); await t.rate(1); await t.rate(1); const empty = [t.chosen(), t.form(), t.says(), Object.keys(stored).length];
      await t.rate(-1); t.write('Half a thought'); await t.rate(-1); const back = [t.chosen(), t.form()]; await t.rate(1); return {empty, back, text: t.find('summary', '[name=reason]').value};
    """)
    assert out == {"empty": [0, False, "Your answer is removed.", 0], "back": [0, False], "text": "Half a thought"}


def test_without_storage_or_with_a_damaged_one_it_works_on_the_page():
    out = run("""
      storage = false; const t = await tab(); await t.rate(1); t.write('Good.'); await t.press(SEND); const sentHere = [t.says().slice(0, 5), t.chosen(), posts()[0].comment]; await t.rate(-1); const final = t.says();
      storage = true; const damaged = ['{', '[]', '{"rating":7}', '{"rating":1,"id":"me"}', '{"rating":"1"}'], seen = [];
      for (const value of damaged) { stored['learn-ai-rating:v1:site:topic-step:summary:generation-summary'] = value; seen.push((await tab()).chosen()); }
      return {sentHere, final, seen};
    """)
    assert out == {"sentHere": ["Sent.", 1, "Good."], "final": "You have already answered this text. Thank you.", "seen": [0, 0, 0, 0, 0]}


def test_one_press_on_send_is_one_request():
    out = run("""
      let done; service = () => new Promise(resolve => { done = () => resolve(reply(QUEUED)); }); const t = await tab(); await t.rate(1); await t.press(SEND); await t.press(SEND); await t.rate(-1);
      const while_ = [t.says(), t.chosen(), t.find('summary', SEND).getAttribute('aria-disabled'), posts().length]; done(); await tick(); return {while_, end: [t.chosen(), t.form(), posts().length]};
    """)
    assert out == {"while_": ["Sending …", 1, "true", 1], "end": [1, False, 1]}


@pytest.mark.parametrize(("sides", "order"), [
    (SIDES, ["3", "Not helpful", "Helpful", "1.2K"]),
    ({"left_button_rating": "right", "right_button_rating": "left"}, ["Not helpful", "3", "1.2K", "Helpful"]),
])
def test_the_numbers_stand_where_the_site_wants_them(sides, order):
    html = page(votes=("3", "1.2K"), sides=sides)
    row = html[html.index('class="learn-rating-choice"'):html.index("data-rating-status")]
    assert [text for text in re.findall(r">([^<>]+)<", row) if text.strip() and text != " readers"] == order


def test_no_votes_show_no_number_and_a_site_without_a_service_asks_nothing():
    assert "learn-rating-votes" not in page()
    assert "data-rat" not in page(can_send=False)
