"""The answer to "Was This Helpful?" (``rating.js``), run in Node on the real templates.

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

from .._pages import _votes

jinja2 = pytest.importorskip("jinja2")
HERE = Path(__file__).resolve().parent
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

SUBJECT = {"id": "topic-step", "kind": "topic", "title": "Step size", "sections": []}
SPECS = [{"id": name, "title": name.title(), "generation": {"mode": "chat"}} for name in ("summary", "pitfalls")]
SIDES = {"left_button_rating": "left", "right_button_rating": "right"}


def page(ratings=(), sides=SIDES, can_send=True, generations=()):
    """The end of two sections, written by the real templates."""
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(HERE.parent / "_templates")), autoescape=False)  # noqa: S701 - as Sphinx does
    html = ['<div class="learn-page" data-learn-page>']
    for spec in SPECS:
        # `section-end.html` closes what `section-start.html` opens.
        html += [f'<section><div class="learn-section" data-section="{spec["id"]}">', env.get_template("learn/section-end.html").render(
            subject=SUBJECT, spec=spec, citations=[], review=None, filled=True, byline={}, studio={}, source_creation_href="#", can_send=can_send,
            generation_id=f"generation-{spec['id']}", feedback_section_id=spec["id"], ai_learn_buttons_ratings=sides, generations=list(generations),
            votes=_votes({"rating": rating} for rating in ratings)), "</section>"]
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
    face: async (value, id = 'summary') => { page.press(inside(id, `[data-rating-face="${value}"]`)); await tick(); },
    write: (text, name = 'comment', id = 'summary') => { const field = find(id, `[name=${name}]`); field.value = text; field.dispatchEvent(new page.Event('input', {bubbles: true})); },
    text: (id = 'summary') => find(id, '[name=comment]').value,
    says: (id = 'summary') => page.words(inside(id, '[data-rating-status]')), words: (part, id = 'summary') => page.words(inside(id, part)),
    chosen: (id = 'summary') => [-1, 1].find(rating => find(id, `[data-rate="${rating}"]`).getAttribute('aria-pressed') === 'true') ?? 0,
    form: (id = 'summary') => { const form = find(id, 'form'); return Boolean(form) && !form.hidden; },
    offers: (id = 'summary') => find(id, MORE).getAttribute('aria-label'),
    focused: (part, id = 'summary') => document.activeElement === find(id, part),
  };
}
const posts = () => sent.filter(row => row !== 'asks'), SEND = '[type=submit]', MORE = '[data-rating-more]', kept = () => Object.values(stored).map(row => JSON.parse(row));
"""


def run(story):
    code = ((HERE / "_page.js").read_text(encoding="utf-8") + f"const html = {json.dumps(page())};" + HARNESS + "(async () => { const out = await (async () => {" + story +
            "})(); process.stdout.write(JSON.stringify(out)); process.exit(0); })().catch(e => { console.error(e); process.exit(1); });")
    done = subprocess.run([NODE, "-", str(HERE.parent / "_static")],
                          input=code, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


SENT = "Sent. Thank you. It counts here after the maintainers have read it."
ANSWERED = "You have already answered this text. Thank you."
UNCERTAIN = "It is not certain that your answer arrived. Send it again: it counts once."


def test_one_press_sends_an_answer_and_it_is_final():
    out = run("""
      const t = await tab(), before = [t.chosen(), t.form(), sent.length]; await t.rate(-1); const says = [t.says(), t.chosen(), t.form(), t.focused('[data-rate="-1"]')], row = kept();
      await t.rate(1); const again = [t.says(), t.chosen()], other = await tab(), there = other.chosen(); await other.rate(1); await t.rate(1, 'pitfalls');
      return {before, posts: posts(), requests: sent.length, says, row, again, other: [there, other.says(), other.chosen()]};
    """)
    # Reading a page asks nobody, and a press asks nobody where it goes: it goes there.
    assert out["before"] == [0, False, 0]
    assert out["requests"] == 2
    first, second = out["posts"]
    ids = [first.pop("feedback_id"), second.pop("feedback_id")]
    assert all(re.fullmatch("feedback-[0-9a-f]{48}", item) for item in ids)
    assert ids[0] != ids[1]
    assert first == {"contract": "learn.publication-request.v1", "action": "feedback", "base_revision": "tree-0123456789abcdef", "subject_id": "topic-step",
                     "section_id": "summary", "generation_id": "generation-summary", "rating": -1, "feedback_mode": "quick"}
    assert second["section_id"] == "pitfalls"
    assert out["says"] == [SENT, -1, False, True]
    # What stays says that there was an answer. It keeps no ID.
    assert [sorted(row) for row in out["row"]] == [["rating", "sent"]]
    assert out["again"] == [ANSWERED, -1]
    assert out["other"] == [-1, ANSWERED, -1]


def test_the_arrow_sends_a_face_a_text_and_a_name_together():
    out = run("""
      const t = await tab(); await t.press(MORE); const opened = [t.form(), t.focused('[data-rating-face="0"]'), t.words('[data-rating-place]'), t.find('summary', MORE).getAttribute('aria-expanded')]; await t.press(SEND); const none = [t.says(), posts().length];
      await t.face(4); const cleared = t.says(); t.write('  The picture\\u0000. '); t.write(' Ada  L. ', 'credit'); await t.press(SEND); const end = [t.says(), t.form(), t.chosen(), t.offers(), t.focused(MORE)]; await t.press(MORE); const more = [t.says(), t.form()]; await t.press(MORE, 'pitfalls');
      return {opened, none, cleared, end, more, posts: posts(), asked: sent.length - posts().length, second: [t.form('pitfalls'), t.words('[data-rating-place]', 'pitfalls')]};
    """)
    assert out["opened"] == [True, True, "in lab/site", "true"]
    assert out["none"] == ["Choose a face first.", 0]
    assert out["cleared"] == ""
    (row,) = out["posts"]
    assert {name: row[name] for name in ("rating", "feedback_mode", "comment", "contributor")} == {
        "rating": 4, "feedback_mode": "detailed", "comment": "The picture.", "contributor": {"display_name": "Ada L."}}
    # Where the site publishes is asked once for a page.
    assert out["second"] == [True, "in lab/site"]
    assert out["asked"] == 1
    # The answer had its text, so nothing more is asked.
    assert out["end"] == [SENT, False, 1, "Details", True]
    assert out["more"] == [ANSWERED, False]


@pytest.mark.parametrize(("rating", "offers", "asks"), [(-1, "Say what was wrong…", "What was wrong or missing?"), (1, "Say what helped…", "What helped you?")])
def test_after_a_press_a_reader_can_say_why_and_it_is_no_second_vote(rating, offers, asks):
    out = run(f"const rating = {rating};" + """
      const t = await tab(); await t.rate(rating); const offer = t.offers(), later = await tab(), again = later.offers(); await later.press(MORE);
      const opened = [later.words('[data-rating-ask]'), later.find('summary', '.learn-rating-faces').hidden, later.focused('[name=comment]')]; await later.press(SEND); const empty = later.says();
      later.write('Because.'); await later.press(SEND); const end = [later.says(), later.form(), later.chosen(), later.offers()]; await later.press(MORE);
      return {offer, again, opened, empty, end, last: [later.says(), later.form()], posts: posts(), row: kept()};
    """)
    assert out["offer"] == out["again"] == offers
    assert out["opened"] == [asks, True, True]
    assert out["empty"] == "Write something first."
    first, second = out["posts"]
    assert (first["rating"], first["feedback_mode"]) == (rating, "quick")
    # A zero is no vote: the numbers on the page count the press alone.
    assert (second["rating"], second["feedback_mode"], second["comment"]) == (0, "detailed", "Because.")
    assert first["feedback_id"] != second["feedback_id"]
    votes = _votes([first, second])
    assert (votes["helpful" if rating > 0 else "not_helpful"], votes["total"]) == ("1", "1 rating")
    assert out["end"] == ["Sent. Thank you. The maintainers read it before it becomes public.", False, rating, "Details"]
    assert out["last"] == [ANSWERED, False]
    assert out["row"][0]["told"] is True
    assert "id" not in out["row"][0]


def test_an_answer_counts_once_when_a_reply_was_lost():
    out = run("""
      service = async () => { throw new TypeError('no connection'); };
      const t = await tab(); await t.rate(1); const says = [t.says(), t.chosen()], later = await tab(), there = [later.says(), later.chosen()]; await later.rate(-1); const other = [later.says(), later.chosen()];
      service = async () => reply(QUEUED); await later.rate(1); return {says, there, other, ids: posts().map(row => row.feedback_id), ratings: posts().map(row => row.rating), end: [later.says(), later.chosen()], row: kept()};
    """)
    assert out["says"] == out["there"] == [UNCERTAIN, 1]
    assert out["other"] == [UNCERTAIN, -1]
    # A changed answer and a new page: still the same file in the repository.
    assert out["ratings"] == [1, -1, 1]
    assert len(set(out["ids"])) == 1
    assert out["end"] == [SENT, 1]
    assert sorted(out["row"][0]) == ["rating", "sent"]


def test_a_refusal_is_told_and_the_text_stays():
    out = run("""
      service = async () => reply({detail: 'comment looks like it holds a GitHub token. Nothing was published.'}, 422);
      const t = await tab(); await t.press(MORE); await t.face(-3); t.write('My key'); await t.press(SEND); const secret = [t.says(), t.form(), t.text(), t.chosen()];
      service = async () => reply({detail: 'Too many answers. Try again later.'}, 429); await t.rate(1, 'pitfalls'); const later = await tab();
      return {secret, quick: [t.says('pitfalls'), t.chosen('pitfalls')], row: kept(), after: [later.chosen(), later.says()]};
    """)
    assert out["secret"] == ["Not sent. comment looks like it holds a GitHub token. Nothing was published.", True, "My key", 0]
    # Nothing was stored there, so the thumb is not pressed and the next attempt is a new one.
    assert out["quick"] == ["Not sent. Too many answers. Try again later.", 0]
    assert out["row"] == [{"reason": "My key"}]
    assert out["after"] == [0, ""]


def test_a_refused_second_attempt_keeps_the_id_of_the_first():
    out = run("""
      service = async () => { throw new TypeError('no connection'); }; const t = await tab(); await t.rate(1);
      service = async () => reply({detail: 'Too many answers.'}, 429); await t.rate(1); const row = kept()[0]; service = async () => reply(QUEUED); await t.rate(1);
      return {same: new Set(posts().map(post => post.feedback_id)).size, kept: Boolean(row.id), end: t.says()};
    """)
    assert out == {"same": 1, "kept": True, "end": SENT}


def test_a_press_on_a_thumb_does_not_throw_a_typed_text_away():
    out = run("""
      const t = await tab(); await t.press(MORE); t.write('Half a thought'); await t.press(MORE); const closed = t.form(); await t.rate(1); const chosen = t.find('summary', '[data-rating-face="1"]').getAttribute('aria-pressed');
      const says = [t.says(), t.form(), posts().length]; await t.press(SEND); return {closed, chosen, says, post: posts().map(row => [row.rating, row.comment])};
    """)
    assert out["closed"] is False
    assert out["says"] == ["You have typed a text. Press “Send feedback” to send it with this rating.", True, 0]
    assert out["chosen"] == "true"
    assert out["post"] == [[1, "Half a thought"]]


@pytest.mark.parametrize(("doc", "endpoint", "says", "is_open"), [
    ("{...OPEN, enabled: false}", "'https://ai.example/v1/learn'", "This site cannot receive answers at the moment. Nothing was sent.", False),
    ("OPEN", "''", "This site cannot receive answers at the moment. Nothing was sent.", False),
    # The service does not know, or it is just starting: the reader may try.
    ("{}", "'https://ai.example/v1/learn'", "", True),
    ("null", "'https://ai.example/v1/learn'", "", True),
    ("{...OPEN, mode: 'stub'}", "'https://ai.example/v1/learn'", "This site is in test mode: nothing is sent.", True),
])
def test_the_form_opens_only_where_somebody_can_receive_the_answer(doc, endpoint, says, is_open):
    out = run(f"place = {doc}; service = async () => {{ throw new TypeError('nobody'); }}; const t = await tab({endpoint}); await t.press(MORE); const form = [t.says(), t.form()];"
              " await t.rate(1, 'pitfalls'); return {form, quick: [t.says('pitfalls'), t.chosen('pitfalls')]};")
    assert out["form"] == [says, is_open]
    # A press says the same when nobody is there, and it is not taken for an answer.
    assert out["quick"] == ([UNCERTAIN, 1] if is_open else [says, 0])


def test_a_site_in_test_mode_sends_nothing_and_keeps_no_answer():
    out = run("service = async () => reply({...QUEUED, mode: 'stub'}); const t = await tab(); await t.rate(1); return {says: t.says(), chosen: t.chosen(), stored: Object.keys(stored).length};")
    assert out == {"says": "This site is in test mode: nothing was sent.", "chosen": 0, "stored": 0}


def test_what_an_earlier_version_of_the_page_kept_is_understood():
    out = run("""
      const key = 'learn-ai-rating:v1:site:topic-step:summary:generation-summary', seen = [];
      for (const row of [{rating: 1, reason: 'Clear.', stored: true}, {rating: 0, reason: 'Clear.'}, {rating: -1, sent: '2026-12-22T10:00:00Z', stored: true}]) { stored[key] = JSON.stringify(row); const t = await tab(); await t.press(MORE); seen.push([t.chosen(), t.text()]); }
      return {seen, posts: posts().length};
    """)
    # An answer that was only kept was never sent, and its text is still there.
    assert out == {"seen": [[0, "Clear."], [0, "Clear."], [-1, ""]], "posts": 0}


def test_without_storage_or_with_a_damaged_one_it_works_on_the_page():
    out = run("""
      storage = false; const t = await tab(); await t.rate(1); const here = [t.says(), t.chosen()]; await t.rate(-1); const final = t.says();
      storage = true; const damaged = ['{', '[]', '{"rating":7,"sent":"x"}', '{"rating":1,"id":"me"}', '{"rating":"1","sent":"x"}'], seen = [];
      for (const value of damaged) { stored['learn-ai-rating:v1:site:topic-step:summary:generation-summary'] = value; const next = await tab(); seen.push([next.chosen(), next.says()]); }
      return {here, final, posts: posts().length, seen};
    """)
    assert out == {"here": [SENT, 1], "final": ANSWERED, "posts": 1, "seen": [[0, ""]] * 5}


def test_two_quick_presses_are_one_request():
    out = run("""
      let done; service = () => new Promise(resolve => { done = () => resolve(reply(QUEUED)); }); const t = await tab(); await t.rate(1); await t.rate(1); await t.rate(-1); await t.press(MORE);
      const during = [t.says(), t.chosen(), t.form(), t.find('summary', '[data-rate="1"]').getAttribute('aria-disabled'), posts().length]; done(); await tick(); return {during, end: [t.says(), t.chosen(), posts().length]};
    """)
    assert out == {"during": ["Sending …", 1, False, "true", 1], "end": [SENT, 1, 1]}


@pytest.mark.parametrize(("sides", "order"), [
    (SIDES, ["3", "Not helpful", "Helpful", "1.2K", "Details", "1.2K ratings"]),
    ({"left_button_rating": "right", "right_button_rating": "left"}, ["Not helpful", "3", "1.2K", "Helpful", "Details", "1.2K ratings"]),
])
def test_the_numbers_stand_where_the_site_wants_them(sides, order):
    html = page(ratings=[-2] * 3 + [5] * 1200 + [0], sides=sides)
    row = html[html.index('class="learn-rating-choice"'):html.index("data-rating-status")]
    assert [text for text in re.findall(r">([^<>]+)<", row) if text.strip()] == order
    assert re.findall(r'aria-label="([^"]+)"', row) == ["Was this helpful?", "Not helpful: 3 readers", "Helpful: 1.2K readers", "Details"]
    assert 'data-tone="positive"' in html


def test_the_words_agree_with_the_number():
    assert "0 ratings" in page()
    assert 'data-tone="neutral"' in page()
    one = page(ratings=[-1])
    assert '"Not helpful: 1 reader"' in one
    assert "1 rating<" in one
    assert 'data-tone="negative"' in one


def test_a_site_without_a_service_has_nothing_to_press():
    assert "learn-rating" not in page(can_send=False)
    versions = [{"by_ai": False, "names": [], "date": "2026-12-01", "votes": _votes(()), "published": first, "blocks": [("text", 0, ["Words."])]} for first in (True, False)]
    html = page(can_send=False, generations=versions)
    # What was there before can be read on every site.
    assert html.count("Accepted generations · 2") == 2
    assert "data-rat" not in html
