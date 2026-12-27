"""Why a request got no answer (``generation-ui.js``), run in Node with a network that fails.

A browser has one bare error for no connection, for a service that is off and for
one that does not allow this site. The studios say which it was, in the words of
the AI Assistant. How it looks is tested in a real browser
(``learn.offline-says-so`` and its neighbours in
``tools/maint_tools/docs_stack_ui_data/cases/learn.json``).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
PACKAGE = Path(__file__).resolve().parents[1]
STATIC = PACKAGE / "_static"
ASSISTANT = PACKAGE.parent / "_sphinx_ai_assistant" / "_static" / "ai-assistant.js"
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node.js")

# ``S.cors`` and ``S.there``: whether a look at the service may be read, and whether it
# arrives at all. ``silent``: it never ends by itself. A request with a body is what the
# reader sent; ``S.sent`` says how it fails.
HARNESS = r"""
const fs = require('node:fs'), vm = require('node:vm');
const S = JSON.parse(process.argv[2]), asked = [], events = [], timers = [];
const doc = {querySelectorAll: () => [], querySelector: () => null, addEventListener() {}, removeEventListener() {}, createElement: () => ({})};
const window = {addEventListener() {}, removeEventListener() {}, dispatchEvent(e) { events.push(e.type); return true; },
  setTimeout: (f, ms) => { if (ms === 4000) timers.push(f); return setTimeout(f, ms); }, clearTimeout,
  location: {origin: 'https://site.example', host: 'site.example', protocol: 'https:', href: 'https://site.example/new.html', ...S.page}};
const bare = new TypeError(S.words || 'Failed to fetch'), reader = new AbortController();
const reply = body => new Response(JSON.stringify(body), {status: 200, headers: {'Content-Type': 'application/json'}});
const look = (how, init) => init.signal?.aborted ? Promise.reject(new DOMException('x', 'AbortError')) : how === 'silent' ? new Promise((_, no) => init.signal.addEventListener('abort', () => no(new DOMException('x', 'AbortError'))))
  : how ? Promise.resolve(reply({})) : Promise.reject(bare);
const fetch = (url, init = {}) => {
  asked.push([init.method || 'GET', init.mode || '', url]);
  if (init.mode) { if (S.stops) reader.abort(); return look(init.mode === 'cors' ? S.cors : S.there, init); }
  if (!init.body) return look(S.sent === 'fine' || S.catalog, init);
  if (S.sent === 'breaks') return Promise.resolve(new Response(new ReadableStream({start: c => c.error(bare)}), {status: 200}));
  if (S.sent === 'aborted') return Promise.reject(new DOMException('stopped', 'AbortError'));
  return Promise.reject(bare);
};
const ctx = vm.createContext({window, document: doc, console, URL, Map, Set, AbortController, DOMException, TextDecoder, Response, Headers, Blob, fetch,
  CustomEvent: class { constructor(type) { this.type = type; } }, navigator: {onLine: S.onLine !== false}});
vm.runInContext(fs.readFileSync(process.argv[1] + '/generation-ui.js', 'utf8'), ctx);
const ui = window.AI_LEARN_GENERATION_UI, says = e => ({name: e.name, code: e.code || '', text: e.message, cause: e.cause === bare});
(async () => {
  const out = {};
  if (S.known) { S.catalog = true; await ui.discoverCapabilities('https://ai.example/v1/chat/completions'); S.catalog = false; asked.length = 0; }
  const done = ui.fetchJson(S.url || 'https://ai.example/v1/chat/completions', {method: 'POST', body: '{}', signal: reader.signal}, {label: 'AI text generation'});
  if (S.silent) setTimeout(() => timers.splice(0).forEach(f => f()), 20);
  const began = Date.now(); await done.catch(e => { out.error = says(e); }); out.took = Date.now() - began;
  if (S.known) { out.later = await ui.discoverCapabilities('https://ai.example/v1/chat/completions').then(() => 'known', e => says(e).text); }
  process.stdout.write(JSON.stringify({...out, asked, events}));
  process.exit(0);
})().catch(e => { console.error(e); process.exit(1); });
"""

HOST = "https://ai.example/"
OFFLINE = "You are offline. The connection broke before an answer came."
LOST = "The connection broke before an answer came. Your request may have arrived."
OFF = "The AI service does not answer. It may still be starting."
REFUSED = "The AI service does not answer this site. It may still be starting, or its owner has to add site.example."
DISK = "This page is opened from disk. The AI service answers web sites only."


def node(code, *args):
    done = subprocess.run([NODE, "-e", code, *args], capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def send(**scenario):
    """Send one request that gets no answer."""
    return node(HARNESS, str(STATIC), json.dumps({"cors": False, "there": False, **scenario}))


SITUATIONS = [
    ({"cors": True}, "AI_NETWORK_ERROR", LOST),
    ({"onLine": False}, "AI_OFFLINE", OFFLINE),
    ({}, "AI_SERVICE_OFF", OFF),
    ({"there": True}, "AI_SITE_REFUSED", REFUSED),
    ({"there": True, "page": {"protocol": "file:", "host": "", "href": "file:///home/me/new.html"}}, "AI_PAGE_ON_DISK", DISK),
    # What the browser believes about the connection can be wrong, and a service on this computer needs none.
    ({"onLine": False, "cors": True}, "AI_NETWORK_ERROR", LOST),
    ({"onLine": False, "url": "http://127.0.0.1:8000/v1/chat/completions"}, "AI_SERVICE_OFF", OFF),
    ({"sent": "breaks", "cors": True}, "AI_NETWORK_ERROR", LOST),
]


@pytest.mark.parametrize(("scenario", "code", "text"), SITUATIONS,
                         ids=["broke", "offline", "off", "refused", "from-disk", "not-offline", "own-service-is-off", "broke-in-the-answer"])
def test_the_reader_hears_why_no_answer_came(scenario, code, text):
    out = send(**scenario)
    # The studios ask again only after a TypeError, so it stays one.
    assert out["error"] == {"name": "TypeError", "code": code, "text": text, "cause": True}
    assert out["events"] == ["ai-learn-no-answer"]


@pytest.mark.parametrize("words", ["Failed to fetch", "Load failed", "NetworkError when attempting to fetch resource."])
def test_no_browser_is_quoted(words):
    assert send(words=words)["error"]["text"] == OFF


@pytest.mark.parametrize(("url", "looked"), [
    ("https://ai.example/v1/learn", HOST), ("https://ai.example/v1/audio/job-1/cancel", HOST),
    ("https://ai.example/behind/a/path/v1/chat/completions", "https://ai.example/behind/a/path/"),
    ("https://own.example/speech", "https://own.example/speech"),
])
def test_what_was_sent_is_not_sent_again_to_find_out(url, looked):
    out = send(url=url, there=True)
    assert out["asked"] == [["POST", "", url], ["GET", "cors", looked], ["GET", "no-cors", looked]]


def test_a_service_that_is_silent_is_not_waited_for():
    assert send(cors="silent", silent=True)["error"]["text"] == OFF


def test_who_stops_while_the_reason_is_looked_for_has_stopped():
    # The press comes while the service is asked. Neither look goes on after it.
    out = send(stops=True, cors="silent", there="silent")
    assert (out["error"]["name"], out["events"]) == ("AbortError", [])
    assert out["took"] < 2000  # one look alone may take 4 seconds


def test_a_stopped_request_is_not_a_failure():
    out = send(sent="aborted")
    assert (out["error"]["name"], len(out["asked"]), out["events"]) == ("AbortError", 1, [])


def test_what_was_known_of_a_silent_service_is_forgotten():
    """Else the head of a studio says *Ready* for half a minute more."""
    out = send(known=True)
    assert out["later"] == "Failed to fetch"
    # Nobody reads the error of this question, so no reason is looked for, and nobody is told: that would ask again.
    assert out["asked"][-1] == ["GET", "", HOST]
    assert out["events"] == ["ai-learn-no-answer"]


def test_a_button_gets_the_keyboard_back_only_when_nobody_has_it():
    code = r"""
    const fs = require('node:fs'), vm = require('node:vm'), body = {}, field = {}, got = [];
    const window = {addEventListener() {}, removeEventListener() {}, setTimeout, clearTimeout, location: {}};
    const document = {body, activeElement: body, querySelectorAll: () => [], querySelector: () => null, addEventListener() {}, removeEventListener() {}};
    vm.runInContext(fs.readFileSync(process.argv[1] + '/generation-ui.js', 'utf8'), vm.createContext({window, document, console, URL, Map}));
    const {keepKeyboard} = window.AI_LEARN_GENERATION_UI, button = {focus: how => got.push(how)};
    keepKeyboard(button); keepKeyboard(null); const lost = got.length; document.activeElement = field; keepKeyboard(button); const elsewhere = got.length;
    // *Cancel* had it, and is hidden now.
    document.activeElement = {closest: s => s === '[hidden]' ? {} : null}; keepKeyboard(button); document.activeElement = {closest: () => null}; keepKeyboard(button);
    process.stdout.write(JSON.stringify([lost, elsewhere, got]));"""
    assert node(code, str(STATIC)) == [1, 1, [{"preventScroll": True}] * 2]


@pytest.mark.skipif(not ASSISTANT.is_file(), reason="this site has no AI Assistant")
def test_the_words_are_those_of_the_assistant():
    """It speaks of a question; a studio also sends drafts and orders."""
    source = ASSISTANT.read_text(encoding="utf-8")
    said = {code: re.search(rf"if \(d\.code === '{code}'\) \{{\s*return (.+?);\n", source)[1]
            for _scenario, code, _text in SITUATIONS}
    words = node("const _pageUrl = () => 'https://site.example/a.html'; process.stdout.write(JSON.stringify({"
                 + ", ".join(f"{code}: {expression}" for code, expression in said.items()) + "}));")
    assert {code: text.replace("Your question", "Your request") for code, text in words.items()} == {
        code: text for _scenario, code, text in SITUATIONS}
