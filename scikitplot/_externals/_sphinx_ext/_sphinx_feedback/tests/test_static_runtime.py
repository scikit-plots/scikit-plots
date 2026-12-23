"""
The browser controller, run under Node, agrees with the Python contract.

Notes
-----
``test_static.py`` reads the script's text; this module runs it. A minimal
stand-in DOM (enough for the controller's own calls), an in-memory
``sessionStorage`` and a fixed random source make the feedback ID known in
advance, so Python computes the request commitment first and the fake
service answers with it. The controller accepts a receipt only when its own
commitment matches, so "accepted" proves that browser and service hash the
same canonical request, channel included. Skipped where Node is not
installed.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from .._contracts import feedback_request_hash, parse_feedback_request

SCRIPT = Path(__file__).resolve().parents[1] / "_static" / "sphinx-feedback.js"
NODE = shutil.which("node")
#: The fixed random source fills every byte with this value.
RANDOM_BYTE = 0xAB
FEEDBACK_ID = "feedback-" + f"{RANDOM_BYTE:02x}" * 24

PAGE = r"""
import { readFileSync } from "node:fs";
const [scriptPath, configJson, answerHash] = process.argv.slice(1);

const kebab = (name) => name.replace(/[A-Z]/g, (c) => "-" + c.toLowerCase());
class Element {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.attributes = new Map();
    this.children = [];
    this.listeners = {};
    this.isConnected = true;
    this.textContent = "";
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    const element = this;
    this.dataset = new Proxy({}, {
      get: (_t, key) => element.attributes.get("data-" + kebab(String(key))),
      set: (_t, key, value) => {
        element.attributes.set("data-" + kebab(String(key)), String(value));
        return true;
      },
    });
  }
  set className(value) { this.attributes.set("class", value); }
  get className() { return this.attributes.get("class") || ""; }
  setAttribute(name, value) { this.attributes.set(name, String(value)); }
  getAttribute(name) { return this.attributes.has(name) ? this.attributes.get(name) : null; }
  append(...nodes) { this.children.push(...nodes); }
  appendChild(node) { this.children.push(node); return node; }
  replaceChildren(...nodes) { this.children = [...nodes]; }
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
  remove() { this.isConnected = false; }
  focus() {}
  *walk() { for (const child of this.children) { yield child; yield* child.walk(); } }
  matches(selector) {
    const attr = /^\[([a-z-]+)(?:="([^"]*)")?\]$/.exec(selector);
    if (attr) {
      return this.attributes.has(attr[1]) &&
        (attr[2] === undefined || this.attributes.get(attr[1]) === attr[2]);
    }
    return /^[a-z]+$/.test(selector) && this.tagName === selector.toUpperCase();
  }
  querySelectorAll(selector) { return [...this.walk()].filter((n) => n.matches(selector)); }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
}

const body = new Element("body");
const configNode = new Element("script");
configNode.textContent = configJson;
globalThis.window = globalThis;
window.addEventListener = () => {};
globalThis.document = {
  readyState: "complete",
  body,
  createElement: (tag) => new Element(tag),
  createElementNS: (_ns, tag) => new Element(tag),
  getElementById: (id) => (id === "sphinx-feedback-config" ? configNode : null),
  querySelector: (s) => body.querySelector(s),
  querySelectorAll: (s) => body.querySelectorAll(s),
  addEventListener: () => {},
};
const store = new Map();
globalThis.sessionStorage = {
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => store.set(k, String(v)),
  removeItem: (k) => store.delete(k),
};
const realCrypto = globalThis.crypto;
Object.defineProperty(globalThis, "crypto", {
  value: {
    subtle: realCrypto.subtle,
    getRandomValues: (bytes) => bytes.fill(__RANDOM_BYTE__),
  },
  configurable: true,
});
""".replace("__RANDOM_BYTE__", str(RANDOM_BYTE))

#: One helpful vote; the service answers with the commitment Python computed.
HARNESS = PAGE + r"""
let sent = null;
globalThis.fetch = async (_url, init) => {
  sent = init.body;
  const request = JSON.parse(init.body);
  return new Response(JSON.stringify({
    ok: true,
    contract: "page.feedback-receipt.v1",
    feedback_id: request.feedback_id,
    status: "accepted",
    request_hash: answerHash,
  }), { status: 202, headers: { "content-type": "application/json" } });
};

(0, eval)(readFileSync(scriptPath, "utf-8"));
const controller = window.__SPHINX_FEEDBACK_CONTROLLER__;
if (controller) await controller.send(1, "quick", "", "");
console.log(JSON.stringify({
  booted: Boolean(controller),
  sent,
  status: controller ? controller.status : "",
  keys: [...store.keys()],
}));
"""

#: A reader's story, step by step, against a service with the real rules: one
#: stored answer per id, 202 for an equal repeat, 409 for a different one.
STORY = PAGE + r"""
import { createHash } from "node:crypto";
const steps = JSON.parse(answerHash);
const canonical = (v) => Array.isArray(v) ? `[${v.map(canonical).join(",")}]`
  : v && typeof v === "object"
    ? `{${Object.keys(v).sort().map((k) => `${JSON.stringify(k)}:${canonical(v[k])}`).join(",")}}`
    : JSON.stringify(v);
let draws = 0;
globalThis.crypto.getRandomValues = (bytes) => bytes.fill(++draws);
let network = {};
Object.defineProperty(globalThis, "navigator", { value: { get onLine() { return !network.offline; } }, configurable: true });
const saved = new Map();
let requests = [];
let busyView = null;
const reply = (status, body) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
globalThis.fetch = async (_url, init) => {
  const request = JSON.parse(init.body), id = request.feedback_id;
  requests.push(id.slice(9, 11) + ":" + request.mode[0] + request.rating);
  busyView = view();
  const mode = network.answers?.length ? network.answers.shift() : "ok";
  if (mode === "offline") throw new TypeError("Failed to fetch");
  if (typeof mode === "number") return reply(mode, { detail: `HTTP ${mode} text` });
  const known = saved.get(id);
  if (known && known !== init.body) return reply(409, { detail: "feedback_id was already used" });
  saved.set(id, init.body);
  if (mode === "lost") throw new TypeError("connection reset");
  return reply(202, { ok: true, contract: "page.feedback-receipt.v1", feedback_id: id,
    status: known ? "replay" : "accepted", request_hash: createHash("sha256").update(canonical(request)).digest("hex") });
};
const byText = (text) => [...body.walk()].find((n) => n.tagName === "BUTTON" && n.textContent === text);
const byLabel = (label) => [...body.walk()].find((n) => (n.getAttribute("aria-label") || "").startsWith(label));
const byClass = (name) => [...body.walk()].find((n) => n.className === name);
function view() {
  const up = byLabel("Helpful"), down = byLabel("Not helpful"), form = byText("Send feedback");
  return { up: !up.disabled, down: !down.disabled,
    details: byLabel("Detailed feedback") ? !byLabel("Detailed feedback").disabled : null,
    comment: byClass("sphinx-feedback-field")?.children.find((n) => n.tagName === "TEXTAREA")?.value ?? null,
    pressed: up.getAttribute("aria-pressed") === "true" ? "up" : down.getAttribute("aria-pressed") === "true" ? "down" : null,
    open: byClass("sphinx-feedback-detail") ? !byClass("sphinx-feedback-detail").hidden : null,
    notes: [...body.walk()].filter((n) => n.className === "sphinx-feedback-length").map((n) => n.hidden ? "" : n.textContent),
    why: ((n) => (n && !n.hidden ? n.textContent : null))(byClass("sphinx-feedback-submit sphinx-feedback-why")),
    asks: byClass("sphinx-feedback-field")?.children[0].textContent ?? null, scale: !byClass("sphinx-feedback-options")?.hidden,
    recovery: !byClass("sphinx-feedback-recovery").hidden, retry: !byText("Try again").disabled,
    status: byClass("sphinx-feedback-status").textContent };
}
const load = () => { delete window.__SPHINX_FEEDBACK_CONTROLLER__; body.replaceChildren(); (0, eval)(readFileSync(scriptPath, "utf-8")); };
let focused = "";
Element.prototype.focus = function () { focused = this.className; };
const click = async (node) => { if (node.disabled) return; for (const fn of node.listeners.click || []) await fn({}); await settle(); };
const settle = async () => {
  for (let i = 0; i < 4; i += 1) await new Promise((r) => setImmediate(r));
  for (let i = 0; window.__SPHINX_FEEDBACK_CONTROLLER__.busy; i += 1) {
    if (i > 2000) throw new Error("the widget never finished");
    await new Promise((r) => setTimeout(r, 5));
  }
};
const out = [];
load();
for (const [action, net] of steps) {
  network = net || {}; requests = []; busyView = null; focused = "";
  const controller = window.__SPHINX_FEEDBACK_CONTROLLER__;
  document.activeElement = network.moved_on ? new Element("a") : body;
  if (action === "load") load();
  else if (action === "up") await click(byLabel("Helpful"));
  else if (action === "down") await click(byLabel("Not helpful"));
  else if (action === "retry") await click(byText("Try again"));
  else if (action === "withdraw") await click(byText("Don't send"));
  else if (action === "other-id") for (const [key, text] of store) { const row = JSON.parse(text);
    row.sent[0].feedback_id = "feedback-" + "9".repeat(48); store.set(key, JSON.stringify(row)); }
  else if (action.startsWith("type|")) { const [, what, text] = action.split("|"), field = what === "credit" ? "INPUT" : "TEXTAREA";
    const node = [...body.walk()].find((n) => n.tagName === field); node.value = text.replace(/^(.+)\*(\d+)$/u, (_m, c, n) => c.repeat(Number(n)));
    for (const fn of node.listeners.input) fn({}); }
  else if (action.startsWith("rate|")) await click([...body.walk()].find((n) => n.className === "sphinx-feedback-rating" && n.getAttribute("data-rating") === action.slice(5)));
  else if (action.startsWith("store|")) store.set("sphinx-feedback:draft:v1:docs:0.5:guide%2Finstall", action.slice(6));
  else if (action === "why") await click(byClass("sphinx-feedback-submit sphinx-feedback-why"));
  else if (action === "send") await click(byText("Send feedback"));
  else if (action === "no-crypto") Object.defineProperty(globalThis.crypto, "subtle", { value: undefined });
  else { const [, rating, comment] = action.split("|"); controller.selected = Number(rating); controller.draftComment = (comment || "").replace(/^(.+)\*(\d+)$/u, (_m, c, n) => c.repeat(Number(n)));
    controller.sync(); await click(byText("Send feedback")); }
  out.push({ bodies: [...saved.values()].map((b) => JSON.parse(b)), ...view(), requests, busy: busyView, focused, saved: [...saved.values()].map((b) => { const r = JSON.parse(b); return r.mode[0] + r.rating; }),
    stored: [...store.values()].join("\n") });
}
console.log(JSON.stringify(out));
"""


def _config(**overrides):
    config = {
        "contract": "page.feedback-config.v2",
        "enabled": True,
        "site_id": "docs",
        "channel": "0.5",
        "page_id": "guide/install",
        "page_revision": "",
        "endpoint": "https://feedback.example.org/v1/feedback",
        "position": "main-bottom",
        "fallback": "main-bottom",
        "page_main": False,
        "quick_enabled": True,
        "buttons_ratings": {"left_button_rating": "left", "right_button_rating": "right"},
        "detailed_enabled": False,
        "comment_enabled": False,
        "contributor_enabled": False,
        "sidebar_selectors": [],
        "main_selectors": [],
        "counter": None,
    }
    config.update(overrides)
    return config


def _expected_request(config):
    return {
        "contract": "page.feedback-request.v2",
        "action": "submit",
        "site_id": config["site_id"],
        "channel": config["channel"],
        "page_id": config["page_id"],
        "feedback_id": FEEDBACK_ID,
        "rating": 1,
        "mode": "quick",
        "contributor": {"display_name": ""},
    }


def _run(config, answer_hash, harness=HARNESS):
    # Inherit the environment (Windows needs SystemRoot); drop NODE_OPTIONS so
    # a developer's shell cannot inject flags into the harness.
    env = {key: value for key, value in os.environ.items() if key != "NODE_OPTIONS"}
    result = subprocess.run(  # noqa: S603 - fixed argv
        [NODE, "--input-type=module", "-e", harness, str(SCRIPT), json.dumps(config),
         answer_hash],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        env=env,
        check=False,
    )
    assert result.returncode == 0, (
        f"node exited {result.returncode}\n--- stderr ---\n{result.stderr}"
    )
    return json.loads(result.stdout)


def _story(*steps, **overrides):
    steps = [step if isinstance(step, tuple) else (step, None) for step in steps]
    config = _config(detailed_enabled=True, comment_enabled=True, contributor_enabled=True, **overrides)
    return _run(config, json.dumps(steps), harness=STORY)


pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


def test_browser_request_is_the_v2_contract_with_the_channel():
    config = _config()
    expected = _expected_request(config)
    out = _run(config, feedback_request_hash(expected))
    assert out["booted"] is True
    sent = json.loads(out["sent"])
    assert parse_feedback_request(sent) == parse_feedback_request(expected)
    assert sent["channel"] == "0.5"


def test_browser_and_service_commit_to_the_same_request():
    config = _config()
    out = _run(config, feedback_request_hash(_expected_request(config)))
    # The controller accepts the receipt only if its own SHA-256 commitment
    # equals the one Python computed: one canonical form in both languages.
    assert out["status"] == "Thank you. Your feedback was received."


def test_a_commitment_for_another_channel_is_refused_by_the_browser():
    config = _config()
    other = dict(_expected_request(config), channel="dev")
    out = _run(config, feedback_request_hash(other))
    assert out["status"].startswith("We could not confirm that your feedback was saved.")


def test_session_state_is_keyed_by_channel():
    config = _config()
    out = _run(config, feedback_request_hash(_expected_request(config)))
    assert out["keys"] == ["sphinx-feedback:accepted:v2:docs:0.5:guide%2Finstall"]


@pytest.mark.parametrize(
    "overrides",
    [{"channel": ""}, {"contract": "page.feedback-config.v1"}],
)
def test_controller_does_not_start_without_a_channel_or_on_a_v1_config(overrides):
    out = _run(_config(**overrides), "0" * 64)
    assert out["booted"] is False
    assert out["sent"] is None


DOWN = {"answers": [503]}
LOST = {"answers": ["lost"]}


def test_a_failure_leaves_every_choice_open_and_names_the_next_step():
    (after,) = _story(("up", DOWN))
    assert after["up"] and after["down"] and after["details"]
    assert after["recovery"] and after["retry"]
    assert after["pressed"] == "up"
    assert after["status"] == (
        "We could not confirm that your feedback was saved. "
        "Try again, or choose another answer. It is counted once either way."
    )
    # While it is being sent nothing can be pressed twice.
    assert not after["busy"]["up"] and not after["busy"]["down"]


def test_try_again_sends_the_same_answer_under_the_same_id():
    first, second = _story(("up", DOWN), "retry")
    assert first["requests"] == second["requests"] == ["01:q1"]
    assert second["saved"] == ["q1"]
    assert not second["recovery"] and not second["up"]
    assert second["status"] == "Thank you. Your feedback was received."
    assert second["focused"] == "sphinx-feedback-status"  # the pressed button is gone


def test_a_failed_retry_keeps_the_buttons_and_the_focus():
    _, second = _story(("up", DOWN), ("retry", DOWN))
    assert second["recovery"] and second["retry"]
    assert second["focused"] == "sphinx-feedback-submit", "a locked button drops the keyboard; it comes back"


def test_a_lost_reply_is_counted_once():
    _, second = _story(("up", LOST), "retry")
    assert second["saved"] == ["q1"]
    assert second["status"] == "Thank you. Your feedback was received."


def test_another_answer_replaces_one_that_never_arrived():
    _, second = _story(("up", DOWN), "down")
    assert second["requests"] == ["01:q-1"]
    assert second["saved"] == ["q-1"]
    assert second["pressed"] == "down"


def test_another_answer_does_not_count_next_to_one_that_did_arrive():
    _, second = _story(("up", LOST), "down")
    assert second["requests"] == ["01:q-1", "01:q1"]
    assert second["saved"] == ["q1"]
    assert second["pressed"] == "up"
    assert "earlier answer, “Helpful”, had already been received" in second["status"]


def test_the_kept_answer_is_found_among_several():
    out = _story(("up", LOST), ("down", DOWN), "form|3|better examples")
    assert out[-1]["requests"] == ["01:d3", "01:q-1", "01:q1"]
    assert out[-1]["saved"] == ["q1"]
    assert "“Helpful”" in out[-1]["status"]


def test_an_outage_while_looking_for_the_kept_answer_stays_open():
    out = _story(("up", LOST), ("down", {"answers": ["ok", 503]}), "retry")
    assert out[1]["recovery"] and out[1]["saved"] == ["q1"]
    assert "“Helpful”" in out[2]["status"]


def test_a_reload_offers_the_same_choices_and_sends_nothing():
    _, loaded, second = _story(("form|2|what about sparse data?", DOWN), "load", "retry")
    assert loaded["requests"] == []
    assert loaded["recovery"] and loaded["up"] and loaded["down"]
    assert loaded["comment"] == "what about sparse data?"
    assert loaded["status"].startswith("Your earlier feedback may not have been saved.")
    assert second["requests"] == ["01:d2"]
    assert second["saved"] == ["d2"]


def test_withdrawing_forgets_the_text_but_not_the_id():
    _, stopped, loaded, last = _story(
        ("form|-4|private words", LOST), "withdraw", "load", "up"
    )
    assert stopped["requests"] == [] and not stopped["recovery"]
    assert stopped["focused"] == "sphinx-feedback-status"
    assert "private words" not in stopped["stored"]
    assert loaded["status"] == "" and loaded["up"]
    # The first attempt had arrived, so the new vote is not a second one.
    assert last["saved"] == ["d-4"]
    assert last["requests"] == ["01:q1"]
    assert "An earlier answer of yours had already been received" in last["status"]
    assert not last["up"]


def test_an_unnamed_kept_answer_survives_a_reload():
    out = _story(("up", LOST), "withdraw", "down", "load")
    assert out[-1]["status"].startswith("You already gave feedback on this page")
    assert not out[-1]["up"]


def test_a_refused_answer_ends_the_attempt_and_the_next_has_its_own_id():
    first, second = _story(("up", {"answers": [422]}), "up")
    assert first["status"] == "Your feedback was not accepted: HTTP 422 text"
    assert first["pressed"] is None and first["up"] and not first["recovery"]
    assert second["requests"] == ["02:q1"]


def test_a_refused_change_keeps_the_earlier_answer_waiting():
    _, second, third = _story(("up", LOST), ("form|5|x", {"answers": [422]}), "retry")
    assert "Your earlier answer is still unconfirmed." in second["status"]
    assert second["recovery"]
    assert third["requests"] == ["01:q1"] and third["saved"] == ["q1"]


def test_a_conflict_on_a_first_attempt_is_a_refusal():
    (only,) = _story(("up", {"answers": [409]}))
    assert only["status"].startswith("Your feedback was not accepted")
    assert only["up"] and not only["recovery"]


@pytest.mark.parametrize(
    ("network", "reason"),
    [
        ({"answers": [429]}, "Too much feedback arrived just now."),
        ({"answers": ["offline"], "offline": True}, "You are offline."),
        ({"answers": ["offline"]}, "We could not confirm that your feedback was saved."),
    ],
)
def test_the_reason_is_one_a_reader_can_use(network, reason):
    (after,) = _story(("up", network))
    assert after["status"].startswith(reason)
    assert after["recovery"]


def test_a_page_without_https_says_so_instead_of_offering_a_retry():
    _, after = _story("no-crypto", "up")
    assert after["requests"] == []
    assert "not served over a secure (https) address" in after["status"]
    assert not after["recovery"]


def test_more_answers_than_are_remembered_still_count_once():
    steps = [("up", LOST)] + [(f"form|{n}|", DOWN) for n in range(-3, 3)]
    out = _story(*steps, "down")
    assert out[-1]["saved"] == ["q1"]
    assert "An earlier answer of yours" in out[-1]["status"]


def test_a_forgotten_answer_still_counts_after_the_others_were_refused():
    refused = {"answers": [422]}
    forms = [f"form|{n}|" for n in range(1, 6)]
    out = _story(("up", LOST), *[(form, DOWN) for form in forms], *[(form, refused) for form in forms], "down")
    assert out[-1]["saved"] == ["q1"]
    assert out[-1]["requests"] == ["01:q-1"]


def test_stored_text_stays_bounded_and_keeps_the_id():
    long = "\N{GRINNING FACE}*1900"
    forms = [f"form|{n}|{long}" for n in range(1, 5)]
    refused = {"answers": [422]}
    waiting = _story(("up", LOST), *[(form, DOWN) for form in forms], "load")
    assert len(waiting[-1]["stored"]) <= 12000
    assert waiting[-1]["recovery"]
    # Only the newest answers fit; the id still knows that there were others.
    out = _story(("up", LOST), *[(form, DOWN) for form in forms], "load",
                 *[(form, refused) for form in forms], "down")
    assert out[-1]["saved"] == ["q1"]


def test_a_stored_answer_with_another_id_is_not_used():
    out = _story(("up", DOWN), "other-id", "load", "up")
    assert out[2]["status"] == "" and not out[2]["recovery"]
    assert out[3]["requests"] == ["02:q1"]


def test_typed_text_survives_a_reload_and_is_never_sent():
    typed, rated, back, sent, after = _story(
        "type|comment|The second figure is wrong.", "rate|-2", "load", "send", "load"
    )
    assert "The second figure is wrong." in typed["stored"]
    assert (back["comment"], back["open"], back["requests"]) == ("The second figure is wrong.", True, [])
    assert sent["requests"] == ["01:d-2"]
    assert "second figure" not in sent["stored"]
    assert (after["comment"], after["open"]) == ("", False)


def test_emptying_the_form_and_not_sending_leave_no_draft():
    steps = _story("type|comment|x", "type|comment|", ("detail|3|y", {"answers": ["offline"]}), "type|comment|later", "withdraw")
    assert steps[1]["stored"] == ""
    assert "later" in steps[3]["stored"]
    assert "later" not in steps[4]["stored"] and "\"y\"" not in steps[4]["stored"]


def test_a_draft_typed_after_an_unconfirmed_answer_is_the_newer_text():
    steps = _story(("detail|3|first", {"answers": ["offline"]}), "type|comment|second", "load")
    assert (steps[2]["comment"], steps[2]["recovery"]) == ("second", True)


@pytest.mark.parametrize(
    "stored",
    [
        "no JSON",
        "null",
        "[]",
        '{"endpoint": "https://other.example.org/v1/feedback", "comment": "x", "contributor": "", "rating": null}',
        '{"endpoint": "https://feedback.example.org/v1/feedback", "comment": 5, "contributor": "", "rating": null}',
        '{"endpoint": "https://feedback.example.org/v1/feedback", "comment": "x", "contributor": "", "rating": 9}',
    ],
)
def test_a_damaged_or_foreign_draft_is_removed(stored):
    _, back = _story("store|" + stored, "load")
    assert (back["comment"], back["open"], back["stored"]) == ("", False, "")


def test_a_long_text_is_kept_whole_counted_and_not_sent_in_part():
    room, near, full, over, sent = _story(
        "type|comment|a*1799", "type|comment|a*1990", "type|comment|😀*2000", "type|comment|a*2500", "rate|3"
    )
    assert [step["notes"][0] for step in (room, near, full, over)] == [
        "", "10 characters left.", "0 characters left.", "500 characters too long. The limit is 2000.",
    ]
    assert len(over["comment"]) == 2500
    *_, refused = _story("type|comment|a*2500", "rate|3", "send")
    assert refused["requests"] == []
    assert refused["status"] == "Optional details must be at most 2000 characters."
    assert len(refused["comment"]) == 2500
    *_, sent = _story("type|comment|😀*2000", "rate|3", "send")
    assert sent["saved"] == ["d3"], "the service counts the same characters"
    *_, credit = _story("type|credit|n*81")
    assert credit["notes"][1] == "1 character too long. The limit is 80."


@pytest.mark.parametrize(
    ("steps", "place"),
    [
        (["up"], "sphinx-feedback-status"),
        ([("up", {"answers": [400]})], "sphinx-feedback-quick-btn"),
        (["rate|3", "send"], "sphinx-feedback-status"),
        ([("up", {"moved_on": True})], ""),
    ],
)
def test_the_keyboard_stays_with_the_button_or_goes_to_the_message(steps, place):
    assert _story(*steps)[-1]["focused"] == place


def test_a_thumb_does_not_throw_a_typed_text_away():
    _, pressed, sent = _story("type|comment|The link is dead.", "down", "send")
    assert (pressed["requests"], pressed["comment"], pressed["open"]) == ([], "The link is dead.", True)
    assert pressed["status"].startswith("You have typed a text.")
    assert sent["saved"] == ["d-1"]


def test_a_thumb_still_replaces_a_text_that_was_tried_already():
    _, second = _story(("detail|3|first", {"answers": ["offline"]}), "up")
    assert second["saved"] == ["q1"]


def test_a_refused_text_does_not_block_the_thumb():
    _, second = _story(("detail|3|first", {"answers": [422]}), "up")
    assert second["saved"] == ["q1"]


def test_a_thumb_after_a_reload_replaces_the_tried_text_but_not_a_newer_one():
    *_, replaced = _story(("detail|3|first", DOWN), "load", "up")
    assert replaced["saved"] == ["q1"]
    *_, kept = _story(("detail|3|first", DOWN), "type|comment|second", ("retry", DOWN), "load", "up")
    assert (kept["requests"], kept["comment"]) == ([], "second")


def test_after_one_press_the_reader_can_say_why_once():
    rated, opened, typed, sent, after = _story("down", "why", "type|comment|The link is dead.", "send", "load")
    assert rated["why"] == "Say what was wrong…"
    assert (opened["open"], opened["scale"], opened["asks"]) == (True, False, "What was wrong or missing?")
    assert opened["focused"] == ""
    assert (opened["up"], opened["down"], opened["pressed"]) == (False, False, "down")
    rating, reason = sent["bodies"]
    assert (reason["mode"], reason["rating"], reason["comment"]) == ("reason", -1, "The link is dead.")
    assert reason["about"] == rating["feedback_id"] != reason["feedback_id"]
    assert parse_feedback_request(reason) == reason
    assert sent["status"] == "Thank you. Your text was received."
    assert (sent["open"], sent["why"], sent["pressed"]) == (False, None, "down")
    assert (after["why"], after["pressed"], "dead" in after["stored"]) == (None, "down", False)


def test_the_question_follows_the_rating():
    helped, opened = _story("up", "why")
    assert (helped["why"], opened["asks"]) == ("Say what helped…", "What helped you?")


def test_an_empty_reason_is_not_sent():
    *_, sent = _story("down", "why", "type|comment|  ", "send")
    assert sent["requests"] == []


def test_a_reason_can_come_after_a_reload_or_never():
    _, back, _, _, sent = _story("down", "load", "why", "type|comment|later", "send")
    assert back["why"] == "Say what was wrong…"
    assert sent["bodies"][1]["about"] == sent["bodies"][0]["feedback_id"]


def test_a_typed_reason_survives_a_reload():
    *_, back = _story("down", "why", "type|comment|half a", "load")
    assert (back["open"], back["comment"], back["asks"]) == (True, "half a", "What was wrong or missing?")


def test_a_lost_reason_is_sent_again_under_the_same_id():
    steps = _story("down", "why", "type|comment|x", ("send", LOST), "load", "retry")
    assert steps[4]["recovery"], "a reload still offers to try again"
    assert steps[4]["pressed"] == "down"
    assert [body["mode"] for body in steps[5]["bodies"]] == ["quick", "reason"]
    assert (steps[5]["recovery"], steps[5]["why"]) == (False, None)


def test_a_reason_that_is_withdrawn_leaves_the_rating():
    steps = _story("down", "why", "type|comment|x", ("send", DOWN), "withdraw")
    assert (steps[4]["pressed"], steps[4]["open"], steps[4]["why"]) == ("down", False, "Say what was wrong…")


def test_a_refused_reason_stays_in_the_form():
    *_, refused = _story("down", "why", "type|comment|x", ("send", {"answers": [422]}))
    assert (refused["open"], refused["comment"]) == (True, "x")


def test_a_detailed_rating_has_its_reason_already():
    *_, rated = _story("detail|-3|bad")
    assert rated["why"] is None


def test_without_comments_there_is_no_such_question():
    steps = [("down", None)]
    config = _config(detailed_enabled=True, comment_enabled=False)
    assert _run(config, json.dumps(steps), harness=STORY)[0]["why"] is None
