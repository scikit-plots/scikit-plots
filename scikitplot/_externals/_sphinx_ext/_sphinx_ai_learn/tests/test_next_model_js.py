"""A studio's request when a provider refuses: the three shared scripts in Node, with a fake proxy."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
STATIC = Path(__file__).resolve().parents[1] / "_static"
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node.js")

SHARED, CODER, DEEP = "openai/gpt-oss-20b", "Qwen/Coder", "deepseek-ai/V3"
EMPTY = "provider-out-of-credit"

# ``refused`` names the providers that answer 402. As the real proxy does, the
# catalog tells about a refusal only after a request met it.
HARNESS = r"""
const fs = require('node:fs'), vm = require('node:vm');
const S = JSON.parse(process.argv[2]), asked = [], said = [], known = new Set(S.known);
const doc = {querySelectorAll: () => [], querySelector: () => null, addEventListener() {},
             removeEventListener() {}, createElement: () => ({})};
const stored = new Map(Object.entries(S.stored));
const reply = (body, status = 200) => Promise.resolve(new Response(JSON.stringify(body),
  {status, headers: {'Content-Type': 'application/json'}}));
const window = {addEventListener() {}, removeEventListener() {}, dispatchEvent() {}, setTimeout, clearTimeout,
  location: {origin: 'https://site.example', href: 'https://site.example/'},
  localStorage: {getItem: (k) => stored.get(k) ?? null, setItem: (k, v) => stored.set(k, v)},
  AI_LEARN_ENDPOINT_CONFIG: {contract: 'ai-learn-endpoint-v1', base: 'https://p.example.org', models: S.models, stub_models: true}};
const catalog = () => ({capabilities: {generation_catalog: {contract: 'scikitplot-generation-catalog-v1',
  modalities: [{modality: 'text', state: 'live', backends: [{id: 'stub/echo', provider: 'stub', execution: 'test'}]}],
  text_choice: {default: S.default, fallback: S.fallback, providers: S.providers.map((p) => ({
    id: p.id, name: p.name, state: known.has(p.id) ? 'refused' : 'ready', reason: known.has(p.id) ? S.reason : null,
    models: S.retires && known.has(p.id) ? [] : p.models.map((id) => ({id}))}))}}}});
window.fetch = (url, init) => {
  if (!init || !init.body) return reply(catalog());
  const model = JSON.parse(init.body).model, [name, route] = model.split('@');
  asked.push(model);
  const able = S.providers.filter((p) => p.models.includes(name) && (!route || p.id === route));
  const free = able.filter((p) => !S.refused.includes(p.id));
  if (S.status) return reply({error: {code: 'UPSTREAM_SERVICE_ERROR', message: 'busy'}}, S.status);
  if (free.length) return reply(S.answer || {choices: [{message: {content: 'by ' + free[0].id}}]});
  able.forEach((p) => known.add(p.id));
  return reply({error: {code: 'UPSTREAM_OUT_OF_CREDIT', message: 'No credit left.'}}, 402);
};
const ctx = vm.createContext({window, document: doc, console, URL, Map, Set, Promise, Date, JSON, Object, Array, String,
  Number, Error, AbortController, TextDecoder, Response, Headers, Blob, setTimeout, clearTimeout, fetch: window.fetch,
  CustomEvent: class { constructor(type) { this.type = type; } }, navigator: {}});
for (const file of process.argv.slice(3)) vm.runInContext(fs.readFileSync(file, 'utf8'), ctx);
(async () => {
  const models = window.AI_ASSISTANT_MODEL_API, text = window.AI_LEARN_TEXT_GENERATION_API;
  await models.refresh();
  if (S.choose) models.selectModel(S.choose);
  const out = {rows: models.listModels().map((r) => [r.id, r.label, r.hint]), first: models.getState().active.id};
  let drafted = null;
  const flow = text.createWorkflow({
    status: (value, state) => said.push([state, value]),
    readProfile: () => ({audiences: ['a'], purposes: ['b']}),
    buildRequest: () => ({contract: text.CHAT_CONTRACT, model: text.activeModel().model, user_message: 'Explain.'}),
    createDraft: ({response, request}) => { drafted = [response.reply, request.model, response.model.label, response.cut]; return drafted; }});
  out.done = await flow.generate();
  process.stdout.write(JSON.stringify({...out, asked, said, drafted, active: models.getState().active.id}));
})();
"""


def studio(**changes):
    """Generate one draft; Hugging Face comes first and has no credit unless told otherwise."""
    scenario = {
        "models": [], "default": SHARED, "fallback": True, "reason": EMPTY, "known": [], "refused": ["huggingface"],
        "stored": {}, "choose": "", "status": 0, "retires": False, "answer": None,
        "providers": [{"id": "huggingface", "name": "Hugging Face", "models": [CODER, SHARED]},
                      {"id": "nebius", "name": "Nebius", "models": [DEEP, SHARED]}],
        **changes,
    }
    files = [str(STATIC / name) for name in ("readable.js", "endpoint-runtime.js", "generation-ui.js", "text-generation-ui.js")]
    result = subprocess.run([NODE, "-e", HARNESS, "x", json.dumps(scenario), *files], capture_output=True,
                            text=True, encoding="utf-8", timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_every_provider_is_listed_and_the_proxy_says_what_comes_first():
    """It was the alphabetically first model, whether or not it could answer."""
    out = studio(refused=[])
    assert out["first"] == SHARED
    assert out["rows"] == [
        [SHARED, SHARED, "Hugging Face, then Nebius"],
        [f"{CODER}@huggingface", "Coder · Hugging Face", "Hugging Face"],
        [f"{SHARED}@huggingface", "gpt-oss-20b · Hugging Face", "Hugging Face"],
        [f"{DEEP}@nebius", "V3 · Nebius", "Nebius"],
        [f"{SHARED}@nebius", "gpt-oss-20b · Nebius", "Nebius"],
        ["stub/echo", "Stub · echo", "stub"],
    ]


def test_what_the_proxy_offers_first_may_have_one_provider():
    assert studio(refused=[], default=DEEP)["first"] == f"{DEEP}@nebius"


def test_a_provider_without_credit_stays_with_its_reason_after_the_others():
    out = studio(known=["huggingface"])
    assert out["rows"][0] == [SHARED, SHARED, "Nebius"]
    assert [row[2] for row in out["rows"][-3:]] == ["Hugging Face — no credit left"] * 2 + ["stub"]


def test_the_next_model_writes_the_draft_and_is_named_in_it():
    out = studio(models=[CODER, DEEP])
    assert out["first"] == CODER
    assert out["asked"] == [CODER, DEEP]
    assert out["done"] is True and out["drafted"][:3] == ["by nebius", DEEP, DEEP]
    assert ["working", f"No credit left. Asking {DEEP}…"] in out["said"]
    assert out["said"][-1] == ["success", (
        f"AI draft ready for human review. {CODER} could not answer. {DEEP} was used instead.")]


def test_a_provider_the_reader_chose_is_not_replaced():
    out = studio(choose=f"{CODER}@huggingface")
    assert out["asked"] == [f"{CODER}@huggingface"] and out["done"] is False
    assert out["said"][-1] == ["error", f"Unable to generate: No credit left. {SHARED} is selected now."]


def test_a_refused_model_can_be_tried_but_is_not_kept():
    chosen = f"{SHARED}@huggingface"
    out = studio(known=["huggingface"], choose=chosen)
    assert (out["first"], out["asked"], out["active"]) == (chosen, [chosen], SHARED)
    later = studio(known=["huggingface"], stored={"ai-learn-endpoint-model:https://p.example.org": chosen})
    assert later["first"] == SHARED  # not on the next page


@pytest.mark.parametrize("changes", [
    {"fallback": False}, {"status": 503}, {"refused": ["huggingface", "nebius"], "known": ["nebius"]},
    {"known": ["huggingface"], "choose": CODER, "status": 503},
], ids=["site-forbids", "may-have-cost", "nobody-left", "insisted-and-may-have-cost"])
def test_nothing_is_sent_twice_when(changes):
    out = studio(models=[CODER, DEEP], **changes)
    assert out["asked"] == [CODER] and out["done"] is False


def test_when_the_last_real_model_is_gone_no_test_model_takes_over():
    out = studio(providers=[{"id": "huggingface", "name": "Hugging Face", "models": [CODER]}], default=CODER, retires=True)
    assert out["asked"] == [CODER] and out["done"] is False


def test_a_test_model_never_writes_a_draft_in_place_of_a_real_one():
    out = studio(providers=[{"id": "huggingface", "name": "Hugging Face", "models": [CODER]}], default=CODER)
    assert out["asked"] == [CODER] and out["active"] == CODER
    assert out["rows"][0] == [CODER, CODER, "Hugging Face"]  # one provider needs no name in the label


def cut(text, **changes):
    return {"choices": [{"message": {"content": text}, "finish_reason": "length"}], **changes}


@pytest.mark.parametrize("answer", [cut("half a sen"), {"content": [{"type": "text", "text": "half a sen"}], "stop_reason": "max_tokens"}])
def test_an_answer_that_stopped_at_the_limit_is_kept_and_said_to_be_cut(answer):
    out = studio(refused=[], answer=answer)
    assert out["drafted"][0] == "half a sen"
    assert out["drafted"][3] is True
    state, text = out["said"][-1]
    assert state == "warning"
    assert "its end is missing" in text


def test_a_complete_answer_is_not_called_cut():
    out = studio(refused=[], answer={"choices": [{"message": {"content": "all"}, "finish_reason": "stop"}]})
    assert out["drafted"][3] is False
    assert out["said"][-1][0] == "success"


def test_a_model_that_only_thought_is_named_as_that():
    out = studio(refused=[], answer=cut(""))
    assert out["drafted"] is None
    assert "used the whole length limit for thinking" in out["said"][-1][1]
