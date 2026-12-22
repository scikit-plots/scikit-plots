"""
Every copy of the secret rules catches the same real-shaped samples.

Text is checked in five places written in two languages: the panel before it
sends a page, the server's mirror answer, and the log filters of the panel,
the proxy, the model Space and the Cloudflare worker. They cannot share code.
An earlier test compared the *names* of the panel's and the server's rules, so
both could miss the same key and the test still passed. Here one set of
samples runs through every shipped implementation.

Notes
-----
**Developer note** -- every sample is assembled from parts at run time: a
complete one in the source would be reported by secret scanners. None was ever
issued. Add a sample here first, then the rule.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time

import pytest

from .._paths import RUNTIME_ROOT

NODE = shutil.which("node")
_FILL = "aB3dE5gH7jK9mN1pQ2rS4tU6vW8xY0zA" * 8


def _fill(count, start=0):
    return _FILL[start : start + count]


_KEY = "PRIVATE" + " KEY"
_BODY = "\n".join(_fill(64, i) for i in range(6)) + "\n" + _fill(20, 9) + "=="


def _pem(kind="", body=_BODY, end=True):
    kind = f"{kind} " if kind else ""
    return f"-----BEGIN {kind}{_KEY}-----\n{body}\n" + (f"-----END {kind}{_KEY}-----" if end else "")


#: name of the rule -> samples, and the part that must never leave.
SAMPLES = {
    "aws_access_key_id": ["AK" + "IA" + "ABCDEFGHIJKLMNOP", "AS" + "IA" + "ABCDEFGHIJKLMNOP"],
    "openai_key": [
        "sk-" + _fill(48),
        "sk-" + "proj-" + _fill(40) + "-" + _fill(20, 3) + "_" + _fill(30, 5),
        "sk-" + "svcacct-" + _fill(60),
        "sk-" + "admin-" + _fill(60),
        "sk-" + "or-v1-" + "0123456789abcdef" * 4,
    ],
    "anthropic_key": ["sk-" + "ant-api03-" + _fill(80) + "-" + _fill(10) + "AA"],
    "github_token": [
        "gh" + "p_" + _fill(36),
        "gh" + "s_1234567_eyJ" + _fill(60) + ".eyJ" + _fill(80, 2) + "." + _fill(90, 4),
        "github" + "_pat_" + _fill(22) + "_" + _fill(59, 7),
    ],
    "gitlab_token": ["gl" + "pat-" + _fill(20), "gl" + "rt-" + _fill(20), "gl" + "agent-" + _fill(50)],
    "huggingface_token": ["h" + "f_" + _fill(34)],
    "slack_token": ["xo" + "xb-123456789012-" + _fill(24), "xa" + "pp-1-A0123456789-" + _fill(40)],
    "google_api_key": ["AI" + "za" + _fill(35)],
    "google_oauth_secret": ["GOC" + "SPX-" + _fill(28)],
    "stripe_key": ["sk" + "_live_" + _fill(24), "rk" + "_test_" + _fill(24)],
    "npm_token": ["np" + "m_" + _fill(36)],
    "pypi_token": ["py" + "pi-AgEIcHlwaS5vcmc" + _fill(120)],
    "jwt": ["eyJ" + _fill(20) + ".eyJ" + _fill(60) + "." + _fill(43)],
    "private_key_block": [
        _pem(),
        _pem("RSA"),
        _pem("EC"),
        _pem("OPENSSH"),
        _pem("ENCRYPTED"),
        _pem("RSA", end=False),
        # One line with "\n" as text: a service-account JSON file, or .env.
        _pem().replace("\n", "\\n"),
        _pem(end=False).replace("\n", "\\n"),
        _pem("RSA", body="Proc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,00\n\n" + _BODY),
        f"-----BEGIN PGP {_KEY} BLOCK-----\nVersion: x\n\n{_BODY}\n-----END PGP {_KEY} BLOCK-----",
    ],
}
CASES = [(name, text) for name, texts in SAMPLES.items() for text in texts]
IDS = [f"{name}-{i}" for name, texts in SAMPLES.items() for i in range(len(texts))]

#: Text that documentation legitimately holds. The panel must not touch it.
INNOCENT = [
    "Set your key with export OPENAI_API_KEY=...",
    "Tokens look like sk-... and sk-proj-... in the docs.",
    "See sk-" + "learn-contrib-imbalanced-datasets-tutorial for the page.",
    "pip install pypi-publish-helper; npm_config_registry=https://registry.npmjs.org",
    "The github_pat_ prefix marks fine-grained tokens; glpat- marks GitLab ones.",
    "stripe.api_" + "key = 'sk_" + "test_...'",
    "import sklearn; sklearn.set_config(display='diagram')",
    "sha256: 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
]


def _secret_part(name, text):
    """What must not survive: the body of a PEM block, else the whole sample."""
    return _fill(64, 2) if name == "private_key_block" else text


NODE_HARNESS = r"""
const fs = require('node:fs');
const [panel, worker] = [process.argv[1], process.argv[2]].map((p) => fs.readFileSync(p, 'utf8'));
const cut = (src, from, to) => { const i = src.indexOf(from), j = src.indexOf(to, i + 1);
  if (i < 0 || j < 0) throw new Error('not found: ' + from); return src.slice(i, j); };
const api = new Function(
  'var _DIAGNOSTIC_MAX_CHARS = 1024;'
  + cut(panel, '    function _sanitizeDiagnosticText(', '\n    }\n') + '\n    }\n'
  + cut(panel, '    var _SECRET_PATTERNS = [', '    /**\n     * One-line summary')
  + cut(panel, '    function _codeBlockMarkdown(', '\n    }\n') + '\n    }\n'
  + cut(panel, '    function _isSafeHref(', '\n    }\n') + '\n    }\n'
  + cut(worker, 'function _safeLogText(', '\n}\n') + '\n}\n'
  + 'return {redact: _redactSecrets, diagnostic: (t) => _sanitizeDiagnosticText(t, 1024),'
  + ' worker: (t) => _safeLogText(t, 4096), href: _isSafeHref, block: _codeBlockMarkdown, rules: _SECRET_PATTERNS};')();
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const started = Date.now();
process.stdout.write(JSON.stringify({
  redact: (input.texts || []).map((t) => api.redact(t)),
  diagnostic: (input.texts || []).map(api.diagnostic),
  worker: (input.texts || []).map(api.worker),
  href: (input.urls || []).map(api.href),
  blocks: (input.blocks || []).map((b) => { const el = (row) => ({ className: row.className || '', textContent: b.text,
    querySelector: () => (b.code === undefined ? null : el({ className: b.code })),
    closest: () => (b.wrapper ? { className: b.wrapper } : null) }); return api.block(el({ className: b.pre })); }),
  rules: api.rules.map((r) => [r.name, r.re.source]),
  ms: Date.now() - started,
}));
"""


def _node(**payload):
    if NODE is None:
        pytest.skip("node is not installed")
    done = subprocess.run(  # noqa: S603 - fixed argv
        [NODE, "-e", NODE_HARNESS, str(RUNTIME_ROOT / "_static" / "ai-assistant.js"),
         str(RUNTIME_ROOT / "_cf_worker" / "index.js")],
        input=json.dumps(payload), capture_output=True, text=True, encoding="utf-8",
        timeout=60, check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _in_page(text):
    return f"Before the key. {text}\n\nAfter the key, the page goes on."


@pytest.fixture(scope="module")
def browser():
    return _node(texts=[_in_page(text) for _name, text in CASES])


@pytest.mark.parametrize(("index", "case"), list(enumerate(CASES)), ids=IDS)
def test_the_panel_removes_the_secret_and_keeps_the_page(browser, index, case):
    name, text = case
    out = browser["redact"][index]
    assert _secret_part(name, text) not in out["text"]
    assert out["findings"] == [{"pattern": name, "count": 1}]
    assert out["text"] == _in_page(f"[redacted:{name}]") or (
        # Without an END line the rule stops at the last full line of the key.
        "END" not in text and out["text"].startswith("Before the key. [redacted:")
        and out["text"].endswith("After the key, the page goes on.")
    )


def _escaped(text):
    """Write text as the page-to-Markdown converter does in a paragraph."""
    return re.sub(r"([\\*`\[\]_=>#+-])", r"\\\1", text)


def test_markdown_escapes_do_not_hide_a_secret():
    texts = [_in_page(_escaped(text)) for _name, text in CASES]
    for (name, text), page, out in zip(CASES, texts, _node(texts=texts)["redact"]):
        assert [row["pattern"] for row in out["findings"]] == [name], name
        assert _escaped(_secret_part(name, text)) not in out["text"], name
        # Everything around the secret is unchanged, escapes included.
        assert out["text"].startswith("Before the key. [redacted:")
        assert out["text"].endswith("After the key, the page goes on.")
        assert "\\[redacted" not in out["text"]


def test_text_around_a_secret_keeps_its_own_escapes():
    key = SAMPLES["github_token"][0]
    text = f"a\\_b \\\\ {_escaped(key)}\\_ c\\*d {_escaped(key)}. \\_e"
    (out,) = _node(texts=[text])["redact"]
    assert out["text"].startswith("a\\_b \\\\ [redacted:github_token]")
    assert out["text"].endswith(" c\\*d [redacted:github_token]. \\_e") or out["text"].endswith("\\_e")
    assert out["findings"] == [{"pattern": "github_token", "count": 2}]


@pytest.mark.parametrize(
    ("block", "written"),
    [
        # Sphinx: no <code>, the language is on a wrapper.
        ({"text": "plot_roc(y_true, *a)\n", "wrapper": "highlight-python notranslate"},
         "```python\nplot_roc(y_true, *a)\n```"),
        ({"text": "x_1\n", "wrapper": "highlight-default notranslate"}, "```\nx_1\n```"),
        ({"text": "x_1", "code": "language-c++ hljs"}, "```c++\nx_1\n```"),
        ({"text": "a_b"}, "```\na_b\n```"),
        # A block that itself holds a fence.
        ({"text": "```\ncode_1\n```\n", "wrapper": "highlight-md"}, "````md\n```\ncode_1\n```\n````"),
    ],
)
def test_code_is_copied_character_for_character(block, written):
    assert _node(blocks=[block])["blocks"] == [f"\n\n{written}\n\n"]


@pytest.mark.parametrize("sink", ["diagnostic", "worker"])
@pytest.mark.parametrize(("index", "case"), list(enumerate(CASES)), ids=IDS)
def test_browser_and_worker_logs_hold_no_secret(browser, sink, index, case):
    assert _secret_part(*case) not in browser[sink][index]


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_the_server_agrees(case):
    from ..._hf_spaces_model import _telemetry as model_logs
    from ..._hf_spaces_proxy._space._utils import _stub_model, _telemetry as proxy_logs

    name, text = case
    page = _in_page(text)
    shown, findings = _stub_model._redact_text_for_display(page)
    assert _secret_part(name, text) not in shown
    assert [row["pattern"] for row in findings] == [name]
    for logs in (proxy_logs, model_logs):
        assert _secret_part(name, text) not in logs.sanitize_log_text(page, max_chars=4096)


def test_panel_and_server_use_the_same_rules_not_only_the_same_names():
    from ..._hf_spaces_proxy._space._utils._stub_model import _SECRET_PATTERNS

    assert [tuple(row) for row in _node()["rules"]] == list(_SECRET_PATTERNS)
    assert {name for name, _rule in _SECRET_PATTERNS} == set(SAMPLES)


def test_documentation_is_left_alone():
    from ..._hf_spaces_proxy._space._utils._stub_model import scan_for_secrets

    for text, out in zip(INNOCENT, _node(texts=INNOCENT)["redact"]):
        assert out == {"text": text, "findings": []}
        assert scan_for_secrets(text) == []


def test_no_end_of_a_secret_stays_behind_when_two_rules_match():
    inner = SAMPLES["aws_access_key_id"][0]
    whole = "xo" + "xb-1234567890-" + inner + "-" + _fill(30)
    (out,) = _node(texts=[f"a {whole} b"])["redact"]
    assert out["text"] == "a [redacted:slack_token] b"


def test_a_page_about_key_files_keeps_its_text():
    text = (f"A key file starts with -----BEGIN {_KEY}-----. Then follows base64.\n\n"
            "Later chapters explain how to protect it.")
    (out,) = _node(texts=[text])["redact"]
    assert "Then follows base64." in out["text"]
    assert "Later chapters explain" in out["text"]


def test_two_keys_do_not_swallow_the_text_between_them():
    text = f"{_pem('RSA')}\nBetween.\n{_pem('EC')}\nBroken: {_pem('RSA', end=False)}\nMiddle.\n{_pem()}"
    (out,) = _node(texts=[text])["redact"]
    assert out["findings"] == [{"pattern": "private_key_block", "count": 4}]
    assert "Between." in out["text"]
    assert "Middle." in out["text"]
    assert _fill(64, 2) not in out["text"]


def test_a_hostile_page_cannot_make_the_rules_slow():
    header = f"-----BEGIN {_KEY}-----"
    texts = [header * 20_000, header + "A" * 400_000, (header + "\\n ") * 20_000, "sk-" * 200_000]
    assert _node(texts=texts)["ms"] < 10_000
    from ..._hf_spaces_proxy._space._utils import _stub_model, _telemetry

    started = time.monotonic()
    for text in texts:
        _stub_model._redact_text_for_display(text)
        _telemetry.sanitize_log_text(text)
    assert time.monotonic() - started < 10  # noqa: PLR2004 - generous; linear is well under 1 s


@pytest.mark.parametrize(
    ("url", "safe"),
    [
        ("https://docs.example/a?b=c d", True),
        ("/guide/index.html", True),
        ("/", True),
        ("/\\evil.example/x", False),
        ("/\t/evil.example/x", False),
        ("/\n/evil.example/x", False),
        ("https:\\\\evil.example", False),
        ("//evil.example", False),
        ("java\nscript:alert(1)", False),
        ("javascript:alert(1)", False),
        ("data:text/html,x", False),
    ],
)
def test_a_link_that_leaves_the_site_is_not_called_local(url, safe):
    assert _node(urls=[url])["href"] == [safe]


def test_the_log_filters_of_proxy_and_model_space_are_one_file():
    proxy = RUNTIME_ROOT / "_hf_spaces_proxy" / "_space" / "_utils" / "_telemetry.py"
    model = RUNTIME_ROOT / "_hf_spaces_model" / "_telemetry.py"
    assert re.sub(r"\s+", " ", proxy.read_text("utf-8")) == re.sub(r"\s+", " ", model.read_text("utf-8"))


def test_the_converter_uses_the_exact_text_and_leaves_controls_out():
    panel = (RUNTIME_ROOT / "_static" / "ai-assistant.js").read_text(encoding="utf-8")
    start = panel.index("function _convertContentElementToMarkdown(content)")
    converter = panel[start : panel.index("return ts.turndown(", start)]
    assert "return _codeBlockMarkdown(node);" in converter
    for control in (".headerlink", ".sphinx-feedback-mount", ".sk-collection-controls", ".linenos"):
        assert f"'{control}'" in converter


# --- What must not become public --------------------------------------------
#
# Feedback, drafts and contributions become pull requests in public
# repositories. Every route is asked here with the same samples.


FEEDBACK_ID = "feedback-" + "a" * 48


def _feedback(**change):
    return {
        "contract": "page.feedback-request.v2", "action": "submit", "site_id": "docs", "channel": "stable",
        "page_id": "guide/index", "feedback_id": FEEDBACK_ID, "rating": 3, "mode": "detailed",
        "contributor": {"display_name": ""}, "comment": "", **change,
    }


def _publish_feedback(text, field="comment"):
    from ...._sphinx_feedback._contracts import FeedbackValidationError
    from ...._sphinx_feedback._service._config import load_service_config
    from ...._sphinx_feedback._service._core import PageFeedbackService

    service = PageFeedbackService(load_service_config({}))
    change = {"contributor": {"display_name": text}} if field == "credit" else {"comment": text}
    try:
        service.validate_request(_feedback(**change))
    except FeedbackValidationError as exc:
        return str(exc) if exc.code == "credential_in_text" else ""
    return ""


def _publish_draft(text, field="summary"):
    from ..._hf_spaces_proxy._space import _server as app
    from ..._hf_spaces_proxy._space._utils import _learn_publication as learn

    policy = learn.policy_for_target(
        app.DEFAULT_AI_LEARN_PUBLICATION_TARGETS["github-template-ai"], site_id="docs", mode="stub")
    draft = {"contract": "learn.record-creation-draft.v1", "title": "T", "sections": [{"body": "b"}]}
    draft.update({"summary": text} if field == "summary" else {"sections": [{"id": "a", "body": text}]})
    request = {"contract": learn.PUBLICATION_REQUEST_CONTRACT, "action": "publish",
               "created_at": "2026-01-01T00:00:00Z", "base_revision": "tree-" + "0" * 16, "draft": draft}
    try:
        learn.parse_publication_request(json.dumps(request).encode(), policy)
    except learn.LearnPublicationCredentialError as exc:
        return str(exc)
    return ""


def _publish_learn_feedback(text):
    from ..._hf_spaces_proxy._space import _server as app
    from ..._hf_spaces_proxy._space._utils import _learn_publication as learn

    policy = learn.policy_for_target(
        app.DEFAULT_AI_LEARN_PUBLICATION_TARGETS["github-template-ai"], site_id="docs", mode="stub")
    request = {"contract": learn.PUBLICATION_REQUEST_CONTRACT, "action": "feedback", "comment": text,
               "base_revision": "tree-" + "0" * 16, "subject_id": "topic-a", "section_id": "summary",
               "generation_id": "generation-a", "feedback_id": "feedback-" + "0" * 48, "rating": 1}
    try:
        learn.parse_publication_request(json.dumps(request).encode(), policy)
    except learn.LearnPublicationCredentialError as exc:
        return str(exc)
    return ""


def _apply_in_the_repository(text):
    from ...._sphinx_ai_learn import _publication_request_cli as cli
    from ...._sphinx_ai_learn._schema import LearnValidationError

    try:
        cli.plan_publication_request("no such folder", {"draft": {"sections": [{"body": text}]}})
    except LearnValidationError as exc:
        return str(exc) if "looks like it holds" in str(exc) else ""
    except OSError:
        return ""
    raise AssertionError("a plan without a folder")


def _contribute(text):
    from fastapi import HTTPException

    from ..._hf_spaces_proxy._space import _server as app

    try:
        app._strict_current_contribution_records([{"recordType": "qa", "query": text, "answer": "a"}])
    except HTTPException as exc:
        return exc.detail if "looks like it holds" in str(exc.detail) else ""
    return ""


def _review_an_answer(text):
    from fastapi import HTTPException

    from ..._hf_spaces_proxy._space import _server as app

    payload = {"schemaVersion": 1, "consentFlag": True, "consentVersion": app.FEEDBACK_REVIEW_CONSENT_VERSION,
               "trainingConsentFlag": True, "trainingConsentVersion": app.FEEDBACK_TRAINING_CONSENT_VERSION,
               "query": "q", "answer": "a", "message": text}
    try:
        app._validate_feedback_review_payload(payload)
    except HTTPException as exc:
        return exc.detail if "looks like it holds" in str(exc.detail) else ""
    return ""


ROUTES = {
    "a feedback comment": _publish_feedback,
    "a feedback credit": lambda text: _publish_feedback(text[:80], "credit"),
    "a draft": _publish_draft,
    "a section of a draft": lambda text: _publish_draft(text, "section"),
    "a comment on a section": _publish_learn_feedback,
    "the workflow in the repository": _apply_in_the_repository,
    "a contributed conversation": _contribute,
    "a review of an answer": _review_an_answer,
}


@pytest.mark.parametrize("case", CASES, ids=IDS)
@pytest.mark.parametrize("route", ROUTES)
def test_no_route_publishes_a_credential(route, case):
    name, secret = case
    if route == "a feedback credit" and (len(secret) > 60 or "\n" in secret):
        pytest.skip("longer than a name can be, or refused for its line breaks")
    text = secret if route == "a feedback credit" else f"My settings:\n{secret}\nThey do not work."
    said = ROUTES[route](text)
    assert "looks like it holds" in said and "Nothing was published" in said
    assert _secret_part(name, secret)[:12] not in said


@pytest.mark.parametrize("route", ROUTES)
def test_every_route_accepts_text_about_credentials(route):
    about = [
        *INNOCENT,
        f"A key file starts with -----BEGIN {_KEY}----- and ends with -----END {_KEY}-----.",
        "AWS writes its samples like " + "AKIA" + "IOSFODNN7" + "EXAMPLE.",
    ]
    for text in about:
        assert ROUTES[route](text[:80] if "credit" in route else text) == ""


def test_a_credential_hides_neither_behind_markdown_nor_in_a_name_nor_deep_down():
    from ...._sphinx_feedback._credentials import credential_in, refusal

    token = SAMPLES["github_token"][0]
    assert credential_in(token.replace("_", "\\_")) == ("a GitHub token", "")
    assert credential_in({"x": [{token: 1}]})[0] == "a GitHub token"
    assert credential_in(f"https://example.org/?access_token={token}")[0] == "a GitHub token"
    deep = token
    for _ in range(5000):
        deep = [deep]
    assert credential_in(deep)[0] == "a GitHub token"
    assert "(display name)" in refusal({"contributor": {"display_name": token}})
    assert "<b>" not in refusal({"<b>x</b>": token})
    assert credential_in(None) is None and credential_in({"a": 1, "b": [None, True]}) is None


def test_feedback_stored_before_the_rule_stays_readable():
    """An old comment must not break every later build of the site."""
    from ...._sphinx_feedback import _contracts as contracts

    event = contracts.build_feedback_event(_feedback(comment=SAMPLES["github_token"][0]))
    assert contracts.parse_feedback_event(event) == event


def test_the_three_copies_of_the_rules_are_one_file():
    from .._paths import STACK_ROOT

    copies = [
        STACK_ROOT / "_sphinx_feedback" / "_credentials.py",
        STACK_ROOT / "_sphinx_ai_learn" / "_credentials.py",
        RUNTIME_ROOT / "_hf_spaces_proxy" / "_space" / "_page_feedback" / "_credentials.py",
    ]
    assert len({path.read_bytes() for path in copies}) == 1, "run sync_page_feedback_runtime.py"
