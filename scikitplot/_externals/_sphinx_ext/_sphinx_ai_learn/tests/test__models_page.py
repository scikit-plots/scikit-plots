"""The ``ai-learn-models`` page: configuration rows and the live-catalog rows."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from .._models_page import configuration_rows

NODE = shutil.which("node")
SCRIPT = Path(__file__).resolve().parents[1] / "_static" / "models-page.js"


def test_no_runtime_says_so():
    assert configuration_rows(runtime="none") == [("Runtime", "none: this site makes no AI requests")]


def test_endpoint_runtime_lists_the_proxy_models_and_stub_setting():
    rows = dict(
        configuration_rows(
            runtime="endpoint",
            endpoint={"base": "https://p.example.org", "models": ["org/a", "org/b"], "stub_models": False},
        )
    )
    assert rows["Proxy"] == "https://p.example.org"
    assert rows["Models"] == "org/a, org/b"
    assert rows["Stub models"] == "not offered"
    assert rows["Keys"] == "held by the proxy; this site holds none"


def test_stub_only_endpoint_runtime_names_what_the_proxy_offers():
    rows = dict(
        configuration_rows(
            runtime="endpoint",
            endpoint={"base": "https://p.example.org", "models": [], "stub_models": True},
        )
    )
    assert rows["Models"] == "the text models the proxy advertises"
    assert rows["Stub models"].startswith("offered (test backends")


def test_assistant_runtime_names_profiles_falling_back_to_their_key():
    rows = dict(
        configuration_rows(
            runtime="assistant",
            assistant_models=[{"id": "m1", "label": "Model one"}, {"id": "m2"}, "plain", {}, 7],
            assistant_profiles={"zeta": {"base": "https://z"}, "alpha": {"label": "Alpha proxy"}},
            assistant_stub_models=False,
        )
    )
    assert rows["Endpoint profiles"] == "Alpha proxy, zeta"
    assert rows["Models"] == "Model one, m2, plain"
    assert rows["Stub models"] == "not offered"


def test_assistant_runtime_without_profiles_or_models():
    rows = dict(configuration_rows(runtime="assistant"))
    assert rows["Endpoint profiles"] == "none configured" and rows["Models"] == "none listed"
    assert rows["Stub models"].startswith("offered")


def test_long_model_lists_are_capped():
    rows = dict(
        configuration_rows(
            runtime="endpoint",
            endpoint={"base": "https://p", "models": [f"m{i}" for i in range(40)]},
        )
    )
    assert rows["Models"].endswith("m31 (and 8 more)")


def test_rows_are_deterministic():
    kwargs = {
        "runtime": "assistant",
        "assistant_profiles": {"b": {}, "a": {}},
        "assistant_models": ["x"],
    }
    assert configuration_rows(**kwargs) == configuration_rows(**kwargs)


HARNESS = r"""
const fs = require('node:fs'), vm = require('node:vm');
const window = {};
const context = {window, Object, Array, String};
vm.createContext(context);
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), context);
process.stdout.write(JSON.stringify(window.AI_LEARN_MODELS_PAGE.catalogRows(JSON.parse(process.argv[2]))));
"""


def catalog_rows(packet):
    result = subprocess.run(
        [NODE, "-e", HARNESS, str(SCRIPT), json.dumps(packet)],
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.skipif(NODE is None, reason="needs Node.js")
def test_live_rows_mark_test_backends_and_unavailable_modalities():
    packet = {
        "generation_catalog": {
            "contract": "scikitplot-generation-catalog-v1",
            "modalities": [
                {
                    "modality": "text",
                    "state": "live",
                    "reason": "routed-models",
                    "backends": [
                        {"id": "org/a", "execution": "live"},
                        {"id": "stub/echo", "execution": "test"},
                        {"id": "", "execution": "live"},
                        {"execution": "live"},
                    ],
                },
                {"modality": "image", "state": "unavailable", "reason": "no-image-renderer", "backends": []},
                {"state": "live"},
            ],
        }
    }
    assert catalog_rows(packet) == [
        {"modality": "text", "state": "live", "backends": "org/a, stub/echo (test)", "reason": "routed-models"},
        {"modality": "image", "state": "unavailable", "backends": "—", "reason": "no-image-renderer"},
    ]


@pytest.mark.skipif(NODE is None, reason="needs Node.js")
@pytest.mark.parametrize(
    "packet",
    [None, {}, {"generation_catalog": {"contract": "other", "modalities": []}}, {"generation_catalog": []}],
)
def test_live_rows_refuse_a_packet_without_the_catalog_contract(packet):
    assert catalog_rows(packet) is None


def test_a_single_string_assistant_model_is_listed():
    rows = dict(configuration_rows(runtime="assistant", assistant_models="gpt-4o"))
    assert rows["Models"] == "gpt-4o"
