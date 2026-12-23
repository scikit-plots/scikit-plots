"""
Start the real AI proxy for ``docs_stack_ui.py``, cut off from the internet.

The proxy is the one of this checkout. Its AI provider and its GitHub are
``provider.py`` on this computer; page feedback goes to a local SQLite file.
"""

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

work, provider = Path(os.environ["DOCS_STACK_WORK"]), os.environ["DOCS_STACK_PROVIDER"]
if not os.environ.get("HTTPS_PROXY", "").startswith("http://127.0.0.1:"):
    sys.exit("refusing to start: this proxy could reach the internet")

origin = os.environ["DOCS_STACK_ORIGIN"]
(work / "profiles.json").write_text(json.dumps({
    "contract": "proxy.site-profiles.v1",
    "endpoints": [
        {"id": "demo", "provider": "nebius", "url": f"{provider}/v1/chat/completions",
         "token_env": None, "catalog": "live", "label": "Demo AI"},
        {"id": "empty", "provider": "openai", "url": f"{provider}/empty/v1/chat/completions",
         "token_env": None, "catalog": "live", "label": "Empty AI"},
    ],
    "profiles": [{
        "site_id": "scikit-plots", "origins": [origin], "local_dev": True,
        "features": ["learn", "assistant", "feedback"], "endpoints": ["demo", "empty"],
        "capabilities": {"learn_publication": {"target": "github-template-ai"},
                         "feedback": {"routes": ["local"]}},
    }],
}), encoding="utf-8")
(work / "routes.json").write_text(json.dumps({
    "contract": "page.feedback-routes.v1",
    "routes": [{"id": "local", "site_id": "scikit-plots", "channels": ["*"], "storage": [{
        "id": "local", "label": "Local test", "authority": "feedback", "provider": "sqlite",
        "role": "primary", "database": str(work / "feedback.sqlite3")}]}],
}), encoding="utf-8")
os.environ.update({
    "SITE_PROFILES_FILE": str(work / "profiles.json"), "FEEDBACK_ROUTES_FILE": str(work / "routes.json"),
    "FEEDBACK_REVIEW_MODE": "sqlite", "LOCAL_DEV_ORIGINS": origin, "PAID_ACCESS_MODE": "open", "PAID_REQUESTS_PER_DAY": "5000",
    "CHAT_RATE_LIMIT_PER_HOUR": "5000", "DOCUMENT_GENERATION_RATE_LIMIT_PER_HOUR": "5000",
    "AI_LEARN_PUBLICATION_MODE": "github", "AI_LEARN_GITHUB_TOKEN": "github" + "_pat_local_test",
    "AI_LEARN_PUBLICATION_RATE_LIMIT_PER_HOUR": "500",
})

import uvicorn  # noqa: E402
from _space import _server  # noqa: E402
from _space._utils import _own_key  # noqa: E402

# The reader's own keys: every known provider is the one on this computer.
_own_key.PROVIDERS.update({
    name: replace(row, url=f"{provider}/own/{name}/v1/chat/completions") for name, row in _own_key.PROVIDERS.items()})
for kind, maker in _server.OWN_KEY_MEDIA.items():
    path = {"image": "images/generations", "speech": "audio/speech", "video": "videos"}[kind]
    maker.providers.update({
        name: replace(row, models_url=None, url=f"{provider}/own/{name}/v1/" + (
            "interactions" if name == "gemini" else path))
        for name, row in maker.providers.items()})
_server._learn_publication_workflow_api_url = lambda policy: f"{provider}/repos/{policy.repository}"


@_server.app.post("/test/forget")
async def forget():
    """Let the next case start with providers that never refused anything."""
    _server._REFUSALS = type(_server._REFUSALS)()
    return {}


uvicorn.run(_server.app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
