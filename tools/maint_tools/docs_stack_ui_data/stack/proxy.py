"""
Start the real AI proxy for ``docs_stack_ui.py``, cut off from the internet.

The proxy is the one of this checkout. Its AI provider and its GitHub are
``provider.py`` on this computer; page feedback goes to a local SQLite file, and
contributions and ratings are reviewed in the memory of this program.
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
    "routes": [{"id": "local", "site_id": "scikit-plots", "channels": ["*"],
                "storage": f"sqlite:{work / 'feedback.sqlite3'}"}],
}), encoding="utf-8")
os.environ.update({
    "SITE_PROFILES_FILE": str(work / "profiles.json"), "FEEDBACK_ROUTES_FILE": str(work / "routes.json"),
    "LOCAL_DEV_ORIGINS": origin, "PAID_ACCESS_MODE": "open", "PAID_REQUESTS_PER_DAY": "5000",
    "CHAT_RATE_LIMIT_PER_HOUR": "5000", "DOCUMENT_GENERATION_RATE_LIMIT_PER_HOUR": "5000",
    "AI_LEARN_PUBLICATION_MODE": "github", "AI_LEARN_GITHUB_TOKEN": "github" + "_pat_local_test",
    "AI_LEARN_PUBLICATION_RATE_LIMIT_PER_HOUR": "500", "CONTRIBUTION_RATE_LIMIT_PER_HOUR": "500",
    "DOCS_STACK_REVIEW_TOKEN": "local-test",
})

import uvicorn  # noqa: E402
from _space import _server  # noqa: E402
from _space._utils import _own_key, _storage  # noqa: E402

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


class _Reviews:
    """The repository in which contributions and ratings are reviewed, in memory."""

    primary = _storage.StorageTarget(
        id="github-primary", label="github", provider="github", role="primary",
        repo="org/repo", token_env="DOCS_STACK_REVIEW_TOKEN")

    def __init__(self):
        self.rows = {}

    async def _get(self, receipt_id, **_hints):
        row = self.rows.get(receipt_id)
        return row and _storage.ReviewReceipt(
            provider="github", target_id=self.primary.id, repo=self.primary.repo, base_branch="main",
            review_branch=_storage.review_branch_for(receipt_id), review_key=_storage.review_key_for(receipt_id),
            review_id=str(row["number"]), review_url="", status=row["status"],
            record_id=_storage.record_id_for(row["content"]),
            path=_storage.review_record_path(self.primary, receipt_id, 0.0))

    async def _open(self, *, receipt_id, content, **_hints):
        self.rows.setdefault(receipt_id, {"number": len(self.rows) + 1, "status": "open", "content": content})
        return await self._get(receipt_id)

    async def _open_or_replace(self, *, receipt_id, content, **_hints):
        """Open a review with this text, or bring the text into the one that is there."""
        review = await self._get(receipt_id)
        if review:
            _storage.StorageCoordinator._refuse_ended_review(review)
            return await self._update(receipt_id=receipt_id, content=content)
        return await self._open(receipt_id=receipt_id, content=content)

    async def _update(self, *, receipt_id, content, **_hints):
        self.rows[receipt_id]["content"] = content
        return await self._get(receipt_id)

    async def _close(self, receipt_id, **_hints):
        self.rows[receipt_id]["status"] = "closed"
        return "closed"

    async def _nothing(self, *_paths, **_hints):
        return {}

    open_contribution_review, open_feedback_review = _open_or_replace, _open
    update_contribution_review = update_feedback_review = _update
    get_contribution_review = get_feedback_review = _get
    close_contribution_review = close_feedback_review = _close
    initialize = close = remove_current_view = _nothing

    def set_client(self, _client):
        """Need no connection."""

    def manifest(self):
        """Name no repository."""
        return {"targets": []}

    def primary_ready(self):
        """Be there from the start."""
        return True


_server._STORAGE = _Reviews()


@_server.app.post("/test/forget")
async def forget():
    """Let the next case start with providers that never refused anything."""
    _server._REFUSALS = type(_server._REFUSALS)()
    return await paid_models("on")


@_server.app.post("/test/paid-models/{state}")
async def paid_models(state: str):
    """Do what the owner of a site can do: pause everything that costs money, or open it."""
    gate = _server._PAID_ACCESS
    _server._PAID_ACCESS = type(gate)(replace(gate.settings, mode="open" if state == "on" else "window"))
    return {}


uvicorn.run(_server.app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
