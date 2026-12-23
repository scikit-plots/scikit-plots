"""A place for records that stands in for a platform, for tests of the server.

Only the calls to the platform are replaced. What is asked, in which order and under which
names goes through :class:`RecordStore` itself.
"""
from __future__ import annotations

from dataclasses import fields, replace

from ......_hf_spaces_proxy._space import _server as proxy_app
from ......_hf_spaces_proxy._space._utils import _storage as st


class Keyed(st.StorageTarget):
    """A target with a key that is no secret. The environment stays as it is."""

    token = "server-only-test-token"


def target(word: str) -> Keyed:
    """Return the target that *word* names, with a key."""
    found = st.read_place([word]).target
    return Keyed(**{field.name: getattr(found, field.name) for field in fields(found)})


class Platform(st.RecordStore):
    """A repository in memory. ``status`` is how each of its proposals stands."""

    def __init__(self, place: str = "github:org/repo", *, status: str = "open") -> None:
        super().__init__(st.Place(target(place)))
        self.status = status
        self.calls: list[str] = []
        self.files: dict[str, bytes] = {}
        self.proposed: dict[str, bytes] = {}
        self.fails: st.StorageWriteError | None = None

    async def initialize(self) -> None:
        """Ask nobody."""

    async def _dispatch(self, target, path, content, message):
        self.calls.append("write")
        if self.fails:
            raise self.fails
        self.files[path] = content

    async def _discover_review_target(self, target, *, branch, key, title):
        self.calls.append("discover")

    async def _open_review_target(self, target, *, branch, key, title, path, record_id, content, **_more):
        self.calls.append("open")
        self.proposed[path] = content
        return self._review_receipt(
            target, branch=branch, key=key, review_id="42", review_url="https://example.test/42",
            status=self.status, record_id=record_id, path=path,
        )

    async def _refresh_review_target(self, target, review):
        assert review.review_id == "42"
        return replace(review, status=self.status)

    async def _update_review_target(self, target, *, review, path, content, message):
        self.calls.append("update")
        self.proposed[path] = content

    async def _close_review_target(self, target, review):
        self.calls.append("close")
        self.status = "closed"

    async def _delete_review_branch(self, target, branch):
        self.calls.append("delete branch")

    async def _delete(self, target, path, message):
        self.calls.append("remove")
        return "removed-current-view" if self.files.pop(path, None) or path in self.proposed else "already-absent"

    _delete_hf = _delete_github = _delete_gitlab = _delete_bitbucket = _delete

    def count(self, call: str) -> int:
        """Tell how often *call* was made."""
        return self.calls.count(call)


def use(monkeypatch, *places: Platform, **of_site: Platform) -> None:
    """Give the server these places: the first for every site, the named ones for theirs."""
    stores = st.RecordStores()
    for site_id, store in {**dict(zip([""], places)), **of_site}.items():
        site_id = site_id.replace("_", "-")
        stores._of_site[site_id] = stores._by_place[store.target.id] = store
    monkeypatch.setattr(proxy_app, "_RECORD_STORES", stores)
