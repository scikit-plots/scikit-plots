"""Generators: snapshot from reviewed events, and conf/env snippets."""

from __future__ import annotations

import json
from types import SimpleNamespace

from .._cli import main
from .._config import validate_config
from .._contracts import (
    build_feedback_event,
    feedback_event_request_hash,
    page_digest,
    repository_event_bytes,
)
from .._service._sqlite import SQLiteFeedbackStore


def _event(site, page, digit, rating, channel="dev"):
    return build_feedback_event(
        {
            "contract": "page.feedback-request.v2",
            "channel": channel,
            "action": "submit",
            "site_id": site,
            "page_id": page,
            "feedback_id": "feedback-" + digit * 48,
            "rating": rating,
            "mode": "quick" if rating in (-1, 1) else "detailed",
            "contributor": {"display_name": ""},
        }
    )


def _write_event(root, event):
    folder = root / "feedback" / "pages" / page_digest(event["site_id"], event["page_id"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{event['feedback']['id']}.json").write_bytes(repository_event_bytes(event))


def test_aggregate_reads_provider_layout_and_sqlite_and_skips_other_sites(tmp_path, capsys):
    events_root = tmp_path / "review-repo"
    _write_event(events_root, _event("scikit-plots", "index", "1", 1))
    _write_event(events_root, _event("scikit-plots", "index", "2", -1))
    _write_event(events_root, _event("scikit-plots-learn", "index", "3", 1))
    _write_event(events_root, _event("scikit-plots", "index", "7", 1, channel="0.5"))
    (events_root / "feedback" / "unrelated.json").write_text("{}", encoding="utf-8")
    store = SQLiteFeedbackStore(tmp_path / "f.sqlite3")
    extra = _event("scikit-plots", "api", "4", 0)
    store.put(
        feedback_id=extra["feedback"]["id"],
        request_hash=feedback_event_request_hash(extra),
        event=extra,
    )
    out = tmp_path / "docs" / "_feedback" / "aggregate.json"
    status = main(
        [
            "aggregate",
            "--site-id", "scikit-plots",
            "--channel", "dev",
            "--out", str(out),
            "--events", str(events_root),
            "--sqlite", str(tmp_path / "f.sqlite3"),
            "--complete",
        ]
    )
    assert status == 0
    snapshot = json.loads(out.read_text(encoding="utf-8"))
    assert snapshot["complete"] is True
    assert (snapshot["site_id"], snapshot["channel"]) == ("scikit-plots", "dev")
    # The 0.5 rating on the same page is read but not counted for dev.
    assert snapshot["pages"]["index"]["count"] == 2
    assert snapshot["pages"]["api"]["neutral_count"] == 1
    out_text = capsys.readouterr().out
    assert "channel=dev events=4 counted=3" in out_text
    assert "other_sites_skipped=1" in out_text


def test_aggregate_is_partial_unless_certified(tmp_path):
    root = tmp_path / "events"
    _write_event(root, _event("docs", "index", "5", 1))
    out = tmp_path / "agg.json"
    assert main(["aggregate", "--site-id", "docs", "--channel", "dev", "--out", str(out), "--events", str(root)]) == 0
    assert "complete" not in json.loads(out.read_text(encoding="utf-8"))


def test_aggregate_refuses_a_corrupt_event_file(tmp_path, capsys):
    root = tmp_path / "events"
    bad = root / "pages" / ("a" * 24)
    bad.mkdir(parents=True)
    (bad / ("feedback-" + "6" * 48 + ".json")).write_text('{"not": "an event"}', "utf-8")
    status = main(["aggregate", "--site-id", "docs", "--channel", "dev", "--out", str(tmp_path / "x.json"), "--events", str(root)])
    assert status == 2
    assert "invalid feedback event file" in capsys.readouterr().err


def test_init_prints_settings_the_build_accepts(capsys):
    assert (
        main(
            [
                "init",
                "--site-id", "intranet-docs",
                "--endpoint", "http://feedback.internal:8080/v1/feedback",
                "--policy", "private-network",
                "--mode", "local",
                "--site-origin", "http://docs.internal:8000",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "FEEDBACK_ORIGIN_POLICY=private-network" in out
    assert "FEEDBACK_ALLOWED_ORIGINS=http://docs.internal:8000" in out
    namespace: dict = {"extensions": []}
    conf = out.split("\n\n")[0]
    exec(conf, namespace)  # noqa: S102 - generated, test-local text
    values = {k: v for k, v in namespace.items() if k.startswith("feedback_")}
    values["feedback_aggregate_file"] = ""
    # Sphinx always sets ``release``; the blank channel is derived from it.
    normalized = validate_config(SimpleNamespace(release="1.2.0", **values))
    assert normalized["endpoint"] == "http://feedback.internal:8080/v1/feedback"
    assert normalized["channel"] == "1.2"


def test_init_writes_a_fixed_channel_that_the_build_accepts(capsys):
    assert main(["init", "--site-id", "docs", "--channel", "latest",
                 "--endpoint", "https://feedback.example.org/v1/feedback"]) == 0
    namespace: dict = {"extensions": []}
    exec(capsys.readouterr().out.split("\n\n")[0], namespace)  # noqa: S102 - generated text
    values = {k: v for k, v in namespace.items() if k.startswith("feedback_")}
    values["feedback_aggregate_file"] = ""
    assert validate_config(SimpleNamespace(release="", **values))["channel"] == "latest"


def test_init_refuses_an_invalid_channel(capsys):
    status = main(["init", "--site-id", "docs", "--channel", "Latest",
                   "--endpoint", "https://feedback.example.org/v1/feedback"])
    assert status == 2
    assert "channel" in capsys.readouterr().err


def test_init_refuses_an_endpoint_the_policy_forbids(capsys):
    status = main(["init", "--site-id", "docs", "--endpoint", "http://feedback.internal/v1"])
    assert status == 2
    assert "private-network" in capsys.readouterr().err


def test_check_provider_runs_read_only_lookups_against_each_forge(tmp_path):
    import asyncio  # noqa: PLC0415

    import httpx  # noqa: PLC0415

    from .._cli import check_targets  # noqa: PLC0415
    from .._service._config import load_service_config  # noqa: PLC0415
    from .test_forge_providers import BitbucketFake, GitLabFake, Repo  # noqa: PLC0415

    gitlab_repo, bitbucket_repo = Repo(), Repo()
    gitlab, bitbucket = GitLabFake(gitlab_repo), BitbucketFake(bitbucket_repo)
    targets = [
        {"id": "gl", "provider": "gitlab", "role": "primary", "repo": GitLabFake.project},
        {"id": "bb", "provider": "bitbucket", "role": "mirror", "repo": BitbucketFake.project},
        {"id": "hook", "provider": "webhook", "role": "mirror", "url": "https://h.example/x"},
    ]
    env = {
        "FEEDBACK_REVIEW_MODE": "provider-pr",
        "FEEDBACK_STORAGE_TARGETS": json.dumps(targets),
        "FEEDBACK_GITLAB_TOKEN": "t",
        "FEEDBACK_BITBUCKET_TOKEN": "t",
    }

    def route(request):
        return (gitlab if request.url.host == "gitlab.com" else bitbucket)(request)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(route)) as client:
            return await check_targets(load_service_config(env), env, client=client)

    results = asyncio.run(run())
    assert [(r[0], r[1]) for r in results] == [("gl", "ok"), ("bb", "ok"), ("hook", "skip")]
    writes = [c for c in gitlab.calls + bitbucket.calls if c[0] != "GET"]
    assert writes == []


def test_check_provider_checks_bitbucket_data_center_read_only():
    import asyncio  # noqa: PLC0415

    import httpx  # noqa: PLC0415

    from .._cli import check_targets  # noqa: PLC0415
    from .._service._config import load_service_config  # noqa: PLC0415
    from .test_forge_providers import DC_API, BitbucketDataCenterFake, Repo  # noqa: PLC0415

    repo = Repo()
    repo.commit("main", {"docs/index.md": b"x"})
    targets = [
        {"id": "dc", "provider": "bitbucket", "role": "primary",
         "repo": BitbucketDataCenterFake.project, "api_url": DC_API},
    ]
    env = {
        "FEEDBACK_REVIEW_MODE": "provider-pr",
        "FEEDBACK_STORAGE_TARGETS": json.dumps(targets),
        "FEEDBACK_BITBUCKET_TOKEN": "server-only",
    }

    def check(fake):
        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(fake)) as client:
                return await check_targets(load_service_config(env), env, client=client)

        return asyncio.run(run())

    fake = BitbucketDataCenterFake(repo)
    [(target_id, status, detail)] = check(fake)
    assert (target_id, status) == ("dc", "ok")
    assert "1 change entry of the base head read" in detail
    assert {method for method, _route in fake.calls} == {"GET"}

    class Unshaped(BitbucketDataCenterFake):
        def __call__(self, request):
            response = super().__call__(request)
            if request.url.path.endswith("/changes"):
                body = json.loads(response.content)
                for value in body["values"]:
                    del value["path"]["components"]
                return httpx.Response(200, json=body)
            return response

    [(_id, status, detail)] = check(Unshaped(repo))
    assert status == "fail"
    assert detail.startswith("provider_shape_unexpected")
