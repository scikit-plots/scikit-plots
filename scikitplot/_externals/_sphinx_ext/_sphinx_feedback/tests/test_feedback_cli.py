"""Generators: event export for the build, and conf/env snippets."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from .._aggregate import count_event_files
from .._cli import export_events, main
from .._config import resolve_events_dir, validate_config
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


def test_export_writes_one_scope_in_the_layout_the_build_counts(tmp_path, capsys):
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
    out = tmp_path / "docs" / "_feedback" / "dev"
    argv = [
        "export",
        "--site-id", "scikit-plots",
        "--channel", "dev",
        "--out", str(out),
        "--events", str(events_root),
        "--sqlite", str(tmp_path / "f.sqlite3"),
    ]
    assert main(argv) == 0
    assert "events=3 written=3 unchanged=0 other_scope_skipped=2" in capsys.readouterr().out
    # The exported files are exactly what a provider writes.
    first = _event("scikit-plots", "index", "1", 1)
    exported = out / "pages" / page_digest("scikit-plots", "index") / f"{first['feedback']['id']}.json"
    assert exported.read_bytes() == repository_event_bytes(first)
    counted = count_event_files(out, site_id="scikit-plots", channel="dev")
    assert counted.pages["index"]["count"] == 2
    assert counted.pages["api"]["neutral_count"] == 1
    # Running it again changes nothing.
    assert main(argv) == 0
    assert "written=0 unchanged=3" in capsys.readouterr().out


def test_export_refuses_an_id_already_exported_with_other_content(tmp_path, capsys):
    out = tmp_path / "out"
    first = _event("docs", "index", "5", 1)
    export_events([first], out)
    changed = _event("docs", "index", "5", -1)
    root = tmp_path / "events"
    _write_event(root, changed)
    status = main(["export", "--site-id", "docs", "--channel", "dev", "--out", str(out), "--events", str(root / "feedback")])
    assert status == 2
    assert "already stored with other content" in capsys.readouterr().err


def test_export_refuses_a_corrupt_event_file(tmp_path, capsys):
    root = tmp_path / "events"
    bad = root / "pages" / ("a" * 24)
    bad.mkdir(parents=True)
    (bad / ("feedback-" + "6" * 48 + ".json")).write_text('{"not": "an event"}', "utf-8")
    status = main(["export", "--site-id", "docs", "--channel", "dev", "--out", str(tmp_path / "x"), "--events", str(root)])
    assert status == 2
    assert "invalid feedback event file" in capsys.readouterr().err


def test_export_needs_a_source(tmp_path, capsys):
    status = main(["export", "--site-id", "docs", "--channel", "dev", "--out", str(tmp_path / "x")])
    assert status == 2
    assert "at least one --events" in capsys.readouterr().err


def test_export_does_not_write_through_a_link_below_the_folder(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    try:
        (out / "pages").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not permitted here")
    with pytest.raises(ValueError, match="leaves the export folder"):
        export_events([_event("docs", "index", "5", 1)], out)
    assert not any(outside.rglob("*"))


def test_export_does_not_write_through_a_planted_partial_link(tmp_path):
    out = tmp_path / "out"
    item = _event("docs", "index", "5", 1)
    folder = out / "pages" / page_digest("docs", "index")
    folder.mkdir(parents=True)
    victim = tmp_path / "victim"
    try:
        (folder / f"{item['feedback']['id']}.json.partial").symlink_to(victim)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not permitted here")
    with pytest.raises(ValueError, match="symbolic link"):
        export_events([item], out)
    assert not victim.exists()


def test_export_replaces_a_partial_file_left_by_an_interrupted_run(tmp_path):
    out = tmp_path / "out"
    item = _event("docs", "index", "5", 1)
    folder = out / "pages" / page_digest("docs", "index")
    folder.mkdir(parents=True)
    (folder / f"{item['feedback']['id']}.json.partial").write_bytes(b"half")
    assert export_events([item], out) == (1, 0)
    assert (folder / f"{item['feedback']['id']}.json").read_bytes() == repository_event_bytes(item)
    assert not (folder / f"{item['feedback']['id']}.json.partial").exists()


def test_export_refuses_a_linked_output_folder(tmp_path):
    (tmp_path / "real").mkdir()
    link = tmp_path / "link"
    try:
        link.symlink_to(tmp_path / "real", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not permitted here")
    with pytest.raises(ValueError, match="symbolic link"):
        export_events([_event("docs", "index", "5", 1)], link)


def test_init_prints_settings_the_build_accepts(capsys):
    assert (
        main(
            [
                "init",
                "--site-id", "intranet-docs",
                "--endpoint", "http://feedback.internal:8080/v1/feedback",
                "--policy", "private-network",
                "--storage", "/srv/feedback",
                "--site-origin", "http://docs.internal:8000",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "FEEDBACK_STORAGE=/srv/feedback" in out
    assert "FEEDBACK_ORIGIN_POLICY=private-network" in out
    assert "FEEDBACK_ALLOWED_ORIGINS=http://docs.internal:8000" in out
    namespace: dict = {"extensions": []}
    conf = out.split("\n\n")[0]
    exec(conf, namespace)  # noqa: S102 - generated, test-local text
    values = {k: v for k, v in namespace.items() if k.startswith("feedback_")}
    # Sphinx always sets ``release``; the blank channel is derived from it.
    normalized = validate_config(SimpleNamespace(release="1.2.0", **values))
    assert normalized["endpoint"] == "http://feedback.internal:8080/v1/feedback"
    assert normalized["channel"] == "1.2"


def test_init_needs_only_the_address_of_the_site(capsys):
    """It names the repositories that a person has to create, and the key to set."""
    assert main(["init", "--site-id", "course", "--endpoint", "/v1/feedback",
                 "--site", "https://gitlab.com/lab/course", "--storage", "gitlab, github", "--format", "env"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "# --- feedback service environment (generated) ---",
        "FEEDBACK_SITE=https://gitlab.com/lab/course",
        "FEEDBACK_STORAGE=gitlab, github",
        "# GitLab: lab/course-feedback",
        "# copy: GitHub: lab/course-feedback-backup",
        "# FEEDBACK_GITLAB_TOKEN=...   (secret store, never conf.py)",
        "FEEDBACK_ALLOWED_SITE_IDS=course",
    ]
    assert main(["init", "--site-id", "course", "--endpoint", "/v1/feedback", "--site", "https://github.com/lab/course"]) == 0
    assert "# GitHub: lab/course-feedback\n" in capsys.readouterr().out
    assert main(["init", "--site-id", "course", "--endpoint", "/v1/feedback", "--storage", "github"]) == 2
    assert "give its address as 'site'" in capsys.readouterr().err


def test_init_writes_a_fixed_channel_that_the_build_accepts(capsys):
    assert main(["init", "--site-id", "docs", "--channel", "latest",
                 "--endpoint", "https://feedback.example.org/v1/feedback"]) == 0
    namespace: dict = {"extensions": []}
    exec(capsys.readouterr().out.split("\n\n")[0], namespace)  # noqa: S102 - generated text
    values = {k: v for k, v in namespace.items() if k.startswith("feedback_")}
    assert validate_config(SimpleNamespace(release="", **values))["channel"] == "latest"
    folder = resolve_events_dir(
        values["feedback_events_dir"], site_id="docs", channel="latest", source_root="/src"
    )
    assert folder is not None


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
    routes = [
        {"id": "docs", "site_id": "docs", "channels": ["*"],
         "storage": [f"gitlab:{GitLabFake.project}", "github:lab/backup", "https://h.example/x"]},
        {"id": "learn", "site_id": "learn", "channels": ["*"], "storage": f"bitbucket:{BitbucketFake.project}"},
    ]
    file = tmp_path / "routes.json"
    file.write_text(json.dumps({"contract": "page.feedback-routes.v1", "routes": routes}), encoding="utf-8")
    env = {
        "FEEDBACK_ROUTES_FILE": str(file),
        "FEEDBACK_GITLAB_TOKEN": "t",
        "FEEDBACK_BITBUCKET_TOKEN": "t",
    }

    def route(request):
        return (gitlab if request.url.host == "gitlab.com" else bitbucket)(request)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(route)) as client:
            return await check_targets(load_service_config(env), env, client=client)

    results = asyncio.run(run())
    assert [(r[0], r[1]) for r in results] == [
        ("docs/gitlab", "ok"), ("docs/webhook", "skip"), ("docs/copy", "skip"), ("learn/bitbucket", "ok")]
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
        "FEEDBACK_STORAGE": json.dumps(targets),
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
