"""
Command-line generators for page feedback.

``export``
    Write the events of one site and channel from SQLite stores or other
    event folders into the provider file layout, so a docs build counts
    them with ``feedback_events_dir``.
``init``
    Print a ready-to-paste ``conf.py`` block and the matching service
    environment for one site, after validating them with the same rules the
    build and the service apply.
``check-provider``
    Read-only check of the storage targets the current environment
    configures (credentials, base branch, lookups); writes nothing.

Run as ``python -m scikitplot._externals._sphinx_ext._sphinx_feedback <command>``.

Notes
-----
**User notes.** A store that is a folder of the docs repository needs no
export: the build counts it directly. ``export`` is for the others (SQLite,
a separate review repository); re-running it is safe, and an event already
exported with other content stops it.

**Developer notes.** Only files at ``.../pages/<24 hex>/feedback-<48 hex>.json``
are read, the exact layout the providers write; any other file is ignored
rather than guessed at. Every event file is validated with the durable-event
contract and must sit at the path its content gives; one invalid file stops
the run.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import subprocess  # noqa: S404 - fixed argument vectors
import sys
from pathlib import Path
from typing import Iterable, Sequence

from ._aggregate import iter_event_files, read_event_file
from ._contracts import (
    canonical_event_bytes,
    normalize_channel,
    normalize_site_id,
    page_digest,
    repository_event_bytes,
)
from ._network import (
    NETWORK_POLICIES,
    NetworkPolicyError,
    normalize_origin,
    validate_endpoint_url,
)


def collect_events(
    *,
    site_id: str,
    channel: str,
    directories: Iterable[Path] = (),
    sqlite: Iterable[Path] = (),
) -> tuple[list[dict], int]:
    """
    Load the events of one site and channel from folders and SQLite stores.

    Parameters
    ----------
    site_id, channel : str
        The scope to keep.
    directories : iterable of pathlib.Path
        Folders in the provider layout (see :func:`iter_event_files`).
    sqlite : iterable of pathlib.Path
        SQLite stores written by the ``sqlite`` provider.

    Returns
    -------
    events : list of dict
        Validated events of the scope, in source order.
    skipped : int
        Valid events of another site or channel.

    Raises
    ------
    ValueError
        If a source is missing, or an event file is invalid or misfiled.
    """
    site_id = normalize_site_id(site_id)
    channel = normalize_channel(channel)
    events: list[dict] = []
    skipped = 0
    for root in directories:
        if not Path(root).is_dir():
            raise ValueError(f"event directory does not exist: {root}")
        for path in iter_event_files(Path(root)):
            event = read_event_file(path)
            if event["site_id"] == site_id and event["channel"] == channel:
                events.append(event)
            else:
                skipped += 1
    for database in sqlite:
        if not Path(database).is_file():
            raise ValueError(f"SQLite store does not exist: {database}")
        from ._service._sqlite import SQLiteFeedbackStore  # noqa: PLC0415

        events.extend(
            SQLiteFeedbackStore(Path(database)).events(site_id=site_id, channel=channel)
        )
    return events, skipped


def export_events(events: Iterable[dict], out: Path) -> tuple[int, int]:
    """
    Write events into the provider layout under *out*.

    Parameters
    ----------
    events : iterable of dict
        Validated durable events.
    out : pathlib.Path
        Folder to write; created when missing.

    Returns
    -------
    written : int
        New event files.
    unchanged : int
        Events already stored with the same content.

    Raises
    ------
    ValueError
        If *out*, a folder below it or an event file in it is a symbolic
        link, or a feedback id is already stored with other content.

    Notes
    -----
    **Developer notes.** Files are written as the git providers write them
    (:func:`repository_event_bytes`), each to a temporary file then renamed,
    so a docs build reading *out* never sees a half-written event.
    """
    out = Path(out)
    if out.is_symlink():
        raise ValueError(f"export folder must not be a symbolic link: {out}")
    written = unchanged = 0
    for event in events:
        bucket = page_digest(event["site_id"], event["page_id"])
        target = out / "pages" / bucket / f"{event['feedback']['id']}.json"
        if target.is_symlink():
            raise ValueError(f"export target must not be a symbolic link: {target}")
        data = repository_event_bytes(event)
        if target.exists():
            existing = read_event_file(target)
            if canonical_event_bytes(existing) != canonical_event_bytes(event):
                raise ValueError(
                    f"feedback id {event['feedback']['id']} is already stored with "
                    f"other content: {target}"
                )
            unchanged += 1
            continue
        # A link at pages/ or at the page folder would put the file elsewhere;
        # check before anything is created.
        for folder in (out / "pages", target.parent):
            if folder.is_symlink():
                raise ValueError(f"export target leaves the export folder: {folder}")
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        if partial.is_symlink():
            raise ValueError(f"export target must not be a symbolic link: {partial}")
        if partial.exists():
            partial.unlink()  # left by an interrupted run
        # O_EXCL: never write through a file or link created in between.
        descriptor = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
        os.replace(partial, target)
        written += 1
    return written, unchanged


def _cmd_export(args: argparse.Namespace) -> int:
    if not args.events and not args.sqlite:
        raise ValueError("give at least one --events directory or --sqlite store")
    events, skipped = collect_events(
        site_id=args.site_id,
        channel=args.channel,
        directories=[Path(item) for item in args.events],
        sqlite=[Path(item) for item in args.sqlite],
    )
    written, unchanged = export_events(events, Path(args.out))
    sys.stdout.write(
        f"exported to {args.out}: site_id={args.site_id} channel={args.channel} "
        f"events={len(events)} written={written} unchanged={unchanged} "
        f"other_scope_skipped={skipped}\n"
    )
    return 0


#: Which variable holds the key of a provider, for the generated settings.
_KEY_ENV = {
    "github": "FEEDBACK_GITHUB_TOKEN",
    "gitlab": "FEEDBACK_GITLAB_TOKEN",
    "bitbucket": "FEEDBACK_BITBUCKET_TOKEN",
    "webhook": "FEEDBACK_WEBHOOK_TOKEN",
}


def _place_settings(args: argparse.Namespace) -> list[str]:
    """Return the settings that say where answers are kept, after a check of them."""
    from ._service._config import (  # noqa: PLC0415
        FeedbackServiceConfigError,
        load_service_config,
    )

    env = {"FEEDBACK_SITE": args.site, "FEEDBACK_STORAGE": args.storage}
    if not args.site and not args.storage:
        env["FEEDBACK_STORAGE"] = "sqlite:/srv/feedback/feedback.sqlite3"
    try:
        config = load_service_config(env)
    except FeedbackServiceConfigError as exc:
        raise ValueError(str(exc)) from exc
    lines = [f"{name}={value}" for name, value in env.items() if value]
    lines += [f"# {target.label}" for target in config.all_targets if target.repo]
    for route in config.routes.routes:
        lines += [f"# copy: {store.label}" for store in route.repositories[1:]]
    keys = {_KEY_ENV[t.provider] for t in config.all_targets if t.provider in _KEY_ENV}
    return lines + [
        f"# {name}=...   (secret store, never conf.py)" for name in sorted(keys)
    ]


def _cmd_init(args: argparse.Namespace) -> int:
    site_id = normalize_site_id(args.site_id)
    try:
        endpoint = validate_endpoint_url(args.endpoint, policy=args.policy)
    except NetworkPolicyError as exc:
        raise ValueError(str(exc)) from exc
    conf = [
        "# --- page feedback (generated) ---",
        'extensions += ["scikitplot._externals._sphinx_ext._sphinx_feedback"]',
        "feedback_page_enabled = True",
        f'feedback_site_id = "{site_id}"',
        (
            f'feedback_channel = "{normalize_channel(args.channel)}"'
            if args.channel
            else '# feedback_channel = "dev"  # blank: derived from release (0.5.1 -> 0.5)'
        ),
        f'feedback_endpoint = "{endpoint}"',
    ]
    if args.policy != "strict":
        conf.append(f'feedback_endpoint_policy = "{args.policy}"')
    conf.extend(
        [
            "# The folder with the merged answers, relative to this file: a clone of the",
            "# feedback repository, or a folder of this one. Blank: no counters.",
            'feedback_events_dir = "_feedback/{channel}"',
        ]
    )
    env = [
        "# --- feedback service environment (generated) ---",
        *_place_settings(args),
        f"FEEDBACK_ALLOWED_SITE_IDS={site_id}",
    ]
    if args.site_origin:
        try:
            origin = normalize_origin(args.site_origin, policy=args.policy)
        except NetworkPolicyError as exc:
            raise ValueError(str(exc)) from exc
        env.append(f"FEEDBACK_ALLOWED_ORIGINS={origin}")
    elif not endpoint.startswith("/"):
        env.append(
            "# FEEDBACK_ALLOWED_ORIGINS=https://docs.example.org   "
            "# the docs site's origin; not needed for a same-origin endpoint"
        )
    if args.policy != "strict":
        env.append(f"FEEDBACK_ORIGIN_POLICY={args.policy}")
    if args.format in {"conf", "both"}:
        sys.stdout.write("\n".join(conf) + "\n")
    if args.format == "both":
        sys.stdout.write("\n")
    if args.format in {"env", "both"}:
        sys.stdout.write("\n".join(env) + "\n")
    return 0


_PROBE_BRANCH = "feedback/" + "0" * 48


def _local_target_check(target) -> tuple[str, str]:
    """Check a ``git`` working tree or a ``sqlite`` directory (no writes)."""
    if target.provider == "git":
        if not Path(target.repository_path).is_absolute():
            return "fail", f"not absolute on this system: {target.repository_path}"
        top = subprocess.run(  # noqa: S603 - fixed argv
            [  # noqa: S607
                "git",
                "-C",
                target.repository_path,
                "rev-parse",
                "--show-toplevel",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        same = (
            top.returncode == 0
            and Path(top.stdout.strip()).resolve()
            == Path(target.repository_path).resolve()
        )
        return "ok" if same else "fail", f"git working tree {target.repository_path}"
    parent = Path(target.database).resolve().parent
    return "ok" if parent.is_dir() else "fail", f"sqlite directory {parent}"


async def _forge_check(target, env, *, client) -> tuple[str, str]:
    """Ask a Git platform what a submission asks it, without writing anything."""
    from ._service._bitbucket import bitbucket_ops  # noqa: PLC0415
    from ._service._forge import ProviderWriteError  # noqa: PLC0415
    from ._service._github import GitHubOps  # noqa: PLC0415
    from ._service._gitlab import GitLabOps  # noqa: PLC0415

    token, name = target.resolve_token(env)
    if not token:
        return "fail", "no credential in " + ", ".join(target.token_env)
    forge_ops = {"github": GitHubOps, "gitlab": GitLabOps, "bitbucket": bitbucket_ops}
    ops = forge_ops[target.provider](client=client, target=target, token=token)
    try:
        base = await ops.resolve_base()
        absent = not await ops.branch_exists(_PROBE_BRANCH)
        no_review = await ops.find_review(_PROBE_BRANCH, target.branch) is None
        shapes = getattr(ops, "check_read_shapes", None)
        shape_note = f"; {await shapes(base)}" if shapes is not None else ""
    except ProviderWriteError as exc:
        return "fail", f"{exc.code}: {exc}"
    ok = absent and no_review
    return (
        "ok" if ok else "fail",
        f"{target.provider} {target.repo}@{target.branch} head {base[:12]} "
        f"(credential {name}); lookups "
        + ("work" if ok else "returned unexpected data")
        + shape_note,
    )


async def check_targets(config, env, *, client) -> list[tuple[str, str, str]]:
    """
    Run read-only checks against every place of *config*.

    Parameters
    ----------
    config : FeedbackServiceConfig
        Loaded service configuration.
    env : Mapping[str, str]
        Environment holding the credentials named by ``token_env``.
    client : httpx.AsyncClient
        Transport for forge calls.

    Returns
    -------
    list of (str, str, str)
        ``(target id, "ok" | "fail" | "skip", detail)`` per target. With several
        routes, the id of the route comes before the one of the target.

    Notes
    -----
    Forges (github, gitlab, bitbucket Cloud and Data Center): the credential
    resolves, the base branch resolves, and a branch that cannot exist
    (``feedback/000...``) is reported absent with no review, which exercises
    the lookup calls a submission makes, without writing anything. A forge
    whose operations define ``check_read_shapes`` (Bitbucket Data Center)
    also reads the changes of the base head and checks their shape.
    ``git``: the path is the top of a working tree. ``sqlite``: the
    database's directory exists. ``webhook``/``custom``: skipped, since any
    call would deliver or store. Copies: skipped, since the service has no key for
    them; the main repository fills them and says when it could not.
    """
    results: list[tuple[str, str, str]] = []
    routes = config.routes.routes if config.routes else ()
    for route, (route_id, targets) in zip(routes, config.route_probes):
        before = f"{route_id}/" if len(routes) > 1 else ""
        for target in targets:
            if target.provider in {"github", "gitlab", "bitbucket"}:
                found = await _forge_check(target, env, client=client)
            elif target.provider in {"git", "sqlite"}:
                found = await asyncio.to_thread(_local_target_check, target)
            else:
                found = "skip", f"{target.provider}: no read-only check exists"
            results.append((before + target.id, *found))
        results += [
            (f"{before}copy", "skip", f"{store.label}: filled by the main repository")
            for store in route.repositories[1:]
        ]
    return results


def _cmd_check_provider(args: argparse.Namespace) -> int:
    import os  # noqa: PLC0415

    import httpx  # noqa: PLC0415

    from ._service._config import (  # noqa: PLC0415
        FeedbackServiceConfigError,
        load_service_config,
    )

    try:
        config = load_service_config(os.environ)
    except FeedbackServiceConfigError as exc:
        raise ValueError(str(exc)) from exc

    async def run():
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=False) as client:
            return await check_targets(config, os.environ, client=client)

    results = asyncio.run(run())
    for target_id, status, detail in results:
        sys.stdout.write(f"{status:4} {target_id}: {detail}\n")
    return 1 if any(status == "fail" for _id, status, _d in results) else 0


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser (exposed for documentation and tests)."""
    parser = argparse.ArgumentParser(
        prog="python -m scikitplot._externals._sphinx_ext._sphinx_feedback",
        description="Page-feedback generators.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser(
        "export",
        help="write one site's and channel's events as event files for the build",
    )
    export.add_argument("--site-id", required=True)
    export.add_argument("--channel", required=True, help="docs channel (dev, 0.5, ...)")
    export.add_argument(
        "--out", required=True, help="folder a site's feedback_events_dir names"
    )
    export.add_argument(
        "--events",
        action="append",
        default=[],
        metavar="DIR",
        help="folder holding provider event files (repeatable)",
    )
    export.add_argument(
        "--sqlite",
        action="append",
        default=[],
        metavar="DB",
        help="SQLite store (repeatable)",
    )
    export.set_defaults(func=_cmd_export)
    init = commands.add_parser("init", help="print conf.py and service settings")
    init.add_argument("--site-id", required=True)
    init.add_argument(
        "--channel",
        default="",
        help="fixed docs channel for a site that is not versioned (default: from release)",
    )
    init.add_argument(
        "--endpoint",
        required=True,
        help="https URL, intranet URL, or same-origin path such as /v1/feedback",
    )
    init.add_argument("--policy", choices=NETWORK_POLICIES, default="strict")
    init.add_argument(
        "--site",
        default="",
        metavar="ADDRESS",
        help="the repository of the site, such as https://github.com/lab/course",
    )
    init.add_argument(
        "--storage",
        default="",
        metavar="PLACES",
        help="where answers are kept: github, sqlite:FILE, a folder, an address; "
        "more after a comma are copies (default: the platform of --site, else sqlite)",
    )
    init.add_argument(
        "--site-origin",
        default="",
        help="the docs site's origin, for the service CORS allowlist",
    )
    init.add_argument("--format", choices=("conf", "env", "both"), default="both")
    init.set_defaults(func=_cmd_init)
    check = commands.add_parser(
        "check-provider",
        help="read-only check of the storage targets in the environment",
    )
    check.set_defaults(func=_cmd_check_provider)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI; return a process exit status (0 ok, 2 usage/input error)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ValueError as exc:
        sys.stderr.write(f"error: {exc}" + "\n")
        return 2


__all__ = ["build_parser", "collect_events", "export_events", "main"]
