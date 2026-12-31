"""
Tests for the GHCR step of ``ci_docker_registry_cleaner.yml``.

The shell of the step is taken from the workflow file and run against a fake
``curl`` that keeps the package versions in a JSON file, so no network and no
token is needed.

Notes
-----
One multi-arch tag is five GHCR versions: the tagged index, a manifest per
platform and an attestation per platform. Only the index has a tag.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

WORKFLOW = Path(
    os.environ.get("CLEANER_WORKFLOW")
    or Path(__file__).resolve().parents[2]
    / "workflows"
    / "ci_docker_registry_cleaner.yml"
)
OLD = "2026-12-01T16:00:00Z"
NEW = "2026-12-31T01:00:00Z"

FAKE_CURL = """\
#!{python}
import json, os, re, sys
path = os.environ["FAKE_STATE"]
state = json.load(open(path))
args = sys.argv[1:]
url = next(a for a in args if a.startswith("https://"))
if "ghcr.io/token" in url:
    print(json.dumps({{"token": "t"}}))
elif "/manifests/" in url:
    digest = url.rsplit("/", 1)[1]
    if digest in state["unreadable"]:
        sys.exit(22)
    print(json.dumps(state["manifests"][digest]))
elif "DELETE" in args:
    vid = int(url.rsplit("/", 1)[1])
    if vid in state["undeletable"]:
        print('{{"message":"no"}}\\n400', end="")
    else:
        state["versions"] = [v for v in state["versions"] if v["id"] != vid]
        json.dump(state, open(path, "w"))
        print("\\n204", end="")
else:
    page = int(re.search(r"[?&]page=(\\d+)", url).group(1))
    print(json.dumps(state["versions"][(page - 1) * 100 : page * 100]))
"""


def step_script() -> str:
    """Return the shell of the GHCR step, read without a YAML package."""
    text = WORKFLOW.read_text(encoding="utf-8")
    step = text[text.index("id: cleanup_ghcr") :]
    body = re.search(r"^        run: \|\n((?:          .*\n|\s*\n)+)", step, re.M)
    return textwrap.dedent(body.group(1))


class Registry:
    """A fake package; versions are listed newest first, as GitHub does."""

    def __init__(self):
        self.versions = []
        self.manifests = {}
        self.unreadable = []
        self.undeletable = []

    def add(self, tags=(), updated=OLD, children=()):
        vid = len(self.versions) + 1
        digest = f"sha256:{vid:064x}"
        self.versions.insert(
            0,
            {
                "id": vid,
                "name": digest,
                "updated_at": updated,
                "metadata": {"container": {"tags": list(tags)}},
            },
        )
        manifest = {"schemaVersion": 2}
        if children:
            manifest["manifests"] = [
                {
                    "digest": f"sha256:{c:064x}",
                    "mediaType": "application/vnd.oci.image.index.v1+json"
                    if "manifests" in self.manifests[f"sha256:{c:064x}"]
                    else "application/vnd.oci.image.manifest.v1+json",
                }
                for c in children
            ]
        self.manifests[digest] = manifest
        return vid

    def add_image(self, *tags, updated=OLD):
        """Add four untagged children and their index; return all five ids."""
        children = [self.add(updated=updated) for _ in range(4)]
        return [*children, self.add(tags, updated, children)]


@unittest.skipUnless(
    sys.platform.startswith("linux") and shutil.which("bash") and shutil.which("jq"),
    "needs Linux, bash and jq",
)
class GhcrCleanupTest(unittest.TestCase):
    def run_step(self, registry, **env):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            state = tmp / "state.json"
            state.write_text(json.dumps(vars(registry)))
            bindir = tmp / "bin"
            bindir.mkdir()
            for name, text in {
                "curl": FAKE_CURL.format(python=sys.executable),
                "sleep": "#!/bin/sh\n",
            }.items():
                (bindir / name).write_text(text)
                (bindir / name).chmod(0o755)
            script = tmp / "step.sh"
            script.write_text(step_script(), encoding="utf-8")
            variables = {
                "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}",
                "FAKE_STATE": str(state),
                "GITHUB_OUTPUT": str(tmp / "out"),
                "GH_TOKEN": "x",
                "GHCR_ORG": "o",
                "IMAGE_REPO": "r",
                "KEEP_DAYS": "0",
                "DRY_RUN": "false",
                "PURGE": "true",
                "IGNORE_PATTERNS": "^latest$,^latest-",
                "PURGE_KEEP_PATTERNS": "^latest$",
                "EXPLICIT_TAGS": "",
                "CUTOFF_EPOCH": "1798675200",  # 2026-12-31T00:00:00Z
                "CUTOFF_DATE": "2026-12-31T00:00:00Z",
                "LC_ALL": "C.UTF-8",
            }
            variables.update(env)
            # The options GitHub uses for ``shell: bash``.
            done = subprocess.run(
                ["bash", "--noprofile", "--norc", "-eo", "pipefail", str(script)],
                env=variables,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            left = {v["id"] for v in json.loads(state.read_text())["versions"]}
        return done, left

    def december(self):
        """Return the package as the purge of 2026-12-31 found it."""
        registry = Registry()
        registry.add_image("latest-jupyter-python3.10")
        latest = registry.add_image("latest", "latest-runtime")
        for n in range(27):
            registry.add_image(f"latest-{n}")
            if n < 12:
                registry.add()  # left by a push that never got its index
        self.assertEqual(len(registry.versions), 157)
        return registry, set(latest)

    def test_purge_reaches_every_page_and_keeps_latest_whole(self):
        registry, latest = self.december()
        done, left = self.run_step(registry)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(left, latest)

    def test_routine_deletes_orphans_only(self):
        registry, _ = self.december()
        done, left = self.run_step(registry, PURGE="false")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(len(left), 29 * 5)

    def test_second_run_changes_nothing(self):
        registry, latest = self.december()
        registry.versions = [v for v in registry.versions if v["id"] in latest]
        done, left = self.run_step(registry)
        self.assertEqual((done.returncode, left), (0, latest))

    def test_dry_run_deletes_nothing(self):
        registry, _ = self.december()
        done, left = self.run_step(registry, DRY_RUN="true")
        self.assertEqual((done.returncode, len(left)), (0, 157))
        self.assertIn("Deleted : 152 (dry-run)", done.stdout)

    def test_unreadable_index_keeps_every_untagged_version(self):
        registry = Registry()
        latest = registry.add_image("latest")
        other = registry.add_image("latest-devel")
        registry.unreadable = [f"sha256:{latest[-1]:064x}"]
        done, left = self.run_step(registry)
        self.assertEqual(done.returncode, 1)
        self.assertEqual(left, {*latest, *other[:-1]})

    def test_children_of_an_undeletable_tag_stay(self):
        registry = Registry()
        image = registry.add_image("latest-devel")
        orphan = registry.add()
        registry.undeletable = [image[-1]]
        done, left = self.run_step(registry)
        self.assertEqual(done.returncode, 1)
        self.assertEqual(left, set(image))
        self.assertNotIn(orphan, left)

    def test_old_child_of_a_new_or_nested_index_stays(self):
        registry = Registry()
        leaf = registry.add()
        inner = registry.add(children=[leaf])
        outer = registry.add(["nightly"], NEW, [inner])
        registry.add()
        done, left = self.run_step(registry, PURGE="false")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(left, {leaf, inner, outer})

    def test_total_wipe_and_empty_package(self):
        registry, _ = self.december()
        done, left = self.run_step(registry, PURGE_KEEP_PATTERNS="")
        self.assertEqual((done.returncode, left), (0, set()))
        done, left = self.run_step(Registry())
        self.assertEqual((done.returncode, left), (0, set()), done.stderr)


if __name__ == "__main__":
    unittest.main()
