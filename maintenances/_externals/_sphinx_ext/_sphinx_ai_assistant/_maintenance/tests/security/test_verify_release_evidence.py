from __future__ import annotations

from .._paths import RUNTIME_ROOT, STACK_ROOT, TOOLING_ROOT

import ast
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from functools import lru_cache

import pytest

HERE = Path(__file__).resolve().parent
ROOT = RUNTIME_ROOT
PROXY = ROOT / "_hf_spaces_proxy"
SECURITY = TOOLING_ROOT / "security"




from _hf_spaces_proxy.security import verify_release_evidence as verify_mod
from _hf_spaces_proxy.security import probe_redis_authority as probe_mod
from _hf_spaces_proxy.security import verify_release_gate as gate_mod
from _hf_spaces_proxy.security import release_subjects as subjects_mod

real_source_tree_sha256 = verify_mod.source_tree_sha256

@lru_cache(maxsize=1)
def source_tree_sha256_for_test(root):
    return real_source_tree_sha256(root)


@lru_cache(maxsize=1)
def _fixture_source_fingerprints() -> tuple[str, str]:
    return (
        verify_mod.source_tree_sha256(verify_mod.EXTENSION_ROOT),
        verify_mod._runtime_source_sha256(),
    )


def _proxy_version_from_source() -> str:
    """
    Return the proxy's version as its own source declares it.

    Evidence is valid only for the version the source states, and the
    verifier reads that from ``_shared_logic.py`` with a regular expression.
    The fixtures here used to restate the number, so the first version bump
    made every evidence test fail on ``RELEASE_PROXY_VERSION_MISMATCH`` before
    it reached the property it was written to check. The fixtures now model
    what they are meant to: evidence produced for the current source. The
    value is read from the syntax tree, independently of the verifier's
    regular expression, so the two readings check each other.
    """
    import ast

    tree = ast.parse((PROXY / "_space" / "_utils" / "_shared_logic.py").read_text(encoding="utf-8"))
    values = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "PROXY_VERSION"
        and isinstance(node.value, ast.Constant)
    ]
    assert len(values) == 1, "PROXY_VERSION must be assigned exactly once, as a literal"
    return values[0]


CURRENT_PROXY_VERSION = _proxy_version_from_source()

#: The release that introduced feedback-review training. The proxy version
#: must never be lower; it may be, and now is, higher.
FEEDBACK_REVIEW_TRAINING_RELEASE = (7, 9, 0)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_artifact(root: Path, name: str, data: object) -> dict[str, object]:
    path = root / name
    if isinstance(data, (dict, list)):
        path.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
    else:
        path.write_text(str(data), encoding="utf-8")
    return {
        "path": name,
        "sha256": _sha(path),
        "status": "pass",
        "tool": {"name": "test-tool", "version": "1.0"},
    }


def _evidence(tmp_path: Path, now: datetime) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    image_digest = "sha256:" + "a" * 64
    dep = _write_artifact(tmp_path, "pip-audit.json", {"vulnerabilities": []})
    scan = _write_artifact(tmp_path, "image-scan.json", {"high": 0, "critical": 0})
    sbom = _write_artifact(tmp_path, "image.cdx.json", {"bomFormat": "CycloneDX", "specVersion": "1.6", "components": []})
    provenance_doc = {
        "_type": "https://in-toto.io/Statement/v1",
        "subject": [{"name": "image", "digest": {"sha256": "a" * 64}}],
        "predicateType": "https://slsa.dev/provenance/v1",
        "predicate": {"buildDefinition": {"resolvedDependencies": [{"uri": "base-image", "digest": {"sha256": "b" * 64}}]}, "runDetails": {}},
    }
    provenance = _write_artifact(tmp_path, "provenance.json", provenance_doc)
    provenance["predicateType"] = "https://slsa.dev/provenance/v1"
    provenance["signatureVerified"] = True
    sig = _write_artifact(tmp_path, "signature-verification.json", {"verified": True, "subject": image_digest})
    dep["subject"] = "sha256:" + _sha(PROXY / "requirements.lock")
    scan["subject"] = image_digest
    sbom["subject"] = image_digest
    provenance["subject"] = image_digest
    sig["subject"] = image_digest

    def fmt(dt):
        return dt.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

    recent_backup = fmt(now - timedelta(days=2))
    # source_tree_sha = verify_mod.source_tree_sha256(verify_mod.EXTENSION_ROOT)
    source_tree_sha, runtime_source_sha = _fixture_source_fingerprints()
    source_revision = "1" * 40

    def chaos_entry(major: int, mode: str) -> dict[str, object]:
        image = verify_mod.POLICY["redis_chaos"][f"redis{major}_image"]
        payload = {
            "schemaVersion": 1,
            "predicateType": verify_mod.REDIS_CHAOS_PREDICATE,
            "generatedAt": fmt(now - timedelta(minutes=7)),
            "subject": {
                "sourceRevision": source_revision,
                "sourceTreeSha256": source_tree_sha,
            },
            "redis": {"major": major, "image": image, "mode": mode},
            "result": {"status": "pass"},
            "tool": {"name": "scikitplot-provider-artifact-redis-chaos", "version": "148"},
        }
        att = _write_artifact(tmp_path, f"redis{major}-{mode}.json", payload)
        att["subject"] = "sha256:" + source_tree_sha
        verification_payload = {
            "schemaVersion": 1,
            "verified": True,
            "verifiedAt": fmt(now - timedelta(minutes=6)),
            "attestationSha256": att["sha256"],
            "sourceRevision": source_revision,
            "signerIdentityVerified": True,
        }
        verification = _write_artifact(
            tmp_path, f"redis{major}-{mode}.signature-verification.json", verification_payload
        )
        verification["subject"] = "sha256:" + str(att["sha256"])
        return {"attestation": att, "signatureVerification": verification}

    doc = {
        "schemaVersion": 2,
        "release": {
            "releaseId": "run20-test",
            "generatedAt": fmt(now - timedelta(minutes=5)),
            "expiresAt": fmt(now + timedelta(hours=12)),
            "proxyVersion": CURRENT_PROXY_VERSION,
            "targetPlatform": "linux/amd64",
        },
        "source": {
            "requirementsLockSha256": _sha(PROXY / "requirements.lock"),
            "pythonSbomSha256": _sha(TOOLING_ROOT / "security/python-runtime.cdx.json"),
            # "runtimeSourceSha256": verify_mod._runtime_source_sha256(),
            "runtimeSourceSha256": runtime_source_sha,
            "sourceTreeSha256": source_tree_sha,
            "sourceRevision": source_revision,
            "baseImageIndexDigest": verify_mod.SUPPLY["base_image"]["index_digest"],
            "baseImageManifestDigest": "sha256:" + "b" * 64,
        },
        "image": {"digest": image_digest, "platform": "linux/amd64"},
        "artifacts": {
            "dependencyScan": dep,
            "imageScan": scan,
            "imageSbom": sbom,
            "provenance": provenance,
            "signatureVerification": sig,
        },
        "redis": {
            "rateLimit": {
                "tlsVerified": True,
                "nonDefaultIdentity": True,
                "leastPrivilegeReviewed": True,
                "persistenceVerified": False,
                "replicationVerified": False,
                "backupRestoreTestedAt": None,
            },
            "share": {
                "tlsVerified": True,
                "nonDefaultIdentity": True,
                "leastPrivilegeReviewed": True,
                "persistenceVerified": True,
                "replicationVerified": True,
                "backupRestoreTestedAt": recent_backup,
            },
            "contribution": {
                "tlsVerified": True,
                "nonDefaultIdentity": True,
                "leastPrivilegeReviewed": True,
                "persistenceVerified": True,
                "replicationVerified": True,
                "backupRestoreTestedAt": recent_backup,
            },
            "providerArtifactLifecycle": {
                "tlsVerified": True,
                "nonDefaultIdentity": True,
                "leastPrivilegeReviewed": True,
                "persistenceVerified": False,
                "replicationVerified": True,
                "backupRestoreTestedAt": None,
            },
        },
        "redisChaos": {
            "redis7": {
                "standalone": chaos_entry(7, "standalone"),
                "cluster": chaos_entry(7, "cluster"),
            },
            "redis8": {
                "standalone": chaos_entry(8, "standalone"),
                "cluster": chaos_entry(8, "cluster"),
            },
        },
        "logging": {
            "requestBodyLogging": False,
            "authorizationHeaderLogging": False,
            "capabilityHeaderLogging": False,
            "queryStringLogging": False,
            "wafBodyCapture": False,
            "apmBodyCapture": False,
            "thirdPartyTelemetryExport": False,
            "reviewedAt": fmt(now - timedelta(minutes=4)),
        },
        "riskExceptions": [],
    }
    target = tmp_path / "release-evidence.json"
    target.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")
    return target


def _mutate(path: Path, fn) -> None:
    doc = json.loads(path.read_text(encoding="utf-8"))
    fn(doc)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")


def test_release_evidence_binds_exact_source_image_provenance_and_privacy(tmp_path):
    now = datetime(2026, 8, 30, 1, 0, tzinfo=timezone.utc)
    path = _evidence(tmp_path, now)
    out = verify_mod.verify(path, now=now)
    assert out["ok"] is True
    assert out["image_digest"] == "sha256:" + "a" * 64
    assert out["logging_privacy"] == "verified"
    assert out["redis_planes"] == ["rateLimit", "share", "contribution", "providerArtifactLifecycle"]
    serialized = json.dumps(out).lower()
    for forbidden in ("redis://", "rediss://", "password", "authorization", "hostname", "username"):
        assert forbidden not in serialized


def test_release_evidence_rejects_stale_wrong_source_and_artifact_tampering(tmp_path):
    now = datetime(2026, 8, 30, 1, 0, tzinfo=timezone.utc)
    stale = _evidence(tmp_path / "stale", now)
    _mutate(stale, lambda d: d["release"].update(generatedAt="2026-08-20T00:00:00Z", expiresAt="2026-08-31T00:00:00Z"))
    with pytest.raises(verify_mod.EvidenceError, match="RELEASE_EVIDENCE_STALE"):
        verify_mod.verify(stale, now=now)

    source = _evidence(tmp_path / "source", now)
    _mutate(source, lambda d: d["source"].update(requirementsLockSha256="0" * 64))
    with pytest.raises(verify_mod.EvidenceError, match="LOCK_EVIDENCE_SOURCE_MISMATCH"):
        verify_mod.verify(source, now=now)

    tamper = _evidence(tmp_path / "tamper", now)
    (tamper.parent / "image-scan.json").write_text("tampered", encoding="utf-8")
    with pytest.raises(verify_mod.EvidenceError, match="IMAGE_SCAN_HASH_MISMATCH"):
        verify_mod.verify(tamper, now=now)


def test_release_evidence_rejects_unbound_provenance_and_unverified_signature(tmp_path):
    now = datetime(2026, 8, 30, 1, 0, tzinfo=timezone.utc)
    wrong = _evidence(tmp_path / "wrong", now)
    prov_path = wrong.parent / "provenance.json"
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    prov["subject"][0]["digest"]["sha256"] = "c" * 64
    prov_path.write_text(json.dumps(prov, sort_keys=True), encoding="utf-8")
    _mutate(wrong, lambda d: d["artifacts"]["provenance"].update(sha256=_sha(prov_path)))
    with pytest.raises(verify_mod.EvidenceError, match="PROVENANCE_SUBJECT_IMAGE_MISMATCH"):
        verify_mod.verify(wrong, now=now)

    unsigned = _evidence(tmp_path / "unsigned", now)
    _mutate(unsigned, lambda d: d["artifacts"]["provenance"].update(signatureVerified=False))
    with pytest.raises(verify_mod.EvidenceError, match="PROVENANCE_SIGNATURE_NOT_VERIFIED"):
        verify_mod.verify(unsigned, now=now)


def test_release_evidence_rejects_logging_telemetry_and_redis_paper_claims(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        verify_mod, "source_tree_sha256", source_tree_sha256_for_test
    )
    now = datetime(2026, 8, 30, 1, 0, tzinfo=timezone.utc)
    telemetry = _evidence(tmp_path / "telemetry", now)
    _mutate(telemetry, lambda d: d["logging"].update(thirdPartyTelemetryExport=True))
    with pytest.raises(verify_mod.EvidenceError, match="LOGGING_THIRDPARTYTELEMETRYEXPORT_POLICY_MISMATCH"):
        verify_mod.verify(telemetry, now=now)

    default_user = _evidence(tmp_path / "default", now)
    _mutate(default_user, lambda d: d["redis"]["share"].update(nonDefaultIdentity=False))
    with pytest.raises(verify_mod.EvidenceError, match="REDIS_SHARE_DEFAULT_IDENTITY"):
        verify_mod.verify(default_user, now=now)

    stale_backup = _evidence(tmp_path / "backup", now)
    _mutate(stale_backup, lambda d: d["redis"]["contribution"].update(backupRestoreTestedAt="2025-01-01T00:00:00Z"))
    with pytest.raises(verify_mod.EvidenceError, match="REDIS_CONTRIBUTION_BACKUP_RESTORE_STALE"):
        verify_mod.verify(stale_backup, now=now)

    lifecycle_replication = _evidence(tmp_path / "lifecycle-replication", now)
    _mutate(lifecycle_replication, lambda d: d["redis"]["providerArtifactLifecycle"].update(replicationVerified=False))
    with pytest.raises(verify_mod.EvidenceError, match="REDIS_PROVIDERARTIFACTLIFECYCLE_REPLICATION_UNVERIFIED"):
        verify_mod.verify(lifecycle_replication, now=now)


def test_release_evidence_rejects_secret_like_values_path_escape_and_risk_waivers(tmp_path):
    now = datetime(2026, 8, 30, 1, 0, tzinfo=timezone.utc)
    secret = _evidence(tmp_path / "secret", now)
    _mutate(secret, lambda d: d.update(note="rediss://user:password@cache.internal/0"))
    with pytest.raises(verify_mod.EvidenceError, match="EVIDENCE_SECRET_LIKE_VALUE_FORBIDDEN"):
        verify_mod.verify(secret, now=now)

    escape = _evidence(tmp_path / "escape", now)
    _mutate(escape, lambda d: d["artifacts"]["imageScan"].update(path="../image-scan.json"))
    with pytest.raises(verify_mod.EvidenceError, match="ARTIFACT_PATH_TRAVERSAL"):
        verify_mod.verify(escape, now=now)

    exception = _evidence(tmp_path / "exception", now)
    _mutate(exception, lambda d: d.update(riskExceptions=[{"id": "skip-scan"}]))
    with pytest.raises(verify_mod.EvidenceError, match="RISK_EXCEPTIONS_FORBIDDEN"):
        verify_mod.verify(exception, now=now)


class _FakeRedis:
    def ping(self):
        return True

    def execute_command(self, *args):
        assert args == ("ACL", "WHOAMI")
        return b"ai-proxy-runtime"

    def info(self, section):
        if section == "persistence":
            return {"aof_enabled": 1, "loading": 0, "rdb_last_save_time": 123456789}
        if section == "replication":
            return {"role": "master", "connected_slaves": 2, "master_repl_offset": 999999}
        raise AssertionError(section)


def test_redis_probe_is_explicit_sanitized_and_does_not_output_authority(monkeypatch):
    secret_url = "rediss://runtime-user:super-secret@cache.internal.example:6380/4"
    monkeypatch.setenv("TEST_REDIS_URL", secret_url)
    out = probe_mod.collect(plane="share", url_env="TEST_REDIS_URL", client=_FakeRedis())
    assert out["transport"]["tls"] is True
    assert out["nonDefaultIdentity"] is True
    assert out["aofPersistenceObserved"] is True
    assert out["replicationObserved"] is True
    serialized = json.dumps(out).lower()
    for forbidden in ("runtime-user", "super-secret", "cache.internal", "6380", "999999", "123456789", "rediss://"):
        assert forbidden not in serialized
    with pytest.raises(RuntimeError, match="URL_ENV_NAME_INVALID"):
        probe_mod.collect(plane="share", url_env="bad-name", client=_FakeRedis())
    lifecycle = probe_mod.collect(plane="providerArtifactLifecycle", url_env="TEST_REDIS_URL", client=_FakeRedis())
    assert lifecycle["plane"] == "providerArtifactLifecycle"


def test_release_evidence_policy_is_fail_closed_and_example_is_non_authoritative():
    policy = verify_mod.POLICY
    assert policy["max_age_hours"] <= 72
    assert policy["require_slsa_provenance"] is True
    assert policy["require_signature_verification"] is True
    assert policy["forbid_unexpired_risk_exceptions"] is True
    assert policy["logging"]["request_body_logging"] is False
    assert policy["logging"]["third_party_telemetry_export"] is False
    example = (SECURITY / "release-evidence.example.json").read_text(encoding="utf-8")
    assert "example-only-not-production" in example
    assert "REPLACE_WITH_64_HEX" in example
    assert "rediss://" not in example



def test_combined_release_gate_requires_both_source_policy_and_bound_evidence(tmp_path, monkeypatch):
    now = datetime.now(timezone.utc)
    path = _evidence(tmp_path, now)
    out = gate_mod.verify(path)
    assert out["ok"] is True
    assert out["source_policy"]["release_evidence_policy"] is True
    assert out["release_evidence"]["image_digest"] == "sha256:" + "a" * 64


def test_evidence_and_artifact_symlinks_are_forbidden(tmp_path):
    now = datetime(2026, 8, 30, 1, 0, tzinfo=timezone.utc)
    path = _evidence(tmp_path / "real", now)
    link = tmp_path / "evidence-link.json"
    try:
        link.symlink_to(path)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    with pytest.raises(verify_mod.EvidenceError, match="EVIDENCE_SYMLINK_FORBIDDEN"):
        verify_mod.verify(link, now=now)

    artifact_case = _evidence(tmp_path / "artifact", now)
    original = artifact_case.parent / "image-scan.json"
    moved = artifact_case.parent / "image-scan-real.json"
    original.rename(moved)
    original.symlink_to(moved.name)
    _mutate(artifact_case, lambda d: d["artifacts"]["imageScan"].update(sha256=_sha(moved)))
    with pytest.raises(verify_mod.EvidenceError, match="ARTIFACT_SYMLINK_FORBIDDEN"):
        verify_mod.verify(artifact_case, now=now)



def test_release_subject_printer_exposes_only_non_secret_content_addressed_inputs():
    out = subjects_mod.subjects()
    assert out["proxy_version"] == CURRENT_PROXY_VERSION
    assert out["target_platform"] == "linux/amd64"
    assert len(out["requirements_lock_sha256"]) == 64
    assert len(out["python_sbom_sha256"]) == 64
    assert len(out["runtime_source_sha256"]) == 64
    assert len(out["source_tree_sha256"]) == 64
    assert str(out["base_image_index_digest"]).startswith("sha256:")
    serialized = json.dumps(out).lower()
    for forbidden in ("redis://", "rediss://", "password", "authorization", "hostname", "username", "token", "cookie"):
        assert forbidden not in serialized



def test_release_evidence_rejects_wrong_proxy_version_unknown_fields_and_bad_tool(tmp_path):
    now = datetime(2026, 8, 30, 1, 0, tzinfo=timezone.utc)

    version = _evidence(tmp_path / "version", now)
    _mutate(version, lambda d: d["release"].update(proxyVersion="6.8.0"))
    with pytest.raises(verify_mod.EvidenceError, match="RELEASE_PROXY_VERSION_MISMATCH"):
        verify_mod.verify(version, now=now)

    extra = _evidence(tmp_path / "extra", now)
    _mutate(extra, lambda d: d.update(comment="harmless but not schema-v2"))
    with pytest.raises(verify_mod.EvidenceError, match="EVIDENCE_SCHEMA_FIELDS_INVALID"):
        verify_mod.verify(extra, now=now)

    nested = _evidence(tmp_path / "nested", now)
    _mutate(nested, lambda d: d["release"].update(buildNumber="123"))
    with pytest.raises(verify_mod.EvidenceError, match="RELEASE_SCHEMA_INVALID"):
        verify_mod.verify(nested, now=now)

    tool = _evidence(tmp_path / "tool", now)
    _mutate(tool, lambda d: d["artifacts"]["imageScan"].update(tool={"name": "", "version": "1"}))
    with pytest.raises(verify_mod.EvidenceError, match="IMAGE_SCAN_TOOL_INVALID"):
        verify_mod.verify(tool, now=now)


def test_release_evidence_rejects_oversize_manifest_old_sbom_and_unresolved_base(tmp_path, monkeypatch):
    now = datetime(2026, 8, 30, 1, 0, tzinfo=timezone.utc)

    oversize = _evidence(tmp_path / "oversize", now)
    monkeypatch.setitem(verify_mod.POLICY, "max_manifest_bytes", 64)
    with pytest.raises(verify_mod.EvidenceError, match="EVIDENCE_MANIFEST_TOO_LARGE"):
        verify_mod.verify(oversize, now=now)
    monkeypatch.setitem(verify_mod.POLICY, "max_manifest_bytes", 262144)

    old_sbom = _evidence(tmp_path / "old-sbom", now)
    sbom_path = old_sbom.parent / "image.cdx.json"
    sbom = json.loads(sbom_path.read_text(encoding="utf-8"))
    sbom["specVersion"] = "1.5"
    sbom_path.write_text(json.dumps(sbom, sort_keys=True), encoding="utf-8")
    _mutate(old_sbom, lambda d: d["artifacts"]["imageSbom"].update(sha256=_sha(sbom_path)))
    with pytest.raises(verify_mod.EvidenceError, match="IMAGE_SBOM_SPEC_VERSION_TOO_OLD"):
        verify_mod.verify(old_sbom, now=now)

    unresolved = _evidence(tmp_path / "unresolved", now)
    index_digest = verify_mod.SUPPLY["base_image"]["index_digest"]
    _mutate(unresolved, lambda d: d["source"].update(baseImageManifestDigest=index_digest))
    with pytest.raises(verify_mod.EvidenceError, match="BASE_IMAGE_MANIFEST_UNRESOLVED"):
        verify_mod.verify(unresolved, now=now)


def test_runtime_source_digest_binds_every_file_the_image_ships(tmp_path):
    """The image copies the whole server package: each of its files is bound."""
    root = tmp_path / "runtime"
    root.mkdir()
    assert verify_mod.RUNTIME_SOURCE_PACKAGES == ("_space", "_dataset")
    assert "deduplicate_dataset.py" not in verify_mod.RUNTIME_SOURCE_FILES
    for name in verify_mod.RUNTIME_SOURCE_FILES:
        (root / name).write_text(f"{name}\n", encoding="utf-8")
    shipped = ("_space/_server.py", "_space/_utils/module.py", "_space/_utils/runtime-policy.dat",
               "_space/_providers/openai.py", "_space/_page_feedback/_contracts.py",
               "_dataset/__init__.py", "_dataset/deduplicate.py")  # fmt: skip
    for rel in shipped:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("a\n", encoding="utf-8")
    base = verify_mod._runtime_source_sha256(root)
    for rel in shipped:
        (root / rel).write_text("b\n", encoding="utf-8")
        assert verify_mod._runtime_source_sha256(root) != base, rel
        (root / rel).write_text("a\n", encoding="utf-8")
    package = root / "_space"
    # Bytecode is not an input; a missing package fails closed.
    (package / "_utils" / "__pycache__").mkdir()
    (package / "_utils" / "__pycache__" / "module.cpython-313.pyc").write_bytes(b"x")
    # The image's .dockerignore drops loose bytecode too, so it is no input.
    (package / "_utils" / "module.pyc").write_bytes(b"x")
    (package / "_utils" / "module.pyo").write_bytes(b"x")
    assert verify_mod._runtime_source_sha256(root) == base
    import shutil

    # A package reached through a link is not the one the image copies.
    elsewhere = tmp_path / "elsewhere"
    package.rename(elsewhere)
    package.symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(verify_mod.EvidenceError, match="RUNTIME_SOURCE_PACKAGE_INVALID"):
        verify_mod._runtime_source_sha256(root)
    package.unlink()
    shutil.rmtree(elsewhere)
    with pytest.raises(verify_mod.EvidenceError, match="RUNTIME_SOURCE_PACKAGE_INVALID"):
        verify_mod._runtime_source_sha256(root)
    # Each package is required: the dataset tools missing fail closed too.
    package.mkdir()
    (package / "_server.py").write_text("a\n", encoding="utf-8")
    shutil.rmtree(root / "_dataset")
    with pytest.raises(verify_mod.EvidenceError, match="RUNTIME_SOURCE_PACKAGE_INVALID"):
        verify_mod._runtime_source_sha256(root)


def test_proxy_version_ratchets_to_feedback_review_training_release():
    """A ratchet is a floor: the version may rise past it and never fall below."""
    current = tuple(int(part) for part in CURRENT_PROXY_VERSION.split("."))
    assert current >= FEEDBACK_REVIEW_TRAINING_RELEASE, CURRENT_PROXY_VERSION
    # The verifier must read the same number the source declares.
    assert verify_mod._current_proxy_version() == CURRENT_PROXY_VERSION


def test_proxy_version_is_stated_once_and_repeated_consistently():
    """
    The version is declared in ``_shared_logic.py`` and repeated in three places.

    A repeat that falls behind is a wrong statement in a file an operator
    reads: the two module banners and the health-check example.
    """
    banner = f"v{CURRENT_PROXY_VERSION}"
    shared_text = (PROXY / "_space" / "_utils" / "_shared_logic.py").read_text(encoding="utf-8")
    app_text = (PROXY / "_space" / "_server.py").read_text(encoding="utf-8")
    readme = (PROXY / "README.md").read_text(encoding="utf-8")
    assert f"# _shared_logic.py  {banner}" in shared_text
    assert f"_hf_spaces_proxy/_space/_server.py  {banner}" in app_text
    assert f'{{"status":"ok","version":"{CURRENT_PROXY_VERSION}"}}' in readme


class _WhoamiFails(_FakeRedis):
    def __init__(self, error):
        self.error = error

    def execute_command(self, *args):
        assert args == ("ACL", "WHOAMI")
        raise self.error


def test_redis_probe_leaves_identity_unproven_when_acl_inspection_is_denied(monkeypatch):
    redis_exceptions = pytest.importorskip("redis.exceptions")
    monkeypatch.setenv("TEST_REDIS_URL", "rediss://runtime-user:pw@cache.internal.example:6380/4")
    for error in (redis_exceptions.NoPermissionError("NOPERM"), redis_exceptions.ResponseError("ERR unknown command")):
        out = probe_mod.collect(plane="share", url_env="TEST_REDIS_URL", client=_WhoamiFails(error))
        assert out["aclIdentityObserved"] is False
        assert out["nonDefaultIdentity"] is False
        assert out["aofPersistenceObserved"] is True


def test_redis_probe_fails_on_any_other_acl_whoami_error(monkeypatch):
    redis_exceptions = pytest.importorskip("redis.exceptions")
    monkeypatch.setenv("TEST_REDIS_URL", "rediss://runtime-user:pw@cache.internal.example:6380/4")
    for error in (redis_exceptions.ConnectionError("reset"), TypeError("client bug")):
        with pytest.raises(RuntimeError, match="REDIS_ACL_WHOAMI_FAILED") as caught:
            probe_mod.collect(plane="share", url_env="TEST_REDIS_URL", client=_WhoamiFails(error))
        assert caught.value.__cause__ is error


def test_redis_probe_without_redis_counts_no_error_as_a_denial(monkeypatch):
    monkeypatch.setitem(sys.modules, "redis", None)
    monkeypatch.setitem(sys.modules, "redis.exceptions", None)
    assert probe_mod._redis_response_error() == ()
    monkeypatch.setenv("TEST_REDIS_URL", "rediss://runtime-user:pw@cache.internal.example:6380/4")
    with pytest.raises(RuntimeError, match="REDIS_ACL_WHOAMI_FAILED"):
        probe_mod.collect(plane="share", url_env="TEST_REDIS_URL", client=_WhoamiFails(ValueError("x")))


#: Every copy of the "stays inside the folder" check. The packages stay
#: self-contained (the feedback runtime is mirrored into the Space), so the
#: function is copied, and this test keeps the copies one function.
RELATIVE_PATH_COPIES = (
    STACK_ROOT / "_sphinx_feedback" / "_contracts.py",
    STACK_ROOT / "_sphinx_ai_learn" / "_schema.py",
    Path(verify_mod.__file__),
)


def _function_source(path: Path, name: str) -> str:
    text = path.read_text(encoding="utf-8")
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node)
    raise AssertionError(f"{path} defines no {name}")


def test_every_copy_of_the_relative_path_check_is_the_same_function():
    copies = {
        str(path): _function_source(path, "is_contained_relative_path")
        for path in RELATIVE_PATH_COPIES
    }
    assert len(set(copies.values())) == 1, sorted(copies)


@pytest.mark.parametrize("raw", ["C:x", "C:evidence.json", "a/../x"])
def test_artifact_paths_that_leave_the_folder_on_windows_are_traversal(tmp_path, raw):
    with pytest.raises(verify_mod.EvidenceError, match="ARTIFACT_PATH_TRAVERSAL"):
        verify_mod._artifact_path(tmp_path, raw)
