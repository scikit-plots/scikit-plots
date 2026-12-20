# HF Spaces proxy release gates: maintainer guides

These guides describe the proxy's release gates (`_hf_spaces_proxy/security/`)
and CI runners (`_hf_spaces_proxy/ci/`). They are maintainer documents: the
gates are never copied into the Space image, and these files are not part of
the installed library.

## How to run a gate

Run every command from the extension folder,
`scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/`; code paths in these
guides are relative to it.

```bash
python -I maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/gate.py --list
python -I maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/gate.py security.<gate> --help
```

`-I` keeps a gate hermetic: no working directory, `PYTHONPATH` or user site
on `sys.path`. A gate run as a bare file stops with an import error.

What a gate prints is a contract. On success, standard output holds exactly one
line: the verified result as canonical JSON (keys sorted, no spaces, ASCII), so
two runs over the same release print the same bytes and the line can be kept,
compared or piped (`... > result.json`, `jq`). Progress and errors go to the log
on standard error. A failing gate prints nothing on standard output and exits
non-zero; so does a gate whose result JSON cannot represent
(`<GATE>_RESULT_NOT_JSON`). The writer is `security/_gate_output.write_result`.

## Writing a gate: act on the bytes you verified

A gate that verifies an input directory and then reads its documents must
read the same bytes it verified. Copy the directory once with
`security._frozen_input.frozen_copy`, verify the copy, and read the copy:

```python
with frozen_copy(previous_dir, fail=_fail, code="MY_GATE_PREVIOUS") as frozen:
    verify_previous(output_dir=frozen, ...)
    docs = _load_output(frozen)
```

Keep naming the original directory where the gate protects it (`_outside`
checks, the input hashes re-checked before committing). The copy is private to
the user, refuses links and special files, and is bounded in size.
`tests/_architecture/test_release_gate_reads_what_it_verified.py` fails when a
gate reads a directory again after verifying it.

## Gates and their guides

Each module that `gate.py --list` prints has one row. A "stage" is started by
another gate; it is listed so no module is undocumented.
`tests/_integration/test_release_gate_guides.py` keeps this table and
the folder in step.

| Module | Guide | Covers |
|---|---|---|
| `security.verify_supply_chain` | [`SECURITY_RELEASE_GATES.md`](SECURITY_RELEASE_GATES.md) | lock, SBOM and image checks |
| `security.release_subjects` | [`SECURITY_RELEASE_GATES.md`](SECURITY_RELEASE_GATES.md) | the subjects a release binds |
| `security.source_tree` | [`SECURITY_RELEASE_GATES.md`](SECURITY_RELEASE_GATES.md) | stage: the whole-extension source subject |
| `security.verify_release_gate` | [`RELEASE_EVIDENCE_GUIDE.md`](RELEASE_EVIDENCE_GUIDE.md) | the production release gate |
| `security.verify_release_evidence` | [`RELEASE_EVIDENCE_GUIDE.md`](RELEASE_EVIDENCE_GUIDE.md) | stage: evidence verifier |
| `security.probe_redis_authority` | [`RELEASE_EVIDENCE_GUIDE.md`](RELEASE_EVIDENCE_GUIDE.md) | Redis authority probe |
| `security.promote_release` | [`RELEASE_PROMOTION_GUIDE.md`](RELEASE_PROMOTION_GUIDE.md) | Run 149 |
| `security.publish_release` | [`RELEASE_PUBLICATION_GUIDE.md`](RELEASE_PUBLICATION_GUIDE.md) | Run 150 |
| `security.finalize_publication` | [`RELEASE_TRANSPARENCY_GUIDE.md`](RELEASE_TRANSPARENCY_GUIDE.md) | Run 151 |
| `security.witness_publication` | [`RELEASE_WITNESS_GUIDE.md`](RELEASE_WITNESS_GUIDE.md) | Run 152 |
| `security.preserve_release_history` | [`RELEASE_HISTORY_GUIDE.md`](RELEASE_HISTORY_GUIDE.md) | Run 153 |
| `security.govern_release_history` | [`RELEASE_GOVERNANCE_GUIDE.md`](RELEASE_GOVERNANCE_GUIDE.md) | Run 154 |
| `security.seal_release_governance` | [`RELEASE_ROOT_GUIDE.md`](RELEASE_ROOT_GUIDE.md) | Run 155 |
| `security.maintain_release_trust` | [`RELEASE_DELEGATED_TRUST_GUIDE.md`](RELEASE_DELEGATED_TRUST_GUIDE.md) | Run 156 |
| `security.continue_recovered_trust` | [`RELEASE_ROOT_CONTINUITY_GUIDE.md`](RELEASE_ROOT_CONTINUITY_GUIDE.md) | Run 157 |
| `security.verify_attestation_lifecycle` | [`RELEASE_ATTESTATION_LIFECYCLE_GUIDE.md`](RELEASE_ATTESTATION_LIFECYCLE_GUIDE.md) | Run 158 |
| `security.verify_native_status_provenance` | [`RELEASE_NATIVE_STATUS_GUIDE.md`](RELEASE_NATIVE_STATUS_GUIDE.md) | Run 159 |
| `security.archive_native_status_evidence` | [`RELEASE_NATIVE_ARCHIVE_GUIDE.md`](RELEASE_NATIVE_ARCHIVE_GUIDE.md) | Run 160 |
| `security.audit_archive_retention` | [`RELEASE_ARCHIVE_HEALTH_GUIDE.md`](RELEASE_ARCHIVE_HEALTH_GUIDE.md) | Run 161 |
| `security.witness_archive_health` | [`RELEASE_ARCHIVE_WITNESS_GUIDE.md`](RELEASE_ARCHIVE_WITNESS_GUIDE.md) | Run 162 |
| `security.anchor_archive_health` | [`RELEASE_ARCHIVE_ANCHOR_GUIDE.md`](RELEASE_ARCHIVE_ANCHOR_GUIDE.md) | Run 163 |
| `security.verify_archive_merkle_transparency` | [`RELEASE_ARCHIVE_MERKLE_GUIDE.md`](RELEASE_ARCHIVE_MERKLE_GUIDE.md) | Run 164 |
| `security.govern_archive_merkle_log_authority` | [`RELEASE_ARCHIVE_LOG_AUTHORITY_GUIDE.md`](RELEASE_ARCHIVE_LOG_AUTHORITY_GUIDE.md) | Run 165 |
| `security.continue_archive_merkle_authority` | [`RELEASE_ARCHIVE_MERKLE_CONTINUITY_GUIDE.md`](RELEASE_ARCHIVE_MERKLE_CONTINUITY_GUIDE.md) | Run 166 |
| `security.rebridge_archive_merkle_authority` | [`RELEASE_ARCHIVE_MERKLE_REBRIDGE_GUIDE.md`](RELEASE_ARCHIVE_MERKLE_REBRIDGE_GUIDE.md) | Run 167 |
| `security.preserve_archive_merkle_rebridge` | [`RELEASE_ARCHIVE_MERKLE_RECOVERY_GUIDE.md`](RELEASE_ARCHIVE_MERKLE_RECOVERY_GUIDE.md) | Run 168 |
| `ci.run_redis_chaos` | [`ci/README.md`](../ci/README.md) | live Redis 7/8 chaos suite |
| `ci.redis_chaos_attestation` | [`ci/README.md`](../ci/README.md) | stage: Run 148 attestation payloads |

## Guides that apply to every gate

| Guide | Covers |
|---|---|
| [`SECURITY_RELEASE_GATES.md`](SECURITY_RELEASE_GATES.md) | the release checklist and every networked gate |
| [`RELEASE_TEST_CLOCK_HERMETICITY_GUIDE.md`](RELEASE_TEST_CLOCK_HERMETICITY_GUIDE.md) | Run 169: synthetic test clock |
| [`RELEASE_PROCESS_HERMETICITY_GUIDE.md`](RELEASE_PROCESS_HERMETICITY_GUIDE.md) | Run 170: subprocess environment and Git authority |

## History

How the gates grew, one run at a time. The guides above are the current
contract; this section only says when and why each part arrived.

### Run 148 — signed Redis chaos release evidence

Release promotion can now bind Redis 7/8 standalone + cluster chaos results to the
exact extension source-tree SHA-256 and source revision. Chaos images are pinned by
version tag **and** immutable index digest; schema-v2 production evidence rejects
missing/stale/wrong-image attestations and requires a separately verified signer
identity record for every chaos payload. No production Redis authority, prompt, media,
ZIP path, provider token, or generated bytes are included in the attestation.

### Run 149 — transactional release promotion

Production release evidence now feeds a one-shot promotion transaction. The release
layer snapshots the verified source tree, proves the baseline→current patch recreates
that tree, builds and verifies the final ZIP, binds ZIP/patch/SBOM hashes into a
canonical release statement, and requires externally verified signing before final
promotion. `finalize` repeats the source/evidence/patch/ZIP/SBOM checks and atomically
emits a path-safe publish allowlist in `promotion-receipt.json`, preventing a verified
tree from being replaced by later rebuilt bytes.

### Run 150 — receipt-authorized release publication

`security/publish_release.py` consumes the Run 149 `promotion-receipt.json` as the
only publication allowlist. It rebinds the receipt to the included signed release
statement, snapshots every authorized object, and calls a publisher adapter using
create-only semantics followed by independent remote read-back. Interrupted releases
are resumable only when an existing remote object has the exact receipt SHA-256 and
size; overwrite/clobber behavior fails closed. Successful publication emits bounded
`publication-transparency.json` and `publication-receipt.json` evidence without local
paths, access URLs, credentials, prompts, user content, or provider secrets. See
[`RELEASE_PUBLICATION_GUIDE.md`](RELEASE_PUBLICATION_GUIDE.md).

### Run 151 — signed post-publication transparency

`security/finalize_publication.py` now re-validates the complete Run 150 publication
evidence, then requires a separately identified read-only verifier to re-read every
remote release object without reusing publisher credentials. The resulting canonical
in-toto statement makes the exact `publication-transparency.json` SHA-256 its subject.
After an external release trust root signs/verifies that statement and its signer
identity, finalization re-reads the remote objects again and binds one deterministic
`release-publication-record.json` to the same release target using create-only + remote
read-back semantics. Retries reproduce the same final-record bytes, while fresh
verifier timestamps remain local audit evidence. See
[`RELEASE_TRANSPARENCY_GUIDE.md`](RELEASE_TRANSPARENCY_GUIDE.md).

### Run 152 — append-only transparency and threshold witnessing

`security/witness_publication.py` now treats Run 151's deterministic
`release-publication-record.json` as an immutable external transparency subject. The
release pipeline must advance from a pinned previous checkpoint, use a distinct
read-only verifier to verify checkpoint signature + exact inclusion + consistency, and
obtain agreement from at least two witness identities across at least two distinct
operators. Only then is the deterministic
`release-transparency-witness-record.json` create-only attached to the original release
target with mandatory remote read-back. See
[`RELEASE_WITNESS_GUIDE.md`](RELEASE_WITNESS_GUIDE.md).

### Run 153 — durable release history and cross-release equivocation detection

`_hf_spaces_proxy/security/preserve_release_history.py` now requires every witnessed
release to advance from the exact previously trusted history state and offline bundle.
At least three read-only gossip replicas are configured by default, with an N-of-M
quorum spanning independent operators; an available conflicting history/checkpoint/key
view fails closed rather than being outvoted. Log-key rotation and compromise recovery
use explicit policy-authorized transition records, retired keys cannot return, and
release/publication/witness subjects cannot be replayed at a later sequence.

The deterministic `release-history-bundle.json` is offline-verifiable and is
create-only replicated with exact remote read-back to at least two independent archive
operators so provenance remains auditable if the original transparency service later
disappears. See [`RELEASE_HISTORY_GUIDE.md`](RELEASE_HISTORY_GUIDE.md).

### Run 154 — threshold-governed trust roots and disaster recovery

`_hf_spaces_proxy/security/govern_release_history.py` adds a governance plane above the
Run 153 durable release history. Governance genesis is accepted only by an explicit
external SHA-256 pin. Changes to policy authorities, emergency authorities, history
replicas, history archives, or their thresholds are canonical epoch transitions bound to
the exact Run 153 history head and require an M-of-N approval set from the currently
trusted authority. Compromise recovery uses a distinct emergency council and permanently
revokes compromised authority keys.

The same boundary can reconstruct the exact Run 153 trusted history state from an N-of-M
quorum of independent immutable archives. Available disagreement fails closed. Successful
governance produces an offline-verifiable governance bundle plus a self-contained
recovery snapshot that is create-only replicated and remotely read back from at least
two independent archive operators.

### Run 155 — cryptographic root-of-trust boundary

`_hf_spaces_proxy/security/seal_release_governance.py` makes the Run 154 governance
output a candidate until real Ed25519 threshold authorization succeeds. Bootstrap is
bound to an out-of-band root SHA-256 pin; root/governance/emergency roles are versioned,
expiring, operator-diverse, and root-role separated. Governance signatures are verified
in-process over the exact candidate subject rather than trusting an external
`signatureVerified: true` assertion.

Root rotation follows an old-root + new-root threshold rule and cannot skip versions.
The accepted `release-root-bundle.json` is offline-verifiable, while
`trusted-release-root-state.json` prevents governance/root rollback and binds the current
root chain to the exact accepted governance artifacts.

### Run 156 — delegated freshness and multi-channel root recovery

`_hf_spaces_proxy/security/maintain_release_trust.py` adds short-lived, threshold-signed
snapshot/timestamp metadata above the Run 155 cryptographic seal. A root-authorized
`release-delegation-root.json` defines disjoint snapshot and timestamp roles; the snapshot
binds every Run 155 seal artifact and the timestamp binds the exact snapshot. Monotonic
versions, root-chain-prefix rebinding, bounded expiry, and live freeze checks prevent
rollback to an otherwise valid but stale release view.

Break-glass root recovery uses a **separately pinned recovery root**, not the potentially
compromised release-root threshold. Recovery requires fresh Ed25519 M-of-N signatures
across independently pinned recovery channels and operators. The replacement root must
self-satisfy its new-root threshold, permanently exclude declared compromised root keys,
and preserve governance/emergency policy authority exactly. See
[`RELEASE_DELEGATED_TRUST_GUIDE.md`](RELEASE_DELEGATED_TRUST_GUIDE.md).

### Run 157 — recovered-root continuity and X.509 key attestation

Run 157 makes an accepted Run 156 replacement root the only valid predecessor for later
cryptographic governance/root rotation. It adds provider-neutral X.509 attestation of
every recovered/new root key against independently SHA-256-pinned attestation trust roots
and a self-contained offline-verifiable continuity bundle. Details are in
[`RELEASE_ROOT_CONTINUITY_GUIDE.md`](RELEASE_ROOT_CONTINUITY_GUIDE.md).

### Run 158 — hardware attestation lifecycle and revocation

Run 158 adds root-threshold-governed attestation CA rotation, independent threshold-signed
certificate-status snapshots, sticky revocation with historical-time semantics, and
certificate-bound vendor/device claim verification on top of Run 157. See
[`RELEASE_ATTESTATION_LIFECYCLE_GUIDE.md`](RELEASE_ATTESTATION_LIFECYCLE_GUIDE.md).

### Run 159 — native OCSP/CRL status provenance and anti-equivocation

`_hf_spaces_proxy/security/verify_native_status_provenance.py` independently verifies
raw DER CRLs and OCSP responses for every Run 158 attestation leaf, preserves the exact
native bytes and responder certificate evidence, requires both source kinds by default,
and fails closed on any CRL↔OCSP or native↔Run-158 disagreement. CRL Number and native
update-time continuity prevent status rollback across refreshes. Optional vendor-native
evidence profiles require an explicitly configured executable verifier and otherwise
fail closed. See [`RELEASE_NATIVE_STATUS_GUIDE.md`](RELEASE_NATIVE_STATUS_GUIDE.md).

### Run 160 — immutable native-status evidence archival and recovery

`_hf_spaces_proxy/security/archive_native_status_evidence.py` turns the complete Run 159
native-status output into one deterministic archival subject, replicates it create-only to
independently operated immutable archives, and requires a separate read-only verifier for
each remote copy. Recovery requires byte-identical agreement from multiple independent
archive readers plus out-of-band pins for both the archive SHA-256 and Run 159 chain head;
any available conflicting copy fails closed. See
[`RELEASE_NATIVE_ARCHIVE_GUIDE.md`](RELEASE_NATIVE_ARCHIVE_GUIDE.md).

### Run 161 — cryptographic archive retention and health continuity

`_hf_spaces_proxy/security/audit_archive_retention.py` adds an append-only durability layer
above Run 160. An out-of-band-pinned Ed25519 threshold root authorizes exact archive
membership and migration. Each storage provider signs its immutable version ID,
retention/legal-hold state, and challenge-bound read-back of the exact Run 160 artifact;
a separate read-only auditor signs an independent read-back of that same version.
Migration cannot authorize retirement until every member of the new set passes the live
audit and the minimum independent durable-copy count remains satisfied. See
[`RELEASE_ARCHIVE_HEALTH_GUIDE.md`](RELEASE_ARCHIVE_HEALTH_GUIDE.md).

### Run 162 release-security note

Archive-retention health can be independently witnessed and a compromised retention root
can be recovered without granting retirement authority. See
[`RELEASE_ARCHIVE_WITNESS_GUIDE.md`](RELEASE_ARCHIVE_WITNESS_GUIDE.md).

### Run 163 release-security note

External archive-health anchoring and witness-root recovery are documented in [`RELEASE_ARCHIVE_ANCHOR_GUIDE.md`](RELEASE_ARCHIVE_ANCHOR_GUIDE.md). Run 163 hash-links each Run 162 witness head across independent channels with separate observers and fails closed on any split view; recovery cannot rewrite already anchored epochs.

### Run 164 release-security note

Run 164 upgrades Run 163's signed hash-linked external channels to independently verified
RFC6962-style Merkle transparency. `verify_archive_merkle_transparency.py` verifies the
exact Run 163 leaf inclusion, cryptographic consistency from each log's previously
accepted tree root, and an independent cross-channel gossip view. See
[`RELEASE_ARCHIVE_MERKLE_GUIDE.md`](RELEASE_ARCHIVE_MERKLE_GUIDE.md).

### Run 165 release-security note

Run 165 adds threshold-governed Merkle log/gossip key lifecycle above Run 164. Scheduled
rotation requires an explicit old + new checkpoint handoff; compromise recovery uses a
separately pinned recovery quorum and permanently revokes replaced log-key fingerprints.
See [`RELEASE_ARCHIVE_LOG_AUTHORITY_GUIDE.md`](RELEASE_ARCHIVE_LOG_AUTHORITY_GUIDE.md).

### Run 166 — post-recovery Merkle authority continuity

Release-security tooling now includes Run 166, which continues RFC6962 archive-health Merkle trees using the rotated/recovered active log authority accepted by Run 165. The first post-handoff checkpoint proves consistency from Run 165's preserved Run 164 checkpoint; retired or compromised keys are not required to append future epochs. See [`RELEASE_ARCHIVE_MERKLE_CONTINUITY_GUIDE.md`](RELEASE_ARCHIVE_MERKLE_CONTINUITY_GUIDE.md).

### Run 167 — recursive Merkle authority re-bridge
Run 167 re-bridges a later scheduled rotation or compromise recovery from the newest accepted Run 166/Run 167 RFC6962 checkpoint, then appends the next leaf under the replacement authority. Append-only epochs remain supported between rotations; see [`RELEASE_ARCHIVE_MERKLE_REBRIDGE_GUIDE.md`](RELEASE_ARCHIVE_MERKLE_REBRIDGE_GUIDE.md).

### Run 168 release-authority cold recovery

The release-security chain can preserve a complete Run 167 recursive Merkle-authority
checkpoint across independent immutable archives and recover the active log/gossip
authority, permanent revocations, and latest RFC6962 checkpoints using out-of-band
rollback pins. See [`RELEASE_ARCHIVE_MERKLE_RECOVERY_GUIDE.md`](RELEASE_ARCHIVE_MERKLE_RECOVERY_GUIDE.md).

### Run 169 — hermetic release-security replay clock


Run 169 removes the wall-clock dependency from the synthetic Run 159 native-status fixture
that feeds Runs 160–168. Release/provenance replay is now deterministic across calendar
time, while production freshness and expiry checks remain live and fail closed. See
[`RELEASE_TEST_CLOCK_HERMETICITY_GUIDE.md`](RELEASE_TEST_CLOCK_HERMETICITY_GUIDE.md).

### Run 170 — hermetic external-tool release gates

Run 170 isolates both synthetic and production release subprocess authority. Run 149's
Git patch proof is independent of executor `GIT_*` state, while production `git apply` uses
a system-default or explicitly pinned absolute Git executable with isolated configuration
and no ambient secrets. All publisher/verifier/witness/archive/gossip/recovery subprocesses
receive an explicit minimal environment rather than inheriting the proxy/release executor's
credentials. See [`RELEASE_PROCESS_HERMETICITY_GUIDE.md`](RELEASE_PROCESS_HERMETICITY_GUIDE.md).
