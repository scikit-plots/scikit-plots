# scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_publication_request_cli.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""Validate one transported reviewed draft and build a JSON-only review bundle.

This CLI is the repository trust boundary used by the GitHub Actions publication
workflow.  It deliberately revalidates the browser/proxy envelope instead of
trusting transport-side validation.  The template's offline
``tools/learn_content.py apply`` calls :func:`plan_publication_request` too, so
a handoff applied in a checkout gives the same plan as the pull request.

Notes
-----
**User note** -- Publishing never duplicates a subject. A record draft whose
subject already exists (same kind, and the same source URL or the same title up
to case and punctuation) is published as new *generations* of that record's
sections; the active generation changes only through the reviewed pull request.
Send ``as_new_record: true`` to create a separate record instead.

A draft made against an older catalog is planned against the current one when
every operation still applies; it fails only on a real conflict (a context
record or target that no longer exists, an explicit ID that is taken). The plan
records what was decided in ``review``: the identity (``new-record`` or
``new-generation``), the revision the draft was generated against, and whether
the catalog changed since.

**Developer note** -- Identity is decided once, here, for the online workflow and
the offline path alike; :func:`_same_subject` is the only rule.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys  # ruff: ignore[unused-import]
import unicodedata
from pathlib import Path

from ._credentials import refusal
from ._materialize import load_content_tree
from ._publication import (
    MAX_OPERATIONS,
    PAGE_OVERVIEW_DRAFT_CONTRACT,
    PUBLICATION_CONTRACT,
    RECORD_DRAFT_CONTRACT,
    SKILL_DRAFT_CONTRACT,
    TOPIC_PROMPT_DRAFT_CONTRACT,
    publication_plan,
    record_from_draft,
    suggested_artifact_id,
)
from ._publication_cli import _write_bundle
from ._schema import FEEDBACK_EVENT_ID_PATTERN, LearnValidationError, timestamp

logger = logging.getLogger(__name__)

REQUEST_CONTRACT = "learn.publication-request.v1"
SECTION_DRAFT_CONTRACT = "learn.section-draft.v2"
_MAX_REQUEST_BYTES = 60_000
_TREE_REVISION = re.compile(r"tree-[0-9a-f]{16}")
_MAX_CONTEXT_IDS = 64
#: The section a record draft's summary becomes a generation of, per kind.
_SUMMARY_SECTION = {"topic": "summary", "problem": "statement", "source": "overview"}


def _load_request(path):
    raw = Path(path).read_bytes()
    if not raw or len(raw) > _MAX_REQUEST_BYTES:
        raise LearnValidationError("publication request: encoded size exceeds limit")

    def duplicates(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise LearnValidationError(
                    f"publication request: duplicate JSON key {key!r}"
                )
            out[key] = value
        return out

    def nonfinite(value):
        raise LearnValidationError(
            f"publication request: non-finite number {value!r} is not allowed"
        )

    try:
        value = json.loads(
            raw,
            object_pairs_hook=duplicates,
            parse_constant=nonfinite,
        )
    except LearnValidationError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise LearnValidationError("publication request: invalid JSON") from exc
    if not isinstance(value, dict):
        raise LearnValidationError("publication request: expected object")
    return value


def _text(value, *, path, limit, empty=False):
    if not isinstance(value, str):
        raise LearnValidationError(f"{path}: expected string")
    value = value.strip()
    if not empty and not value:
        raise LearnValidationError(f"{path}: expected non-empty string")
    if len(value) > limit:
        raise LearnValidationError(f"{path}: exceeds limit")
    return value


def _public_display_name(value, *, path="contributor.display_name"):
    value = _text(value, path=path, limit=80, empty=True)
    if any(
        ord(ch) < 32 or ord(ch) == 127  # ruff: ignore[magic-value-comparison]
        for ch in value
    ):
        raise LearnValidationError(f"{path}: control characters are not allowed")
    return value or "Anonymous"


def _contributor_display_name(request):
    """Return bounded public credit without treating it as verified identity."""
    if "contributor" in request:
        value = request.get("contributor")
        if not isinstance(value, dict) or set(value) - {"display_name"}:
            raise LearnValidationError("contributor: expected {display_name}")
        return _public_display_name(value.get("display_name", ""))
    if "author" in request:
        return _text(request.get("author"), path="author", limit=80)
    return "Anonymous"


def _generation_created_at(draft, subject):
    """Return deterministic accepted-generation time from reviewed draft metadata."""
    candidates = []
    provenance = draft.get("provenance") if isinstance(draft, dict) else None
    if isinstance(provenance, dict):
        candidates.append(provenance.get("generated_at"))
    if isinstance(draft, dict):
        candidates.append(draft.get("generated_at"))
    for raw in candidates:
        if not isinstance(raw, str):
            continue
        value = re.sub(r"\.\d{1,6}Z$", "Z", raw.strip())
        try:
            return timestamp(value, "generation.created_at")
        except LearnValidationError:
            continue
    return timestamp(subject.get("created_at"), "subject.created_at")


def _generation_provenance(draft):
    """Project only bounded public model/workflow provenance into canonical JSON."""
    source = draft.get("provenance") if isinstance(draft, dict) else None
    if not isinstance(source, dict):
        source = draft if isinstance(draft, dict) else {}
    result = {}
    for key, limit in (
        ("authorship", 40),
        ("model", 200),
        ("workflow_id", 120),
        ("agent", 120),
        ("skill", 120),
        ("request_id", 200),
    ):
        if isinstance(source.get(key), str):
            result[key] = _text(
                source[key],
                path="generation.provenance." + key,
                limit=limit,
                empty=True,
            )
    return result


def _normalized_url(value):
    return str(value or "").strip().rstrip("/").casefold()


def _title_key(value):
    """Return a title's identity: every letter and digit, in any script.

    NFKC folds compatibility forms, ``casefold`` removes case (including
    non-English rules), and everything that is not a letter or digit only
    separates words. Nothing is truncated, so two long titles that share a
    prefix stay different subjects, and non-Latin titles keep their words.
    """
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    words = "".join(ch if ch.isalnum() else " " for ch in text).split()
    return " ".join(words)


def _same_subject(tree, draft):
    """Return the existing record a record draft describes, or None.

    A subject is one kind plus one identity: for a source, its URL; for any
    record, its full title up to case, punctuation and spacing
    (:func:`_title_key`). Record IDs are not compared, because many are
    chosen by hand (``topic-lda-qda``) and title-derived IDs are truncated.
    Catalog order decides between several matches, so the answer is
    deterministic.
    """
    kind = draft.get("kind")
    key = _title_key(draft.get("title"))
    if kind not in _SUMMARY_SECTION or not key:
        return None
    candidates = [row for row in tree.catalog["subjects"] if row.get("kind") == kind]
    url = _normalized_url(draft.get("url")) if kind == "source" else ""
    by_url = (
        row for row in candidates if url and _normalized_url(row.get("url")) == url
    )
    by_title = (row for row in candidates if _title_key(row.get("title")) == key)
    return next(by_url, None) or next(by_title, None)


def _generation_operations(draft, subject, *, contributor, metadata_reviewed):
    """Turn a record draft of an existing subject into section generations.

    The draft is validated as a record first (the same rules as creating one);
    its summary becomes a generation of the kind's summary section, and each
    non-empty section a generation of the section with the same ID, added when
    the record does not have it yet.
    """
    probe = record_from_draft(
        draft,
        record_id=subject["id"],
        created_at=subject["created_at"],
        metadata_reviewed=metadata_reviewed,
        contributor=contributor,
    )
    created_at = _generation_created_at(draft, subject)
    provenance = _generation_provenance(draft)
    bodies = {}
    summary_id = _SUMMARY_SECTION[subject["kind"]]
    if probe["summary"].strip():
        bodies[summary_id] = (
            "Summary" if summary_id == "summary" else summary_id.title(),
            probe["summary"],
        )
    for section in probe["sections"]:
        if section.get("body", "").strip():
            bodies[section["id"]] = (section["title"], section["body"])
    if not bodies:
        raise LearnValidationError("publication request.draft: no content to publish")
    if len(bodies) > MAX_OPERATIONS:
        raise LearnValidationError(
            f"publication request.draft: more than {MAX_OPERATIONS} sections in one publication"
        )
    existing_titles = {
        row["id"]: row.get("title") for row in subject.get("sections", [])
    }
    return [
        {
            "op": "upsert-section",
            "subject_id": subject["id"],
            "section_id": section_id,
            "title": existing_titles.get(section_id) or title,
            "body": body,
            "contributor": contributor,
            "created_at": created_at,
            "provenance": provenance,
        }
        for section_id, (title, body) in bodies.items()
    ]


def _check_context(tree, draft):
    """Fail when a context record the draft was generated from is gone."""
    provenance = draft.get("provenance")
    ids = provenance.get("context_ids", []) if isinstance(provenance, dict) else []
    if not isinstance(ids, list) or len(ids) > _MAX_CONTEXT_IDS:
        raise LearnValidationError("draft.provenance.context_ids: invalid list")
    known = {row["id"] for row in tree.catalog["subjects"]}
    known.update(row["id"] for row in tree.prompts)
    known.update(row["id"] for row in tree.skills)
    for value in ids:
        if not isinstance(value, str) or not value.strip():
            raise LearnValidationError(
                "draft.provenance.context_ids: invalid identifier"
            )
        if value not in known:
            raise LearnValidationError(
                f"draft.provenance.context_ids: context record {value!r} no longer "
                "exists; regenerate the draft"
            )
    return list(ids)


def _existing_subject_operations(request, draft, same, contributor, review):
    """Return section-generation operations for a draft of an existing record."""
    if draft.get("kind") == "source" and request.get("metadata_reviewed") is not True:
        raise LearnValidationError(
            "metadata_reviewed: explicit Source metadata review is required"
        )
    review["identity"] = "new-generation"
    review["subject_id"] = same["id"]
    return _generation_operations(
        draft,
        same,
        contributor=contributor,
        metadata_reviewed=request.get("metadata_reviewed") is True,
    )


def _creation_operation(tree, request, draft, contributor, review):
    """Return the operation(s) that publish a record, prompt or skill draft.

    A record draft of an existing subject (:func:`_same_subject`) becomes new
    section generations of that record unless ``as_new_record`` is true;
    anything else creates a record, prompt or skill with a free ID. The
    decision is written to ``review`` (``identity`` and ``subject_id``).
    """
    contract = draft.get("contract")
    existing_ids = [subject["id"] for subject in tree.catalog["subjects"]]
    existing_ids.extend(prompt["id"] for prompt in tree.prompts)
    existing_ids.extend(skill["id"] for skill in tree.skills)
    as_new_record = request.get("as_new_record", False)
    if not isinstance(as_new_record, bool):
        raise LearnValidationError("as_new_record: expected true or false")
    artifact_id = request.get("artifact_id", "auto")
    if (
        contract == RECORD_DRAFT_CONTRACT
        and artifact_id == "auto"
        and not as_new_record
    ):
        same = _same_subject(tree, draft)
        if same is not None:
            return _existing_subject_operations(
                request, draft, same, contributor, review
            )
    if artifact_id == "auto":
        artifact_id = suggested_artifact_id(draft, existing_ids=existing_ids)
    else:
        artifact_id = _text(artifact_id, path="artifact_id", limit=64)
        if artifact_id in existing_ids:
            raise LearnValidationError(
                f"artifact_id: {artifact_id!r} is taken; leave it 'auto' or choose another"
            )
    review["identity"] = "new-record"
    review["subject_id"] = artifact_id

    if contract == TOPIC_PROMPT_DRAFT_CONTRACT:
        order = request.get("order")
        if order is None:
            order = max((prompt["order"] for prompt in tree.prompts), default=0) + 10
        return {
            "op": "create-topic-prompt",
            "prompt_id": artifact_id,
            "author": contributor,
            "order": order,
            "default_enabled": bool(request.get("default_enabled", False)),
            "draft": draft,
        }
    if contract == SKILL_DRAFT_CONTRACT:
        order = request.get("order")
        if order is None:
            order = max((skill["order"] for skill in tree.skills), default=0) + 10
        return {
            "op": "create-skill",
            "skill_id": artifact_id,
            "author": contributor,
            "order": order,
            "default_enabled": bool(request.get("default_enabled", False)),
            "draft": draft,
        }
    created_at = timestamp(request.get("created_at"), "created_at")
    op = {
        "op": "create-record",
        "record_id": artifact_id,
        "created_at": created_at,
        "contributor": contributor,
        "draft": draft,
    }
    if draft.get("kind") == "source":
        if request.get("metadata_reviewed") is not True:
            raise LearnValidationError(
                "metadata_reviewed: explicit Source metadata review is required"
            )
        op["metadata_reviewed"] = True
    return op


def _request_operation(root, request, review):  # noqa: PLR0912
    if request.get("contract") != REQUEST_CONTRACT:
        raise LearnValidationError("publication request: unsupported contract/action")
    action = request.get("action")
    if action not in {"publish", "feedback"}:
        raise LearnValidationError("publication request: unsupported contract/action")

    feedback_allowed = {
        "contract",
        "action",
        "base_revision",
        "subject_id",
        "section_id",
        "generation_id",
        "feedback_id",
        "rating",
        "comment",
        "contributor",
        "feedback_mode",
    }
    publish_allowed = {
        "contract",
        "action",
        "draft",
        "base_revision",
        "created_at",
        "metadata_reviewed",
        "artifact_id",
        "author",
        "contributor",
        "order",
        "default_enabled",
        "subject_id",
        "section_id",
        "section_title",
        "as_new_record",
    }
    allowed = feedback_allowed if action == "feedback" else publish_allowed
    if set(request) - allowed:
        raise LearnValidationError(
            f"{action} request: unexpected fields: "
            + ", ".join(sorted(set(request) - allowed))
        )
    if "base_revision" not in request:
        raise LearnValidationError("publication request: missing required fields")
    contributor = _contributor_display_name(request)
    base_revision = _text(
        request.get("base_revision"),
        path="publication request.base_revision",
        limit=128,
    )
    if not _TREE_REVISION.fullmatch(base_revision):
        raise LearnValidationError(
            "publication request.base_revision: invalid tree revision"
        )
    tree = load_content_tree(root)
    # A stale base is not a conflict by itself. Every operation is planned
    # against the current tree, and each one fails closed when its target or
    # context no longer exists (feedback: the generation; a section: its
    # subject; a record draft: its context records; an explicit ID: taken).
    # Other merges in between therefore never invalidate an unrelated
    # contribution, and the reviewer sees in ``review`` that the base moved.
    review["generated_against"] = base_revision
    review["current_revision"] = tree.catalog["revision"]
    review["stale_base"] = tree.catalog["revision"] != base_revision

    if action == "feedback":
        required = {
            "subject_id",
            "section_id",
            "generation_id",
            "feedback_id",
            "rating",
        }
        if not required.issubset(request):
            raise LearnValidationError("feedback request: missing required fields")
        rating = request.get("rating")
        if (
            isinstance(rating, bool)
            or not isinstance(rating, int)
            or not -5 <= rating <= 5  # ruff: ignore[magic-value-comparison]
        ):
            raise LearnValidationError("rating: expected integer from -5 to 5")
        feedback_id = _text(request["feedback_id"], path="feedback_id", limit=64)
        if not FEEDBACK_EVENT_ID_PATTERN.fullmatch(feedback_id):
            raise LearnValidationError(
                "feedback_id: expected opaque reviewed-feedback event nonce"
            )
        op = {
            "op": "rate-section-generation",
            "subject_id": _text(request["subject_id"], path="subject_id", limit=64),
            "section_id": _text(request["section_id"], path="section_id", limit=64),
            "generation_id": _text(
                request["generation_id"], path="generation_id", limit=64
            ),
            "feedback_id": feedback_id,
            "rating": rating,
            "contributor": contributor,
        }
        if "comment" in request:
            comment = _text(
                request.get("comment", ""), path="comment", limit=2000, empty=True
            )
            if any(
                (
                    ord(ch) < 32  # ruff: ignore[magic-value-comparison]
                    and ch not in "\t\n\r"
                )
                or ord(ch) == 127  # ruff: ignore[magic-value-comparison]
                for ch in comment
            ):
                raise LearnValidationError(
                    "comment: contains unsupported control characters",
                )
            if comment:
                op["comment"] = comment
        if "feedback_mode" in request:
            mode = _text(request.get("feedback_mode"), path="feedback_mode", limit=16)
            if mode not in {"quick", "detailed"}:
                raise LearnValidationError(
                    "feedback_mode: expected quick or detailed",
                )
            if mode == "quick" and rating not in {-1, 1}:
                raise LearnValidationError(
                    "rating: quick feedback must be -1 or 1",
                )
            op["feedback_mode"] = mode
        return tree, op

    if "draft" not in request:
        raise LearnValidationError(
            "publication request: missing required fields",
        )
    draft = request.get("draft")
    if not isinstance(draft, dict):
        raise LearnValidationError(
            "publication request.draft: expected object",
        )
    provenance = draft.get("provenance")
    embedded_revision = ""
    if isinstance(provenance, dict) and isinstance(
        provenance.get("base_revision"),
        str,
    ):
        embedded_revision = provenance["base_revision"].strip()
    elif isinstance(draft.get("base_revision"), str):
        embedded_revision = draft["base_revision"].strip()
    if embedded_revision and embedded_revision != base_revision:
        raise LearnValidationError(
            "publication request: draft/base revision mismatch",
        )
    review["context_ids"] = _check_context(tree, draft)

    contract = draft.get("contract")
    if contract in {
        RECORD_DRAFT_CONTRACT,
        TOPIC_PROMPT_DRAFT_CONTRACT,
        SKILL_DRAFT_CONTRACT,
    }:
        return tree, _creation_operation(tree, request, draft, contributor, review)

    if contract == PAGE_OVERVIEW_DRAFT_CONTRACT:
        subject_id = _text(
            request.get("subject_id"),
            path="subject_id",
            limit=128,
        )
        section_id = _text(
            request.get("section_id", "summary"),
            path="section_id",
            limit=128,
        )
        title = _text(
            request.get("section_title", "Summary"),
            path="section_title",
            limit=200,
        )
        body = _text(
            draft.get("body"),
            path="draft.body",
            limit=50_000,
            empty=True,
        )
        subject = next(
            (row for row in tree.catalog["subjects"] if row["id"] == subject_id), None
        )
        if subject is None:
            raise LearnValidationError("subject_id: target subject does not exist")
        return tree, {
            "op": "upsert-section",
            "subject_id": subject_id,
            "section_id": section_id,
            "title": title,
            "body": body,
            "contributor": contributor,
            "created_at": _generation_created_at(draft, subject),
            "provenance": _generation_provenance(draft),
        }

    if contract == SECTION_DRAFT_CONTRACT:
        subject_id = _text(request.get("subject_id"), path="subject_id", limit=128)
        section_id = _text(request.get("section_id"), path="section_id", limit=128)
        title = _text(
            request.get("section_title", draft.get("title")),
            path="section_title",
            limit=200,
        )
        body = _text(draft.get("body"), path="draft.body", limit=50_000, empty=True)
        subject = next(
            (row for row in tree.catalog["subjects"] if row["id"] == subject_id), None
        )
        if subject is None:
            raise LearnValidationError("subject_id: target subject does not exist")
        return tree, {
            "op": "upsert-section",
            "subject_id": subject_id,
            "section_id": section_id,
            "title": title,
            "body": body,
            "contributor": contributor,
            "created_at": _generation_created_at(draft, subject),
            "provenance": _generation_provenance(draft),
        }

    raise LearnValidationError("publication request.draft.contract: unsupported")


def plan_publication_request(content_root, request):
    """
    Plan one publication request against the current canonical tree.

    Parameters
    ----------
    content_root : str or pathlib.Path
        The canonical ``learn-ai`` directory.
    request : dict
        A ``learn.publication-request.v1`` document.

    Returns
    -------
    dict
        The :func:`~._publication.publication_plan` result plus ``review``:
        ``identity`` (``new-record``, ``new-generation``; absent for
        feedback, section and definition requests), ``subject_id``,
        ``generated_against``, ``current_revision``, ``stale_base`` and
        ``context_ids``.

    Raises
    ------
    LearnValidationError
        On an invalid request, a real conflict with the current tree, or a
        text that holds a key or a token.
    """
    # Again here: a request can reach the workflow without the proxy.
    reason = refusal(request)
    if reason:
        raise LearnValidationError(reason)
    review = {}
    tree, operation = _request_operation(content_root, request, review)
    operations = operation if isinstance(operation, list) else [operation]
    publication = {
        "contract": PUBLICATION_CONTRACT,
        "base_revision": tree.catalog["revision"],
        "operations": operations,
    }
    plan = publication_plan(content_root, publication)
    plan["review"] = review
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("content_root")
    parser.add_argument("request")
    parser.add_argument("destination")
    parser.add_argument("--repo-prefix", default="docs/source/learn-ai")
    args = parser.parse_args(argv)
    request = _load_request(args.request)
    plan = plan_publication_request(Path(args.content_root), request)
    manifest = _write_bundle(plan, args.destination, args.repo_prefix)
    logger.info(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
