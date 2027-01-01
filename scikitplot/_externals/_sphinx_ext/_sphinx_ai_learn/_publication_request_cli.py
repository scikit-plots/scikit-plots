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
from pathlib import Path

from ._credentials import refusal
from ._generation import draft_provenance, noted, section_generation_id
from ._join import normalized_url, title_key
from ._materialize import load_content_tree
from ._publication import (
    LIST_SECTIONS,
    MAX_OPERATIONS,
    PAGE_OVERVIEW_DRAFT_CONTRACT,
    PUBLICATION_CONTRACT,
    RECORD_DRAFT_CONTRACT,
    SKILL_DRAFT_CONTRACT,
    SUMMARY_SECTION,
    TOPIC_PROMPT_DRAFT_CONTRACT,
    draft_section,
    publication_plan,
    record_from_draft,
    same_definition,
    suggested_artifact_id,
)
from ._publication_cli import _write_bundle
from ._readable import bare_json, readable_json
from ._recipe import recipe_of
from ._schema import (
    FEEDBACK_EVENT_ID_PATTERN,
    MAX_RECIPE_RECORDS,
    LearnValidationError,
    timestamp,
)

logger = logging.getLogger(__name__)

REQUEST_CONTRACT = "learn.publication-request.v1"
SECTION_DRAFT_CONTRACT = "learn.section-draft.v2"
_MAX_REQUEST_BYTES = 60_000
_TREE_REVISION = re.compile(r"tree-[0-9a-f]{16}")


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


def _same_subject(tree, draft):
    """Return the existing record a record draft describes, or None.

    A subject is one kind plus one identity: for a source, its URL; for any
    record, its full title up to case, punctuation and spaces, with its signs
    (:func:`~._join.title_key`). Record IDs are not compared, because many are
    chosen by hand (``topic-lda-qda``) and title-derived IDs are truncated.
    Catalog order decides between several matches, so the answer is
    deterministic.
    """
    kind = draft.get("kind")
    key = title_key(draft.get("title"))
    if kind not in SUMMARY_SECTION or not key:
        return None
    candidates = [row for row in tree.catalog["subjects"] if row.get("kind") == kind]
    url = normalized_url(draft.get("url")) if kind == "source" else ""
    by_url = (
        row for row in candidates if url and normalized_url(row.get("url")) == url
    )
    by_title = (row for row in candidates if title_key(row.get("title")) == key)
    return next(by_url, None) or next(by_title, None)


def _records(tree):
    """Return everything that a draft can name as its context, by identifier."""
    rows = (*tree.prompts, *tree.skills, *tree.catalog["subjects"])
    return {row["id"]: row for row in rows}


def _kept(tree, draft, review, own="", section_id=""):
    """
    Return the recipe of a draft as a part of an operation, or nothing.

    Parameters
    ----------
    tree : ContentTree
        The records as they are now.
    draft : dict
        The draft to publish.
    review : dict
        Says whether something was published since the draft was made.
    own, section_id : str, optional
        The record, and the part of it whose text the model was given.
    """
    known = _records(tree)
    subject = known.get(own, {})
    read = ""
    for section in subject.get("sections", ()):
        if section["id"] == section_id:
            read = section_generation_id(subject, section)
            if review["stale_base"]:
                # The draft says it, for a version that was there when it was made.
                made = _generation_created_at(draft, subject)
                rows = section.get("generations", ())
                versions = {row["id"] for row in rows if row["created_at"] <= made}
                said = noted(draft).get("read_generation")
                if not rows:
                    versions = {read}
                read = said if isinstance(said, str) and said in versions else ""
    recipe = recipe_of(
        draft, known, unchanged=not review["stale_base"], own=own, read=read
    )
    return {"recipe": recipe} if recipe else {}


def _written_alone(draft):
    """
    Separate the parts of a record draft that were written one by one.

    Parameters
    ----------
    draft : dict
        A record draft. A part that was asked for alone has its own ``provenance``,
        with the same fields as the one of the draft.

    Returns
    -------
    whole : dict
        The draft with all parts, as if they were written in one go.
    together : dict
        The draft without the parts that were written alone.
    alone : dict of str to dict
        For the identifier of each such part its ``title``, its ``body`` and ``made``,
        what it says about itself.

    Raises
    ------
    LearnValidationError
        For the overview, which is written with the record, and for a part without a text.
    """
    rows = draft.get("sections")
    if (
        draft.get("contract") != RECORD_DRAFT_CONTRACT
        or not isinstance(rows, list)
        or not any(isinstance(row, dict) and "provenance" in row for row in rows)
    ):
        return draft, draft, {}
    whole, together, alone = [], [], {}
    for index, row in enumerate(rows):
        path = f"draft.sections[{index}]"
        plain = row
        if isinstance(row, dict):
            plain = {key: value for key, value in row.items() if key != "provenance"}
        # A name that has to be made comes from the place in the whole draft. So it is
        # made here, once, and not again from the place among fewer parts.
        part = draft_section(plain, path=path, fallback=f"section-{index + 1}")
        plain = {**plain, "id": part["id"]}
        if "provenance" not in row:
            whole.append(plain)
            together.append(plain)
            continue
        if not isinstance(row["provenance"], dict):
            raise LearnValidationError(f"{path}.provenance: expected object")
        facts = {"provenance": row["provenance"]}
        if part["id"] == SUMMARY_SECTION.get(draft.get("kind")):
            raise LearnValidationError(
                f"{path}.provenance: the overview has the one of the draft"
            )
        if not part["body"]:
            raise LearnValidationError(f"{path}.body: text is required")
        whole.append(plain)
        alone[part["id"]] = {**part, "made": facts}
    # A part takes the place of a list, as it does in a draft that was written in one go.
    rest = {
        key: value
        for key, value in draft.items()
        if LIST_SECTIONS.get(key) not in alone
    }
    return {**draft, "sections": whole}, {**rest, "sections": together}, alone


def _part_facts(tree, part, review, subject):
    """
    Return who wrote a part that was written alone, when, and its recipe.

    A part can be older or newer than its draft, so its own ``base_revision`` says
    whether the site has changed since. Without one it is as old as the draft.
    """
    base = part["made"]["provenance"].get("base_revision")
    if base:
        if not isinstance(base, str) or not _TREE_REVISION.fullmatch(base):
            raise LearnValidationError(
                f"draft.sections: {part['id']!r} has an invalid base_revision"
            )
        review = {**review, "stale_base": base != tree.catalog["revision"]}
    return {
        "created_at": _generation_created_at(part["made"], subject),
        "provenance": draft_provenance(part["made"]),
        **_kept(tree, part["made"], review),
    }


def _generation_operations(
    draft, subject, *, contributor, metadata_reviewed, kept, alone
):
    """Turn a record draft of an existing subject into section generations.

    The draft becomes a record first (the same rules as creating one, so its
    summary is a section too), and each non-empty section a generation of the
    section with the same ID, added when the record does not have it yet.
    ``alone`` has the facts of each section that was written one by one.
    """
    probe = record_from_draft(
        draft,
        record_id=subject["id"],
        created_at=subject["created_at"],
        metadata_reviewed=metadata_reviewed,
        contributor=contributor,
    )
    created_at = _generation_created_at(draft, subject)
    provenance = draft_provenance(draft)
    bodies = {
        section["id"]: (section["title"], section["body"])
        for section in probe["sections"]
        if section.get("body", "").strip()
    }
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
            **alone.get(
                section_id,
                {"created_at": created_at, "provenance": provenance, **kept},
            ),
        }
        for section_id, (title, body) in bodies.items()
    ]


def _check_context(tree, draft):
    """
    Return the records that a draft was made from.

    A new record fails when one of them is gone: a press makes it again. A text of a
    record does not, because its author may have edited it by hand. Its recipe names a
    record that is gone by its identifier.
    """
    ids = noted(draft).get("context_ids", [])
    if not isinstance(ids, list) or len(ids) > MAX_RECIPE_RECORDS:
        raise LearnValidationError("draft.provenance.context_ids: invalid list")
    known = _records(tree)
    for value in ids:
        if not isinstance(value, str) or not value.strip():
            raise LearnValidationError(
                "draft.provenance.context_ids: invalid identifier"
            )
        if value not in known and draft.get("contract") in {
            RECORD_DRAFT_CONTRACT,
            TOPIC_PROMPT_DRAFT_CONTRACT,
            SKILL_DRAFT_CONTRACT,
        }:
            raise LearnValidationError(
                f"draft.provenance.context_ids: context record {value!r} no longer "
                "exists; regenerate the draft"
            )
    return list(ids)


def _existing_subject_operations(tree, request, draft, same, review):
    """Return section-generation operations for a draft of an existing record."""
    if draft.get("kind") == "source" and request.get("metadata_reviewed") is not True:
        raise LearnValidationError(
            "metadata_reviewed: explicit Source metadata review is required"
        )
    review["identity"] = "new-generation"
    review["subject_id"] = same["id"]
    whole, _, alone = _written_alone(draft)
    return _generation_operations(
        whole,
        same,
        contributor=_contributor_display_name(request),
        metadata_reviewed=request.get("metadata_reviewed") is True,
        kept=_kept(tree, draft, review, same["id"]),
        alone={
            name: _part_facts(tree, part, review, same) for name, part in alone.items()
        },
    )


def _new_identifier(tree, draft, wanted, review):
    """
    Return the identifier of a new record, prompt or skill, and note it in ``review``.

    A prompt or skill that is published in the same words keeps its identifier: a file
    that is applied twice, or two authors of the same words, make one.
    """
    taken = [
        row["id"]
        for rows in (tree.catalog["subjects"], tree.prompts, tree.skills)
        for row in rows
    ]
    definitions = {
        TOPIC_PROMPT_DRAFT_CONTRACT: tree.prompts,
        SKILL_DRAFT_CONTRACT: tree.skills,
    }.get(draft.get("contract"), ())
    same = same_definition(definitions, draft)
    review["identity"] = "new-record"
    if wanted != "auto":
        wanted = _text(wanted, path="artifact_id", limit=64)
        if wanted in taken:
            raise LearnValidationError(
                f"artifact_id: {wanted!r} is taken; leave it 'auto' or choose another"
            )
    elif same is not None:
        review["identity"] = "same-definition"
        wanted = same["id"]
    else:
        wanted = suggested_artifact_id(draft, existing_ids=taken)
    review["subject_id"] = wanted
    return wanted


def _creation_operation(tree, request, draft, contributor, review):
    """Return the operation(s) that publish a record, prompt or skill draft.

    A record draft of an existing subject (:func:`_same_subject`) becomes new
    section generations of that record unless ``as_new_record`` is true;
    anything else creates a record, prompt or skill with a free ID. The
    decision is written to ``review`` (``identity`` and ``subject_id``).
    """
    contract = draft.get("contract")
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
            return _existing_subject_operations(tree, request, draft, same, review)
    artifact_id = _new_identifier(tree, draft, artifact_id, review)
    kept = _kept(tree, draft, review)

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
            **kept,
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
            **kept,
        }
    created_at = timestamp(request.get("created_at"), "created_at")
    whole, together, alone = _written_alone(draft)
    op = {
        "op": "create-record",
        "record_id": artifact_id,
        "created_at": created_at,
        "contributor": contributor,
        "draft": together,
        **kept,
    }
    if draft.get("kind") == "source":
        if request.get("metadata_reviewed") is not True:
            raise LearnValidationError(
                "metadata_reviewed: explicit Source metadata review is required"
            )
        op["metadata_reviewed"] = True
    if not alone:
        return op
    # All parts together obey the limits of one record: their number and their names.
    record_from_draft(
        whole,
        record_id=artifact_id,
        created_at=created_at,
        metadata_reviewed=op.get("metadata_reviewed", False),
        contributor=contributor,
    )
    subject = {"created_at": created_at}
    return [
        op,
        *(
            {
                "op": "upsert-section",
                "subject_id": artifact_id,
                "section_id": name,
                "title": part["title"],
                "body": part["body"],
                "contributor": contributor,
                **_part_facts(tree, part, review, subject),
            }
            for name, part in alone.items()
        ),
    ]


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
    for part in _written_alone(draft)[2].values():
        made = {"contract": draft["contract"], **part["made"]}
        for name in _check_context(tree, made):
            if name not in review["context_ids"]:
                review["context_ids"].append(name)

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
            # Only a model makes such a draft, and its first versions did not say so.
            "provenance": {
                "authorship": "ai-generated",
                **draft_provenance(draft),
            },
            **_kept(
                tree,
                draft,
                review,
                subject_id,
                section_id if "sections" in (draft.get("contexts") or ()) else "",
            ),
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
            "provenance": draft_provenance(draft),
            **_kept(tree, draft, review, subject_id, section_id),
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
        ``context_ids``, and ``unseen_characters_removed`` when a text held
        characters that no screen shows.

    Raises
    ------
    LearnValidationError
        On an invalid request, a real conflict with the current tree, or a
        text that holds a key or a token.
    """
    # Again here: a request can reach the workflow without the page and the proxy. First
    # the text as a screen shows it, then the look for a key in that text.
    request, unseen = readable_json(request)
    reason = refusal(request) or refusal(bare_json(request))
    if reason:
        raise LearnValidationError(reason)
    review = {"unseen_characters_removed": unseen} if unseen else {}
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
