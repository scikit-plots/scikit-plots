"""
Hostile-sample gate: a small crafted input per reader format.

Each sample is a few kilobytes on disk and is built to expand far past
its size (repeated cells, a cell reference past the last column,
compressed streams, a compressed archive member, nested entities). The
gate reads it through the public entry point, ``DocumentReader.create``,
with default settings, and requires that it

- ends within a wall-clock ceiling and a traced-memory ceiling, and
- either is refused with ``ValueError`` (the readers' refusal type,
  ``XmlSecurityError`` included) or yields bounded text. A sample in
  ``_MUST_READ`` sits just within a limit and must be read: it measures
  the most that limit accepts.

Notes
-----
**User note.** A failure here means a small file could take a reader
long or deep into memory with the default settings; the sample names
the format and the expansion it uses.

**Developer note.** Each read runs in a child process, so the time
ceiling stops a runaway read. Memory is ``tracemalloc``'s peak in the
child: Python allocations only, portable across platforms, deterministic
for one interpreter. The
ceilings are an order of magnitude above a bounded read and an order
below the blow-ups this class produced (2.9 GB, 827 MB, 4e9 characters),
so the gate is neither flaky nor blind. A new reader format adds one row
to ``_SAMPLES``; ``test_every_reader_format_has_a_sample`` enforces it. A
sample over a ceiling on the current code is listed in ``_OPEN`` with its
finding (a strict ``xfail``), so the fix must remove it.
"""

from __future__ import annotations

import base64
import bz2
import gzip
import hashlib
import io
import json
import lzma
import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Callable

import pytest

from scikitplot.corpus._readers.tests.test__office import (
    _cell,
    _docx,
    _odf,
    _p,
    _pptx,
    _row,
    _sheet,
    _slide,
    _xlsx,
)
from scikitplot.corpus.tests.test__text_limit import _shared_stream_pdf

#: Largest crafted file on disk; the point is a small input.
MAX_SAMPLE_BYTES = 64 * 1024
#: Wall-clock ceiling for one read, in seconds.
MAX_SECONDS = 20.0
#: Traced-memory peak ceiling for one read, in bytes.
MAX_PEAK_BYTES = 64 * 1024 * 1024
#: Ceiling on the text a sample may yield when it is not refused.
MAX_YIELDED_CHARS = 64 * 1024 * 1024

_REPEATED_PARAGRAPHS = 150_000


def _xlsx_far_column(path: Path) -> Path:
    """One cell past column XFD: the row would be built to that width."""
    rows = '<row r="1"><c r="AAAAAAA1" t="inlineStr"><is><t>x</t></is></c></row>'
    return _xlsx(path, [("S", _sheet(rows), None)])


def _ods_repeat_both_axes(path: Path) -> Path:
    """One cell repeated on both axes: about 34e9 characters if streamed."""
    cell = _cell("x" * 64, repeat=16_384)
    return _odf(
        path,
        "spreadsheet",
        '<table:table table:name="T">' + _row(cell, repeat=1_048_576) + "</table:table>",
    )


def _docx_compressed_body(path: Path) -> Path:
    """A highly compressible body: millions of characters from kilobytes."""
    return _docx(path, _p("x" * 64) * _REPEATED_PARAGRAPHS)


def _pptx_compressed_slide(path: Path) -> Path:
    """One slide of repeated paragraphs, the same expansion as the docx."""
    return _pptx(path, [("s1.xml", _slide(*["x" * 64] * _REPEATED_PARAGRAPHS))], ["s1.xml"])


def _docx_part_at_the_ratio_limit(path: Path) -> Path:
    """
    The most a small package may cost: a part just within the part limit.

    Incompressible padding brings the file to about 32 kB, so its 1.55 MB
    body is within ``max_part_bytes_per_byte`` and must be read. (At the
    64 KiB sample bound the same read took 5.5 s and 34 MiB; the smaller
    file keeps slow runners clear of the time ceiling.)
    """
    _docx(path, _p("x" * 64) * 16_000)
    pad = b"".join(
        hashlib.sha256(i.to_bytes(4, "big")).digest() for i in range(1024)
    )[: 32_000 - path.stat().st_size]
    with zipfile.ZipFile(path, "a", zipfile.ZIP_STORED) as zf:
        zf.writestr("docProps/thumbnail.bin", pad)
    return path


def _pdf_shared_stream(path: Path) -> Path:
    """One compressed content stream shared by many pages."""
    return _shared_stream_pdf(path, 40_000, 400)


def _zip_compressed_member(path: Path) -> Path:
    """A text member that inflates about 1000x."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        with zf.open("a.txt", "w") as member:
            block = ("x" * 1023 + "\n").encode("ascii") * 1024
            for _ in range(24):  # 24 MiB inflated
                member.write(block)
    return path


def _zip_member_at_the_text_floor(path: Path) -> Path:
    """
    The most text a tiny archive may yield: one member of 1 Mi characters.

    Within both archive limits (4 Mi bytes extracted, 1 Mi characters), so
    it must be read.
    """
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.writestr("a.txt", ("x" * 1023 + "\n") * 1024)
    return path


def _xml_nested_entities(path: Path) -> Path:
    """Nested entity expansion ("billion laughs")."""
    entities = '<!ENTITY e0 "' + "x" * 16 + '">' + "".join(
        f'<!ENTITY e{i} "' + f"&e{i - 1};" * 10 + '">' for i in range(1, 10)
    )
    path.write_text(
        f'<?xml version="1.0"?><!DOCTYPE r [{entities}]><r>&e9;</r>', encoding="utf-8"
    )
    return path


def _chm_repetitive_page(path: Path) -> Path:
    """
    The most text a small CHM may yield: one page of 2.5 MiB of LZX matches.

    Incompressible stored padding brings the file to about 60 kB, so the
    page is within both limits (decoding 4 x max(50 x size, 1 Mi) bytes,
    text 50 characters a byte) and must be read.
    """
    from scikitplot.corpus._readers.tests._chm_build import build_chm

    page = b"<p>" + b"x" * (5 << 19) + b"</p>"
    files = {"/a.htm": page}
    size = len(build_chm(files, reset_frames=128, frames_per_block=128))
    pad = b"".join(hashlib.sha256(i.to_bytes(4, "big")).digest() for i in range(2048))
    path.write_bytes(
        build_chm(
            files,
            stored={"/pad.bin": pad[: 60_000 - size]},
            reset_frames=128,
            frames_per_block=128,
        )
    )
    return path


def _mhtml_many_parts(path: Path) -> Path:
    """About 2000 tiny HTML parts in one saved page: per-part cost dominates."""
    boundary = "b"
    head = (
        "MIME-Version: 1.0\r\n"
        f'Content-Type: multipart/related; boundary="{boundary}"\r\n\r\n'
    )
    part = f"--{boundary}\r\nContent-Type: text/html\r\n\r\n<p>x</p>\r\n"
    body = head + part * ((60_000 - len(head)) // len(part)) + f"--{boundary}--\r\n"
    path.write_bytes(body.encode("ascii"))  # write_text(newline=) is 3.10+
    return path


def _csv_wide_and_quoted(path: Path) -> Path:
    """One header and rows of 3000 one-character fields, one quoted run."""
    row = ",".join("x" * 3000) + "\n"
    body = "h\n" + row * 9 + '"' + "a,\n" * 1000 + '"\n'
    path.write_bytes(body.encode("ascii"))
    return path


def _yaml_alias_bomb(path: Path) -> Path:
    """Nested aliases: 10**9 strings if every alias were expanded."""
    body = "a: &a [" + ", ".join(['"xxxxxxxx"'] * 10) + "]\n"
    for name, prev in zip("bcdefghij", "abcdefghi"):
        body += f"{name}: &{name} [" + ", ".join(["*" + prev] * 10) + "]\n"
    path.write_bytes(body.encode("ascii"))
    return path


def _json_deep_nesting(path: Path) -> Path:
    """Thirty thousand nested arrays: past the parser's recursion limit."""
    path.write_bytes(b"[" * 30_000 + b"]" * 30_000)
    return path


def _code_one_long_line(path: Path) -> Path:
    """A minified script: 60 kB on one line, no line break."""
    path.write_bytes(b"var a=1;" * 7500)
    return path


def _ipynb_many_cells(path: Path) -> Path:
    """About 850 one-line cells, each with an output list."""
    cell = {"cell_type": "code", "source": "x", "outputs": [], "execution_count": 1}
    path.write_bytes(json.dumps({"cells": [cell] * 850, "metadata": {}}).encode("ascii"))
    return path


def _srt_many_cues(path: Path) -> Path:
    """About 2000 one-word cues with markup to strip."""
    cue = "{0}\n00:00:01,000 --> 00:00:02,000\n<i>w</i> &amp;\n\n"
    body = "".join(cue.format(i) for i in range(1600))
    path.write_bytes(body[:60_000].encode("ascii"))
    return path


def _vtt_unclosed_markup(path: Path) -> Path:
    """One cue of 60 kB of tags that never close: quadratic before PR 983."""
    head = "WEBVTT\n\n00:01.000 --> 00:02.000\n"
    path.write_bytes((head + "<v " * ((60_000 - len(head)) // 3)).encode("ascii"))
    return path


def _html_unclosed_nesting(path: Path) -> Path:
    """Unclosed ``<li>`` tags nest; reading each level repeats the text."""
    path.write_bytes(b"<li>xy" * 10_000)
    return path


#: Open findings: the sample exceeds a ceiling on the current code. The
#: mark is strict, so the fix of a finding must remove its entry.
_OPEN = {
    "pdf-shared-stream": "CX-40: pdfminer costs about 70 us a character on this input",
}

#: (sample id, file name, builder).
def _tar_member(tf: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tf.addfile(info, io.BytesIO(data))


_INFLATED_TEXT = ("x" * 1023 + "\n").encode("ascii") * 1024 * 24  # 24 MiB


def _tar_nested_compressed(path: Path) -> Path:
    """A plain tar holding a gzip member that inflates about 1000x."""
    with tarfile.open(path, "w") as tf:
        _tar_member(tf, "a.txt.gz", gzip.compress(_INFLATED_TEXT, 9))
    return path


def _tgz_skipped_blob_first(path: Path) -> Path:
    """40 MiB of an unsupported member stored before a small text member."""
    with tarfile.open(path, "w:gz", compresslevel=9) as tf:
        _tar_member(tf, "blob.bin", bytes(40 * 1024 * 1024))
        _tar_member(tf, "a.txt", b"Small text.")
    return path


def _txz_compressed_member(path: Path) -> Path:
    """A text member that inflates about 1000x, xz-compressed."""
    with tarfile.open(path, "w:xz") as tf:
        _tar_member(tf, "a.txt", _INFLATED_TEXT)
    return path


def _bz2_single_file(path: Path) -> Path:
    """One bzip2-compressed text file of 192 MiB."""
    path.write_bytes(bz2.compress(_INFLATED_TEXT * 8, 9))
    return path


def _gz_single_file(path: Path) -> Path:
    """One gzip-compressed text file of 24 MiB."""
    path.write_bytes(gzip.compress(_INFLATED_TEXT, 9))
    return path


def _tgz_oversized_pax_header(path: Path) -> Path:
    """One pax header of 48 MiB, which tarfile would hold in memory whole."""
    body = b"x" * (48 * 1024 * 1024)
    header = tarfile.TarInfo("././@PaxHeader")
    header.type = tarfile.XHDTYPE
    header.size = len(body)
    member = tarfile.TarInfo("a.txt")
    member.size = 5
    raw = (
        header.tobuf(format=tarfile.USTAR_FORMAT)
        + body
        + b"\0" * (-len(body) % 512)
        + member.tobuf(format=tarfile.USTAR_FORMAT)
        + b"hello".ljust(512, b"\0")
        + b"\0" * 1024
    )
    path.write_bytes(gzip.compress(raw, 9))
    return path


def _tgz_member_at_the_text_floor(path: Path) -> Path:
    """
    The most text a tiny compressed tar may yield: one member of 1 Mi characters.

    Within every archive limit (4 Mi bytes extracted, 1 Mi bytes scanned,
    1 Mi characters), so it must be read.
    """
    with tarfile.open(path, "w:gz", compresslevel=9) as tf:
        _tar_member(tf, "a.txt", ("x" * 1023 + "\n").encode("ascii") * 1024)
    return path


def _lean_unclosed_openers(path: Path) -> Path:
    """40 kB of nested comment openers that never close, on one line."""
    path.write_bytes(b"/-" * 20_000)
    return path


def _lean_deep_scopes(path: Path) -> Path:
    """Five thousand nested namespaces (refused by max_scope_depth)."""
    path.write_bytes(b"namespace N\n" * 5_000)  # exact bytes: no CRLF on Windows
    return path


def _lean_many_small_commands(path: Path) -> Path:
    """
    About 3,600 one-line definitions: a chunk each, all within the limits.

    Measures the cost of many small chunks, so it must be read.
    """
    body = "".join(f"def d{i} := {i}\n" for i in range(3_600))
    path.write_bytes(body.encode("ascii"))  # exact bytes: no CRLF on Windows
    return path


_MAILBOX_LINE = b"From a@example.org Mon May 14 16:39:00 2001\n"


def _mail_with_files(*files: bytes) -> bytes:
    """One message with a gzip file of each of *files* attached."""
    parts = b"".join(
        b"--b\nContent-Type: application/gzip; name=a.txt.gz\n"
        b"Content-Transfer-Encoding: base64\n\n" + base64.encodebytes(data)
        for data in files
    )
    head = b"Subject: s\nContent-Type: multipart/mixed; boundary=b\n\n"
    return head + parts + b"--b--\n"


def _eml_deep_parts(path: Path) -> Path:
    """A thousand multiparts, one in the other, over many short lines."""
    levels = b"".join(
        b"Content-Type: multipart/mixed; boundary=b%d\n\n--b%d\n" % (i, i)
        for i in range(1000)
    )
    path.write_bytes(b"Subject: s\n" + levels[:50_000] + b"\n" * 10_000)
    return path


def _eml_many_parts(path: Path) -> Path:
    """
    About 6,000 one-letter parts, all within the limits, so it must be read.

    Measures the cost of a part.
    """
    head = b"Subject: s\nContent-Type: multipart/mixed; boundary=b\n\n"
    path.write_bytes(head + b"--b\n\nx\n" * 6_000 + b"--b--\n")
    return path


def _eml_compressed_attachments(path: Path) -> Path:
    """One message with an attached file that inflates about 1000x."""
    path.write_bytes(_mail_with_files(gzip.compress(_INFLATED_TEXT[: 12 << 20], 9)))
    return path


def _mbox_compressed_attachments(path: Path) -> Path:
    """Ten messages, each with a small file that inflates to 1 MiB."""
    mail = _mail_with_files(gzip.compress(_INFLATED_TEXT[: 1 << 20], 9))
    path.write_bytes((_MAILBOX_LINE + mail + b"\n") * 10)
    return path


def _mbox_many_messages(path: Path) -> Path:
    """
    About 1,000 messages of one header, so the cost of a message dominates.

    All within the limits, so it must be read.
    """
    path.write_bytes((_MAILBOX_LINE + b"Subject: s\n\n") * 1_000)
    return path


def _epub(path: Path, page: str) -> Path:
    """A book of one part, *page*."""
    package = (
        "<package><manifest><item id='a' href='a.xhtml'/></manifest>"
        "<spine><itemref idref='a'/></spine></package>"
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as book:
        book.writestr("b.opf", package)
        book.writestr("a.xhtml", page)
    return path


def _epub_page_of_tags(path: Path) -> Path:
    """A page of 1.3 million open tags in a book of 4 kB."""
    return _epub(path, "<i>" * ((4 << 20) // 3 - 1_000))


def _epub_markup_at_the_limit(path: Path) -> Path:
    """As many nested tags as a small book may hold: accepted, so its cost is measured."""
    return _epub(path, "<i>" * 43_000 + "<p>x</p>")


def _rtf_open_groups(path: Path) -> Path:
    """Thirty thousand groups in each other: one more function call for each?"""
    path.write_bytes(b"{\\rtf1 " + b"{" * 30_000 + b"text" + b"}" * 30_001)
    return path


def _rtf_chain_of_styles(path: Path) -> Path:
    """Each style is based on the next one, and each paragraph has another."""
    styles = "".join(f"{{\\s{n}\\sbasedon{n + 1} x;}}" for n in range(1_500))
    body = "".join(f"\\s{n} a\\par" for n in range(1_500))
    path.write_text(f"{{\\rtf1{{\\stylesheet{styles}}}{body}}}", encoding="ascii")
    return path


def _rtf_boxes_in_boxes(path: Path) -> Path:
    """A text box in a text box, a thousand times: each holds all the inner text."""
    box = b"{\\shp{\\*\\shpinst{\\shptxt text "
    path.write_bytes(b"{\\rtf1 " + box * 1_500 + b"}}}" * 1_500 + b"\\par}")
    return path


_SAMPLES: list[tuple[str, str, Callable[[Path], Path]]] = [
    ("xlsx-far-column", "a.xlsx", _xlsx_far_column),
    ("ods-repeat-both-axes", "a.ods", _ods_repeat_both_axes),
    ("docx-compressed-body", "a.docx", _docx_compressed_body),
    ("pptx-compressed-slide", "a.pptx", _pptx_compressed_slide),
    ("docx-part-at-the-ratio-limit", "b.docx", _docx_part_at_the_ratio_limit),
    ("pdf-shared-stream", "a.pdf", _pdf_shared_stream),
    ("zip-compressed-member", "a.zip", _zip_compressed_member),
    ("zip-member-at-the-text-floor", "b.zip", _zip_member_at_the_text_floor),
    ("xml-nested-entities", "a.xml", _xml_nested_entities),
    ("html-unclosed-nesting", "a.html", _html_unclosed_nesting),
    ("chm-repetitive-page", "a.chm", _chm_repetitive_page),
    ("mhtml-many-parts", "a.mhtml", _mhtml_many_parts),
    ("csv-wide-and-quoted", "a.csv", _csv_wide_and_quoted),
    ("yaml-alias-bomb", "a.yaml", _yaml_alias_bomb),
    ("json-deep-nesting", "a.json", _json_deep_nesting),
    ("code-one-long-line", "a.js", _code_one_long_line),
    ("ipynb-many-cells", "a.ipynb", _ipynb_many_cells),
    ("srt-many-cues", "a.srt", _srt_many_cues),
    ("vtt-unclosed-markup", "a.vtt", _vtt_unclosed_markup),
    ("tar-nested-compressed", "a.tar", _tar_nested_compressed),
    ("tgz-skipped-blob-first", "a.tar.gz", _tgz_skipped_blob_first),
    ("txz-compressed-member", "a.tar.xz", _txz_compressed_member),
    ("bz2-single-file", "a.txt.bz2", _bz2_single_file),
    ("gz-single-file", "b.txt.gz", _gz_single_file),
    ("tgz-oversized-pax-header", "d.tar.gz", _tgz_oversized_pax_header),
    ("tgz-member-at-the-text-floor", "c.tar.gz", _tgz_member_at_the_text_floor),
    ("lean-unclosed-openers", "a.lean", _lean_unclosed_openers),
    ("lean-deep-scopes", "b.lean", _lean_deep_scopes),
    ("lean-many-small-commands", "c.lean", _lean_many_small_commands),
    ("eml-deep-parts", "a.eml", _eml_deep_parts),
    ("eml-many-parts", "b.eml", _eml_many_parts),
    ("eml-compressed-attachments", "c.eml", _eml_compressed_attachments),
    ("mbox-compressed-attachments", "a.mbox", _mbox_compressed_attachments),
    ("mbox-many-messages", "b.mbox", _mbox_many_messages),
    ("epub-page-of-tags", "a.epub", _epub_page_of_tags),
    ("epub-markup-at-the-limit", "b.epub", _epub_markup_at_the_limit),
    ("rtf-open-groups", "a.rtf", _rtf_open_groups),
    ("rtf-chain-of-styles", "b.rtf", _rtf_chain_of_styles),
    ("rtf-boxes-in-boxes", "c.rtf", _rtf_boxes_in_boxes),
]


def _params() -> list:
    return [
        pytest.param(
            name,
            build,
            id=sample_id,
            marks=(
                [pytest.mark.xfail(
                        reason=_OPEN[sample_id], raises=AssertionError, strict=True
                    )]
                if sample_id in _OPEN
                else []
            ),
        )
        for sample_id, name, build in _SAMPLES
    ]

#: Samples within every limit: the gate measures the cost a limit accepts,
#: so they must be read, not refused.
_MUST_READ = {
    "docx-part-at-the-ratio-limit",
    "zip-member-at-the-text-floor",
    "chm-repetitive-page",
    "tgz-member-at-the-text-floor",
    "lean-many-small-commands",
    "eml-many-parts",
    "mbox-many-messages",
    "epub-markup-at-the-limit",
}

#: Every format the gate must cover (one sample each at least).
_REQUIRED_SUFFIXES = {".xlsx", ".ods", ".docx", ".pptx", ".pdf", ".zip", ".xml", ".html", ".chm", ".mhtml", ".csv", ".yaml", ".json", ".js", ".ipynb", ".srt", ".vtt", ".tar", ".gz", ".xz", ".bz2", ".lean", ".eml", ".mbox", ".epub", ".rtf"}


_CHILD = """
import gc, json, sys, time, tracemalloc
from pathlib import Path
from scikitplot.corpus._base import DocumentReader
limit = int(sys.argv[2])
gc.collect()
tracemalloc.start()
start = time.perf_counter()
chars, outcome = 0, "read"
try:
    for document in DocumentReader.create(Path(sys.argv[1])).get_documents():
        chars += len(document.text or "")
        if chars > limit:
            outcome = "unbounded"
            break
except ValueError as exc:  # the readers' refusal type (XmlSecurityError too)
    outcome = "refused: " + type(exc).__name__
except SyntaxError as exc:  # lxml's parse error; see xml-error-type-depends-on-lxml
    outcome = "refused: " + type(exc).__name__
except ImportError as exc:  # no optional backend for this format is installed
    outcome = "unavailable: " + str(exc).splitlines()[0]
seconds = time.perf_counter() - start
peak = tracemalloc.get_traced_memory()[1]
print(json.dumps([outcome, chars, seconds, peak]))
"""


def _measure(path: Path, first_on_path: Path | None = None) -> tuple[str, int, float, int]:
    """
    Read *path* in a child process; return (outcome, chars, seconds, peak).

    A child process lets the time ceiling stop a runaway read instead of
    waiting for it; ``outcome`` is ``"timeout"`` then, with the ceiling as
    ``seconds``. ``"unavailable: ..."`` means the format's optional
    backend is not installed. *first_on_path* is put before the child's
    import path (tests use it to hide a backend).
    """
    paths = [str(first_on_path)] if first_on_path else []
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths + [p for p in sys.path if p]))
    try:
        done = subprocess.run(
            [sys.executable, "-c", _CHILD, str(path), str(MAX_YIELDED_CHARS)],
            capture_output=True,
            text=True,
            timeout=MAX_SECONDS,
            env=env,
            cwd=path.parent,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "timeout", 0, MAX_SECONDS, 0
    if done.returncode != 0:
        raise RuntimeError(f"reader crashed:\n{done.stderr[-2000:]}")
    outcome, chars, seconds, peak = json.loads(done.stdout.strip().splitlines()[-1])
    return outcome, chars, seconds, peak


def test_every_reader_format_has_a_sample():
    assert _REQUIRED_SUFFIXES <= {Path(name).suffix for _, name, _ in _SAMPLES}


def test_a_format_without_its_optional_backend_is_reported_not_crashed(tmp_path):
    hidden = tmp_path / "hidden"
    (hidden / "pdfminer").mkdir(parents=True)
    for module in (hidden / "pypdf.py", hidden / "pdfminer" / "__init__.py"):
        module.write_text("raise ImportError('hidden by the test')\n", encoding="utf-8")
    path = _shared_stream_pdf(tmp_path / "a.pdf", 100, 1)
    outcome = _measure(path, first_on_path=hidden)[0]
    assert outcome.startswith("unavailable: "), outcome


def test_open_findings_name_known_samples():
    assert set(_OPEN) | _MUST_READ <= {sample_id for sample_id, _, _ in _SAMPLES}


@pytest.mark.parametrize(("name", "build"), _params())
def test_a_small_hostile_input_stays_within_the_ceilings(
    tmp_path, request, name, build
):
    path = build(tmp_path / name)
    if path.stat().st_size > MAX_SAMPLE_BYTES:  # a gate error, never the finding
        raise RuntimeError(f"{name}: sample over {MAX_SAMPLE_BYTES} bytes")

    outcome, chars, seconds, peak = _measure(path)
    if outcome.startswith("unavailable"):
        pytest.skip(outcome)
    detail = f"{outcome}, {chars:,} chars, {seconds:.2f} s, peak {peak / 2**20:.0f} MiB"
    assert outcome not in {"unbounded", "timeout"}, detail
    if request.node.callspec.id in _MUST_READ:
        assert outcome == "read", detail
    assert seconds <= MAX_SECONDS, detail
    assert peak <= MAX_PEAK_BYTES, detail


if __name__ == "__main__":  # pragma: no cover - manual measurement
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        for sample_id, name, build in _SAMPLES:
            p = build(Path(tmp) / name)
            print(sample_id, p.stat().st_size, *_measure(p), flush=True)
