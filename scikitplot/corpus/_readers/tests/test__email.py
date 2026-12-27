# scikitplot/corpus/_readers/tests/test__email.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Tests for :class:`~scikitplot.corpus._readers._email.EmailReader`.

Messages are written here byte for byte, as mail programs send them. The
standard library's :mod:`mailbox` and :mod:`email.header` serve as a second
opinion where they follow the same rule.
"""

from __future__ import annotations

import base64
import email.header
import gzip
import io
import json
import logging
import mailbox
import tracemalloc
import zipfile
from email.message import Message
from pathlib import Path
from unittest import mock

import pytest

from .... import corpus
from ..._base import DocumentReader
from ..._schema import SourceType
from .. import _email
from .._email import EmailReader, _header_text, _iso_date
from .._zip import ArchiveBudgetError, ZipReader, _archive_ctx

_FROM = b"From ana@example.org Mon May 14 16:39:00 2001\n"
_HEAD = b"From: Ana <ana@example.org>\nSubject: The contract\nMessage-ID: <1@x>\n"
_LETTER = _HEAD + b"\nPlease sign it by Friday.\n"


def _write(tmp_path: Path, data: bytes, name: str = "a.eml") -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def _part(body: bytes, *headers: str) -> bytes:
    return "\n".join(headers).encode("utf-8") + b"\n\n" + body


def _file(name: str, data: bytes, ctype: str = "application/octet-stream") -> bytes:
    return _part(
        base64.encodebytes(data),
        f"Content-Type: {ctype}",
        "Content-Transfer-Encoding: base64",
        f'Content-Disposition: attachment; filename="{name}"',
    )


def _multi(kind: str, *parts: bytes, boundary: str = "b1") -> bytes:
    """Return the header line and body of a multipart, to follow other headers."""
    edge = f"--{boundary}\n".encode()
    return (
        f"Content-Type: multipart/{kind}; boundary={boundary}\n\n".encode()
        + b"".join(edge + part + b"\n" for part in parts)
        + f"--{boundary}--\n".encode()
    )


def _html(page: str, *headers: str) -> bytes:
    return _part(page.encode("utf-8"), "Content-Type: text/html; charset=utf-8", *headers)


_PLAIN = _part(b"Plain words.", "Content-Type: text/plain")


def _chunks(path: Path, **kwargs) -> list[dict]:
    return list(EmailReader(input_path=path, **kwargs).get_raw_chunks())


def _read(tmp_path: Path, data: bytes, name: str = "a.eml", **kwargs):
    reader = EmailReader(input_path=_write(tmp_path, data, name), **kwargs)
    return list(reader.get_raw_chunks()), reader.coverage


def _body(tmp_path: Path, tail: bytes) -> str:
    """Return the body of a message whose headers end with *tail*'s."""
    chunk = _read(tmp_path, _HEAD + tail)[0][0]
    return chunk["text"][chunk["body_start"] :]


# -- one message -------------------------------------------------------------


@pytest.mark.parametrize("name", ["a.eml", "A.EML", "b.mbox"])
def test_extensions_create_the_reader(tmp_path, name):
    path = _write(tmp_path, _FROM + _LETTER, name)
    assert type(DocumentReader.create(path)) is EmailReader


def test_the_reader_is_public():
    assert corpus.EmailReader is EmailReader


def test_a_message_is_one_record_with_its_headers_as_fields(tmp_path):
    data = (
        b"Received: from relay.example.org\r\nFrom: Ana <ana@example.org>\r\n"
        b"To: b@example.org,\r\n c@example.org\r\nCc: d@example.org\r\n"
        b"Bcc: hidden@example.org\r\nSubject: The contract\r\n"
        b"Date: Mon, 14 May 2001 16:39:00 -0700\r\nMessage-ID: <2@x>\r\n"
        b"In-Reply-To: <1@x>\r\nReferences: <0@x>\r\n <1@x>\r\n\r\n"
        b"Please sign it.\r\n\r\nAna\r\n"
    )
    (chunk,), coverage = _read(tmp_path, data)
    assert chunk == {
        "text": "The contract\n\nPlease sign it.\n\nAna",
        "section_type": "text",
        "source_type": "email",
        "source_title": "The contract",
        "source_author": "Ana <ana@example.org>",
        "source_date": "2001-05-14T16:39:00-07:00",
        "body_start": 14,
        "message_index": 0,
        "message_id": "<2@x>",
        "in_reply_to": "<1@x>",
        "email_to": "b@example.org, c@example.org",
        "email_cc": "d@example.org",
        "email_date": "Mon, 14 May 2001 16:39:00 -0700",
        "references": ["<0@x>", "<1@x>"],
    }
    assert coverage.summary() == "1 read, 0 empty of 1 part(s)"


def test_the_document_carries_the_fields(tmp_path):
    (doc,) = DocumentReader.create(_write(tmp_path, _LETTER)).get_documents()
    assert doc.text == "The contract\n\nPlease sign it by Friday."
    assert (doc.source_type, doc.source_title) == (SourceType.EMAIL, "The contract")
    assert doc.source_author == "Ana <ana@example.org>"
    assert (doc.input_path, doc.metadata["message_id"]) == ("a.eml", "<1@x>")


def test_a_one_word_reply_is_kept_by_the_default_filter(tmp_path):
    data = b"Subject: Re: Contract 17\n\nApproved.\n"
    (doc,) = DocumentReader.create(_write(tmp_path, data)).get_documents()
    assert doc.text == "Re: Contract 17\n\nApproved."


def test_a_subject_alone_is_text_and_nothing_at_all_is_empty(tmp_path):
    (chunk,), coverage = _read(tmp_path, b"Subject: Closed on Monday\n\n \n")
    assert (chunk["text"], chunk["body_start"]) == ("Closed on Monday", 16)
    chunks, coverage = _read(tmp_path, b"From: a@x\n\n\n")
    assert (chunks, coverage.empty, coverage.read) == ([], 1, 0)


@pytest.mark.parametrize("lead", [b"\xef\xbb\xbf", b"\r\n\n", _FROM])
def test_bytes_before_the_headers_do_not_hide_them(tmp_path, lead):
    (chunk,), _ = _read(tmp_path, lead + _LETTER)
    assert chunk["source_title"] == "The contract"


@pytest.mark.parametrize(
    "data", [b"", b"just words\nand more\n", b"\x00\x01\x02binary\xff" * 9, b"\n\n"]
)
def test_a_file_that_is_no_message_is_refused(tmp_path, data):
    with pytest.raises(ValueError, match=r"EmailReader: a\.eml: it holds no e-mail header"):
        _read(tmp_path, data)


# -- headers -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("plain  words", "plain words"),
        ("=?utf-8?q?Caf=C3=A9_menu?=", "Caf\u00e9 menu"),
        ("=?ISO-8859-9?B?3nVi?= 7", "\u015eub 7"),
        ("a =?utf-8?q?b?= c =?utf-8?q?d?=", "a b c d"),
        # A character split between two words, and the space between them.
        ("=?utf-8?q?caf=C3?=\r\n =?utf-8?q?=A9?=", "caf\u00e9"),
        ("=?utf-8?q?=C3=A9?= =?iso-8859-1?q?=E9?=", "\u00e9\u00e9"),
        ("=?iso-8859-9*tr?Q?=FEa=20b?=", "\u015fa b"),
        ("=?x-unknown?q?caf=E9?=", "caf\u00e9"),
        ("=?hex?q?ab?=", "ab"),
        ("=?utf-8?B?YWI?=", "ab"),  # padding left out
        ("=?utf-8?b?a?= tail", "=?utf-8?b?a?= tail"),  # damaged
        ("caf\udcc3\udca9", "caf\u00e9"),  # raw UTF-8, as the parser hands it over
        ("caf\udce9", "caf\u00e9"),  # raw Latin-1
        ("a\x00b\x07", "ab"),
        ("", ""),
    ],
)
def test_header_text(value, expected):
    assert _header_text(value) == expected


@pytest.mark.parametrize(
    ("subject", "expected"),
    [
        (b"\xdeubat", "\u015eubat"),  # raw, in the charset of the body
        ("\u00e7ubuk".encode(), "\u00e7ubuk"),  # raw UTF-8, whatever the body has
    ],
)
def test_a_raw_header_is_read_as_the_body_is(tmp_path, subject, expected):
    body = b"\nContent-Type: text/plain; charset=windows-1254\n\n\xfd"
    (chunk,), _ = _read(tmp_path, b"Subject: " + subject + body)
    assert chunk["text"] == f"{expected}\n\n\u0131"
    parts = _multi("mixed", _part(b"\xfd", "Content-Type: text/plain; charset=windows-1254"))
    (chunk,), _ = _read(tmp_path, b"Subject: " + subject + b"\n" + parts)
    assert chunk["source_title"] == expected


@pytest.mark.parametrize("charset", ["utf-8", "iso-8859-9", "windows-1254"])
@pytest.mark.parametrize("text", ["\u0130mza ve onay", "\u015eubat " * 30])
def test_encoded_headers_read_as_the_standard_library_reads_them(charset, text):
    value = email.header.Header(text, charset).encode()
    assert "=?" in value
    reference = str(email.header.make_header(email.header.decode_header(value)))
    assert _header_text(value) == " ".join(reference.split()) == " ".join(text.split())


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("Mon, 14 May 2001 16:39:00 -0700 (PDT)", "2001-05-14T16:39:00-07:00"),
        ("14 May 01 16:39 GMT", "2001-05-14T16:39:00+00:00"),
        ("Mon, 14 May 2001 16:39:00 -0000", "2001-05-14T16:39:00"),
        ("Mon, 31 Feb 2001 16:39:00 +0000", None),
        ("Mon, 14 May 2001 99:39:00 +0000", None),
        ("14 May 99999999999999999999 10:00 +0000", None),
        ("yesterday", None),
        ("", None),
    ],
)
def test_dates_become_iso_8601_or_none(value, expected):
    assert _iso_date(value) == expected


def test_a_malformed_date_is_kept_as_it_was_sent(tmp_path):
    (chunk,), _ = _read(tmp_path, b"Subject: a\nDate: 32 Foo 2001\n\nb\n")
    assert (chunk["source_date"], chunk["email_date"]) == (None, "32 Foo 2001")


def test_a_very_long_header_is_cut_and_named(tmp_path):
    people = b", ".join(b"person%05d@example.org" % i for i in range(5000))
    (chunk,), _ = _read(tmp_path, b"To: " + people + b"\n" + _LETTER)
    assert len(chunk["email_to"]) == _email._MAX_HEADER_CHARS
    assert chunk["headers_cut"] == ["email_to"]


# -- the body ----------------------------------------------------------------


def test_of_two_versions_the_plain_one_is_the_body(tmp_path):
    parts = _multi("alternative", _PLAIN, _html("<p>Marked words.</p>"))
    assert _body(tmp_path, parts) == "Plain words."
    swapped = _multi("alternative", _html("<p>Marked words.</p>"), _PLAIN)
    assert _body(tmp_path, swapped) == "Plain words."


def test_a_blank_plain_version_gives_way_to_the_last_one_with_text(tmp_path):
    blank = _part(b" \n", "Content-Type: text/plain")
    parts = (blank, _html("<p>first</p>"), _html("<p>last</p>"), _html("<p> </p>"))
    assert _body(tmp_path, _multi("alternative", *parts)) == "last"


def test_texts_of_a_mixed_message_follow_each_other(tmp_path):
    footer = _part(b"The list's footer.", "Content-Type: text/plain")
    parts = _multi("mixed", _PLAIN, _html("<p>Middle</p>"), footer)
    assert _body(tmp_path, parts) == "Plain words.\n\nMiddle\n\nThe list's footer."


def test_a_file_beside_the_version_not_chosen_is_still_attached(tmp_path):
    rich = _multi("mixed", _html("<p>Marked</p>"), _file("n.txt", b"Notes."), boundary="b2")
    chunks, _ = _read(tmp_path, _HEAD + _multi("alternative", _PLAIN, rich))
    assert [c["text"] for c in chunks] == ["The contract\n\nPlain words.", "Notes."]


def test_a_message_that_is_an_attached_file_has_no_body(tmp_path):
    data = _HEAD + _file("n.txt", b"Notes.", "text/plain")
    chunks, _ = _read(tmp_path, data)
    assert [c["text"] for c in chunks] == ["The contract", "Notes."]


def test_the_only_part_is_the_body_also_when_it_has_a_name(tmp_path):
    named = b'Content-Type: text/plain; name="letter.txt"\n\nThe words.\n'
    assert _body(tmp_path, named) == "The words."
    (chunk, attached), _ = _read(tmp_path, _HEAD + _multi("mixed", _PLAIN, named))
    assert (chunk["attachments"], attached["text"]) == (["letter.txt"], "The words.\n")


@pytest.mark.parametrize(
    ("page", "expected"),
    [
        # As Gmail writes a mail: every line a bare <div>.
        ('<div dir="ltr"><div>Hello,</div><div><br></div><div>sign it.</div></div>', "Hello,\nsign it."),
        ("one<br>two<br/>three", "one\ntwo\nthree"),
        ("<p>a <b>bold</b>\n  word</p><p>b</p>", "a bold word\nb"),
        ("<table><tr><td>a</td><td>b</td></tr><tr><th>c</th></tr></table>", "a b\nc"),
        ("<title>T</title><style>p{}</style><script>x()</script><p>text</p>", "text"),
        ("<!--[if mso]><p>office</p><![endif]--><p>caf&eacute; &#8364;5&nbsp;now</p>", "caf\u00e9 \u20ac5 now"),
        ("<p>a &lt;b&gt;", "a <b>"),
        ("<div>a</div>b", "a\nb"),
    ],
)
def test_visible_text_of_an_html_body(tmp_path, page, expected):
    assert _body(tmp_path, _html(page)) == expected


@pytest.mark.parametrize(
    ("ctype", "raw", "expected"),
    [
        ("text/plain; charset=iso-8859-9", b"\xdeubat", "\u015eubat"),
        ("text/plain; charset*=utf-8''iso-8859-9", b"\xdeubat", "\u015eubat"),
        ("text/plain; charset=x-unknown", "caf\u00e9".encode(), "caf\u00e9"),
        # Labelled with the small charset of a family, written in the large one.
        ("text/plain; charset=iso-8859-1", b"\x93caf\xe9\x94 \x805", "\u201ccaf\u00e9\u201d \u20ac5"),
        ("text/plain; charset=gb2312", "\u9555\u57fa".encode("gbk"), "\u9555\u57fa"),
        ("text/plain; charset=GBK", "\u3400".encode("gb18030"), "\u3400"),
        ("text/plain; charset=big5", "\u5605".encode("big5hkscs"), "\u5605"),
        ("text/plain; charset=ks_c_5601-1987", "\ub620".encode("cp949"), "\ub620"),
        ("text/plain; charset=shift_jis", "\u2460\u9ad9".encode("cp932"), "\u2460\u9ad9"),
        ("text/plain; charset=tis-620", b"\xa1\x85", "\u0e01\u2026"),
        # The larger one lacks a byte that the declared one has.
        ("text/plain; charset=iso-8859-1", b"\x81a", "\x81a"),
        ("text/plain; charset=iso-2022-jp", "\u5951\u7d04".encode("iso2022_jp"), "\u5951\u7d04"),
        ("text/plain; charset=us-ascii", b"\x93caf\xe9\x94", "\u201ccaf\u00e9\u201d"),
        ("text/plain; charset=utf-8", b"\x81caf\xe9", "\x81caf\u00e9"),
        ("text/plain", b"\xef\xbb\xbfwords", "words"),
        ("text/html", b"<meta charset=iso-8859-9>\xdeubat", "\u015eubat"),
        ("text/plain", b"<meta charset=iso-8859-9>\xde", "<meta charset=iso-8859-9>\u00de"),
    ],
)
def test_the_charset_of_a_body(tmp_path, ctype, raw, expected):
    assert _body(tmp_path, f"Content-Type: {ctype}\n\n".encode() + raw) == expected


@pytest.mark.parametrize(
    "name", ["hex", "undefined", "punycode", "idna", "unicode_escape", "raw_unicode_escape"]
)
def test_codecs_that_are_no_charsets_are_not_used(tmp_path, name):
    """The text is read as if nothing was declared, in a header, a body and a page."""
    raw = b"caf\xe9 a-b\\u0041"
    expected = "caf\u00e9 a-b\\u0041"
    assert _body(tmp_path, f"Content-Type: text/plain; charset={name}\n\n".encode() + raw) == expected
    page = f"Content-Type: text/html\n\n<meta charset={name}>".encode() + raw
    assert _body(tmp_path, page) == expected
    assert _header_text(f"=?{name}?q?caf=E9_a-b?=") == "caf\u00e9 a-b"


_TURKISH = "toplant\u0131 yar\u0131n \u00f6\u011fleden sonra"
_JAPANESE = "\u3053\u3093\u306b\u3061\u306f\u3001\u5951\u7d04\u66f8\u3067\u3059"


@pytest.mark.parametrize(
    ("ctype", "raw", "whole"),
    [
        ("text/plain; charset=utf-8", _TURKISH.encode() + b"\xc5", _TURKISH),
        ("text/plain", _TURKISH.encode() + b"\xc5", _TURKISH),
        ("text/html; charset=utf-8", _TURKISH.encode() + b"\xc5", _TURKISH),
        ("text/plain", b"\xef\xbb\xbf" + _TURKISH.encode() + b"\xc5", _TURKISH),
        ("text/plain; charset=windows-1254", _TURKISH.encode("cp1254") + b"\x9e", _TURKISH),
        ("text/plain; charset=gb2312", "\u9555\u57fa\u5148\u751f\u7684".encode("gbk")[:-1], "\u9555\u57fa\u5148\u751f"),
        ("text/plain; charset=shift_jis", _JAPANESE.encode("shift_jis")[:-1], _JAPANESE[:-1]),
        # Seven-bit Japanese: all of its bytes are ASCII, or were.
        ("text/plain; charset=iso-2022-jp", _JAPANESE.encode("iso2022_jp")[:-4], _JAPANESE[:-1]),
        ("text/html", b"<meta charset=windows-1254>" + _TURKISH.encode("cp1254") + b"\x9e", _TURKISH),
    ],
)
def test_a_damaged_letter_costs_that_letter_alone(tmp_path, ctype, raw, whole):
    body = _body(tmp_path, f"Content-Type: {ctype}\n\n".encode() + raw)
    assert body.startswith(whole)
    assert set(body[len(whole) :]) <= {"\ufffd"}


def test_the_charset_named_comes_before_utf_8(tmp_path):
    """Both can decode these bytes."""
    head = b"Content-Type: text/plain; charset=windows-1254\n\n"
    assert _body(tmp_path, head + b"BOTA\xde\x92") == "BOTA\u015e\u2019"


def test_damage_in_a_header_and_in_a_name(tmp_path):
    raw = _TURKISH.encode() + b"\xc5"
    assert _header_text(raw.decode("ascii", "surrogateescape")) == _TURKISH + "\ufffd"
    word = base64.b64encode(raw).decode()
    assert _header_text(f"=?utf-8?b?{word}?=") == _TURKISH + "\ufffd"
    quoted = "".join(f"%{b:02X}" for b in raw)
    part = _part(b"x", f"Content-Disposition: attachment; filename*=utf-8''{quoted}.txt")
    (chunk, *_), _ = _read(tmp_path, _HEAD + _multi("mixed", _PLAIN, part))
    assert chunk["attachments"] == [_TURKISH + "\ufffd.txt"]


def test_a_wrong_label_is_not_taken_for_damage(tmp_path):
    """Hardly a letter is whole in the charset named, so another one is right."""
    raw = "d\u00e9j\u00e0 vu, caf\u00e9".encode("cp1252")
    for name in ("utf-8", "us-ascii"):
        head = f"Content-Type: text/plain; charset={name}\n\n".encode()
        assert _body(tmp_path, head + raw) == "d\u00e9j\u00e0 vu, caf\u00e9"
    # Two of its letters happen to be one in UTF-8, the others are broken there.
    raw = "BOTA\u015e\u2019\u0131n a\u011f\u0131".encode("cp1254")
    head = b"Content-Type: text/plain; charset=utf-8\n\n"
    assert _body(tmp_path, head + raw) == raw.decode("cp1252")
    chinese = "\u9555\u57fa\u5148\u751f\u7684"
    head = b"Content-Type: text/plain; charset=gb2312\n\n"
    assert _body(tmp_path, head + chinese.encode()) == chinese


@pytest.mark.parametrize(
    ("lines", "joined", "delsp"),
    [
        ("One long \nline.\nNext", "One long line.\nNext", "One longline.\nNext"),
        ("build \ning", "build ing", "building"),
        ("> a \n> b\nc", "> a b\nc", "> ab\nc"),
        ("> a \n>> b \nc", "> a \n>> b \nc", "> a\n>> b\nc"),  # other depths
        ("a \n-- \nAna", "a \n-- \nAna", "a\n-- \nAna"),  # a signature
        (">quoted\n From here", "> quoted\nFrom here", "> quoted\nFrom here"),
        ("a\n\nb", "a\n\nb", "a\n\nb"),
    ],
)
def test_flowed_text_is_joined(tmp_path, lines, joined, delsp):
    for params, expected in (("; format=Flowed", joined), ("; format=flowed; delsp=YES", delsp)):
        head = f"Content-Type: text/plain{params}\n\n"
        for end in ("\n", "\r\n"):
            raw = (head + lines).replace("\n", end).encode()
            assert _body(tmp_path, raw) == expected
    assert _body(tmp_path, f"Content-Type: text/plain\n\n{lines}".encode()) == lines


def test_transfer_encodings_are_decoded_and_what_is_wrong_is_named(tmp_path):
    quoted = b"Content-Type: text/plain; charset=utf-8\nContent-Transfer-Encoding: quoted-printable\n\ncaf=C3=\n=A9"
    assert _body(tmp_path, quoted) == "caf\u00e9"
    cut_off = _HEAD + b"Content-Type: multipart/mixed; boundary=b1\n\n--b1\n\nwords\n"
    (chunk,), _ = _read(tmp_path, cut_off)
    assert chunk["text"].endswith("words")
    assert chunk["mime_defects"] == ["CloseBoundaryNotFoundDefect"]


# -- forwarded messages and other parts ---------------------------------------


def test_forwarded_messages_are_records_of_their_own(tmp_path):
    inner = b"Subject: Inner\nMessage-ID: <3@x>\n\nOldest words.\n"
    middle = b"Subject: Middle\nMessage-ID: <2@x>\n" + _multi(
        "mixed", _PLAIN, _part(inner, "Content-Type: message/rfc822"), boundary="b2"
    )
    data = _HEAD + _multi("mixed", _PLAIN, _part(middle, "Content-Type: message/rfc822"))
    chunks, coverage = _read(tmp_path, data)
    assert [c["source_title"] for c in chunks] == ["The contract", "Middle", "Inner"]
    assert [c.get("forwarded_depth") for c in chunks] == [None, 1, 2]
    assert [c.get("forwarded_in") for c in chunks] == [None, "<1@x>", "<2@x>"]
    assert chunks[0]["text"] == "The contract\n\nPlain words."
    assert coverage.read == 3


def test_a_digest_holds_messages(tmp_path):
    parts = [b"\nSubject: One\n\nfirst", b"\nSubject: Two\n\nsecond"]
    chunks, _ = _read(tmp_path, _HEAD + _multi("digest", *parts))
    assert [c["source_title"] for c in chunks] == ["The contract", "One", "Two"]


def test_parts_that_are_not_read_are_counted(tmp_path):
    parts = _multi(
        "mixed",
        _PLAIN,
        _part(b"Final-Recipient: rfc822; a@x", "Content-Type: message/delivery-status"),
        _part(b"x", "Content-Type: application/pgp-encrypted"),
        _part(b"no header here", "Content-Type: message/rfc822"),
        _file("a.unknown", b"x"),
        _file(".hidden.txt", b"x"),
    )
    (chunk,), coverage = _read(tmp_path, _HEAD + parts)
    assert coverage.skipped == {"unnamed": 2, "malformed": 1, "unsupported": 1, "hidden": 1}
    assert chunk["attachments"] == ["a.unknown", ".hidden.txt"]


def test_pictures_of_a_page_are_counted_and_files_in_it_are_read(tmp_path):
    picture = _part(b"x", 'Content-Type: image/png; name="logo.png"', "Content-ID: <p>")
    page = _multi("related", picture, _html("<p>Page</p>", "Content-ID: <r>"), _file("n.txt", b"Notes."))
    page = page.replace(b"boundary=b1", b'boundary=b1; start="<r>"', 1)
    chunks, coverage = _read(tmp_path, _HEAD + page)
    assert [c["text"] for c in chunks] == ["The contract\n\nPage", "Notes."]
    assert chunks[0]["page_parts"] == 1
    assert not coverage.skipped


# -- attachments ---------------------------------------------------------------


def test_attachments_are_read_by_their_own_readers(tmp_path):
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as zf:
        zf.writestr("in/deep.txt", "Inside an archive.")
    data = _HEAD + _multi(
        "mixed",
        _PLAIN,
        _file("n.txt", b"First notes."),
        _file("N.TXT", b"Second notes."),
        _file("t.csv", b"a;b\n1;2\n"),
        _file("p.zip", packed.getvalue()),
    )
    chunks, coverage = _read(
        tmp_path, data, reader_kwargs={".csv": {"delimiter": ";"}}
    )
    assert [(c.get("input_path"), c["text"]) for c in chunks[1:]] == [
        ("a.eml/n.txt", "First notes."),
        ("a.eml/2/N.TXT", "Second notes."),
        ("a.eml/t.csv", "a\tb\n1\t2"),
        ("a.eml/p.zip/in/deep.txt", "Inside an archive."),
    ]
    assert {(c["message_index"], c["message_id"]) for c in chunks} == {(0, "<1@x>")}
    assert coverage.read == 5
    assert "source_author" not in chunks[1]  # the sender did not write the file


@pytest.mark.parametrize(
    ("header", "name"),
    [
        ('filename="../../up.txt"', "up.txt"),
        ('filename="C:\\\\dir\\\\up.txt"', "up.txt"),
        ("filename*=utf-8''%C5%9Eubat.txt", "\u015eubat.txt"),
        ("filename*0=\"lo\"; filename*1=\"ng.txt\"", "long.txt"),
        ('filename="=?utf-8?b?xZ51YmF0LnR4dA==?="', "\u015eubat.txt"),
        ('filename="a\tb.txt"', "a b.txt"),
    ],
)
def test_names_of_attachments(tmp_path, header, name):
    part = _part(b"Notes.", "Content-Type: application/x", f"Content-Disposition: attachment; {header}")
    chunks, _ = _read(tmp_path, _HEAD + _multi("mixed", _PLAIN, part))
    assert chunks[0]["attachments"] == [name]
    assert chunks[1]["input_path"] == f"a.eml/{name}"


def test_attachments_can_be_left_out(tmp_path):
    data = _HEAD + _multi("mixed", _PLAIN, _file("n.txt", b"Notes."))
    with mock.patch.object(_email.tempfile, "mkdtemp") as mkdtemp:
        (chunk,), coverage = _read(tmp_path, data, attachments=False)
    mkdtemp.assert_not_called()
    assert chunk["attachments"] == ["n.txt"]
    assert coverage.summary() == "1 read, 0 empty of 1 part(s)"


def test_nothing_is_left_on_disk(tmp_path):
    made = []
    real = _email.tempfile.mkdtemp

    def mkdtemp(**kwargs):
        made.append(real(dir=tmp_path, **kwargs))
        return made[-1]

    data = _HEAD + _multi("mixed", _PLAIN, _file("n.txt", b"Notes."))
    with mock.patch.object(_email.tempfile, "mkdtemp", side_effect=mkdtemp):
        assert len(_read(tmp_path, data)[0]) == 2
    assert made and not Path(made[0]).exists()


def test_mail_in_an_archive_is_labelled_and_counted_there(tmp_path):
    path = tmp_path / "z.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("in/a.eml", _HEAD + _multi("mixed", _PLAIN, _file("n.txt", b"Notes.")))
        zf.writestr("b.mbox", (_FROM + _LETTER + b"\n") * 2)
    reader = DocumentReader.create(path)
    chunks = list(reader.get_raw_chunks())
    assert [c["input_path"] for c in chunks] == [
        "z.zip/b.mbox", "z.zip/b.mbox", "z.zip/in/a.eml", "z.zip/in/a.eml/n.txt",
    ]
    assert {c["source_type"] for c in chunks[:3]} == {"email"}
    assert reader.coverage.read == 4


# -- mailboxes -------------------------------------------------------------------


def test_a_mailbox_gives_one_record_per_message(tmp_path):
    second = b"Subject: Reply\n" + _multi("mixed", _PLAIN, _file("n.txt", b"Notes."))
    data = _FROM + _LETTER + b"\n" + _FROM + second + b"\n"
    chunks, _ = _read(tmp_path, data, "in.mbox")
    assert [(c["message_index"], c.get("input_path"), c["text"]) for c in chunks] == [
        (0, None, "The contract\n\nPlease sign it by Friday."),
        (1, None, "Reply\n\nPlain words."),
        (1, "in.mbox/1/n.txt", "Notes."),
    ]


@pytest.mark.parametrize(
    "line",
    [
        b"From ana@example.org Mon May 14 16:39:00 2001",
        b"From - Mon May 14 16:39:00 2001",
        b"From MAILER-DAEMON Mon May 14 16:39 GMT 2001",
        b"From 1234@xxx Mon May 14 16:39:00 +0000 2001",
        b"From ana@example.org  Mon May 14 16:39:00 2001 remote from host",
    ],
)
@pytest.mark.parametrize("end", [b"\n", b"\r\n"])
def test_lines_that_begin_a_message(tmp_path, line, end):
    message = (line + b"\n" + _LETTER + b"\n").replace(b"\n", end)
    assert len(_read(tmp_path, message * 3, "in.mbox")[0]) == 3


@pytest.mark.parametrize(
    "sentence",
    [
        b"From the start in 2001 we knew.\nNote: it is late.",  # no time
        b"From 10:00 to 11:00 we meet.\nAgenda: the budget",  # no year
        b"From 16:39 in 2001 on.\nWe took a taxi.",  # no header after it
        b"From 16:39 in 2001 on, see\nhttp://example.org/late",
        b"Taken From 16:39 in 2001\nNote: it is late.",  # not at the line's start
    ],
)
def test_sentences_that_do_not_begin_a_message(tmp_path, sentence):
    data = _FROM + _HEAD + b"\n" + sentence + b"\n\n"
    (chunk,), _ = _read(tmp_path, data, "in.mbox")
    assert chunk["text"].endswith(sentence.decode())


@pytest.mark.parametrize(
    ("mark", "deleted"),
    [
        (b"X-Mozilla-Status: 0009", True),
        (b"X-Mozilla-Status: 0008", True),
        (b"X-Mozilla-Status: 1019", True),
        (b"X-Mozilla-Status: 0011", False),  # read and in 16: another bit
        (b"X-Mozilla-Status: 0001", False),
        (b"X-Mozilla-Status: none", False),
        (b"X-Mozilla-Status2: 00000008", False),
        (b"X-Status: AD", True),
        (b"X-Status: AF", False),
        (b"Status: RO", False),
    ],
)
def test_deleted_messages_of_a_mailbox_are_left_out(tmp_path, mark, deleted):
    marked = mark + b"\n" + _HEAD + _multi("mixed", _PLAIN, _file("n.txt", b"Notes."))
    data = _FROM + marked + b"\n" + _FROM + b"Subject: Kept\n\nb\n"
    chunks, coverage = _read(tmp_path, data, "in.mbox")
    assert [c["message_index"] for c in chunks] == ([1] if deleted else [0, 0, 1])
    assert coverage.skipped == ({"deleted": 1} if deleted else {})
    assert len(_read(tmp_path, marked)[0]) == 2  # a single file was given on purpose


def test_the_standard_library_marks_deleted_messages_so(tmp_path):
    path = tmp_path / "in.mbox"
    box = mailbox.mbox(str(path))
    for flags in ("RO", "ROD"):
        message = mailbox.mboxMessage(f"Subject: {flags}\n\nb\n")
        message.set_flags(flags)
        box.add(message)
    box.close()
    assert [c["source_title"] for c in _chunks(path)] == ["RO"]


def test_a_quoted_from_line_loses_one_mark(tmp_path):
    body = b">From the start.\n>>From there.\n> From here.\n"
    (chunk,), _ = _read(tmp_path, _FROM + _HEAD + b"\n" + body, "in.mbox")
    assert chunk["text"].endswith("From the start.\n>From there.\n> From here.")
    (chunk,), _ = _read(tmp_path, _HEAD + b"\n" + body)  # not in a single message
    assert chunk["text"].endswith(">From the start.\n>>From there.\n> From here.")


def test_mailboxes_split_as_the_standard_library_splits_its_own(tmp_path):
    path = tmp_path / "in.mbox"
    box = mailbox.mbox(str(path))
    for i in range(20):
        body = f"From here on {i}\nFrom 10:10 a line\nSubject: no\n\nEnd {i}\n"
        box.add(f"Subject: Message {i}\n\n{body}".encode())
    box.flush()
    expected = [m["Subject"] for m in box]
    box.close()
    chunks = _chunks(path)
    assert [c["source_title"] for c in chunks] == expected
    assert chunks[7]["text"] == (
        "Message 7\n\nFrom here on 7\nFrom 10:10 a line\nSubject: no\n\nEnd 7"
    )


def test_what_a_file_holds_decides_unless_it_is_named_mbox(tmp_path):
    data = (_FROM + _LETTER + b"\n") * 2
    assert len(_read(tmp_path, data, "Inbox")[0]) == 2
    assert len(_read(tmp_path, data, "a.eml")[0]) == 2
    with pytest.raises(ValueError, match=r"a\.mbox is not a mailbox"):
        _read(tmp_path, _LETTER, "a.mbox")


@pytest.mark.parametrize("data", [b"", b"\n\n"])
def test_an_empty_mailbox_holds_no_message(tmp_path, data):
    chunks, coverage = _read(tmp_path, data, "in.mbox")
    assert (chunks, coverage.total) == ([], 0)


def test_a_mailbox_is_read_one_message_at_a_time(tmp_path):
    message = _FROM + _HEAD + b"\n" + b"A line of ordinary words.\n" * 4000 + b"\n"
    path = _write(tmp_path, message * 100, "in.mbox")  # about 10 MB
    reader = EmailReader(input_path=path)
    tracemalloc.start()
    try:
        assert sum(1 for _ in reader.get_raw_chunks()) == 100
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < path.stat().st_size / 4


def test_a_message_past_the_limit_is_not_held(tmp_path):
    data = _FROM + _HEAD + b"\n" + b"A line of ordinary words.\n" * 200_000
    path = _write(tmp_path, data, "in.mbox")  # about 5 MB
    reader = EmailReader(input_path=path, max_message_bytes=1000)
    tracemalloc.start()
    try:
        assert list(reader.get_raw_chunks()) == []
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert (reader.coverage.skipped, peak < 1 << 20) == ({"too-large": 1}, True)


def test_a_line_without_end_is_read_in_bounded_pieces(tmp_path):
    data = _FROM + _HEAD + b"\n" + b"x" * 100 + _FROM + b"A: b\n"
    with mock.patch.object(_email, "_MAX_LINE_BYTES", 100):
        (chunk,), _ = _read(tmp_path, data, "in.mbox")
    assert chunk["text"].endswith("x" + _FROM.decode() + "A: b")


# -- limits ------------------------------------------------------------------------


def _deep(levels: int) -> bytes:
    return b"Subject: a\n" + b"".join(
        b"Content-Type: multipart/mixed; boundary=b%d\n\n--b%d\n" % (i, i)
        for i in range(levels)
    )


@pytest.mark.parametrize(
    ("reason", "bad", "why"),
    [
        ("too-large", _HEAD + b"\n" + b"x" * 3000, "max_message_bytes=2,500"),
        ("too-deep", _deep(33), "deeper than 32 levels"),
        ("too-many-parts", _HEAD + _multi("mixed", *[b"\nx"] * 41), "max_files=40 parts"),
        ("malformed", b"no header here\n", "holds no e-mail header"),
    ],
)
def test_a_message_past_a_limit_is_refused_alone_and_skipped_in_a_mailbox(
    tmp_path, reason, bad, why
):
    limits = {"max_message_bytes": 2500, "max_files": 40}
    with pytest.raises(ValueError, match=why):
        _read(tmp_path, bad, **limits)
    # In a mailbox a header line must follow, so the malformed one has a bad one.
    bad = b">From x\n" + bad if reason == "malformed" else bad
    data = b"\n".join(_FROM + m for m in (_LETTER, bad, _LETTER))
    chunks, coverage = _read(tmp_path, data, "in.mbox", **limits)
    assert [c["message_index"] for c in chunks] == [0, 2]
    assert coverage.skipped == {reason: 1}


def test_what_lies_within_the_limits_is_read(tmp_path):
    assert len(_read(tmp_path, _deep(32) + b"\nx")[0]) == 1
    data = _HEAD + _multi("mixed", *[b"\nx"] * 20)
    assert len(_read(tmp_path, data, max_files=20)[0]) == 1
    assert len(_read(tmp_path, _LETTER, max_message_bytes=len(_LETTER))[0]) == 1


def test_an_oversized_content_header_is_refused_and_another_is_not(tmp_path):
    long = b"a" * (_email._MAX_CONTENT_HEADER_CHARS + 1)
    with pytest.raises(ValueError, match="a content-TYPE header of 16,385 characters"):
        _read(tmp_path, b"content-TYPE: " + long + b"\n" + _LETTER)
    assert len(_read(tmp_path, b"X-Trace: " + long + b"\n" + _LETTER)[0]) == 1


def _bomb() -> bytes:
    """Return a gzip file within a zip of 20 MB of text: more than a small mail may take."""
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("a.txt", b"word " * 4_000_000)
    return packed.getvalue()


def test_an_archive_bomb_costs_a_mailbox_only_its_own_attachments(tmp_path):
    bad = _HEAD + _multi("mixed", _PLAIN, _file("n.txt", b"Notes."), _file("b.zip", _bomb()), _file("z.txt", b"Late."))
    good = _HEAD + _multi("mixed", _PLAIN, _file("n.txt", b"Notes."))
    data = b"\n".join(_FROM + m for m in (bad, good))
    chunks, coverage = _read(tmp_path, data, "in.mbox")
    assert [(c["message_index"], c["text"].split("\n")[0]) for c in chunks] == [
        (0, "The contract"), (0, "Notes."), (1, "The contract"), (1, "Notes."),
    ]
    assert coverage.skipped == {"over-budget": 2}


def test_archives_nested_too_deep_cost_only_their_message(tmp_path):
    packed = b"The innermost words."
    name = "a.txt"
    for _ in range(3):
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as zf:
            zf.writestr(name, packed)
        packed, name = out.getvalue(), "a.zip"
    data = b"\n".join([_FROM + _HEAD + _multi("mixed", _PLAIN, _file(name, packed)), _FROM + _LETTER])
    chunks, coverage = _read(tmp_path, data, "in.mbox", max_depth=3)
    assert ([c["message_index"] for c in chunks], coverage.skipped) == ([0, 1], {"too-deep": 1})
    assert len(_read(tmp_path, data, "in.mbox", max_depth=4)[0]) == 3


def test_in_an_archive_the_limit_of_the_archive_holds(tmp_path):
    path = tmp_path / "z.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("a.eml", _HEAD + _multi("mixed", _PLAIN, _file("b.zip", _bomb())))
    with pytest.raises(ArchiveBudgetError):
        list(DocumentReader.create(path).get_raw_chunks())


def _packed_text(tmp_path: Path, chars: int, messages: int, **kwargs):
    """Read *messages* small ones, each with a gzip file of *chars* characters."""
    text = gzip.compress(b"word " * (chars // 5))
    message = _FROM + _HEAD + _multi("mixed", _PLAIN, _file("a.txt.gz", text)) + b"\n"
    chunks, coverage = _read(tmp_path, message * messages, "in.mbox", **kwargs)
    taken = sum(len(c["text"]) for c in chunks if "input_path" in c)
    assert sum("input_path" not in c for c in chunks) == messages
    assert sum(coverage.skipped.values()) + coverage.read == 2 * messages
    return taken, len(message) * messages, coverage


def test_the_text_of_attachments_stays_within_what_the_file_allows(tmp_path):
    taken, size, coverage = _packed_text(tmp_path, 1_000_000, 12)
    assert 0 < taken <= max(50 * size, 1 << 20) - size
    assert set(coverage.skipped) == {"over-budget"}


def test_many_small_messages_share_what_the_file_may_extract(tmp_path):
    """Each may extract 4 MiB alone; together they get what the file's size gives."""
    real, copied = ZipReader._copy_into, []

    def copy_into(self, *args):
        copied.append(real(self, *args))
        return copied[-1]

    with mock.patch.object(ZipReader, "_copy_into", copy_into):
        _taken, size, coverage = _packed_text(tmp_path, 2_000_000, 12)
    assert 4 << 20 < sum(copied) <= 4 * max(50 * size, 1 << 20)
    assert coverage.skipped["over-budget"] >= 6


def test_a_bomb_that_is_refused_costs_what_it_may_have_taken(tmp_path):
    """Many small messages with one each do not unpack more than the file allows."""
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("a.txt", b"word " * 1_000_000)  # 5 MB; a message may take 4 MiB
    message = _FROM + _HEAD + _multi("mixed", _PLAIN, _file("b.zip", packed.getvalue()))
    data = (message + b"\n") * 12
    real, given = ZipReader._allowance, []

    def allowance(own_limit, own_described, used, budget):
        given.append(real(own_limit, own_described, used, budget))
        return given[-1]

    with mock.patch.object(ZipReader, "_allowance", staticmethod(allowance)):
        chunks, coverage = _read(tmp_path, data, "in.mbox")
    assert (len(chunks), coverage.skipped) == (12, {"over-budget": 12})
    # The attached file itself is asked for first, then what is in it.
    assert sum(allowed for allowed, _described in given) <= 2 * 200 * len(data)


def test_truncation_keeps_the_files_extracted_so_far(tmp_path):
    data = _HEAD + _multi("mixed", _PLAIN, _file("a.txt", b"Early."), _file("b.txt", b"x" * 99))
    options = {"max_total_bytes": 50}
    with mock.patch.object(_email, "logger") as logger:
        chunks, coverage = _read(tmp_path, data, on_text_limit="truncate", **options)
    logger.log.assert_called_once()
    assert ([c["text"] for c in chunks[1:]], coverage.skipped) == (["Early."], {"over-budget": 1})
    chunks, coverage = _read(tmp_path, data, **options)
    assert (len(chunks), coverage.skipped) == (1, {"over-budget": 2})


def test_the_context_of_archives_is_left_as_it_was(tmp_path):
    _read(tmp_path, _HEAD + _multi("mixed", _PLAIN, _file("b.zip", _bomb())))
    assert _archive_ctx.get() is None


# -- failures of the standard library, logging, options --------------------------


def test_a_message_the_parser_fails_on_does_not_end_a_mailbox(tmp_path):
    real = _email.message_from_bytes

    def parse(raw, **kwargs):
        if b"Reply" in raw:
            raise TypeError("a fault of an older Python")
        return real(raw, **kwargs)

    data = b"\n".join(_FROM + m for m in (_LETTER, b"Subject: Reply\n\nb\n", _LETTER))
    with mock.patch.object(_email, "message_from_bytes", side_effect=parse):
        chunks, coverage = _read(tmp_path, data, "in.mbox")
        with pytest.raises(ValueError, match="the parser fails on it .TypeError"):
            _read(tmp_path, b"Subject: Reply\n\nb\n")
    assert ([c["message_index"] for c in chunks], coverage.skipped) == ([0, 2], {"malformed": 1})


def test_damaged_parameters_and_encodings_do_not_raise(tmp_path):
    """Older Pythons raise on both; there the text is read without them."""
    with mock.patch.object(Message, "get_param", side_effect=TypeError):
        assert _body(tmp_path, b"Content-Type: text/plain; a=b\n\nwords") == "words"
    real = Message.get_payload

    def get_payload(self, i=None, decode=False):
        if decode:
            raise ValueError("Illegal char")
        return real(self, i, decode)

    with mock.patch.object(Message, "get_payload", get_payload):
        assert _body(tmp_path, b"Content-Transfer-Encoding: x-uuencode\n\nwords") == "words"


def test_the_warnings_of_one_mailbox_are_bounded(tmp_path):
    data = (_FROM + b">From x\nno header\n\n") * 50 + _FROM + _LETTER
    with mock.patch.object(_email, "logger") as logger:
        _chunks_, coverage = _read(tmp_path, data, "in.mbox")
    levels = [call.args[0] for call in logger.log.call_args_list]
    assert levels == [logging.WARNING] * 20 + [logging.DEBUG] * 30
    assert coverage.skipped == {"malformed": 50}


def test_two_reads_give_the_same_and_it_can_be_stored(tmp_path):
    data = _HEAD + _multi("mixed", _PLAIN, _file("n.txt", b"Notes."), _part(_LETTER, "Content-Type: message/rfc822"))
    path = _write(tmp_path, (_FROM + data + b"\n") * 2, "in.mbox")
    reader = EmailReader(input_path=path)
    first = [json.dumps(c, sort_keys=True) for c in reader.get_raw_chunks()]
    summary = reader.coverage.summary()
    assert [json.dumps(c, sort_keys=True) for c in reader.get_raw_chunks()] == first
    assert reader.coverage.summary() == summary


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "1"])
def test_a_wrong_message_limit_is_refused(tmp_path, value):
    with pytest.raises(ValueError, match="max_message_bytes must be an int > 0"):
        EmailReader(input_path=tmp_path / "a.eml", max_message_bytes=value)


def test_a_wrong_attachments_option_is_refused(tmp_path):
    with pytest.raises(TypeError, match="attachments must be a bool"):
        EmailReader(input_path=tmp_path / "a.eml", attachments="no")


def test_the_text_of_a_large_mailbox_has_no_fixed_limit(tmp_path):
    reader = EmailReader(input_path=tmp_path / "a.mbox")
    assert (reader.max_text_chars, reader.max_text_chars_per_byte) == (None, 50)
