.. currentmodule:: scikitplot.corpus

.. _corpus-formats-export:

Formats, structured evidence, and export
========================================

Readers normalize heterogeneous sources into :class:`CorpusDocument` rather
than making exporters understand every original file format.

Important provenance fields include the source path/URI, chunk identity,
section/type metadata and reader-specific metadata such as timecodes or archive
member paths.

Document identity
-----------------

Every durable identity is a full SHA-256 digest of 64 lowercase hex characters:
``doc_id``, ``content_hash``, the :class:`EmbeddingManifest` fingerprint and
the :class:`IndexGeneration` fingerprint. A document can be named by one of two
schemes (:class:`DocIdScheme`):

==============  ==================================  ==================================
Scheme          ``doc_id``                          The same source built twice
==============  ==================================  ==================================
``"sha256"``    SHA-256 of source type, path,       the same ids: rebuilds replace,
(default)       chunk index and the full content    qrels and checkpoints stay valid
``"uuid7"``     an RFC 9562 UUIDv7, minted per      new ids: deduplicate by
                source in reading order (36 chars)  ``content_hash``, never ``doc_id``
==============  ==================================  ==================================

Choose ``"uuid7"`` when the store that receives the documents wants
time-ordered keys: ids sort by creation and carry the millisecond they were
minted. They are not secrets: the time is readable by anyone who sees the id.

.. code-block:: python

    from scikitplot.corpus import (
        BuilderConfig, CorpusDocument, DocIdScheme, assign_doc_ids,
        doc_id_scheme_of, uuid7_unix_ms,
    )

    doc = CorpusDocument.create("notes.txt", 0, "Hello world.")
    len(doc.doc_id), doc_id_scheme_of(doc.doc_id)  # (64, <DocIdScheme.SHA256: 'sha256'>)

    (named,) = assign_doc_ids([doc], "uuid7")
    doc_id_scheme_of(named.doc_id) is DocIdScheme.UUID7  # True
    named.content_hash == doc.content_hash               # True
    uuid7_unix_ms(named.doc_id) > 0                      # True: milliseconds since 1970

    config = BuilderConfig(doc_id_scheme="uuid7")  # CorpusPipeline takes the same
    # FluentCorpus: .identity("uuid7"); create_corpus(..., doc_id_scheme="uuid7")

:func:`assign_doc_ids` keeps parent links: a child's ``parent_doc_id`` follows
its parent to the new id, and a link to a document outside the batch is kept as
it is. Within one process every :func:`uuid7` is greater than the one before,
even when the clock steps back; across processes ids are unique, not ordered.

Data written before identities were widened carries 16-character ids: document
exports, ``JSONLStorage`` and ``SQLiteStorage`` stores, pickle and joblib
exports, ``PipelineGuard`` checkpoints, embedding manifests and index
artifacts. Each is refused with :class:`IncompatibleSchemaError` or a "rebuild"
message, never read as empty or as current: rebuild it with this version.

Archives
--------

Archive extraction is bounded by file-count and total-size limits. Extracted
members are routed through the same builder reader seam as normal files. A
format-specific reader may be tried first for archive extensions that have a
dedicated meaning; generic extraction is a deliberate fallback, not a silent
replacement.

E-mail
------

:class:`EmailReader` reads a message (``.eml``) or a mailbox (``.mbox``) with
the standard library alone, and gives one record per message. The text is the
subject and the body; sender, date and subject are fields, and the other
headers are metadata. A forwarded message is a record of its own. Attachments
go to the reader for their file type, under the limits of archives.

.. code-block:: python

    from pathlib import Path
    from scikitplot.corpus import DocumentReader, EmailReader

    for doc in DocumentReader.create(Path("inbox.mbox")).get_documents():
        doc.source_date, doc.source_author, doc.source_title
        doc.metadata["message_index"], doc.metadata["message_id"]

    # Without the attached files, and for a mailbox without an extension:
    reader = EmailReader(input_path=Path("Inbox"), attachments=False)
    docs = list(reader.get_documents())
    reader.coverage.summary()  # what was read, empty and skipped

A mailbox is read one message at a time, so its size does not matter; one
message may take 50 MiB (``max_message_bytes``). Records name the people who
wrote and received the mail (``source_author``, ``email_to``, ``email_cc``);
blind copies are never kept. Encrypted text is not read.

Books
-----

:class:`EPUBReader` reads an EPUB book (``.epub``, version 2 or 3) in the
reading order that the book itself states, not in the order of the file names in
it. It needs ``beautifulsoup4``. Each heading, paragraph, list item and table
cell is one record, and carries its chapter:

.. code-block:: python

    from pathlib import Path
    from scikitplot.corpus import DocumentReader

    reader = DocumentReader.create(Path("book.epub"))
    for doc in reader.get_documents():
        doc.source_title, doc.source_author
        doc.metadata["heading_path"]  # ["Part I", "Chapter 3"]
        doc.metadata["spine_index"], doc.metadata["epub_part"]

    reader.coverage.summary()  # "40 read, 1 empty, 1 skipped (1 missing) of 42 part(s)"
    reader.part_problems       # {"text/ch07.xhtml": "missing"}

The titles come from the table of contents, else from the first heading of the
part; ``heading_source`` says which. Nothing is left out in silence. The cover,
the contents, the index and the notes are read and marked, so leave out what you
do not want:

.. code-block:: python

    unwanted = {"cover", "toc", "index"}
    docs = [d for d in docs if not unwanted & set(d.metadata["epub_types"])]

``part_problems`` also names each part with text outside the elements that are
read (``"text-left-out"``), such as text directly in a ``div``. Some books are
written that way and lose most of their text, so look at it after a read;
``extract_tags`` chooses other elements. A book with a locked chapter (DRM) is
refused. Pictures are not read, so a book of pictures gives no records and a
warning.

Tables in PDF files
-------------------

A PDF file holds no tables, only letters and lines at positions.
:class:`PDFReader` reads a page in the order of its layout, so the cells of a
table come out as loose lines. With ``tables="lines"`` a table with drawn lines
is a record of its own: a line for each row, tabs between the cells, and the
header on it.

.. code-block:: python

    from pathlib import Path
    from scikitplot.corpus import BuilderConfig, DocumentReader

    reader = DocumentReader.create(Path("report.pdf"), tables="lines")
    for doc in reader.get_documents():
        if "table_index" in doc.metadata:
            rows = [line.split("\t") for line in doc.text.split("\n")]
            doc.page_number, doc.metadata["row_start"], doc.metadata["row_end"]

    config = BuilderConfig(reader_kwargs={".pdf": {"tables": "auto"}})

The table is taken out of the text of its page, so a search finds each number
once. A table that goes on over the next page keeps its number
(``table_index``) and its header there, a title or a second row of names
included. ``bbox``, ``row_bounds`` and ``column_bounds`` say where it stands on
the page.

===========  ================================================================
``tables``   What it does
===========  ================================================================
``"off"``    The default: a table is part of the text of its page.
``"lines"``  Tables with drawn lines are records of their own. Without
             ``pdfminer.six`` this is an error.
``"auto"``   The same where ``pdfminer.six`` reads the page; else as
             ``"off"``.
===========  ================================================================

Lines or shaded cells must part the columns in at least one row; lines between
the rows and around the table may be missing. All other tables stay in the text
of the page, and so do scanned ones and a grid that may be something else, such
as a chart or a page of a form. Set the log level to ``DEBUG`` to see why a grid
was not read.

Rich Text Format
----------------

:class:`OfficeReader` reads ``.rtf`` files as it reads Word files, with the
standard library alone: paragraphs, tables, footnotes, and headings that the
pieces below them carry.

.. code-block:: python

    from pathlib import Path
    from scikitplot.corpus import DocumentReader

    reader = DocumentReader.create(Path("contract.rtf"), hidden=False)
    for doc in reader.get_documents():
        doc.metadata.get("heading_path")  # ["1. Terms", "1.2 Payment"]

Every code page of Windows and of old Macs is decoded, one for each font if the
file has several. The numbers of lists and headings are read as the file shows
them. Text that a tracked change removed is left out, and with ``hidden=False``
hidden text too. A file that is cut off is refused. Headers and footers,
comments, pictures and formulas are not read.

Signs in office files
---------------------

In the fonts Symbol and Wingdings a letter draws a sign, and the file holds only
the letter. A dose of 10 μg can be stored as 10 mg in the font Symbol, and a
ticked cell as ``ü`` in the font Wingdings. :class:`OfficeReader` gives the sign
that a person sees, in Word, PowerPoint, Excel, OpenDocument and Rich Text Format
files. A sign that it does not know gives a private character, U+F020 to U+F0FF,
and never a letter that is not on the page.

Export and adapters
-------------------

Use the export/adapters layer after canonical document creation rather than
re-parsing source files. Existing adapters cover downstream formats such as
LangChain/LangGraph/MCP and data exports.

When adding a new reader or exporter, keep source decoding and destination
serialization separate so a new output format cannot alter ingestion semantics.

Export and load back
--------------------

:func:`export_documents` writes a document list in one :class:`ExportFormat`.
:func:`load_documents` reads it back. Only some formats keep every field, and
only some are safe to load:

===========================  ===============  ===========  ==================================================
Format                       Embeddings       Load back    Needs
===========================  ===============  ===========  ==================================================
``JSON``, ``JSONL``          yes, with dtype  yes, safe    nothing
``YAML``                     yes, with dtype  yes, safe    PyYAML
``TOML``                     yes, with dtype  yes, safe    ``tomli-w`` (``tomli`` to read before Python 3.11)
``PICKLE``, ``JOBLIB``       yes              ``trusted``  nothing / joblib
``CSV``, ``PANDAS``          no               refused      nothing / pandas
``PARQUET``, ``POLARS``      no               refused      pandas + pyarrow / polars
``NUMPY``                    only embeddings  refused      nothing
``HUGGINGFACE``              yes              refused      datasets
``MLFLOW``                   yes              see below    mlflow
===========================  ===============  ===========  ==================================================

The four text formats share one contract with the evaluation reports:

* **Strict JSON.** ``NaN`` is written as ``null``, because JSON has no
  ``NaN``, and an infinity is refused.
* **Escaped line breaks.** The characters U+0085, U+2028 and U+2029 are
  written escaped, so a line-splitting reader never breaks a JSON Lines
  record in two.
* **No YAML aliases.** A YAML file that uses them is refused on load.
* **TOML.** TOML has no top-level array, so a TOML export keeps the
  documents under the key ``documents``.
* **Exact embeddings.** Each embedding is stored as a list of numbers with
  its ``embedding_dtype``, so it comes back with the same values and dtype,
  ``NaN`` included. Only one-dimensional ``float16``, ``float32`` and
  ``float64`` arrays can be written this way; an integer, boolean, complex
  or 2-D array is refused, naming the document. A plain Python list counts
  as ``float64``.
* **Checked records.** Every record is checked field by field on load. A
  wrong type (``chunk_index: "7"``), an unknown key, an unquoted YAML or
  TOML date where a string belongs, or an embedding value that overflows its
  dtype is refused, and the error names the file and the record. A file
  that breaks the contract never loads as plausible documents.

.. code-block:: python

   import tempfile
   from pathlib import Path

   import numpy as np
   from scikitplot.corpus import CorpusDocument, ExportFormat, export_documents, load_documents

   docs = [
       CorpusDocument.create("notes.txt", 0, "First paragraph.", metadata={"page": 1},
                             embedding=np.array([0.25, np.nan], dtype=np.float32)),
       CorpusDocument.create("notes.txt", 1, "Second paragraph.", metadata={"page": np.int64(2)}),
   ]
   out = Path(tempfile.mkdtemp())
   path = export_documents(docs, out / "corpus.jsonl", ExportFormat.JSONL)
   back = load_documents(path)              # the format comes from the suffix (or format="jsonl")
   back[0].embedding                        # array([0.25,  nan], dtype=float32)
   back[1].metadata                         # {'page': 2}

Metadata must hold JSON-like values: strings, numbers, booleans, ``None``,
lists, and mappings with string keys. NumPy scalars are converted. Anything
else, such as a ``datetime`` or a ``set``, is refused, and the error names
the document. Tuples come back as lists.

Each format has limits of its own:

* **JSON.** A ``NaN`` in metadata reads back as ``None``. A ``NaN`` in
  any other field (``bbox``, a timecode) is refused, because it would not
  come back.
* **TOML.** ``None`` inside metadata or inside a list is refused, because
  TOML would silently drop it.
* **JSON and TOML.** A string with a lone surrogate is refused, because
  these formats cannot encode it. YAML keeps it.

Loading a CSV, Parquet, NumPy or HuggingFace export raises
:class:`ValueError` and names the formats to use instead. Those formats
flatten metadata or drop embeddings, so they cannot rebuild every field, and
an empty or partial result would look like real data. An MLflow export is a
JSON Lines artifact of a run: download its ``corpus_documents.jsonl`` and
load that file. A pickle or joblib file
can run code when it is loaded, so it needs ``trusted=True``. Every format
accepts ``expected_sha256``, which checks the file before it is parsed.
