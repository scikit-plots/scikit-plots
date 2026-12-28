.. currentmodule:: scikitplot.corpus

.. _corpus-getting-started:

Getting started
===============

Installation philosophy
-----------------------

The core Corpus import does not need every media, NLP, OCR, ASR or vector
backend. Install only the capabilities needed by your workload. Optional
packages are loaded lazily by the operation that uses them.

A local text build can start with :class:`CorpusBuilder`:

.. code-block:: python

   from scikitplot.corpus import BuilderConfig, CorpusBuilder

   builder = CorpusBuilder(
       BuilderConfig(
           chunker="paragraph",
           filter_kwargs={"min_words": 2, "min_chars": 8},
       )
   )
   result = builder.build("notes.txt")

``filter_kwargs`` is applied by the builder's central filter factory and is
shared by the readers it creates.

.. _corpus-reuse:

Build again, read only what changed
-----------------------------------

A build reads every file, also when only one of them has changed. Name a folder
with ``reuse_dir``, and the builder keeps there what it read. The next build
with that folder reads only new and changed files, and gives the same result
as a full build:

.. code-block:: python

   config = BuilderConfig(chunker="paragraph", reuse_dir="my-store")
   result = CorpusBuilder(config).build("my-documents/")
   print(result.reuse.summary())
   # 299 files: 298 unchanged, 1 read again, 1 removed

The content of a file decides, not its time. All files are read again after a
change of a setting that decides about the pieces, and after another version of
Python, scikit-plots or a package that reads files; ``result.reuse.notice``
then names it. Use one folder for one set of settings: pieces that the last
build did not use are deleted.

What is always read again:

* a file that could not be read, or an archive with such a file inside. When
  the missing package is there, the next build finds out by itself;
* an address on the web;
* a file that your own chunker, reader or factory works on. Nothing tells when
  its code changes, unless you give it a text attribute ``fingerprint`` and
  change that text with the code;
* a file whose pieces hold pictures, sound or vectors.

``result.reuse.not_stored`` gives the reason for each of them, except for a
file that failed: that one is in ``result.errors``.

.. note::

   The folder holds the text of your files in readable form, and is often larger
   than text files are. Keep it as private as the files, and outside of the
   folder that you build. Who can write to it can change the text of your corpus.
   It holds JSON only, so reading it never runs code.

Not noticed are another version of a package that a reading package itself
needs, and a model that was exchanged under the same name. Delete the folder
after such a change.

Immutable configuration
-----------------------

Use :class:`FluentCorpus` when configuration should be reusable before any
source is opened:

.. code-block:: python

   from scikitplot.corpus import FluentCorpus

   base = FluentCorpus.from_config(
       chunker="paragraph",
       storage="memory",
   )

   strict = base.with_overrides(retrieval="strict")
   print(base.diff(strict))

``FluentCorpus`` does not make call order into execution order. The plan remains
data until it is materialized and run.

Capability preflight
--------------------

Package presence is only the first question for optional backends. A wrapper can
be installed while a model, NLTK corpus, executable or other asset is absent.
Use the readiness API when that distinction matters:

.. code-block:: python

   from scikitplot.corpus import component_capabilities

   report = component_capabilities([
       "asr:faster-whisper",
       "asr:openai-whisper",
       "ocr:pytesseract",
       "xml:lxml",
   ])

   for name, state in report.items():
       print(name, state["installed"], state["assets_ready"], state["ready"])

``ready=None`` means readiness was deliberately not guessed. For model-backed
systems, proving the model is cached can itself require backend-specific work;
Corpus does not silently download a model merely to make a diagnostic green.
