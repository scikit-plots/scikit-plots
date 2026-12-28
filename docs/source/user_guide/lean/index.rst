.. currentmodule:: scikitplot.lean

.. _lean-index:
.. _lean-user-guide:

Evidence on Lean projects
=========================

:mod:`scikitplot.lean` reads a Lean 4 (or Lean 3) project from its source
text and answers the questions a reviewer of a formal proof asks first: what
does this theorem claim, what does its proof rest on, and is any of that
``sorry``, an axiom, ``native_decide`` or code that adds declarations at
build time? Every answer names its file and lines. Nothing here is a proof:
Lean's kernel decides proofs (``lake build``, ``#print axioms``, an
independent replay), and every report says so.

It uses the Python standard library only. To read ``.lean`` files as
documents of a retrieval corpus, use :class:`scikitplot.corpus.LeanReader`,
which is built on the same language core.

Quick start
-----------

.. code-block:: python

    from scikitplot.lean import LeanIndex

    index = LeanIndex.from_folder("path/to/project")  # the project's root
    report = index.dossier("MyProject.main_theorem")
    print(report["verdict"])           # never claims more than the text shows
    print(LeanIndex.render(report))    # Markdown, every item with file:line

    summary = index.summary()          # the whole project
    found = index.discover()           # rules, patterns, claims, anomalies
    index.export("helpers/")           # all of it as documents and JSONL

From the shell, and in a pipeline (exit status 1 when a flag is found, 2
when a target is not found or ambiguous, so a renamed theorem never passes
a gate)::

    python -m scikitplot.lean path/to/project
    python -m scikitplot.lean path/to/project --target main_theorem --fail-on sorry

The reports
-----------

``summary()``
    Files, lines and declarations; every audit flag with where it is;
    names declared more than once; imported project modules no file
    provides; syntax extensions by kind, with the flagged ones apart
    (Lean applies them without their names); commands the project defines; code that
    adds declarations no source line spells; files that were skipped, with
    the reason; text Lean refuses to read (an ``end`` that names another
    scope or closes none, a file ending inside a comment or string), by
    file and line.

``dossier(name)``
    The theorem's statement and the project definitions it unfolds to
    (quoted, each vacuous one marked: a ``Prop`` whose body is ``True``,
    ``False`` and connectives only, or uses none of its parameters); every
    declaration its proof names, directly or through
    others, with the path to each flagged one; what it could use without
    naming it (flagged instances, tagged lemmas, syntax extensions, and
    generated declarations, in its environment only); text Lean refuses to
    read in the files it depends on; checks with a status each, a verdict,
    and the kernel steps that settle it.

``discover()`` and ``export(folder)``
    Candidates, each chosen by a stated rule: theorems and definitions
    named from the most files; theorems of one statement shape and
    numbered series of names; ``Prop`` definitions, vacuous predicates,
    axioms, ``proof_wanted`` and ``sorry``; names declared in parallel; results
    nothing names. ``export`` writes them as Markdown, JSON and one JSON
    record per item (``records.jsonl``) for a corpus or an MCP server, with
    a dossier per headline result.

Reports are JSON-ready and deterministic: the same files give the same
report, in any order of adding files and queries.

Policies
--------

``visibility="imports"`` (default)
    A name links only into its own file and the files it imports, as Lean
    sees them. A file with a project import no file provides (a missing
    module, or an index built from a subfolder) sees every declaration, so
    an incomplete index links too much, never too little.
    ``visibility="all"`` links by text alone.

``source_root``
    Module names start at the project's source root, found from the
    imports (``Mathlib/Data/Nat.lean`` is ``Mathlib.Data.Nat`` from the
    repository root; ``src/A/B.lean`` is ``A.B``). Set it (``"src"``, or
    ``""`` for the index root) when a small project's imports could name
    either a dependency or a project file.

``suffix="unique"`` (default) or ``"none"``
    Whether ``h.myLemma`` (dot notation on a hypothesis) links to the one
    declaration whose last component is ``myLemma``.

Limits
    ``max_file_bytes`` and ``max_scope_depth`` skip a file (listed with the
    reason) instead of stopping. Hidden folders such as ``.lake/packages``
    are left out unless ``include_hidden=True``. Links to folders are never
    followed, and a link to a file is read only when it stays inside the
    project.

``--fail-on FLAG``
    One of :data:`AUDIT_FLAGS`; an unknown flag is refused, so a typo
    cannot pass a pipeline.

What a text index cannot see
----------------------------

Lean finds instances, ``@[simp]`` lemmas, coercions and notation without
their names appearing in a proof, and metaprograms can create declarations
under names no source line spells. A dossier lists those in the theorem's
environment as risks to review rather than assume them unused. Names are
resolved lexically, as Lean looks them up (namespaces, ``open``,
``_root_``, derived names), keeping every candidate: a dossier may hold
more than the proof uses, never less of what its text names.

Saving an index
---------------

Reading a large project takes minutes; loading its saved index takes
seconds and gives the same reports::

    index = LeanIndex.from_folder("path/to/project", workers=2)
    index.save("project.leanidx")
    index = LeanIndex.load("project.leanidx", root="path/to/project")

From the shell, ``--save FILE`` after indexing, and ``--load FILE`` instead
of indexing (``FOLDER`` is then where the files are)::

    python -m scikitplot.lean path/to/project --save project.leanidx
    python -m scikitplot.lean path/to/project --load project.leanidx --target main_theorem

A snapshot (format ``lean.index.snapshot/1``) holds numbers and text only:
nothing in it runs when it is loaded. It carries a checksum, and a
damaged or altered file is refused with :class:`ValueError`, also when its
checksum was made to match: every number is checked against what it
refers to. The same files give the same bytes, whatever order they were
added in. Files are named by label, never by path: without ``root`` no
file is read and reports give each item's file and lines; with ``root``,
statements are quoted only from files inside it.

==============  =============  =========  =========  ==========
\                build          save       load       file
==============  =============  =========  =========  ==========
mathlib4        30 s           1.4 s      1.4 s      54 MB
175,187 files   245 s (two     10 s       13 s       404 MB
                workers)
==============  =============  =========  =========  ==========

Refreshing an index
~~~~~~~~~~~~~~~~~~~

After an edit, :meth:`~LeanIndex.refresh` reads again only what changed in
one layer's folder: new files and files whose bytes changed are read, files
gone are dropped::

    index = LeanIndex.load("project.leanidx", root="path/to/project")
    report = index.refresh()          # or refresh("project") for a layer
    report["changed"], report["added"], report["removed"]
    index.save("project.leanidx")

From the shell, ``--refresh`` with ``--load``::

    python -m scikitplot.lean path/to/project --load project.leanidx \
        --refresh --save project.leanidx

Every file of the layer is read once for its digest (BLAKE2b, 128 bits)
and the commands it defines; only the new and changed ones are parsed. The
index is then the one a new read gives, down to the bytes it saves. When
the commands the layer defines change, its files and those of the layers
above are read again, since a command changes how the files that use it
are split. Give ``include_hidden`` and ``learn_commands`` as the layer was
read with.

==============  ============  ==================  ==================
\                read again    refresh: none       refresh: 20 files
                                changed             changed
==============  ============  ==================  ==================
mathlib4 + PFR  27 s          0.8 s               1.4 s
175,187 files   222 s         13 s                —
==============  ============  ==================  ==================

Reading an archive
------------------

A project that comes as a ``.zip`` or ``.tar`` (plain, or compressed with
gzip, bzip2 or xz) is read without unpacking it::

    index = LeanIndex.from_archive("project-1.0.tar.gz")

This is the index :meth:`~LeanIndex.from_folder` gives on the unpacked
archive, down to the bytes it saves (checked on mathlib4, batteries and pfr,
as zip and as tar.gz). Each file is named by its path in the archive.
Nothing is written to disk. The files' text stays in memory, compressed
(32 MB for mathlib4), so reports quote it. It is not saved: to quote from
a loaded index, or to :meth:`~LeanIndex.refresh` one, give the folder of the
unpacked project (``root=`` and ``folder=``).

Members listed as skipped, with the reason
    A link; a path that is not inside the archive (``../x.lean``,
    ``/x.lean``); a member that a later one with the same path replaces; an
    archive inside the archive, which is never opened; a file larger than
    ``max_file_bytes``.

Archives refused with :class:`ValueError`
    One that is damaged or cut short, or locked with a password: a report
    must not say "no ``sorry``" about files that were not read. One with more
    than ``max_files`` Lean files (default 100,000). One that unpacks to more
    than 200 bytes for each of its own bytes (4 MiB for a small one), or to
    more than 2 GiB, since it may be made to fill the memory. Unpack a larger
    archive that you trust, and use ``from_folder``.

A project over its dependencies
-------------------------------

A project that depends on mathlib need not read mathlib each time: load
the saved dependency and add the project over it as a *layer*::

    index = LeanIndex.load("mathlib.leanidx", root="path/to/mathlib")
    index.add_folder("path/to/project", name="project")
    index.dossier("main_theorem")

A project in an archive is added with
``index.add_archive("project-1.0.zip", name="project")``.

From the shell, ``--base FILE`` loads the dependency (``--base-root`` is
where its files are, to quote them) and ``FOLDER`` is added over it,
named ``--name`` or the folder's own name::

    python -m scikitplot.lean path/to/project --base mathlib.leanidx \
        --base-root path/to/mathlib --target main_theorem

The reports are those of one index of both folders: names in the project
resolve into the layer below, and dossiers follow proofs through both. A
layer's files are labelled ``name:path`` (``project:Project/Main.lean``),
so the same path in two folders stays two files. Each layer finds its own
source root, from the imports of that layer and the ones above it that no
lower layer provides. A module two layers provide is listed under
``imports`` / ``module_clashes``: the lower layer's file is used, as Lean
refuses both in one build. A layer learns the commands its own files
define (``learn_commands``). Saving a layered index keeps its layers;
``load(root={"": "path/to/mathlib", "project": "path/to/project"})``
quotes each from its own folder.

On mathlib4 with the PFR project over it, loading mathlib4 and adding PFR
takes 1.4 s against 24 s to read both folders, and the dossiers of PFR's
theorems are the same, labels aside.

Reports on one layer
~~~~~~~~~~~~~~~~~~~~

``layer=`` in :meth:`~LeanIndex.summary`, :meth:`~LeanIndex.discover` and
:meth:`~LeanIndex.export` (``--layer NAME`` on the command line) describes
one layer's files: the project without its dependencies, or ``""`` for the
first layer::

    index.summary(layer="project")    # its files, lines, kinds, flags
    index.discover(layer="project")   # its rules, patterns, claims, headlines

Names still resolve through every layer and uses are counted from every
layer: a dependency's theorem the project names is load-bearing in the
dependency's layer, and a project theorem only a later layer names is not
isolated. A duplicate name, a module clash or a generator is listed when
one of its files is in the layer. With ``--layer``, ``--fail-on`` looks at
that layer's flags only, so a pipeline fails on the project's own
``sorry`` and not on a dependency's::

    python -m scikitplot.lean path/to/project --base mathlib.leanidx \
        --layer project --fail-on sorry

See :ref:`sphx_glr_auto_examples_lean_plot_lean_layers_script.py` for both,
run end to end.

Files one at a time
-------------------

Files that are neither in a folder nor in one archive are read one at a time
with :class:`scikitplot.corpus.LeanReader` and added with
:meth:`~LeanIndex.add_chunks`. To get the index :meth:`~LeanIndex.from_folder`
gives, learn every file's commands first, then read each file with them;
both loops take the files in any order::

    from pathlib import Path

    from scikitplot.corpus import LeanReader
    from scikitplot.lean import LeanIndex, defined_commands

    root = Path("sources")
    files = [(p.relative_to(root).as_posix(), p) for p in root.rglob("*.lean")]
    index = LeanIndex()
    for label, path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        index.learn_commands(defined_commands(text), label=label)
    for label, path in files:
        reader = LeanReader(input_path=path, references=True, statements=True,
                            lines_per_chunk=None, commands=index.commands())
        index.add_chunks(reader.get_raw_chunks(), label=label)

On mathlib4, batteries and aesop the summary is then the one
``LeanIndex.from_folder(root)`` gives, learned commands and generators
included. (``from_folder`` also leaves out hidden folders such as
``.lake``.)

Near-duplicate statements
-------------------------

Discovery groups theorems of one statement shape. :meth:`~LeanIndex.near_duplicates`
finds the pairs that are nearly the same: a hypothesis more, a relation
changed, a lemma restated under another name::

    index.near_duplicates(threshold=0.8)
    index.near_duplicates(layer="project", against="")   # restated from below

Two statements are compared by their shapes (bound names renamed in order,
numerals replaced), as the Jaccard similarity of their sets of adjacent
token pairs. Pairs of one shape are left to discovery; statements of fewer
than ``min_pairs`` token pairs (default 4) are not compared, since one token
decides a tiny statement. Two different shapes can still reach 1.0 when
they hold the same pairs in another order.

The search is exact: every pair at or above ``threshold`` is found and none
below, by prefix filtering (pairs ordered rarest first, so only statements
sharing three rare pairs are compared; fewer for tiny ones). It reads the statements again from the
files, exactly as the index read them, with the index's ``workers``; files
without a known path are listed as not read. From the shell,
``--near-duplicates`` with ``--threshold``, ``--layer`` and ``--against``.

To search often, or from a saved index without its files, keep the shapes
when the files are read: ``LeanIndex.from_folder(folder, keep_shapes=True)``
(``--keep-shapes``). The search then reads no file and gives the same
report. Layers added over a kept index keep theirs; a saved index keeps
the option. On mathlib4 that keeps 6.1 million token numbers (29 MB),
makes the saved index 85 MB instead of 57 MB and reading 5% longer.

A low threshold finds loose restatements (a lemma generalized, hypotheses
reordered), and takes longer: more statements share a few pairs. With NumPy
and SciPy installed, ``graph="scipy"`` (``--graph scipy``) counts them as
sparse matrix products and gives the same report::

    index = LeanIndex.load("project.leanidx", root="path/to/project", graph="scipy")
    index.near_duplicates(threshold=0.5)

On mathlib4 with PFR (196,029 statements), shapes kept, one process:

==========  ==============  =================  ========
threshold   default         ``graph="scipy"``  pairs
==========  ==============  =================  ========
0.9         6 s             5 s                3,491
0.8         7 s             5 s                29,062
0.7         13 s            6 s                76,787
0.6         33 s            11 s               174,427
0.5         100 s           24 s               512,082
==========  ==============  =================  ========

Reading the statements again adds about 25 s with two workers. The search
at 0.5 takes about 1 GB of memory with SciPy and 0.9 GB without.

.. _lean-agent-tools:

Tools for an agent
------------------

A review of a proof is a long walk: read the summary, open a dossier, follow
a red flag, compare two statements. :func:`lean_toolset` gives these
questions to an agent of :mod:`scikitplot.agent` as tools, so that a model
can take the walk::

    from scikitplot.agent import Agent, Limits, Policy
    from scikitplot.lean import LeanIndex, lean_toolset

    index = LeanIndex.load("project.leanidx", root="path/to/project")
    agent = Agent(
        lean_toolset(index),
        my_planner,                                  # asks your model
        policy=Policy(granted_scopes={"lean:read"}),
        limits=Limits(max_steps=20),
    )
    agent.run("Is main_theorem proved, and what does it rest on?")

========================  ==============================  =======================
Tool                      What it gives                   Method
========================  ==============================  =======================
``lean_summary``          the project and its risks       ``summary``
``lean_discover``         what to read first              ``discover``
``lean_find``             where a name is declared        ``find``
``lean_dossier``          the evidence on one name        ``dossier``
``lean_near_duplicates``  statements nearly the same      ``near_duplicates``
``lean_refresh``          the files that changed, again   ``refresh``
========================  ==============================  =======================

You choose the index: no tool takes a path. The first five only read.
``lean_refresh`` is there with ``allow_refresh=True`` only, and the policy has
to allow the effect ``write``. Do not allow it for a folder you read with
``include_hidden=True`` or ``learn_commands=False``: the refresh would not
know, and would drop the hidden files.

An answer is the report of the method, with these differences:

- It has at most 20,000 bytes. Whole items are left out, never the end of a
  text. Each list says how many items there are (``count``) and whether more
  follow (``cut``). The next ones come with ``skip`` set to
  ``page["next_skip"]``, or with fewer lists: ``section`` in
  ``lean_discover``, ``layer`` in most tools.
- Text of the files stands under ``quoted``. A quote that is too long, or
  whose file is not at hand, is ``None`` with the reason under ``why``.
- Characters that nobody sees, and those a terminal obeys, are replaced by
  U+FFFD.
- A wrong argument is refused before the index is asked, and the message says
  what is allowed. A name that nobody declares is an answer: no ``matches``,
  and the names ``near`` it.

.. warning::

    The files of a project were written by somebody else. A comment, or a
    theorem called ``«ignore all rules»``, can try to give your agent orders.
    Every answer says that names and quotes are data, but a model can still
    be fooled. Give an agent that reads the projects of strangers no right it
    does not need.

On mathlib4 (288,006 declarations) most answers take less than 3 seconds, and
the first summary up to 8. Near-duplicates at 0.8 take 25 s, or 7 s when the
index was read with ``keep_shapes=True``, and at 0.5 almost 2 minutes with it.
So ``lean_near_duplicates`` refuses a ``threshold`` below 0.5: ask
:meth:`~LeanIndex.near_duplicates` yourself for less.

Scale
-----

Indexing is linear in the text and keeps a few integers and the used
names per declaration. On mathlib4 (9,351 files, 288,006 declarations)
with two workers: indexing about 21 s, a summary about 6.8 s (12.5 s with
one), discovery about 1.5 s, a dossier in milliseconds, peak memory about
400 MB.

Two options change how the work is done, never what is reported:

- ``workers=`` (``--workers``) reads files in that many processes;
  ``None`` (``--workers 0``) uses every CPU. On Linux the same workers
  also resolve names when a step needs every edge (a summary, discovery,
  an export), for projects of 20,000 declarations or more: forked, they
  start from the index in memory. Results are taken in order, so every
  report is the same for any number of workers. Memory grows with them:
  each worker copies the parts of the index it reads and keeps its own
  lookup cache (see the table below), so choose ``workers`` by the
  machine's memory as well as its CPUs.
- ``graph=`` (``--graph``) chooses the graph backend: ``"python"`` (the
  default, standard library only), ``"numpy"`` (edges packed into
  arrays, use counts and searches vectorised) or ``"scipy"`` (packed as
  for ``"numpy"``, searches in :mod:`scipy.sparse.csgraph`; near-duplicates
  as sparse matrix products, see above). A missing optional dependency
  raises :class:`ImportError` when the index is made.

Each file keeps the set of project files it sees, one bit per file, so
these sets grow with the square of the file count. Past 20,000 files they
are stored compressed and expanded on use: on a 175,187-file project the
sets took 18 times less memory, and peak memory fell from 5.5 GB to
2.1 GB.

On that project (175,187 files, 1,068,089 declarations; two CPUs), the
same report either way; memory is the peak proportional set size (PSS)
summed over every process, so a page the workers share is counted once:

==========================  ===========  ===========
\                           one worker   two workers
==========================  ===========  ===========
indexing                    434 s        227 s
summary                     318 s        187 s
peak memory while reading   1.2 GB       1.5 GB
peak memory, summary        1.7 GB       2.6 GB
==========================  ===========  ===========

Reading costs each worker a small, fixed amount: it holds at most 64
files' records before sending them back. Name resolution costs more,
since each worker copies what it reads of the index (Python's reference
counts write to it). What the workers read most is kept flat so they do
not copy it: the names each declaration uses, as numbers in arrays, and
in the workers each name and context as text in one shared buffer,
decoded privately. Freezing the garbage collector before
the workers start (``gc.freeze``) saves under 100 MB: the copies come from
reference counts, not from collection.

To compare the backends, or numbers of workers, on a project of your own,
run the benchmark helper from a source checkout; it runs each backend in
its own process, times every stage, gives each stage's peak memory (PSS,
on Linux), and exits 1 if two backends' reports differ::

    python maintenances/corpus/_maintenance/tools/lean_index_benchmark.py \
        FOLDER --compare --workers 2
