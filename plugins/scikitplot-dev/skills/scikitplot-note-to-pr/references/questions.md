# Questions that fit the code

`pr_prompt.py` reads the code that a note names. For each group below that fits, the prompt gets the
places (file and line) and the questions. Nothing fits: the group is left out.

**To change it:** edit the questions, or add a group. No program has to change. Afterwards run
`pr_prompt.py --check`. When a check of a pull request finds a fault that no question asks for, add
the question here: then the next prompt is better.

A group is a line `## group: name`, one line with its title, one or more `find` lines, and the
questions. What a `find` line can look for, with `*` for "anything", separated by commas:

| Line | Finds |
|---|---|
| `find calls:` | a call. Names are followed through the imports: `np.load` is `numpy.load`. A method is `*.read_text`. `open:r` and `open:w` are `open` for reading and for writing. `requests` is everything in it |
| `find imports:` | an import of this package, or of anything in it |
| `find bases:` | a class that comes from this one |
| `find params:` | a parameter with this name (small letters) |
| `find names:` | a name or a short text in the code (small letters) |
| `find defines:` | a function or a method that is made here |
| `find optional:` | an import of a package that only an extra brings, or one that may fail |
| `find files:` | the path of the file, also of files that are not Python |

## group: reads-files

It reads files

find calls: open:r, io.open:r, codecs.open:r, *.open:r, *read_text, *read_bytes, *_read_*, numpy.load, numpy.loadtxt, numpy.fromfile, numpy.memmap, pandas.read_*, json.load, csv.reader, csv.DictReader, tomllib.load, tomli.load

- Empty, missing, a folder, no right to read: does the error name the file?
- A BOM, UTF-16, bytes that are no text, `\r\n`: what comes out?
- 1 KB, 100 MB, 5 GB: does the memory grow with the file? Is there a limit, and does the message say it?
- Is the file closed after an error? Run the test with `-W error::ResourceWarning`.

## group: writes-files

It writes files

find calls: open:w, io.open:w, codecs.open:w, *.open:w, *.write_text, *.write_bytes, *.savefig, *.to_csv, *.to_json, *.to_parquet, *.to_pickle, numpy.save, numpy.savez, numpy.savez_compressed, json.dump, pickle.dump, joblib.dump, shutil.copy, shutil.copyfile, shutil.copytree, shutil.move, os.replace, os.rename

- It stops half way: what is on the disk?
- Two programs write at the same moment: does one of them win whole?
- Does it replace a file of the user without asking?
- Names that Windows does not take (`a:b`, `con`, more than 260 letters)?

## group: unpacks-archives

It opens archives

find calls: zipfile, tarfile, gzip.open, bz2.open, lzma.open, shutil.unpack_archive, *.extractall, *.extract, py7zr, rarfile

- `../x`, an absolute name, a link, the same name twice: does everything stay inside?
- A small file that becomes huge, an archive in an archive: where does it stop?
- Broken, or locked with a password: a clear error, and nothing left behind?

## group: uses-the-network

It uses the network

find calls: urllib.request, requests, httpx, aiohttp, http.client, socket.create_connection, socket.socket, huggingface_hub, pooch, websockets, *.urlopen

- Has every call a time limit and a size limit?
- Can an address, or a redirect, lead inside (127.0.0.1, 169.254.x.x, a private net)?
- Is a key sent on to another host after a redirect?
- No line, slow, 429, 500, half an answer: what does the user see, and what stays on the disk?

## group: starts-programs

It starts programs

find calls: subprocess, os.system, os.popen, os.exec*, os.spawn*, asyncio.create_subprocess_exec, asyncio.create_subprocess_shell

- Is a shell in between? Can a name that begins with `-` become an option?
- The program is missing, hangs, or writes without end: what happens?
- Which variables of the environment does it get? Is a key among them?

## group: loads-objects-or-code

It loads objects or code

find calls: pickle.load, pickle.loads, joblib.load, eval, exec, compile, yaml.load, torch.load, marshal.load, marshal.loads, dill.load, cloudpickle.load, runpy.run_path, importlib.util.spec_from_file_location

- Who can write what is loaded?
- Is the safe way the default, and does the docstring say what the other one risks?

## group: searches-with-patterns

It searches with patterns

find calls: re, regex

- 10, 100, 1000 KB of the worst text for this pattern: does the time grow in a straight line?
- Accents in two spellings, a dotless i, Arabic, emoji, `\r\n`: does it still find the same?

## group: reads-xml-or-html

It reads or makes XML or HTML

find calls: xml, lxml, defusedxml, bs4, html.escape, html.unescape, html5lib, markupsafe
find bases: html.parser.HTMLParser
find names: *_html, html_*, innerhtml

- Entities that grow, files and addresses from outside: are they refused?
- Is every value escaped, in text, in an attribute and in a script?

## group: talks-sql

It talks to a database

find calls: sqlite3, sqlalchemy, duckdb, psycopg2, *.executescript, *.executemany

- Are values always parameters, and names from a fixed list?
- Locked, full, stopped half way: what is kept?

## group: uses-chance

It uses chance

find calls: numpy.random, random, sklearn.utils.check_random_state, scipy.stats.*.rvs
find params: random_state, seed, rng

- The same seed: the same result, also in another process and on another computer?
- Is the user's own state (`numpy.random.seed`) left alone?

## group: does-things-at-once

It does several things at once

find imports: threading, multiprocessing, concurrent.futures, asyncio, joblib.Parallel, queue, anyio
find calls: joblib.Parallel, asyncio, threading, multiprocessing, concurrent.futures

- Two calls at the same moment: does each get its own answer?
- A cancel in the middle, one error of ten: does everything end, and is the error told?
- In a notebook, where a loop runs already?

## group: calculates-with-arrays

It calculates with arrays

find calls: numpy, scipy, pandas, sklearn.metrics, sklearn.utils.validation, *.to_numpy

- Empty, one row, a wrong shape: a clear error, or a right answer?
- float32, int8, bool, object; NaN, infinity, all values equal?
- A pandas index that is not 0..n: does anything fall to the wrong row?
- The same as a trusted library, to 1e-12?
- Time and memory for 10^3, 10^5, 10^7 values?

## group: draws

It draws

find calls: matplotlib, *.subplots, *.add_subplot, *.set_title, *.set_xlabel, *.plot, *.imshow, *.legend, PIL.ImageDraw, seaborn
find params: ax

- Is `ax` used and given back? Are `rcParams` and the current figure left alone?
- One class, no class, 200 classes, long names: is it still readable? Also without colors?
- 100 calls: how many figures stay open?
- Do the tests read the values from the picture, and not only that something is drawn?

## group: is-an-estimator

It is an estimator

find bases: *.BaseEstimator, BaseEstimator, *.TransformerMixin, TransformerMixin, *.ClassifierMixin, ClassifierMixin, *.RegressorMixin, RegressorMixin, *.SelectorMixin, SelectorMixin

- Does it pass `check_estimator`, `clone`, `get_params`, pickle, and `fit` twice?
- Names of the columns, `sample_weight`, a pipeline around it?

## group: is-compiled

It is compiled code

find files: *.pyx, *.pxd, *.pxi, *.c, *.cc, *.cpp, *.cxx, *.h, *.hpp

- Sizes 0, negative, above 2^31; a wrong type; memory that is not in one piece?
- Does a C++ error reach Python as an exception? Is memory given back on every way out?
- Without the GIL: is anything of Python touched?
- Windows, macOS, ARM, a 32-bit system?

## group: runs-in-the-browser

It runs in the browser

find files: *.js, *.mjs, *.css, *.html, *.svg

- Only the keyboard; a screen reader; a phone (360 px); text at 200 %; dark; right to left?
- Storage full or forbidden, two tabs, the line gone in the middle?
- Is text of a user or of a model put in as text, never as HTML?
- Used in a real browser, on every site that has it?

## group: is-a-public-service

It is a public service

find imports: fastapi, starlette, uvicorn, flask, aiohttp.web
find files: *_cf_worker/*, *wrangler*

- Every path that writes, costs money or asks another service: who, how often, how big, how long?
- The same request twice, and two at the same moment?
- What is lost in a restart, and is it told?
- What does a stranger learn from an error?

## group: lets-a-model-act

It lets a model or an agent act

find imports: mcp, fastmcp
find names: tool_call, tool_calls, system_prompt, call_tool

- Is text from a tool, a page or a file only material, and never an order?
- Wrong arguments, a loop without end, a used-up budget, a cancel?
- Does everything that writes, sends or pays ask first?

## group: keeps-a-cache

It keeps a cache

find calls: functools.lru_cache, functools.cache, functools.cached_property, joblib.Memory, diskcache, cachetools
find names: *_cache, cache_dir, cache_key, use_cache

- When is it wrong? What is in its key: the version, the options, the time of the file?
- A broken file in it, two programs at once, its largest size?

## group: has-optional-packages

It has optional packages

find optional: *
find defines: __getattr__

- Without the package: a clear sentence with the install command? Is that command true on the oldest and
  the newest Python that we promise?
- The package is half there, or too old: does the sentence still fit?
- The mistake is in our own code: does the user see that one, and not "please install"?
- Does the import stay fast? What do `hasattr`, `dir` and `import *` do without the package?

## group: has-a-command-line

It has a command line

find calls: argparse, click, typer, sys.exit, optparse

- Exit codes for good, wrong input and failure? `--help` without heavy imports?
- A closed pipe (`| head`), Ctrl-C, JSON that stays the same, Windows?

## group: touches-private-data

It touches keys or private data

find names: *api_key*, *apikey*, *password*, *passwd*, *_secret*, secret_*, *access_token*, *auth_token*, *hf_token*, *github_token*, *authorization*, *credential*, *bearer*

- Can a key stand in an error, a log, a `repr`, a saved file, an address, a test?
- Is private data kept longer, or sent further, than the user was told?
