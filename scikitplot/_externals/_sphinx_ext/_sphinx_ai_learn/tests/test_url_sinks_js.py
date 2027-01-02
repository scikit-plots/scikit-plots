"""
The studio scripts put only http(s) URLs into a link or a media source.

A URL in the published catalog (``subject.url``, ``subject.media.src``,
``video.href``) or in the proxy's answer (``job.result.url``,
``job.result.thumbnail_url``) came from data, not from this code. Assigned
unchecked to an ``href`` or a ``src``, a ``javascript:`` URL runs when clicked
(CodeQL ``js/xss-through-dom``, alerts 228, 229, 230). Each script checks such a
URL with ``safeHref``, which keeps ``http:`` and ``https:`` and refuses the rest.

Two checks:

- the rule: every shipped copy of ``safeHref``, run in Node with
  hostile values;
- the inventory: every ``href`` / ``src`` assignment and every HTML-parsing
  call in the scripts is listed in :data:`SINKS` with the reason it is safe. A
  new one fails until it is reviewed and listed, so the next unchecked URL is
  caught here rather than by a scanner after it is merged.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
STATIC = Path(__file__).resolve().parents[1] / "_static"

#: ``(script, attribute, right-hand side)`` -> why the value is safe.
SINKS = {
    ("answer.js", "href", "`#${home()?.id || SECTION"): "a place on the same page, always after #",
    ("answer.js", "href", "addressOf(question)"): "#ask= and the encoded question: the same page",
    ("answer.js", "href", "href"): "webAddress(row.url): http(s), or the disk when this page is on it; else no link",
    ("answer.js", "href", "url"): "blob: URL from URL.createObjectURL (download)",
    ("ai-learn.js", "href", "url"): "blob: URL from URL.createObjectURL (draft download)",
    ("ai-learn.js", "href", "routeHref"): "safeHref(route)",
    ("ai-learn.js", "href", "url.href"): "this page's own URL with one query parameter set",
    ("ai-learn.js", "href", "href"): "safeHref(subject.url)",
    ("ai-learn.js", "href", "file"): "safeHref(config.files[id])",
    ("ai-learn.js", "src", "mediaHref"): "safeHref(subject.url)",
    ("ai-learn.js", "src", '"https://www.youtube-nocookie.com/embed/" + videoId'): "fixed origin; id matches ^[a-zA-Z0-9_-]{11}$",
    ("ai-learn.js", "src", "file"): "safeHref(config.files[id])",
    ("ai-learn.js", "href", 'fragment(instance + "-" + id + "-" + section.id)'): "an encoded #fragment",
    ("explore.js", "href", "href"): "safeHref(address), or safeHref(row.href, root) with #ask= and the encoded question",
    ("explore.js", "src", "address"): "safeHref of the records of this site; the address is written by the build",
    ("explorer.js", "src", "address"): "the catalog of this site; its address is written by the build",
    ("explorer.js", "href", "link"): "safeHref(value, root)",
    ("explorer.js", "src", "link"): "safeHref(value, root)",
    ("explorer.js", "href", "safeHref(url.href)"): "the list of another kind; its address is written by the build, and the question is a parameter",
    ("explorer.js", "src", "safeHref(value"): "safeHref(value, root)",
    ("generation-ui.js", "src", "address"): "blob: URL from URL.createObjectURL (the picture on a card)",
    ("generation-ui.js", "href", "href"): "safeWorkflowUrl(): https://github.com/<owner>/<repo>/actions/runs/<id> only",
    ("look-further.js", "href", "href"): "safeHref(row.href, root) from the records, or an address of the site's own setting: check_searches() takes https only, and the title is encoded",
    ("section-generation.js", "href", "`${form"): "data-problem-form: the form of this site, written by the build; the words are encoded behind #",
    ("media-player.js", "src", "copy"): "data-copies: written by the build, or safeHref in explorer.js",
    ("media-generation.js", "src", "link"): "blob: URL from URL.createObjectURL",
    ("media-generation.js", "href", "url"): "blob: URL from URL.createObjectURL (download)",
    ("media-generation.js", "href", "address"): "safeLink(): https, or http on this computer",
    ("media-generation.js", "href", "earlier.href"): "a page of this site, written by the build",
    ("publication-box.js", "href", "address"): "blob: URL from URL.createObjectURL (a draft saved as a file)",
    ("topic.js", "href", "href"): "safeHref(target) in safeLink",
    ("topic.js", "href", "url"): "blob: URL from URL.createObjectURL (download)",
    ("topic.js", "src", "source.currentSrc||source.src"): "an image already on the page (resolved by the browser)",
    ("topic.js", "src", "images[at].currentSrc||images[at].src"): "an image already on the page (resolved by the browser)",
}

_SINK = re.compile(
    r"""[A-Za-z_$][\w$]*\.(?P<attr>href|src)\s*=(?!=)\s*(?P<rhs>[^;,}]+)"""
    r"""|setAttribute\(\s*['"](?P<attr2>href|src)['"]\s*,\s*(?P<rhs2>[^)]+)\)"""
    r"""|\b(?P<html>innerHTML|outerHTML|insertAdjacentHTML|document\.write)\b"""
)


def _sinks() -> set:
    found = set()
    for path in sorted(STATIC.glob("*.js")):
        if path.name.endswith(".min.js"):
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(("*", "//", "/*")):
                continue
            for m in _SINK.finditer(line):
                if m.group("html"):
                    found.add((path.name, m.group("html"), ""))
                else:
                    found.add((path.name, m.group("attr") or m.group("attr2"), (m.group("rhs") or m.group("rhs2")).strip()))
    return found


def test_every_url_sink_is_reviewed():
    found = _sinks()
    unreviewed = sorted(found - set(SINKS))
    assert not unreviewed, (
        "an href/src assignment or an HTML-parsing call that is not in SINKS: pass the URL"
        f" through safeHref (http(s) only) and list it with the reason: {unreviewed}"
    )
    assert not sorted(set(SINKS) - found), f"listed but gone: {sorted(set(SINKS) - found)}"


@pytest.mark.parametrize("name", ["catalog", "proxy"])
def test_no_data_url_reaches_a_sink_unchecked(name):
    # The values CodeQL traced: none may be the right-hand side of a sink.
    raw = {"catalog": ("subject.url", "subject.media.src", "video.href"),
           "proxy": ("video.url", "result(row).link")}[name]
    rhs = {r for _f, _a, r in _sinks()}
    assert not rhs & set(raw)


HARNESS = r"""
const fs = require('node:fs');
const path = require('node:path');
const [files, raw] = [JSON.parse(process.argv[1]), JSON.parse(process.argv[2])];
const out = {};
// The definition of `name` in `src`, from its keyword to its closing brace
// (braces counted; the scripts' strings in these helpers hold none).
function extract(src, name) {
  const start = src.search(new RegExp('(?:function\\s+' + name + '\\b|const\\s+' + name + '\\s*=)'));
  if (start < 0) throw new Error('no ' + name);
  let i = src.indexOf('{', start), depth = 0;
  for (; i < src.length; i++) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}' && --depth === 0) break;
  }
  return src.slice(start, i + 1) + ';';
}
for (const file of files) {
  const src = fs.readFileSync(file, 'utf8');
  // Each script defines the same rule; take its own text and run it.
  const document = {baseURI: 'https://learn.test/topics/page.html'}, location = new URL(document.baseURI);
  const fn = new Function('document', 'location', extract(src, 'safeHref') + '\nreturn safeHref;')(document, location);
  out[path.basename(file)] = raw.map(v => fn(v));  // any OS's separators
}
process.stdout.write(JSON.stringify(out));
"""

CASES = [
    ("https://example.org/a b", "https://example.org/a%20b"),
    ("http://example.org/x", "http://example.org/x"),
    ("other.html", "https://learn.test/topics/other.html"),
    ("javascript:alert(1)", ""),
    ("JaVaScRiPt:alert(1)", ""),
    (" javascript:alert(1)", ""),
    ("data:text/html,<script>alert(1)</script>", ""),
    ("vbscript:msgbox(1)", ""),
    ("blob:https://learn.test/x", ""),
    ("http://[::1", ""),  # malformed
    ("", ""),
    (None, ""),
    (42, ""),
]


@pytest.mark.skipif(NODE is None, reason="needs Node.js")
def test_safe_href_refuses_every_non_http_scheme():
    names = [path.name for path in sorted(STATIC.glob("*.js")) if re.search(r"\bsafeHref\s*=|function\s+safeHref\b", path.read_text(encoding="utf-8"))]
    assert {"ai-learn.js", "explore.js", "explorer.js", "topic.js"} <= set(names)
    out = subprocess.run(
        [NODE, "-e", HARNESS, json.dumps([str(STATIC / name) for name in names]), json.dumps([c for c, _ in CASES])],
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=True,
    )
    assert json.loads(out.stdout) == dict.fromkeys(names, [e for _, e in CASES])
