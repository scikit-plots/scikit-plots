"""
The studio scripts put only http(s) URLs into a link or a media source.

A URL in the published catalog (``subject.url``, ``subject.media.src``,
``video.href``) or in the proxy's answer (``job.result.url``,
``job.result.thumbnail_url``) came from data, not from this code. Assigned
unchecked to an ``href`` or a ``src``, a ``javascript:`` URL runs when clicked
(CodeQL ``js/xss-through-dom``, alerts 228, 229, 230). Each script checks such a
URL with ``safeHref`` (``topic.js``'s fetched pages with ``rebase``), which
keeps ``http:`` and ``https:`` and refuses the rest.

Two checks:

- the rule: every shipped copy of ``safeHref``, and ``rebase``, run in Node with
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
    ("ai-learn.js", "href", "url"): "blob: URL from URL.createObjectURL (draft download)",
    ("ai-learn.js", "href", "routeHref"): "safeHref(route)",
    ("ai-learn.js", "href", "url.href"): "this page's own URL with one query parameter set",
    ("ai-learn.js", "href", "href"): "safeHref(subject.url) / safeHref(subject.media.src)",
    ("ai-learn.js", "src", "mediaHref"): "safeHref(subject.url)",
    ("ai-learn.js", "src", '"https://www.youtube-nocookie.com/embed/" + videoId'): "fixed origin; id matches ^[a-zA-Z0-9_-]{11}$",
    ("ai-learn.js", "src", "audioSrc"): "safeHref(subject.media.src)",
    ("ai-learn.js", "href", 'fragment(instance + "-" + id + "-" + section.id)'): "an encoded #fragment",
    ("audio-generation.js", "src", "objectUrl"): "blob: URL from URL.createObjectURL",
    ("document-generation.js", "href", "u"): "blob: URL from URL.createObjectURL",
    ("generation-ui.js", "href", "href"): "safeWorkflowUrl(): https://github.com/<owner>/<repo>/actions/runs/<id> only",
    ("overview-generation.js", "href", "url"): "blob: URL from URL.createObjectURL",
    ("record-generation.js", "href", "url"): "blob: URL from URL.createObjectURL",
    ("topic.js", "href", "href"): "safeHref(target) in safeLink",
    ("topic.js", "href", "url"): "blob: URL from URL.createObjectURL (download)",
    ("topic.js", "href", "nextHref"): "rebase(): http(s) resolved against the fetched page, else removed",
    ("topic.js", "src", "source.currentSrc||source.src"): "an image already on the page (resolved by the browser)",
    ("topic.js", "src", "images[at].currentSrc||images[at].src"): "an image already on the page (resolved by the browser)",
    ("video-generation.js", "href", "href"): "safeHref(video.href)",
    ("video-generation.js", "src", "thumbnail"): "safeHref(job.result.thumbnail_url)",
    ("video-generation.js", "href", "videoHref"): "safeHref(job.result.url)",
    ("whiteboard-generation.js", "src", "objectUrl"): "blob: URL from URL.createObjectURL",
    ("whiteboard-generation.js", "href", "objectUrl"): "blob: URL from URL.createObjectURL",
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
           "proxy": ("job.result.url", "job.result.thumbnail_url")}[name]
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
  const document = {baseURI: 'https://learn.test/topics/page.html'};
  const fn = new Function('document', extract(src, 'safeHref') + '\nreturn safeHref;')(document);
  out[path.basename(file)] = raw.map(v => fn(v));  // any OS's separators
}
const rebase = new Function(extract(fs.readFileSync(process.argv[3], 'utf8'), 'rebase') + '\nreturn rebase;')();
out.rebase = raw.filter(v => typeof v === 'string').map(v => {
  const attrs = {href: v};
  const el = {getAttribute: a => attrs[a], setAttribute: (a, x) => { attrs[a] = x; }, removeAttribute: a => { delete attrs[a]; }};
  rebase(el, 'href', 'https://learn.test/topics/page2.html');
  return attrs.href === undefined ? null : attrs.href;
});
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
def test_safe_href_and_rebase_refuse_every_non_http_scheme():
    files = [str(STATIC / f) for f in ("ai-learn.js", "topic.js", "video-generation.js")]
    out = subprocess.run(
        [NODE, "-e", HARNESS, json.dumps(files), json.dumps([c for c, _ in CASES]), str(STATIC / "topic.js")],
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=True,
    )
    got = json.loads(out.stdout)
    expected = [e for _, e in CASES]
    for name in ("ai-learn.js", "topic.js", "video-generation.js"):
        assert got[name] == expected, name
    # rebase resolves against the fetched page and removes what is refused.
    strings = [(c, e) for c, e in CASES if isinstance(c, str)]
    # The relative link resolves against page2's folder (the same one here);
    # an empty href means "this document", which is the fetched page itself.
    want = [e or None for _c, e in strings]
    want[[c for c, _e in strings].index("")] = "https://learn.test/topics/page2.html"
    assert got["rebase"] == want
