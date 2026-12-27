// Links to the pages of the site in an answer. Until 2026-12 the page went to
// the model with addresses such as "../guide.html", and an answer that repeated
// them had plain text where its proof should be.
import fs from 'node:fs';
import vm from 'node:vm';
import { shipped } from './_shipped.mjs';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function is(name, got, want) { if (JSON.stringify(got) === JSON.stringify(want)) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name + '\n  got  ' + JSON.stringify(got) + '\n  want ' + JSON.stringify(want)); fail++; } }

const HERE = 'https://docs.example/dev/api/guide.html';
function space(given = {}) {
  const c = shipped(js, ['_escapeHtml', '_mdPlain', '_unescapeHtml', '_isOwnPage', '_wholeAddress', '_askedAbout', '_privacyPreparePageContext'], {
    URL, window: {}, location: { href: HERE + '#top', origin: 'https://docs.example' }, _pageUrl: () => HERE,
    document: { getElementById: (id) => id === 'options' || id === 'größe' },
    _log() {}, _stripInvisibleChars: (text) => ({ text, removed: 0, hidden: 0 }), _redactSecrets: (text) => ({ text, findings: [] }), ...given,
  });
  // Its expressions hold single brackets, which extract() would count.
  const from = js.indexOf('    function _mdToHtml(');
  vm.runInContext(/^ {4}var _MD_FENCE_RE = .*$/m.exec(js)[0] + js.slice(from, js.indexOf('\n    }\n', from) + 7), c);
  return c;
}
const c = space();
const link = (url, ...rest) => (c._mdToHtml('[x](' + url + ')', ...rest).match(/<a href="([^"]*)"/) || [])[1];

// ── Which addresses are links ───────────────────────────────────────────────

for (const [url, want] of [
  ['/dev/plot.html#roc', 'https://docs.example/dev/plot.html#roc'],
  ['../plot.html', 'https://docs.example/dev/plot.html'],
  ['./media.html', 'https://docs.example/dev/api/media.html'],
  ['media.html?a=1&b=2', 'https://docs.example/dev/api/media.html?a=1&amp;b=2'],
  ['/dev/tutorials/', 'https://docs.example/dev/tutorials/'],
  ['#options', HERE + '#options'],
  ['#gr%C3%B6%C3%9Fe', HERE + '#gr%C3%B6%C3%9Fe'],
  ['https://other.example/a_b', 'https://other.example/a_b'],
]) is('a link: ' + url, link(url), want);

for (const url of ['javascript:alert(1)', 'JaVaScRiPt:x.html', 'data:text/html,x.html', 'vbscript:x.html', '//evil.example/a.html', '/\\evil.example/a.html', 'http:evil.html', 'mailto:a@b.example', 'app.py', 'src/app.py', 'sandbox:/mnt/a.html', '#step-2', '#%E0%A4%A', 'file:///etc/a.html']) is('text: ' + url, link(url), undefined);
is('the words stay without the link', c._mdToHtml('See [the **file**](app.py).'), '<p class="ai-md-p" dir="auto">See the <strong>file</strong>.</p>');

// ── From where a short address starts ───────────────────────────────────────

is('from the page the question was about', link('../plot.html', 'https://docs.example/dev/learn/a/b.html'), 'https://docs.example/dev/learn/plot.html');
is('a section of a page that is not on the screen is not guessed', link('#options', 'https://docs.example/dev/other.html'), undefined);
is('in a file without its page', link('/dev/plot.html', '', true), undefined);
is('a page without an address', link('/dev/plot.html', 'about:blank'), undefined);
const asked = (...items) => c._askedAbout({ resources: { items } });
is('the page of the question, before a pinned one', asked({ kind: 'page', contextRole: 'pinned', sourceUrl: 'https://p' }, { kind: 'page', contextRole: 'current', sourceUrl: 'https://c' }), 'https://c');
is('only a pinned page went along', asked({ kind: 'file', sourceUrl: 'https://f' }, { kind: 'page', contextRole: 'pinned', sourceUrl: 'https://p' }), 'https://p');
is('no page went along', [asked({ kind: 'page', sourceUrl: '' }), c._askedAbout(null), c._askedAbout({})], [HERE, HERE, HERE]);

// ── Where it opens ──────────────────────────────────────────────────────────

const opens = (space_, url, ...rest) => / target="_blank" rel="noopener noreferrer"/.test(space_._mdToHtml('[x](' + url + ')', ...rest)) ? 'new tab' : 'this tab';
is('a page of this site', [opens(c, '/dev/plot.html'), opens(c, 'https://docs.example/dev/plot.html')], ['this tab', 'this tab']);
is('another site', opens(c, 'https://other.example/'), 'new tab');
is('a saved file', opens(c, '/dev/plot.html', HERE, true), 'new tab');
is('isolated: the panel is a page of another site', opens(space({ window: { AI_ASSISTANT_ISOLATION_BRIDGE: {} } }), '/dev/plot.html'), 'new tab');

// ── What the model gets ─────────────────────────────────────────────────────

const page = '[a](https://docs.example/dev/plot.html#roc) [b](https://docs.example.evil/x) [c](https://other.example/y)';
is('pages of this site without its name', (await space({ convertToMarkdown: async () => page })._privacyPreparePageContext()).text, '[a](/dev/plot.html#roc) [b](https://docs.example.evil/x) [c](https://other.example/y)');
is('a page without an address goes as it is', (await space({ convertToMarkdown: async () => page, _pageUrl: () => '' })._privacyPreparePageContext()).text, page);

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
