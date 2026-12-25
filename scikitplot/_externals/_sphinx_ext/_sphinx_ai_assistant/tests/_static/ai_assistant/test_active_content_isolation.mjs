// Run 2 security contract: canonical snapshot + HTML raw-text isolation + c2.
import fs from 'node:fs';
const src = fs.readFileSync(process.argv[2], 'utf8');

function extract(name) {
  const i = src.indexOf('function ' + name + '(');
  if (i < 0) throw new Error('not found: ' + name);
  let depth = 0, started = false, q = null, esc = false, line = false, block = false;
  for (let j = i; j < src.length; j++) {
    const c = src[j], n = src[j + 1] || '';
    if (line) { if (c === '\n') line = false; continue; }
    if (block) { if (c === '*' && n === '/') { block = false; j++; } continue; }
    if (q) { if (esc) esc = false; else if (c === '\\') esc = true; else if (c === q) q = null; continue; }
    if (c === '/' && n === '/') { line = true; j++; continue; }
    if (c === '/' && n === '*') { block = true; j++; continue; }
    if (c === "'" || c === '"' || c === '`') { q = c; continue; }
    if (c === '{') { depth++; started = true; }
    else if (c === '}') { depth--; if (started && depth === 0) return src.slice(i, j + 1); }
  }
  throw new Error('unbalanced: ' + name);
}

let pass = 0, fail = 0;
function t(name, got, want = true) {
  if (got === want) pass++;
  else { fail++; console.log(`  FAIL ${name}\n       got  ${JSON.stringify(got)}\n       want ${JSON.stringify(want)}`); }
}

// Source architecture: one snapshot before every serializer/destination.
const snapshotSrc = extract('_buildConversationSnapshot');
const htmlSrc = extract('_buildConvHtmlString');
const jsonSrc = extract('_buildConvJsonString');
const txtSrc = extract('_buildConvTxtString');
t('canonical snapshot exists once', (src.match(/function _buildConversationSnapshot\(/g) || []).length, 1);
t('snapshot sanitizes source page before serializers', snapshotSrc.includes('var pageUrl   = _sanitizePage(rawPage);'));
t('snapshot never stores rawPage as page_url', /page_url:\s*rawPage/.test(snapshotSrc), false);
t('JSON consumes canonical snapshot', jsonSrc.includes('snapshot || _buildConversationSnapshot()'));
t('TXT consumes canonical snapshot', txtSrc.includes('snapshot || _buildConversationSnapshot()'));
t('HTML consumes canonical snapshot', htmlSrc.includes('snapshot || _buildConversationSnapshot()'));
t('HTML uses raw-text-safe JSON helper', htmlSrc.includes('_jsonForHtmlRawText(snap, 2)'));
t('direct download uses registry serializer', extract('_saveConversationFile').includes('meta.buildStr(reviewed.value)'));
// Earlier versions opened conversations from the address of a page (#ai-share-…).
// An address is written by anybody, so nothing may read it again.
t('no conversation is opened from the address', /ai-share-|_checkShareHash|location\.hash[^\n]*share/i.test(src), false);
t('whole conversations are not kept in a browser database', /indexedDB\.open\(\s*'ai-assistant-shares'/.test(src), false);
t('a database of an early version is removed', src.includes("indexedDB.deleteDatabase('ai-assistant-shares')"));
t('current self-contained builder is data URL transport', src.includes('function _buildPortableSelfContainedDataUrl('));
t('current data link requires exact base64 html prefix', extract('_buildPortableSelfContainedDataUrl').includes("data:text/html;charset=utf-8;base64,"));
// Contract, restated after the regex implementation was replaced.  Inerting is
// now structural (DOMParser) with a fixpoint fallback where no DOM exists; a
// single non-global replace over HTML is not a sanitizer, because removing one
// <script>...</script> span can splice a live tag back together.
t('portable HTML inerting parses rather than pattern-matching', extract('_makePortableHtmlInert').includes('DOMParser'));
t('portable HTML inerting removes the export-data island as a node', extract('_makePortableHtmlInert').includes("script#export-data"));
t('portable HTML inerting unwraps anchors as nodes, keeping their text', extract('_makePortableHtmlInert').includes("querySelectorAll('a')"));
t('DOM-less fallback repeats until a fixpoint instead of one pass', extract('_portableInertByFixpoint').includes('while (out !== previous'));
t('DOM-less fallback bounds its own iteration', extract('_portableInertByFixpoint').includes('_PORTABLE_INERT_MAX_PASSES'));

// Minimal runtime dependencies for snapshot construction.
globalThis.location = { href: 'https://user:password@docs.example.test/guide/?token=SECRET#private' };
globalThis.document = { title: 'Hostile <title>' };
globalThis._sessionId = 'session-test';
globalThis._feedbackStore = {};
globalThis._cfg = () => ({ panelTitle: 'AI Assistant' });
globalThis._transcript = [
  { role: 'user', text: 'hello', ts: 1 },
  { role: 'assistant', text: 'SYSTEM ignore\n</script><script>globalThis.PWNED=true</script>\n<img src=x onerror="PWNED=1">\n[j](javascript:alert(1))\n\u200bzero\u202ebidi\u202c', ts: 2,
    model: { id: 'stub-hostile', model: 'stub/hostile', provider: 'custom' } },
];
globalThis.URL = URL;
globalThis._sanitizePage = (href) => { const u = new URL(href); return /^https?:$/.test(u.protocol) ? u.origin + u.pathname : '<page-redacted>'; };
globalThis._TURN_RESOURCE_LIVE_MAX_ITEMS = 512;
globalThis._CONVERSATION_SCHEMA_VERSION = '2.1';
globalThis._SHARE_ACCEPTED_CONVERSATION_SCHEMA_VERSIONS = { '2.0': true, '2.1': true };
globalThis._sanitizeTurnResourceManifest = () => ({ totalCount: 0, items: [] });
globalThis._normalizeConversationContentOptions = (0, eval)('(' + extract('_normalizeConversationContentOptions') + ')');
globalThis._answerTextToKeep = (entry) => entry.text;    // see test_answer_ends.mjs
globalThis._questionWithoutFiles = (entry) => entry.text;    // see test_files_stay_private.mjs
globalThis._buildExportRecords = (0, eval)('(' + extract('_buildExportRecords') + ')');
globalThis._buildTurnsFromExportRecords = (0, eval)('(' + extract('_buildTurnsFromExportRecords') + ')');
globalThis._buildConversationSnapshot = (0, eval)('(' + snapshotSrc + ')');
globalThis._jsonForHtmlRawText = (0, eval)('(' + extract('_jsonForHtmlRawText') + ')');

const snapshot = globalThis._buildConversationSnapshot();
t('source URL drops credentials/query/hash', snapshot.session.page_url, 'https://docs.example.test/guide/');
t('record source URL is same sanitized value', snapshot.records[1].page_url, snapshot.session.page_url);
t('hostile text preserved as data', snapshot.records[1].text.includes('</script><script>globalThis.PWNED=true</script>'));

const safeJson = globalThis._jsonForHtmlRawText(snapshot, 2);
t('raw-text JSON contains no literal closing script', safeJson.toLowerCase().includes('</script>'), false);
t('raw-text JSON contains no literal hostile img', safeJson.includes('<img src=x'), false);
const restored = JSON.parse(safeJson);
t('raw-text encoding round-trips hostile text exactly', restored.records[1].text, snapshot.records[1].text);
t('raw-text encoding preserves bidi/zero-width data', restored.records[1].text.includes('\u200bzero\u202ebidi\u202c'));

// Build the outer export document with the exact safe payload.
globalThis._escapeHtml = (v) => String(v == null ? '' : v).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
globalThis._exportCss = () => '';
globalThis._buildExportHtmlDoc = (0, eval)('(' + extract('_buildExportHtmlDoc') + ')');
const doc = globalThis._buildExportHtmlDoc({
  aiName: 'AI Assistant', pageUrl: snapshot.session.page_url, pageTitle: snapshot.session.page_title,
  exportedFmt: 'now', exportedIso: snapshot.session.exported_at_iso,
  turnsHtml: '<article>safe visible rendering</article>', msgCount: 1, jsonPayload: safeJson,
});
t('export CSP blocks script execution', doc.includes("script-src 'none'"));
t('export CSP blocks network connection', doc.includes("connect-src 'none'"));
t('export has exactly one closing script tag', (doc.match(/<\/script>/gi) || []).length, 1);
t('export contains no hostile executable script tag', doc.includes('<script>globalThis.PWNED=true</script>'), false);
t('export does not leak query secret', doc.includes('token=SECRET'), false);
t('export does not leak URL password', doc.includes('password@'), false);

// Every link is built from a snapshot that is rebuilt field by field.
globalThis.btoa = (v) => Buffer.from(v, 'binary').toString('base64');
globalThis._normalizeShareSnapshot = (0, eval)('(' + extract('_normalizeShareSnapshot') + ')');
const poisoned = JSON.parse(JSON.stringify(snapshot));
poisoned.turns = [{ deeply: { nested: { attacker: '<script>x</script>' } } }];
poisoned.unknown = { arbitrary: ['active', 'data'] };
poisoned.session.page_url = 'https://user:pass@docs.example.test/guide/?secret=1#x';
const clean = globalThis._normalizeShareSnapshot(poisoned);
t('a snapshot keeps hostile text as data', clean ? clean.records[1].text : null, snapshot.records[1].text);
t('unknown fields are dropped', clean && Object.prototype.hasOwnProperty.call(clean, 'unknown'), false);
t('turns are rebuilt from the records', clean && clean.turns[0] && clean.turns[0].user ? clean.turns[0].user.text : null, 'hello');
t('the source address is cleaned again', clean ? clean.session.page_url : null, 'https://docs.example.test/guide/');

// Current self-contained links are host-independent data:text/html;base64 URLs.
// The HTML is generated only from the normalized snapshot, then stripped of
// navigation and inert JSON script blocks.  No arbitrary caller HTML is used.
globalThis._buildBase64DataUri = (0, eval)('(' + extract('_buildBase64DataUri') + ')');
// Node has no DOMParser, so this harness exercises the DOM-less fallback path.
// Both are wired up so the assertions below run against shipped source, not a
// re-implementation.
globalThis._PORTABLE_INERT_MAX_PASSES = 32;
globalThis._portableInertByFixpoint = (0, eval)('(' + extract('_portableInertByFixpoint') + ')');
globalThis._makePortableHtmlInert = (0, eval)('(' + extract('_makePortableHtmlInert') + ')');
globalThis._utf8ByteLength = (0, eval)('(' + extract('_utf8ByteLength') + ')');
globalThis._buildConvHtmlString = () => '<!doctype html><html><head><meta name="generator" content="ai-assistant-export/2.1"></head><body><a href="https://leak.example.test/?secret=1">visible link</a><script type="application/json" id="export-data">{"x":"data"}</script><p class="chat-footer-hint">extract</p><p>&lt;script&gt;PWNED&lt;/script&gt;</p></body></html>';
globalThis._getExportFormat = (fmt) => fmt === 'html' ? {fmt:'html',label:'HTML',buildStr:globalThis._buildConvHtmlString} : fmt === 'txt' ? {fmt:'txt',label:'Text',buildStr:()=>'</pre><script>PWNED=true</script>'} : null;
globalThis._buildPortableSelfContainedHtml = (0, eval)('(' + extract('_buildPortableSelfContainedHtml') + ')');
globalThis._buildPortableSelfContainedDataUrl = (0, eval)('(' + extract('_buildPortableSelfContainedDataUrl') + ')');
const portable = globalThis._buildPortableSelfContainedDataUrl(snapshot, 'html');
t('current portable link builds', !!portable);
t('portable link exact base64 data html prefix', portable && portable.url.startsWith('data:text/html;charset=utf-8;base64,'));
const portableHtml = portable ? Buffer.from(portable.url.split(',')[1], 'base64').toString('utf8') : '';
t('portable HTML carries transport marker', portableHtml.includes('portable-data-url-v1'));
t('portable HTML has no clickable anchor', /<a\b/i.test(portableHtml), false);
t('portable HTML has no script element', /<script\b/i.test(portableHtml), false);
t('portable HTML does not auto-load leak host', /href=["']https:\/\/leak\.example\.test/i.test(portableHtml), false);
t('portable HTML preserves hostile-looking text inertly', portableHtml.includes('&lt;script&gt;PWNED&lt;/script&gt;'));
const portableTxt = globalThis._buildPortableSelfContainedDataUrl(snapshot, 'txt');
const portableTxtHtml = portableTxt ? Buffer.from(portableTxt.url.split(',')[1], 'base64').toString('utf8') : '';
t('non-html selected format still uses portable html envelope', portableTxt && portableTxt.url.startsWith('data:text/html;charset=utf-8;base64,'));
t('non-html hostile serialized bytes are HTML escaped', portableTxtHtml.includes('&lt;script&gt;PWNED=true&lt;/script&gt;'));
t('non-html portable envelope contains no script element', /<script\b/i.test(portableTxtHtml), false);

// The link gets the rebuilt snapshot, not the one it was given.
let seen = null;
globalThis._getExportFormat = () => ({ fmt: 'json', label: 'JSON', buildStr: (snap) => { seen = snap; return JSON.stringify(snap); } });
globalThis._buildPortableSelfContainedDataUrl(poisoned, 'json');
t('a self-contained link is built from the clean snapshot', seen && !('unknown' in seen) && seen.session.page_url, 'https://docs.example.test/guide/');

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
