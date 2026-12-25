import fs from 'node:fs';
import vm from 'node:vm';

const src = fs.readFileSync(process.argv[2], 'utf8');
let passed = 0, failed = 0;
function ok(cond, name) {
  if (cond) passed++;
  else { failed++; console.error('FAIL ' + name); }
}
function section(a, b) {
  const i = src.indexOf(a); const j = src.indexOf(b, i + 1);
  return i >= 0 && j > i ? src.slice(i, j) : '';
}

const start = src.indexOf('var _SECRET_PATTERNS = [');
const end = src.indexOf('var _HIDDEN_SELECTORS = [', start);
ok(start >= 0 && end > start, 'privacy helper source section found');
const helper = src.slice(start, end);
const ctx = { Promise, console };
vm.createContext(ctx);
vm.runInContext(helper + `\nthis.__api = {scan:_privacyPreflightScan, redact:_privacyRedactValue};`, ctx);
const { scan, redact } = ctx.__api;

const secret = 'sk-' + 'A'.repeat(32);
const hf = 'hf_' + 'b'.repeat(32);
const jwt = 'eyJabcdefghijk.abcdefghijk.abcdefghijk';
const email = 'alice@example.com';
const phone = '+90 555 123 45 67';
const ip = '10.20.30.40';
const card = '4111 1111 1111 1111';
const hostile = `contact ${email} ${phone} ${ip} card ${card} key ${secret} ${hf} ${jwt} \u202Ehidden\u202C zero\u200Bwidth`;
const findings = scan(hostile);
ok(findings.flagged === true, 'sensitive text is flagged');
ok(findings.secret_findings.length >= 3, 'multiple credential classes are counted');
ok(findings.personal_findings.some(x => x.pattern === 'email_address'), 'email category detected');
ok(findings.personal_findings.some(x => x.pattern === 'international_phone'), 'phone category detected');
ok(findings.personal_findings.some(x => x.pattern === 'ipv4_address'), 'IP category detected');
ok(findings.personal_findings.some(x => x.pattern === 'payment_card_number'), 'Luhn-valid card category detected');
ok(findings.control_findings.some(x => x.codepoint === 'U+202E'), 'RTL override surfaced by codepoint');
ok(findings.control_findings.some(x => x.codepoint === 'U+200B'), 'zero-width character surfaced by codepoint');

const serializedFindings = JSON.stringify(findings);
for (const value of [secret, hf, jwt, email, phone, ip, card]) {
  ok(!serializedFindings.includes(value), 'finding object never retains matched value');
}

const clean = scan('Ordinary documentation question about array shapes and model metrics.');
ok(clean.flagged === false, 'ordinary prose is not flagged');

for (const address of ['http://127.0.0.1:8080/', '0.0.0.0', '255.255.255.0', '192.0.2.7', '198.51.100.7', '203.0.113.7']) {
  ok(scan('Open ' + address + ' in the browser.').flagged === false, address + ' names nobody');
  ok(redact('Open ' + address) === 'Open ' + address, address + ' is not redacted');
}
for (const address of ['10.0.0.7', '192.168.1.20', '192.0.3.7', '203.0.114.7', '12.127.0.1', '100.255.0.1']) {
  ok(scan('from ' + address).personal_findings.length === 1, address + ' is still found');
}

// What the site shows to everybody is not the reader's secret.
const site = `http://10.20.30.40/ Write to ${email}, card ${card}, password=example-only-1 key ${secret}`;
ok(scan(`Is ${email} at ${ip} right?`, site).flagged === false, 'an address that the site publishes is no finding');
ok(scan('Try password=example-only-1', site).flagged === false && scan(card, site).flagged === false, 'nor is an example from the page');
const mixed = scan(`${email} and me@home.example`, site).personal_findings;
ok(mixed.length === 1 && mixed[0].count === 1, 'the address of the reader is found beside it');
ok(scan('110.20.30.40', site).flagged && scan('10.20.30.4', site).flagged, 'a part of a published number is another number');
ok(scan(`My key ${secret}`, site).secret_findings.length === 1, 'a key is found, also when it is published');
ok(scan('a\u200Bb', 'a\u200Bb').flagged, 'and so is a hidden character');

{
  const reader = section('async function _readOwnPage(', '\n    }\n') + '\n    }';
  const own = section('async function _publishedOnPages(sources) {', '\n    }\n') + '\n    }';
  const asked = [];
  const c = vm.createContext({
    URL, AbortController, _CHAT_RESPONSE_MAX_BYTES: 8, _readResponseTextBounded: response => response.text(), setTimeout, clearTimeout, Promise,
    _pageUrl: () => 'https://docs.example/en/guide.html',
    DOMParser: function () { this.parseFromString = html => ({ body: { textContent: 'Write\n  to us', innerHTML: html } }); },
    fetch: async (url, options) => {
      asked.push([url, options.credentials]);
      if (url.endsWith('gone.html')) return { ok: false, text: async () => 'Write to someone@site.org' };
      if (url.endsWith('off.html')) throw new TypeError('Failed to fetch');
      return { ok: true, text: async () => '<p>Write\n  to <a href="mailto:link@site.org">us</a></p>' };
    },
  });
  const published = vm.runInContext(reader + ';(' + own + ')', c);
  const page = await published([{ sourceUrl: 'https://docs.example/en/a.html' }]);
  ok(page.includes('Write to us') && page.includes('link@site.org'), 'the text and the links of the page as the site sends it');
  ok(page.startsWith('https://docs.example/en/a.html\n'), 'and its address');
  ok(await published([{ sourceUrl: 'https://docs.example/gone.html' }, { sourceUrl: 'https://docs.example/off.html' }]) ===
    'https://docs.example/gone.html\nhttps://docs.example/off.html', 'without an answer only the addresses are known');
  asked.length = 0;
  ok(await published([{ sourceUrl: 'https://other.example/a.html' }]) === '' && !asked.length, 'another site is never asked');
}

const original = {records: [{text: hostile}], nested: {note: email}};
const redacted = redact(original);
ok(original.records[0].text === hostile, 'redaction does not mutate original object');
ok(!redacted.records[0].text.includes(secret), 'redaction removes OpenAI-shaped secret');
ok(!redacted.records[0].text.includes(hf), 'redaction removes HF-shaped secret');
ok(!redacted.records[0].text.includes(email), 'redaction removes email');
ok(!redacted.records[0].text.includes(phone), 'redaction removes phone-like number');
ok(!redacted.records[0].text.includes(ip), 'redaction removes IP');
ok(!redacted.records[0].text.includes(card), 'redaction removes payment-card-like number');
ok(!/[\u200B-\u200F\u202A-\u202E\u2060-\u2064\u2066-\u2069\uFEFF]/.test(redacted.records[0].text), 'explicit redaction removes invisible/bidi controls');
ok(redacted.records[0].text.includes('[redacted:email_address]'), 'redaction is type-labelled, not silent deletion');

// Whatever the question has found is gone after "Redact", in every way to write it.
const setting = (name, value) => `${name}="${value}"`;
const ways = {
  'an address in the target of a link': ['[Jane](mailto:jane.roe%40example.net)', '[Jane](mailto:[redacted:email_address])'],
  'an address and its link': ['[jane@example.net](mailto:jane%40example.net)', '[[redacted:email_address]](mailto:[redacted:email_address])'],
  'an address with the escapes of Markdown': ['Write to jane\\_roe@example\\.net.', 'Write to [redacted:email_address].'],
  'an IP address in an expression': ['^10\\.20\\.30\\.40$', '^[redacted:ipv4_address]$'],
  'a card with escapes': ['4111\\-1111\\-1111\\-1111', '[redacted:payment_card_number]'],
  'a password in code': [`login(${setting('password', 'hunter2-hunter2')})`, `login(${setting('password', '[redacted:credential_assignment]')})`],
  'a password with an escape': ['password\\=hunter2-hunter2', 'password\\=[redacted:credential_assignment]'],
  'a key in a setting': [setting('api_key', secret), setting('api_key', '[redacted:openai_key]')],
  'a key behind other letters': [`password=abc/${secret}`, 'password=[redacted:credential_assignment]'],
  'an address with a hidden letter in it': ['jane.r\u200Boe@exa\u2060mple.net', '[redacted:email_address]'],
};
ok(scan(ways['an address with a hidden letter in it'][0]).personal_findings[0].count === 1, 'a hidden letter hides no address from the question');
for (const [name, [text, left]] of Object.entries(ways)) {
  ok(scan(text).flagged && redact(text) === left, name + ': ' + redact(text));
  ok(!scan(redact(text)).flagged, name + ': nothing is found any more');
}
// The same for 2,000 texts put together at random, always the same ones. Without
// card numbers: beside other digits one of them is a longer number.
let seed = 7;
const pick = (list) => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; return list[(seed >>> 0) % list.length]; };
const pieces = Object.entries(ways).filter(([name]) => name !== 'a card with escapes').map(([, [text]]) => text)
  .concat([hf, jwt, phone, ip, 'mailto:', '%40', '@', '.com', 'password=', 'token', '\\', '\\\\', '"', ' ', '\n', '-', '_', '.', 'Z', '7', '\u202E']);
const random = Array.from({ length: 2000 }, () => Array.from({ length: 6 }, () => pick(pieces)).join(''));
ok(random.filter((text) => scan(text).flagged).length > 1000, 'most of them hold something');
ok(random.find((text) => scan(redact(text)).flagged) === undefined, 'nothing is found after Redact: ' + random.find((text) => scan(redact(text)).flagged));
ok(random.find((text) => !scan(text).flagged && redact(text) !== text) === undefined, 'a text without a finding is not changed');
ok(scan('[us](mailto:Alice%40example.com)', site).flagged === false, 'a published address is the same one in a link');
ok(redact(`${email} and me@home.example`, site) === `${email} and [redacted:email_address]`, 'what the site publishes stays, also after Redact');
ok(redact(`password=example-only-1 ${secret}`, site) === 'password=example-only-1 [redacted:openai_key]', 'a published key does not');
ok(!scan('Order 4111 1111 1111 1112').flagged && redact('Order 4111 1111 1111 1112') === 'Order 4111 1111 1111 1112', 'a long number is no card');
ok(redact(null) === null && redact(7) === 7 && redact('') === '', 'what is no text stays as it is');

const review = section('function _privacyPreflightReview(value, options)', 'var _HIDDEN_SELECTORS = [');
ok(review.includes("'Redact & continue'"), 'dialog offers explicit redaction action');
ok(review.includes("'Continue unchanged'"), 'dialog offers explicit unchanged action');
ok(review.includes("'Go back'"), 'dialog offers explicit cancel/edit action');
ok(review.includes('Detection is advisory and incomplete'), 'dialog does not claim complete detection');
ok(review.includes('No matching value is logged or sent by this warning'), 'dialog states warning itself does not exfiltrate matches');
ok(review.includes("e.key === 'Escape'"), 'Escape cancels preflight');
ok(review.includes("return Promise.resolve({ action: 'cancel'"), 'flagged data fails closed when dialog cannot be built');

const submit = section('async function handleAIPanelSubmit(request)', '// ── API + stub');
ok(submit.includes('await _privacyPreflightReview(outboundCandidate'), 'inference uses privacy preflight');
ok(submit.indexOf('await _privacyPreflightReview(outboundCandidate') < submit.indexOf('_appendPanelMessage(questionText'), 'inference preflight runs before transcript mutation');
ok(submit.includes("page_context: reviewed ? '' : preparedPageContext.text"), 'the pages are part of what the reader is asked about, once');
ok(/reviewed === 'redact' \|\| _privacyPreflightScan\(outboundCandidate\)\.flagged\s*\? await _publishedOnPages\(/.test(submit), 'the site is asked only when something was found');
ok(submit.includes('_privacyRedactValue(preparedPageContext.text, published)'), 'the next question about redacted pages has the same text as the first');
ok(review.includes('_privacyRedactValue(value, options.published)'), 'Redact knows what the question knew');
ok(submit.includes('published: published'), 'and the reader is asked about the rest');
ok(submit.includes("cancelLabel: 'Edit message'"), 'cancel preserves edit workflow');

const sharePanel = section('function _buildConversationShareSheet(initialFmt)', '/**\n     * Build the "Project Links"');
ok(sharePanel.includes('await _privacyPreflightReview(snapshot'), 'all Share destinations use shared privacy preflight');
ok(sharePanel.includes("destination: destinationLabel"), 'Share preflight is destination-aware');
ok(sharePanel.includes("var artifact = _addArtifact({ kind: 'local', url: url, snapshot: snapshot"), 'local preview retains exact reviewed snapshot');
ok(sharePanel.includes("var artifact = _addArtifact({ kind: 'self_contained', url: url, content: portable.content, bytes: portable.bytes"), 'a self-contained link keeps the reviewed document it holds');
ok(sharePanel.includes("snapshot: snapshot, bytes: bytes, format: meta.fmt"), 'Global managed artifact retains reviewed snapshot');
const contributionPanel = section('function _buildDatasetContributionSheet()', 'function _buildKeyboardShortcutsSheet()');
ok(contributionPanel.includes("var review = await _privacyPreflightReview(payload"), 'dataset contribution uses privacy preflight');
ok(sharePanel.includes('var content = meta.buildStr(snapshot)'), 'serializer consumes reviewed snapshot');
ok(sharePanel.includes("new Blob([artifact.content], { type: 'text/html;charset=utf-8' })"), 'Open shows the reviewed document and never builds it again from the conversation');

const twice = scan({ session: {}, records: [{ text: 'a\u200Bb' }], turns: [{ user: { text: 'a\u200Bb' } }] });
ok(twice.control_findings[0].count === 1, 'a conversation that holds a text twice is counted once');

ok(!review.includes('PII free'), 'user-facing review never claims PII-free status');

console.log(`${passed} passed, ${failed} failed`);
if (failed) process.exit(1);
