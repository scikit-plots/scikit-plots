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

// What people really write. Each secret must be found, no part of it may stay, and
// nothing may be found again. The examples are put together, so that no scanner
// takes this file for a leak.
const pass = 'Sommer2026' + '!geheim', key = 'q7Zp4mX9rT2' + 'wB6nL8vK1', marks = 'Ab(c)d[9]' + ',x{y}z|w';
const login = Buffer.from('jane:' + pass).toString('base64');
const written = {
  'Python': [`conn = login("jane", password="${pass}", port=22)`, pass],
  'Python, an f-string': [`password = f"${pass}"`, pass],
  'Python, a dictionary': [`{'password': '${pass}'}`, pass],
  'Python, compared': [`if password == "${pass}":`, pass],
  'Go': [`password := "${pass}"`, pass],
  'PHP': [`'password' => '${pass}',`, pass],
  'XML': [`<password>${pass}</password>`, pass],
  'JSON': [`{"user": "jane", "password": "${pass}", "port": 1}`, pass],
  'JSON, a key': [`"api_key": "${key}"`, key],
  'JSON, an access token': [`"accessToken": "${key}"`, key],
  'JSON, a client secret': [`"client_secret": "${key}",`, key],
  'YAML': [`password: ${pass}`, pass],
  'YAML, on the next line': [`password:\n  ${pass}`, pass],
  'YAML, a longer name': [`POSTGRES_PASSWORD: ${pass}`, pass],
  'an .env file': [`HOST=db\nDB_PASSWORD=${pass}\nPORT=1`, pass],
  'a shell': [`export OPENAI_API_KEY=${key}`, key],
  'a numbered name': [`DB_PASSWORD2=${pass}`, pass],
  'a key of a service': [`STRIPE_KEY=${key}`, key],
  'Rails': [`SECRET_KEY_BASE=${key}`, key],
  'a token': [`GITLAB_TOKEN=${key}`, key],
  'a token in quotes': [`token = "${key}"`, key],
  'Django': [`SECRET_KEY = "dj-insecure-${key}!"`, key],
  'AWS': [`aws_secret_access_key = ${key}/${key}+Q`, key],
  'a connection string': [`Server=db;Uid=jane;Password=${pass};`, pass],
  'the address of a database': [`postgres://jane:${pass}@localhost:5432/db`, pass],
  'an address without a name': [`redis://:${pass}@cache/0`, pass],
  'Markdown': [`**Password:** ${pass}`, pass],
  'Markdown, the name alone': [`**Password**: ${pass}`, pass],
  'Markdown, as code': ['`password`: `' + pass + '`', pass],
  'a sentence': [`My password: ${pass}, please help.`, pass],
  'a wide colon': [`\u5bc6\u7801\uff1a${pass}`, pass],
  'only letters': ['POSTGRES_PASSWORD=super' + 'secretword', 'secretword'],
  'words in quotes': [setting('password', 'correct horse battery'), 'horse'],
  'brackets in quotes': [setting('password', marks), marks],
  'brackets without quotes': [`password=${marks}`, marks],
  'a key with a blank in its name': [`My API key: ${key}`, key],
  'a key in Markdown': ['**API Key:** `' + key + '`', key],
  'a secret key': [`Secret key = ${key}`, key],
  'a short name': [`DB_PASS=${pass}`, pass],
  'a short name with a word': ['SMTP_PASS=super' + 'secretword', 'secretword'],
  'a shorter name': [`pwd: ${pass}`, pass],
  'a short name in a connection string': [`Server=db;Uid=jane;Pwd=${pass};`, pass],
  'a sentence without a colon': [`The password is ${pass}.`, pass],
  'a key in a sentence': [`My API key is ${key}, please help.`, key],
  'a German sentence': [`Mein Passwort ist ${pass}`, pass],
  'a sentence without any sign': [`My password ${pass} does not work.`, pass],
  'a Turkish sentence': [`\u015eifrem ${pass} olmad\u0131`, pass],
  'a key without any sign': [`The API key ${key} does not work.`, key],
  'an option of a command': [`docker login --password ${pass} x.org`, pass],
  'curl': [`curl -u jane:${pass} https://x.org`, pass],
  'curl, in quotes': [`curl --user "jane:${pass}" https://x.org`, pass],
  'an option alone': [`--token ${key}`, key],
  'an option with single quotes': [`tool --password '${pass}'`, pass],
  'an option for a login': [`-u jane:${pass}`, pass],
  'the header of a login': [`Authorization: Basic ${login}`, login],
  'SQL': [`CREATE USER jane PASSWORD '${pass}'`, pass],
  'MySQL': [`CREATE USER jane IDENTIFIED BY '${pass}'`, pass],
  'R': [`password <- "${pass}"`, pass],
  'a phone number with a slash': ['+49 (0) 30 / 1234567', '1234567'],
  'a bank account': ['IBAN: TR33 0006 1005 1978 6457 8413 26', 'TR33 0006 1005 1978 6457 8413 26'],
  'a bank account without blanks': ['Pay to GB29NWBK60161331926819.', 'GB29NWBK60161331926819'],
  'a short bank account': ['NO93 8601 1117 947', 'NO93 8601 1117 947'],
  'a card in groups of four': ['4111 1111 1111 1111', '1111'],
  'a card of fifteen digits': ['3782 822463 10005', '822463'],
  'a card in a sentence': ['Card: 5555555555554444.', '5555'],
  'an IP address with a port': ['http://10.20.30.40:8080/', '10.20'],
  'an IP address at the end': ['It is 10.20.30.40.', '10.20'],
};
for (const [name, [text, value]] of Object.entries(written)) {
  const left = redact(text), found = scan(text);
  ok(found.flagged, name + ': found');
  ok([...found.secret_findings, ...found.personal_findings].every((row) => row.count === 1), name + ': counted once');
  ok(!left.includes(value) && !left.includes(value.slice(0, 5)) && !left.includes(value.slice(-5)), name + ': no part stays: ' + left);
  ok(!scan(left).flagged, name + ': not found again: ' + left);
}
for (const word of ['\u015eifre', 'Parola', 'Passwort', 'Mot de passe', 'Contrase\u00f1a', 'Senha', 'Wachtwoord', 'Has\u0142o', 'L\u00f6senord', '\u041f\u0430\u0440\u043e\u043b\u044c',
  '\u5bc6\u7801', '\u5bc6\u78bc', '\u30d1\u30b9\u30ef\u30fc\u30c9', '\ube44\ubc00\ubc88\ud638', 'Kennwort', 'Heslo', 'Passord', 'Salasana',
  '\u0643\u0644\u0645\u0629 \u0627\u0644\u0645\u0631\u0648\u0631', '\u015eifrem', 'Parolam\u0131z']) {
  ok(redact(`${word}: ${pass}, 1`) === `${word}: [redacted:credential_assignment], 1`, word + ' is a password');
}
ok(redact(`login(${setting('password', pass)}, port=22)`) === `login(${setting('password', '[redacted:credential_assignment]')}, port=22)`, 'code stays readable');
ok(redact(`postgres://jane:${pass}@localhost/db`) === 'postgres://jane:[redacted:credential_in_address]@localhost/db', 'only the password goes out of an address');
ok(!scan(`Use ${setting('password', 'example-only-1')}`, setting('password', 'example-only-1').replace(/"/g, "'")).flagged, 'the example of a page is known, whatever its quotes are');
ok(!scan('To DE89370400440532013000?', 'Donate: DE89 3704 0044 0532 0130 00').flagged, 'the bank account of a page is known, whatever its blanks are');

// Nobody should be asked about these, and "Redact" must not break them.
const row = (count, make) => Array.from({ length: count }, (_, i) => make(i)).join('\n');
const harmless = {
  'a value from the environment': 'password=os.environ["DB_PASSWORD"]',
  'a value from a function': 'password = getpass.getpass()',
  'a function with two values': 'secret = config.get("a", default)',
  'a value, and what is done with it': 'secret = os.environ["NAME"].encode()',
  'a variable of the same name': 'connect(user=user, password=password)',
  'an attribute': 'client = Client(api_key=settings.API_KEY)',
  'a value of a value': 'password = settings["db"]["password"]',
  'the number of a row': 'primary_key: 1398235163796161000, order_key=20261225093000123',
  'a chain of calls': 'self._secret = str(key_secret).encode("utf-8")',
  'a field of a list': 'token: log[0].body2.cancel === log[1]',
  'a type': 'def login(user, password: Optional[str] = None):',
  'a field': 'password = CharField(max_length=128)',
  'a key that is no secret': 'sort_key = "name_of_the_column", primary_key=True, cache_key=f"{user}-2026-profile"',
  'nothing': 'secret: undefined',
  'C++': 'Secret::Secret(const std::string& value)',
  'Rust': 'Option<Secret>::from_value(x)',
  'a heading': 'Reset the password\n==================\n\nText',
  'a table': '| password | string | required |',
  'a sentence': 'The password: at least twelve letters.',
  'a sentence about a key': 'API key: required for the hosted service. API keys: all you need to know.',
  'how a password is kept': 'The password is sha256-hashed, and the secret is base64-encoded.',
  'what a password is': 'The password is case-sensitive. The token is optional.',
  'a step': 'First pass: understanding the problem',
  'where a password is changed': 'Reset the password https://example.org/login?step=2 or password-reset2 first.',
  'a function for passwords': 'password hashing with PBKDF2-HMAC-SHA256 or bcrypt2b',
  'a program for passwords': 'The password manager2go-free opens. Is the API key documentation-page good?',
  'a compass': 'compass: 12degrees-north, bypass=3rd-lane-closed',
  'the result of a test': 'PASS: test_case_12_of_the_module',
  'the folder of a shell': 'PWD=/home/jane/2026/owl\nOLD_PWD=/home/jane/2025/owl',
  'a user of a container': 'docker run -u 1000:1000 --user jane:developers image',
  'options with a variable': 'tool --password $DB_PASSWORD2 --token "${TOKEN2}" --secret <your secret 1>',
  'a mark of a language model': 'pad_token="<|endoftext|>"',
  'words of a language model': 'token = "Hello, world of words"',
  'a long word': 'token = "internationalization"',
  'a tensor': 'next_token: torch.Tensor',
  'a number of tokens': 'max_tokens=1000000000',
  'a stand-in in capitals': setting('api_key', 'YOUR_API_KEY'),
  'a stand-in in brackets': 'password=<your password>',
  'a stand-in in quotes': 'password="<your password>"',
  'a variable of a shell': 'openai_api_key: $OPENAI_API_KEY',
  'a variable in braces': 'PASSWORD=${DB_PASSWORD}',
  'a secret of a workflow': 'token: ${{ secrets.GITHUB_TOKEN }}',
  'a value to fill in': '"password": "%(password)s"',
  'stars': 'password: ********',
  'crosses': setting('api_key', 'xxxxxxxxxxxx'),
  'a form': '<input type="password" name="password" autocomplete="current-password">',
  'the header of a login in a manual': 'Authorization: Basic authentication, or Authorization: Basic base64encode(user)',
  'an address in a manual': 'postgres://user:password@localhost/db',
  'a table with results': row(1000, (i) => [i, Math.sin(i), Math.cos(i)].join(',')),
  'the counts of a histogram': '[ 3  3  7 25 44 70 55 77 65 83 76 91 93 89 61 42 39 27 17]',
  'times in milliseconds': row(300, (i) => 1781002584724 + i * 977),
  'long identifiers': row(300, (i) => String(1398235163796161n + BigInt(i) * 7919n)),
  'the drawing of an icon': '<path d="M1.5 2.75v9.5c0 .138.112.25.25.25h2a.75.75 0 0 1 0 1.5zM3.72.98.24.13.46.38.67.67"/>',
  'a number that is no bank account': 'DE89 3704 0044 0532 0130 01, AB12 3456 7890 1234',
  'the number of a system': 'Windows 10.0.19041.1',
  'the number of a section': 'See 3.1.2.1.4 of the manual.',
  'a calculation': 'x +12 -3 / 45',
};
for (const [name, text] of Object.entries(harmless)) {
  ok(!scan(text).flagged, name + ' is not private: ' + JSON.stringify(scan(text)).slice(0, 200));
  ok(redact(text) === text, name + ' stays as it is');
}
// A long text without blanks, such as a picture written as text, must not stop the page.
for (const piece of ['a-', '1.', 'x%40', '%3Cpath%20d%3D%22M0', 'token=', 'secret-', 'password=a)))', 'http://a:b', '1234 ', 'api key ', 'pass is a1', ' -u a:', "password '", 'TR00 ']) {
  const begin = Date.now();
  scan(piece.repeat(Math.ceil(100000 / piece.length)));
  ok(Date.now() - begin < 1500, `100,000 letters of ${piece} take ${Date.now() - begin} ms`);
}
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
