// Copying: "copied" is said when the clipboard has the text, and only then.
import fs from 'node:fs';
import { shipped } from './_shipped.mjs';
const src = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
const t = (name, got, want = true) => { if (JSON.stringify(got) === JSON.stringify(want)) { pass++; console.log('ok   ' + name); } else { fail++; console.log(`  FAIL ${name}\n       got  ${JSON.stringify(got)}\n       want ${JSON.stringify(want)}`); } };

/** A browser. *api*: 'works', 'refuses', 'throws' or nothing. *old*: what execCommand returns; 'throws' or nothing. */
function browser({ api, old, share } = {}) {
  const b = { clipboard: 'old', said: [], done: 0, fields: 0, focused: 'button', scrolled: false, transcript: [], ratings: {} };
  const button = { focus(how) { b.focused = 'button'; b.scrolled = !(how && how.preventScroll); } };
  let field = null;
  const navigator = {};
  if (api) navigator.clipboard = { writeText(text) {
    if (api === 'throws') throw new Error('not here');
    if (api === 'refuses') return Promise.reject(new Error('NotAllowedError'));
    b.clipboard = text; return Promise.resolve();
  } };
  if (share) navigator.share = (what) => { b.shared = what; return share === 'works' ? Promise.resolve() : Promise.reject(Object.assign(new Error(share), { name: share })); };
  const document = { activeElement: button, body: { appendChild(node) { field = node; b.fields++; } },
    createElement: () => ({ value: '', style: {}, select() { b.focused = 'field'; }, remove() { b.fields--; } }) };
  if (old !== undefined) document.execCommand = () => { if (old === 'throws') throw new Error('no'); if (old === true) b.clipboard = field.value; return old; };
  const label = { textContent: 'Share' };
  b.btn = { disabled: false, querySelector: () => label }; b.label = () => label.textContent;
  const own = ['_copyText', '_copyBySelection', '_copyAndSay', '_sanitizePage', '_shareAnswer', 'copyAnswer', 'handleCopyMarkdown'];
  b.run = shipped(src, own, { navigator, document, setTimeout() {}, location: { href: 'https://docs.example.org/' }, _transcript: b.transcript, _feedbackStore: b.ratings, _ratingDisplay: () => ({ emoji: '!' }),
    showNotification: (text) => b.said.push(text), showProblem: (text) => b.said.push('red: ' + text), _cfg: () => ({}), _pageUrl: () => b.page || 'https://docs.example.org/', URL, _bubbleRawText: (_, text) => text, _log() {},
    _copyMode: () => 'browser', convertToMarkdown: () => Promise.resolve('# Page'), closeDropdown() {}, showInlineSuccessState() { b.inline = true; } });
  return b;
}
const settle = () => new Promise((done) => setTimeout(done, 5));
const REFUSED = 'red: Not copied: your browser did not allow it. Press the button again, or select the text and copy it yourself.';

// Every way a browser can answer.
for (const [name, how, copied] of [
  ['the clipboard works', { api: 'works' }, true], ['refused, the old way works', { api: 'refuses', old: true }, true],
  ['throws, the old way works', { api: 'throws', old: true }, true], ['no HTTPS, the old way works', { old: true }, true],
  ['refused, and the old way says no', { api: 'refuses', old: false }, false], ['no HTTPS, and the old way says no', { old: false }, false],
  ['the old way throws', { api: 'refuses', old: 'throws' }, false], ['there is no old way', { api: 'refuses' }, false], ['the old way returns nothing', { old: null }, false]]) {
  const b = browser(how), result = await b.run._copyAndSay('new', 'Code copied', () => b.done++);
  t(`${name}: the result, the clipboard, the message and the check mark agree`, [result, b.clipboard, b.said, b.done], copied ? [true, 'new', ['Code copied'], 1] : [false, 'old', [REFUSED], 0]);
  t(`${name}: nothing is left on the page, the keyboard is on the button, and the page does not jump`, [b.fields, b.focused, b.scrolled], [0, 'button', false]);
}
{
  const long = 'line "1"\n\t\u{1F600}\r\n'.repeat(2e5), b = browser({ old: true }); await b.run._copyText(long);
  t('a very long text is copied whole', b.clipboard === long);
  const none = browser({ api: 'works' }), result = await none.run._copyAndSay('', 'Code copied', () => none.done++);
  t('nothing to copy: the clipboard keeps what it has, and nothing is said', [result, none.clipboard, none.said, none.done], [false, 'old', [], 0]);
  const quiet = browser({ api: 'works' }); await quiet.run._copyAndSay('new', '');
  t('a button with a sign of its own says nothing more', quiet.said, []);
}

// What a press says.
{
  const answer = browser({ api: 'works' }); answer.run.copyAnswer('A', {}, () => answer.done++); await settle();
  t('Copy this answer', [answer.clipboard, answer.said, answer.done], ['A', ['Answer copied'], 1]);
  const page = browser({ api: 'works' }); page.run.handleCopyMarkdown(false); await settle();
  t('Copy page, from the menu', [page.clipboard, page.said, page.inline], ['# Page', ['Page copied as Markdown'], undefined].map((x) => x ?? null));
  const main = browser({ api: 'works' }); main.run.handleCopyMarkdown(true); await settle();
  t('Copy page, the button: it shows it itself', [main.said, main.inline], [[], true]);
  const no = browser({ api: 'refuses', old: false }); no.run.handleCopyMarkdown(true); await settle();
  t('Copy page, refused', [no.said, no.inline ?? null], [[REFUSED], null]);
}

// Share.
const shares = async (how) => { const b = browser(how); b.run._shareAnswer('A', 'Q', {}, b.btn); await settle(); return [b.clipboard.startsWith('Q: Q'), b.said, b.label()]; };
t('shared', await shares({ share: 'works', api: 'works' }), [false, [], 'Shared!']);
t('the reader cancels: nothing happens', await shares({ share: 'AbortError', api: 'works' }), [false, [], 'Share']);
t('the browser refuses to share: it is copied', await shares({ share: 'NotAllowedError', api: 'works' }), [true, ['Question and answer copied'], 'Copied!']);
t('no sharing here: it is copied', await shares({ api: 'works' }), [true, ['Question and answer copied'], 'Copied!']);
t('neither: that is said', await shares({ share: 'NotAllowedError', api: 'refuses', old: false }), [false, [REFUSED], 'Share']);

// What is shared goes to other people: no search words of the address, and no folder of this computer.
for (const [page, last] of [['https://docs.example.org/guide.html?token=SECRET#part', 'A\n\n\u2014 AI Assistant \u00b7 https://docs.example.org/guide.html'], ['file:///home/jane/docs/guide.html', 'Q: Two\n\nlines\n\nA: A']]) {
  const b = browser({ share: 'works' }); b.page = page; b.run._shareAnswer('A', 'Two\n\nlines', {}, b.btn);
  t('the address that goes along: ' + page, [b.shared.text.endsWith(last), /SECRET|jane|file:/.test(JSON.stringify(b.shared))], [true, false]);
  t('... and the title is one line', b.shared.title, 'Two lines');
}

// A rating is private until its reader sends it, and then it goes to the project: Share gives it to nobody.
const RATED = { ratingLabel: 'negative', ratingTitle: 'Not really', ratingValue: -1, message: 'My boss will not like it' };
const FROM = '\n\n\u2014 AI Assistant \u00b7 https://docs.example.org/', BOTH = 'Q: Q\n\nA: A' + FROM;
for (const [name, rating, question, want] of [
  ['a rating with a comment', RATED, 'Q', BOTH], ['a rating without a comment', { ...RATED, message: '' }, 'Q', BOTH], ['a rating that was sent', { ...RATED, sentAt: 1 }, 'Q', BOTH],
  ['no rating', null, 'Q', BOTH], ['a rated answer without its question', RATED, null, 'A' + FROM]]) {
  for (const how of [{ api: 'works' }, { share: 'works' }]) {
    const b = browser(how); b.transcript.push({ role: 'user' }, { role: 'assistant', model: { model: 'model-x', provider: 'Lab' } }); if (rating) b.ratings[0] = rating;
    b.run._shareAnswer('A', question, {}, b.btn, 0); await settle();    // 0: the number of the answer, with which the rating was found
    t(`${name}: the question, the answer and the address, nothing else (${how.share ? 'to an app' : 'copied'})`, how.share ? b.shared.text : b.clipboard, want);
  }
}

// One function for one thing.
const code = src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/^\s*\/\/.*$/gm, '');
t('one place writes to the clipboard, one knows the old way', [code.split('clipboard.writeText(').length - 1, code.split("execCommand(").length - 1], [1, 1]);
t('"copied" is written only where the result is known', (code.match(/showNotification\([^;\n]*\bcopied\b[^;\n]*/gi) || []).filter((line) => !line.includes('Not copied')), []);
console.log(`\n${pass} passed, ${fail} failed`); process.exit(fail ? 1 : 0);
