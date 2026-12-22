// Share this page: what is shown, copied and sent is one address, the current one.
import fs from 'node:fs';
const src = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
const t = (name, got, want = true) => { if (got === want) pass++; else { fail++; console.log(`  FAIL ${name}\n       got  ${JSON.stringify(got)}\n       want ${JSON.stringify(want)}`); } };
function extract(name) {
  const i = src.indexOf('function ' + name + '('); if (i < 0) throw new Error('not found: ' + name);
  return src.slice(i, src.indexOf('\n    }\n', i) + 6);
}
function node(tag) {
  return { tag, className: '', attrs: {}, children: [], on: {}, textContent: '', value: '',
    setAttribute(k, v) { this.attrs[k] = String(v); }, getAttribute(k) { return this.attrs[k] ?? null; },
    appendChild(c) { this.children.push(c); return c; }, addEventListener(e, fn) { (this.on[e] ||= []).push(fn); },
    select() {}, press() { for (const fn of this.on.click || []) fn({}); } };
}
const walk = (n) => [n, ...n.children.flatMap(walk)];
let url = 'https://docs.example.org/guide.html', copied = [], opened = [], asked = 0;
Object.assign(globalThis, {
  document: { createElement: node }, ICONS: { close: '', share: '' }, _pageUrl: () => url, _pageTitle: () => 'A & B',
  _createIconBtn: () => node('button'), _buildSheetHamburgerBtn: () => null,
  copyToClipboard: (text, _i, _f, message) => copied.push(text + ' | ' + message),
  window: { open: (u) => { opened.push(u); return null; } },
  _cfg: () => ({ panelShareTargets: [{ id: 'copy_link', label: 'Copy link' }, { id: 'mail', label: 'Email', url_template: 'mailto:?subject={title}&body={url}' }] }),
});
const build = (0, eval)('(' + extract('_buildShareSheet') + ')');
const sheet = build({ onShareConversation: () => { asked++; } });
const all = walk(sheet), field = all.find((n) => n.tag === 'input');
const target = (id) => all.find((n) => n.attrs['data-target'] === id);
t('the address is there', field.value, url);
url += '#api'; sheet._beforeOpen();
t('it is drawn again when the sheet opens', field.value, url);
const shown = url; url += '-later'; target('copy_link').press();
t('the shown address is copied, and the message says what', copied.join(), shown + ' | Link copied');
sheet.attrs['data-open'] = 'true'; url = 'https://docs.example.org/other.html'; target('mail').press();
t('the shown address is sent, escaped', opened.join(), 'mailto:?subject=A%20%26%20B&body=https%3A%2F%2Fdocs.example.org%2Fguide.html%23api');
t('the sheet closes', sheet.attrs['data-open'], 'false');
target('conversation').press(); t('one way to the conversation', asked, 1);
t('the page sheet has no formats of its own', all.some((n) => /export/.test(n.className)), false);
t('no conversation sheet: no such entry', walk(build({})).some((n) => n.attrs['data-target'] === 'conversation'), false);
console.log(`\n${pass} passed, ${fail} failed`); process.exit(fail ? 1 : 0);
