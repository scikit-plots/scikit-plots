// Contract harness for the shared export-format registry.
//
//   node tests/test_export_formats.mjs _static/ai-assistant.js
//
// Guards the invariant that motivated the refactor: the toolbar dropdown and
// the share sheet's format cards render ONE registry, in ONE order, with each
// format appearing exactly once. Two hand-maintained arrays previously drifted
// (different order, a duplicated TOML preview); this makes that drift a failing
// test rather than a visual defect someone has to notice.
import fs from 'node:fs';

const src = fs.readFileSync(process.argv[2], 'utf8');

function extract(name) {
  const i = src.indexOf('function ' + name + '(');
  if (i < 0) throw new Error('not found: ' + name);
  let depth = 0, started = false;
  for (let j = i; j < src.length; j++) {
    if (src[j] === '{') { depth++; started = true; }
    else if (src[j] === '}') { depth--; if (started && depth === 0) return src.slice(i, j + 1); }
  }
  throw new Error('unbalanced: ' + name);
}

// Balanced-bracket extraction of `var NAME = [ ... ];` at module scope.
function extractArray(name) {
  const i = src.indexOf('var ' + name + ' = [');
  if (i < 0) throw new Error('not found: ' + name);
  const start = src.indexOf('[', i);
  let depth = 0;
  for (let j = start; j < src.length; j++) {
    if (src[j] === '[') depth++;
    else if (src[j] === ']') { depth--; if (depth === 0) return src.slice(start, j + 1); }
  }
  throw new Error('unbalanced: ' + name);
}

// ── fakes ──────────────────────────────────────────────────────────────────
globalThis.ICONS = {
  exportJson: '<svg data-icon="json"></svg>',
  exportHtml: '<svg data-icon="html"></svg>',
  exportTxt:  '<svg data-icon="txt"></svg>',
};

const _EXPORT_FORMATS = (0, eval)('(' + extractArray('_EXPORT_FORMATS') + ')');
globalThis._EXPORT_FORMATS = _EXPORT_FORMATS;

// ── runner ─────────────────────────────────────────────────────────────────
let pass = 0, fail = 0;
const t = (name, got, want) => {
  if (got === want) { pass++; }
  else { fail++; console.log(`  FAIL ${name}\n       got  ${JSON.stringify(got)}\n       want ${JSON.stringify(want)}`); }
};

// ── the list of formats ────────────────────────────────────────────────────
t('formats in one order', _EXPORT_FORMATS.map((f) => f.fmt).join(), 'json,html,txt,yaml,toml');
t('extensions follow the formats', _EXPORT_FORMATS.map((f) => f.ext).join(), '.json,.html,.txt,.yaml,.toml');
t('every format is complete', _EXPORT_FORMATS.every((f) => f.label && f.hint && f.desc && f.icon.startsWith('<svg') && f.mime && typeof f.buildStr === 'function'), true);
t('media types', _EXPORT_FORMATS.map((f) => f.mime).join(), 'application/json;charset=utf-8,text/html;charset=utf-8,text/plain;charset=utf-8,application/yaml,application/toml');

// ── the menu: every entry does what it says ────────────────────────────────
function node(tag) {
  return { tag, className: '', attrs: {}, children: [], on: {}, textContent: '', innerHTML: '',
    setAttribute(k, v) { this.attrs[k] = String(v); }, getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; },
    appendChild(c) { this.children.push(c); return c; }, addEventListener(e, fn) { (this.on[e] ||= []).push(fn); },
    contains() { return false; }, fire(e) { for (const fn of this.on[e] || []) fn({ stopPropagation() {}, preventDefault() {} }); } };
}
const walk = (n) => [n, ...n.children.flatMap(walk)];
globalThis.document = { createElement: node, addEventListener() {} };
globalThis._hapticFeedback = () => {};
globalThis.ICONS.linkChain = '<svg data-icon="link"></svg>';
globalThis._closeExportMenu = (0, eval)('(' + extract('_closeExportMenu') + ')');
const build = (0, eval)('(' + extract('_buildExportDropdownBtn') + ')');
let done = [];
globalThis._saveConversationFile = (fmt) => done.push('save ' + fmt);
const menuOf = (opts) => { const all = walk(build(opts)); return { trigger: all.find((n) => n.attrs['aria-haspopup']), menu: all.find((n) => n.attrs.role === 'menu'), items: all.filter((n) => n.attrs.role === 'menuitem') }; };
{
  const { trigger, menu, items } = menuOf({ onShare: () => done.push('share'), onSelect: () => done.push('closed') });
  t('one entry for each format and one for a link', items.map((n) => n.attrs['aria-label'].split(' \u2014')[0]).join('|'),
    'Save as JSON|Save as HTML|Save as Text|Save as YAML|Save as TOML|Share a link\u2026');
  t('the visible words are the spoken words', items.every((n) => { const [label, hint] = walk(n).filter((c) => /menu-(label|hint)$/.test(c.className)).map((c) => c.textContent); return n.attrs['aria-label'] === label + ' \u2014 ' + hint; }), true);
  t('no switch in the menu', walk(menu).some((n) => n.attrs.role === 'menuitemcheckbox'), false);
  let left = 0;
  items.forEach((n) => { trigger.fire('click'); n.fire('click'); if (menu.attrs['data-open'] === 'true') left++; });
  t('no entry leaves the menu open', left, 0);
  t('each entry closes the menu and does its one thing', done.join(), 'closed,save json,closed,save html,closed,save txt,closed,save yaml,closed,save toml,closed,share');
  t('the menu is closed', menu.attrs['data-open'] + trigger.attrs['aria-expanded'], 'falsefalse');
  t('without a sheet there is no entry for a link', menuOf({}).items.length, 5);
}

// ── saving: one way, with the check ────────────────────────────────────────
{
  const files = [], said = [];
  let chat = 'a', review = (v) => ({ action: 'continue', value: v }), empty = false, asked = null;
  Object.assign(globalThis, {
    _getExportFormat: (f) => _EXPORT_FORMATS.find((x) => x.fmt === f) || null,
    _buildConversationSnapshot: (o) => (empty ? null : { made: o }), _buildConvJsonString: JSON.stringify,
    _getConversationId: () => chat, _privacyPreflightReview: async (v, o) => { asked = o; return review(v); },
    _conversationArtifactFilename: (_r, f) => 'chat.' + f, _downloadBlob: (c, _m, n) => files.push(n + ' ' + c),
    showNotification: (m) => said.push(m), showProblem: (m) => said.push(m), _utf8ByteLength: (x) => x.length, _registerManagedConversationArtifact: (a) => ({ id: 1, ...a }),
  });
  globalThis._conversationContentPreset = (0, eval)('(' + extract('_conversationContentPreset') + ')');
  const save = (0, eval)('(async ' + extract('_saveConversationFile') + ')');
  let row = await save('json');
  t('a file is saved', files.length, 1);
  t('a file of the menu has no session number', JSON.parse(files[0].slice(10)).made.includeSessionId, false);
  t('and keeps the names of files', JSON.parse(files[0].slice(10)).made.includeFileNames, true);
  t('the reader was asked about keys and hidden characters', asked.title, 'Review before saving');
  t('the message names the file', said.at(-1), 'Saved as chat.json');
  t('it is in the list', row.kind + row.format, 'downloadjson');
  await save('json', { includeModel: false }); t('the sheet decides what is in its file, which always has the text of attached files', files[1], 'chat.json {"made":{"includeModel":false,"includeFileText":true}}');
  t('a file of the menu has it too', JSON.parse(files[0].slice(10)).made.includeFileText, true);
  review = () => ({ action: 'redact', value: { made: 'clean' } }); await save('json');
  t('what was removed is not in the file', files[2], 'chat.json {"made":"clean"}'); t('and that is said', said.at(-1), 'Flagged values redacted. Saved as chat.json');
  review = () => ({ action: 'cancel' }); t('Go back saves nothing', await save('json'), null);
  review = (v) => { chat = 'b'; return { action: 'continue', value: v }; }; t('a new chat meanwhile: nothing is saved', await save('json'), null);
  empty = true; t('no conversation: nothing is saved', await save('json'), null); t('and that is said', said.at(-1), 'There is no conversation to save yet');
  t('three files in all', files.length, 3);
}

{
  t('Contribute registry points at the dedicated dataset icon',
    /icon: 'dataset', label: 'Contribute'/.test(src), true);
  t('dataset icon is defined in the JS icon registry',
    /dataset: '<svg viewBox="0 0 16 16"/.test(src), true);
}


// ── Session-field parity across formats ───────────────────────────────────
//
// The snapshot has already had the reader's review applied, so every format
// renders the same decisions. A format that silently drops a field the reader
// chose to include is deciding for them -- and invisibly, since the same
// export in another format carried it.
//
// Found by diffing five real exports of one conversation: JSON, YAML, TOML and
// HTML all carried `session.id`; the text export did not.
const txtBuilder = extract('_buildConvTxtString');
['page_title', 'page_url', 'exported_at_iso', 'id'].forEach(function (field) {
  t('text export renders session.' + field, txtBuilder.includes('session.' + field), true);
});
t('session id is emitted only when the snapshot carries it',
  txtBuilder.includes("if (session.id) lines.push('Session: ' + session.id);"), true);
t('no session field is emitted unconditionally',
  !/lines\.push\('Session: '/.test(txtBuilder.replace("if (session.id) lines.push('Session: ' + session.id);", '')), true);

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
