// One set of rules for a profile: adding, importing and the preview of an
// import ask the same function of the registry, so they cannot disagree.
//
// Runs the registry (_EP) of the real file over a small stand-in for the page.
//
// Usage: node <this file> <path to ai-assistant.js>   (defaults to the runtime)
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const src = fs.readFileSync(process.argv[2] || new URL('../../../_static/ai-assistant.js', import.meta.url), 'utf8');
const start = src.indexOf('var _EP = (function () {');
const block = src.slice(start, src.indexOf('\n    }());', start) + 10);

function boot({ tokens = false, start = {}, isFull = false } = {}) {
  const store = new Map(Object.entries(start));
  const sent = [];
  const context = {
    URL, decodeURIComponent, console: { warn() {}, log() {}, error() {} },
    CustomEvent: function (type, init) { this.type = type; this.detail = init && init.detail; },
    document: { dispatchEvent() {} },
    localStorage: { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => { if (isFull) throw new Error('full'); store.set(k, v); }, removeItem: (k) => store.delete(k) },
    window: {
      AI_ASSISTANT_CONFIG: { allowRuntimeTokens: tokens },
      AI_ASSISTANT_ENDPOINT_DEFAULT: 'site',
      AI_ASSISTANT_ENDPOINTS: { site: { label: 'Site', base: 'https://site.example.com' } },
    },
    _runtimeTokensAllowed: () => tokens,
    _dispatchAssistantEvent: (event) => sent.push(event),
  };
  vm.createContext(context);
  vm.runInContext(block + '\nglobalThis.EP = _EP;', context);
  return { EP: context.EP, store, sent, full: (yes) => { isFull = yes; }, config: context.window.AI_ASSISTANT_CONFIG };
}
const plain = (value) => JSON.parse(JSON.stringify(value));
const plan = (EP, entries) => Object.fromEntries(plain(EP.planImport(entries)).map((row) => [row.key, row]));
const A = { label: 'Mine', base: 'https://mine.example.com' };

// The plan changes nothing and says what happens to each profile.
{
  const { EP, store } = boot();
  assert.ok(EP.addProfile('mine', A).ok);
  EP.setActive('mine');
  const before = [plain(EP.list()), [...store]];
  const rows = plan(EP, {
    mine: { label: 'Other', base: 'https://other.example.net' },
    fresh: { base: 'https://fresh.example.com' },
    site: A, 'Bad key': A, home: { base: 'http://192.168.0.1' }, list: [], ['__proto__x']: A,
  });
  assert.deepEqual([plain(EP.list()), [...store]], before, 'a plan stores nothing');
  assert.deepEqual([rows.mine.action, rows.mine.inUse, rows.mine.label, rows.mine.base], ['replace', true, 'Mine', 'https://other.example.net']);
  assert.deepEqual([rows.fresh.action, rows.fresh.label, rows.fresh.inUse], ['new', 'fresh', false]);
  for (const key of ['site', 'Bad key', 'home', 'list', '__proto__x']) {
    assert.equal(rows[key].action, 'refused', key);
    assert.match(rows[key].error, /^.{10,}\.$/, `${key}: a sentence`);
  }
  assert.match(rows.site.error, /belongs to the site/);
  assert.match(rows.home.error, /^base: Private/);
}

// The same profile again is no change, also with a token that is not in the file.
{
  const { EP } = boot({ tokens: true });
  EP.addProfile('mine', { ...A, chat: '/v1/chat', shareToken: 'abc', ttlDays: 7 });
  assert.equal(plan(EP, JSON.parse(EP.exportCustomJson())).mine.action, 'same');
  for (const change of [{ label: 'x' }, { chat: '' }, { publication: 'v1/p' }, { ttlDays: 8 }, { datasetRepo: 'a/b' }]) {
    assert.equal(plan(EP, { mine: { ...A, chat: '/v1/chat', ttlDays: 7, ...change } }).mine.action, 'replace', JSON.stringify(change));
  }
}

// A token is taken only where the site allows it, and never follows a profile to another server.
for (const tokens of [false, true]) {
  const { EP, config } = boot({ tokens });
  const token = () => EP.getProfile('mine').shareToken || '';
  EP.addProfile('mine', { ...A, shareToken: 'abc' });
  config.allowRuntimeTokens = true;  // allowed later: a token refused then was not kept
  assert.equal(token(), tokens ? 'abc' : '');
  EP.importProfile('mine', { base: 'https://other.example.net' });
  assert.equal(token(), '', 'the old token does not reach the new server');
}

// Every row of the plan comes true.
{
  const { EP } = boot();
  const entries = { site: A, 'Bad key': A };
  for (let i = 0; i < 23; i++) entries[`p${i}`] = { base: 'https://p.example.com' };
  const rows = Object.values(plan(EP, entries));
  assert.equal(rows.filter((row) => row.action === 'new').length, EP.MAX_CUSTOM_PROFILES);
  assert.match(rows.at(-1).error, /Maximum custom profiles \(20\)/);
  for (const row of rows) {
    const done = EP.importProfile(row.key, entries[row.key]);
    assert.equal(done.ok, row.action === 'new', row.key);
    if (!done.ok) assert.equal(done.error, row.error, `${row.key}: the same sentence`);
  }
  assert.equal(plan(EP, { p1: { base: 'https://q.example.com' } }).p1.action, 'replace', 'a full list can still be changed');
}

// The preview of a key is the key.
{
  const { EP } = boot();
  for (const [name, key] of [['Alpha', 'custom_alpha'], ['Alpha', 'custom_alpha_2'], ['Мой прокси', 'custom_profile'],
    ['代理', 'custom_profile_2'], ['  A--b  ', 'custom_a_b'], ['x'.repeat(100), 'custom_' + 'x'.repeat(50)]]) {
    const promised = EP.nextKey(name);
    assert.equal(promised, key);
    assert.deepEqual(plain(EP.addCustomProfile({ label: name, base: 'https://a.example.com' })), { ok: true, key: promised });
  }
  assert.equal(EP.addCustomProfile(null).ok, false);
}

// The form shows the sentence of the validator, wherever it asks.
{
  const { EP } = boot();
  for (const address of ['proxy.example.com', 'javascript:alert(1)', 'http://10.0.0.1', 'https://u:p@a.example.com']) {
    const answer = EP.validateUrl(address);
    assert.equal(answer.ok, false, address);
    assert.match(answer.error, /\w+ .*\.$/, address);
  }
  assert.match(EP.validateUrl('proxy.example.com').error, /https:\/\//);
  const sheet = src.slice(src.indexOf('function _buildEndpointConfigSheet'), src.indexOf('function _buildPrivacySheet'));
  assert.doesNotMatch(sheet, /\b(?:bv|vr|_vr|check|baseCheck)\.reason\b/, 'the validator has no "reason"');

  assert.match(sheet, /fKeyPreviewVal\.textContent = [^;]*_epSafe\.nextKey\(name\)/, 'the preview asks the registry');

  // The line under the field: right words, and it never leaves its place.
  const from = sheet.indexOf('function _makeUrlNote(inp) {');
  const make = vm.runInNewContext(`(${sheet.slice(from, sheet.indexOf('\n        }\n', from) + 10)})`, {
    _epSafe: EP,
    document: { createElement: () => ({ style: {}, setAttribute() {} }) },
  });
  const on = {}, state = {};
  const field = {
    id: 'f', value: '', classList: { toggle: (name, yes) => { state.marked = yes; } },
    setAttribute: (name, value) => { state[name] = value; }, addEventListener: (name, run) => { on[name] = run; },
  };
  const note = make(field);
  assert.deepEqual([note.id, state['aria-describedby']], ['f-note', 'f-note']);
  for (const [value, kind, words] of [['a.example.com', 'error', /https:/], ['http://a.example.com', 'warn', /not encrypted/],
    ['https://a.example.com', '', /^$/], ['http://127.0.0.1', 'error', /Private/], ['  ', '', /^$/]]) {
    field.value = value;
    on.blur();
    assert.match(note.textContent, words, value);
    assert.equal(note.className.endsWith(kind ? `--${kind}` : 'ep-url-note'), true, value);
    assert.equal(state['aria-invalid'], String(kind === 'error'), value);
    assert.equal(note.style.display, undefined, 'the line keeps its place');
  }
  field.value = 'x'; on.blur(); on.focus();
  assert.equal(note.textContent, '', 'no blame while typing');
}

// A refusal names the field, and a write the browser refused is not kept quiet.
{
  const { EP, store, sent, full } = boot();
  assert.deepEqual([EP.addProfile('mine', { ...A, share: 'http://10.0.0.1' }).field, EP.isStored()], ['share', true]);
  full(true);
  assert.ok(EP.addProfile('mine', A).ok, 'it works for this page');
  assert.deepEqual([EP.isStored(), store.size, EP.list().length], [false, 0, 2]);
  full(false);
  assert.ok(EP.setActive('mine'));
  assert.equal(EP.isStored(), true, 'the next write that works stores everything');
  assert.match([...store.values()].join(), /mine\.example\.com/);

  // Whoever listens learns a new address of the profile in use, and only of that.
  sent.length = 0;
  EP.addProfile('other', A);
  EP.addProfile('other', { ...A, label: 'Changed' });
  assert.equal(sent.length, 0, 'not in use: nobody has to know');
  EP.addProfile('mine', { ...A, base: 'https://second.example.com' });
  assert.deepEqual(sent.map((event) => event.detail.activeKey), ['mine']);
}

// Storage that is full from the start is known before the first change.
{
  const old = boot();
  old.EP.addProfile('mine', A);
  const key = [...old.store.keys()][0];
  const broken = JSON.parse(old.store.get(key));
  broken.profiles['Bad key'] = A;  // the loader wants to write without it
  assert.equal(boot({ start: { [key]: JSON.stringify(broken) }, isFull: true }).EP.isStored(), false);
}

// Typed text belongs to its profile until it is saved, undone or typed back.
{
  const { EP } = boot();
  EP.addProfile('mine', { ...A, chat: 'https://chat.example.com/v1/chat/completions' });
  EP.addProfile('other', A);
  const sheet = src.slice(src.indexOf('function _buildEndpointConfigSheet'), src.indexOf('function _buildPrivacySheet'));
  const take = (name) => {
    const code = sheet.slice(sheet.indexOf(`function ${name}(`));
    const line = code.slice(0, code.indexOf('\n'));
    return line.endsWith('}') ? line : code.slice(0, code.indexOf('\n        }\n') + 10);
  };
  const box = vm.createContext({ _epSafe: EP, _refreshSaveRow() {} });
  vm.runInContext(['var _drafts = Object.create(null);', ...['_tidy', '_keepDraft', '_draftOr'].map(take)].join('\n'), box);
  const drafts = () => plain(box._drafts);
  EP.setActive('mine');
  box._keepDraft('base', 'https://typed.example.com');
  EP.setActive('other');
  box._keepDraft('datasetRepo', 'me/data');
  assert.deepEqual(drafts(), { mine: { base: 'https://typed.example.com' }, other: { datasetRepo: 'me/data' } });
  assert.equal(box._draftOr('mine', 'base', 'stored'), 'https://typed.example.com');
  assert.equal(box._draftOr('mine', 'chat', 'stored'), 'stored');
  box._keepDraft('datasetRepo', '  ');
  EP.setActive('mine');
  box._keepDraft('chat', '');
  assert.equal(box._draftOr('mine', 'chat', 'stored'), '', 'an emptied field is a change too');
  box._keepDraft('base', ' https://mine.example.com/ ');
  assert.deepEqual(drafts(), { mine: { chat: '' } }, 'the stored address, typed again, is no change');
  EP.setActive('site');
  box._keepDraft('base', 'https://x.example.com');
  assert.deepEqual(Object.keys(drafts()), ['mine'], 'a profile of the site has no draft');
}
console.log('9 passed, 0 failed');  // the nine blocks above; a wrong one ends the run
