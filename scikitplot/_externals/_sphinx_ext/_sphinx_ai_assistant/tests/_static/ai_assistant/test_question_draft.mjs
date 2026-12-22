// A question that is being written survives a change of page. Until 2026-12
// only the conversation did.
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, ok) { if (ok) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name); fail++; } }
function take(name) {
  const from = js.indexOf('    function ' + name + '(');
  return js.slice(from, js.indexOf('\n    }\n', from) + 7);
}
const KEY = js.match(/_DRAFT_KEY = '([^']+)'/)[1];

const tab = {};                       // the storage of one browser tab
let remember = true;
function page({ panel = true, storage = tab } = {}) {
  const on = {};
  const input = { value: '' };
  const doc = { visibilityState: 'visible', getElementById: () => (page.opened ? input : null), addEventListener: (n, f) => { on[n] = f; } };
  page.opened = panel;
  const context = vm.createContext({
    document: doc, window: { addEventListener: (n, f) => { on[n] = f; } },
    _ssGet: (k) => (k in storage ? storage[k] : null), _ssSet: (k, v) => { if (storage.full) return false; storage[k] = v; return true; }, _ssDel: (k) => { delete storage[k]; },
    _persistEnabled: () => remember, _updateSendBtnState: () => { input.updated = true; },
    _redactSecrets: (text) => ({ text, findings: /SECRET/.test(text) ? ['key'] : [] }),
  });
  vm.runInContext(`var _DRAFT_KEY='${KEY}', _DRAFT_MAX_CHARS=100000, _parkedDraft=null;\n` + ['_saveDraft', '_restoreDraft', '_bindDraft'].map(take).join('\n'), context);
  if (panel) context._bindDraft();
  return { input, park: (text) => { context._parkedDraft = { text }; }, leave: () => (panel ? on.pagehide() : context._saveDraft()), hide: () => { doc.visibilityState = 'hidden'; on.visibilitychange(); }, show: () => { doc.visibilityState = 'visible'; on.visibilitychange(); }, back: (persisted) => on.pageshow({ persisted }) };
}

let a = page(); a.input.value = 'Why does\n the curve'; a.leave();
let b = page();
t('the text is there on the next page', b.input.value === 'Why does\n the curve' && b.input.updated);
b.leave(); page({ panel: false }).leave();
t('a page whose panel stays closed keeps it', page().input.value === 'Why does\n the curve');
b = page(); b.input.value = ''; b.leave();
t('a sent or deleted question does not come back', page().input.value === '' && !(KEY in tab));

a = page(); a.input.value = 'phone'; a.hide();
t('a page that ends in the background', page().input.value === 'phone');
a.input.value = ''; a.show();
t('coming to the front writes nothing', tab[KEY] === 'phone');

const old = page(); old.input.value = ''; tab[KEY] = 'written on the next page'; old.back(true);
t('"Back" to a page that was kept alive', old.input.value === 'written on the next page');
old.input.value = 'mine'; tab[KEY] = 'other'; old.back(true);
t('a text that is there is not replaced', old.input.value === 'mine');
delete tab[KEY];

a = page(); a.input.value = 'the edited question'; a.park('my own text'); a.leave();
t('while an earlier question is edited, the own text is the one that is kept', page().input.value === 'my own text');
delete tab[KEY];

a = page(); a.input.value = 'my key is SECRET'; a.leave();
t('a text with a key is not kept', !(KEY in tab));
tab[KEY] = 'before'; a.leave();
t('nor the version from before', !(KEY in tab));
a.input.value = 'x'.repeat(100001); a.leave();
t('a huge text is not kept', !(KEY in tab));
tab[KEY] = 'x'.repeat(100001);
t('a huge stored text is not used', page().input.value === '');

remember = false; a.input.value = 'private'; tab[KEY] = 'old'; a.leave();
t('"Remember conversation" is off: nothing is kept', !(KEY in tab));
tab[KEY] = 'old'; t('and nothing is put back', page().input.value === ''); remember = true; delete tab[KEY];
const full = { full: true }; a = page({ storage: full }); a.input.value = 'text'; a.leave();
t('a full storage does no harm', !(KEY in full));

const off = js.slice(js.indexOf('function _setRememberConversationInTab('), js.indexOf('_renderComposerAttachments();', js.indexOf('function _setRememberConversationInTab(')));
t('turning the switch off deletes it at once', /_ssDel\(_DRAFT_KEY\)/.test(off));
t('it is kept in this tab only', js.split('_DRAFT_KEY').length > 4 && !/localStorage[^\n]*_DRAFT_KEY/.test(js));

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
