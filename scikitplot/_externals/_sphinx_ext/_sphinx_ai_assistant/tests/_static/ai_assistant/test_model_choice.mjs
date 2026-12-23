// Which model answers. Until 2026-12 a question about the model could decide it
// for the rest of the page, and removing one could put a test model in its place.
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, got, want) { if (got === want) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name + ': ' + got); fail++; } }
function take(name) { const from = js.indexOf('    function ' + name + '('); return js.slice(from, js.indexOf('\n    }\n', from) + 7); }
const stored = {}, said = [];
const context = vm.createContext({
  sessionStorage: { getItem: (k) => stored[k] ?? null, setItem: (k, v) => { stored[k] = v; }, removeItem: (k) => { delete stored[k]; } },
  _isBuiltInStubModel: (m) => /^stub/.test(m.id), _cfg: () => context.cfg, cfg: { panelApiModels: [] },
  _syncInlinePickers() {}, _syncModelSheet() {}, _dispatchAssistantEvent() {}, CustomEvent: class {},
  _getActiveModel: (cfg) => context._findModel(cfg.panelApiModels, context._getActiveModelId(cfg.panelApiModels)),
  _announceModelChange: (a, b) => said.push(a.id + '>' + b.id),
});
vm.runInContext("var _activeModelIdMemory = null, _refusedModelChosen = '', _PANEL_MODEL_KEY = 'm';\n" +
  ['_getActiveModelId', '_setActiveModelId', '_forgetActiveModel', '_findModel', '_showActiveModel'].map(take).join('\n'), context);
const active = (list) => context._getActiveModelId(list);
const real = { id: 'real' }, own = { id: 'own', _isCustom: true }, stub = { id: 'stub-qa' }, gone = { id: 'gone', disabled: true };

stored.m = 'own';
t('a part of the list gives the preferred model', active([stub, real]), 'real');
t('and does not forget the choice of the reader', active([stub, real, own]), 'own');
context._setActiveModelId('own'); context._forgetActiveModel();
t('taking the choice back goes to the preferred model', active([stub, real, own]), 'real');
t('also after a reload', stored.m, undefined);
t('before the proxy has answered, a test model may be all there is', active([stub]), 'stub-qa');
t('a real one that arrives later is used', active([stub, real]), 'real');
t('no real one can answer: the reader is told so, not given sample text', active([stub, gone]), 'gone');
context._setActiveModelId('stub-qa');
t('a reader who wants a test model gets it', active([stub, real, gone]), 'stub-qa');

context._forgetActiveModel();
context.cfg.panelApiModels = [stub, real]; context._showActiveModel(stub);
t('a better model that arrives is not called a loss', said.length, 0);
context.cfg.panelApiModels = [gone, real]; context._showActiveModel(gone);
t('a model that went away is', said[0], 'gone>real');

context.sessionStorage.setItem = () => { throw new Error('blocked'); };
stored.m = 'stub-qa'; context._setActiveModelId('real');
t('a browser that stores nothing does not undo the choice', active([stub, real]), 'real');

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
