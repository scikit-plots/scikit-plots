// The last press wins. Until 2026-12 the panel was hidden 0.3 s after Close,
// also when the reader had opened it again: panel and button were both gone.
import fs from 'node:fs';
import vm from 'node:vm';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function t(name, ok) { if (ok) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name); fail++; } }
function take(name) {
  const from = js.indexOf('    function ' + name + '(');
  return js.slice(from, js.indexOf('\n    }\n', from) + 7);
}

function reader() {
  let now = 0, timers = [], id = 0;
  const classes = new Set();
  const panel = {
    style: { display: 'none' }, attributes: {}, offsetHeight: 1,
    classList: { add: (c) => classes.add(c), remove: (c) => classes.delete(c) },
    setAttribute(k, v) { this.attributes[k] = v; }, removeAttribute(k) { delete this.attributes[k]; },
    contains: (el) => el === 'in the panel', _focusOpenSheet: () => state.sheet && (state.at = 'sheet', true),
  };
  const state = { pill: 'idle', focused: 0, sheet: false, at: '', kept: {} };
  const page = { activeElement: 'opener' };
  const context = vm.createContext({
    _aiPanelEl: panel, createAIPanel: () => panel, _refreshModelCatalog() {}, _closeAttachmentPreview() {},
    _takeMarkedText() {}, _PANEL_OPEN_KEY: 'open', _ssSet: (k, v) => { state.kept[k] = v; }, _ssDel: (k) => { delete state.kept[k]; },
    _stopListening() { state.listens = false; }, _autoResizeInput() {},
    _applyPanelTriggerVisibility: (s) => { state.pill = s; },
    document: { getElementById: (name) => (name === 'ai-assistant-panel-input' ? { focus: () => { state.focused++; page.activeElement = 'in the panel'; } } : null), get activeElement() { return page.activeElement; }, body: 'body' },
    _aiTriggerEl: 'pill', _giveKeyboard: (all) => { state.at = all.filter(Boolean)[0]; },
    setTimeout: (run, delay) => { timers.push({ id: ++id, at: now + delay, run }); return id; },
    clearTimeout: (which) => { timers = timers.filter((x) => x.id !== which); },
  });
  vm.runInContext('var _panelHideTimer = null, _panelOpener = null;\n' +
    ['_hidePanelAfter', 'toggleAIPanel', '_openAIPanel', 'minimizeAIPanel', 'restoreAIPanel', 'closeAIPanel'].map(take).join('\n'), context);
  return {
    do: (name) => context[name](), state, panel,
    wait(ms) { now += ms; for (const x of timers.filter((y) => y.at <= now).sort((a, b) => a.at - b.at)) { timers = timers.filter((y) => y !== x); x.run(); } },
    // What a reader can use: the panel, or the button that opens it.
    get panelShown() { return panel.style.display === 'flex' && classes.has('ai-assistant-panel--open'); },
  };
}

for (const leave of ['closeAIPanel', 'minimizeAIPanel']) {
  for (const back of ['restoreAIPanel', 'toggleAIPanel']) {
    for (const pause of [0, 50, 279]) {
      const r = reader(); r.do('_openAIPanel'); r.wait(1000);
      r.do(leave); r.wait(pause); r.do(back); r.wait(1000);
      t(`${leave}, after ${pause} ms ${back}: the panel is there`, r.panelShown && r.state.pill === 'open' && !('data-minimized' in r.panel.attributes));
    }
  }
  const r = reader(); r.do('_openAIPanel'); r.wait(1000); r.do(leave); r.wait(1000);
  t(`${leave}: the panel is gone, its button is there`, r.panel.style.display === 'none' && r.state.pill === (leave === 'closeAIPanel' ? 'idle' : 'minimized'));
  t(`${leave}: the microphone does not go on behind it`, r.state.listens === false);
}
{
  const r = reader(); r.do('_openAIPanel'); r.wait(1000);
  r.do('minimizeAIPanel'); r.wait(100); r.do('closeAIPanel'); r.wait(1000);
  t('minimize, then close: closed, not minimized', r.state.pill === 'idle' && !('data-minimized' in r.panel.attributes));
}
{
  const r = reader(); r.do('_openAIPanel'); r.wait(20); r.do('closeAIPanel'); r.wait(1000);
  t('a panel that was closed at once does not take the keyboard', r.state.focused === 0 && r.panel.style.display === 'none');
}
{
  const r = reader();
  for (let i = 0; i < 9; i++) { r.do('toggleAIPanel'); r.wait(30); }
  r.wait(1000);
  t('nine presses of the shortcut: open', r.panelShown && r.state.pill === 'open');
}
{
  const r = reader(); r.do('_openAIPanel'); r.wait(1000); r.do('closeAIPanel');
  t('closed: the keyboard is where it came from', r.state.at === 'opener');
  r.wait(1000); r.do('_openAIPanel'); r.wait(1000); r.do('minimizeAIPanel'); r.wait(1000);
  t('minimized: the keyboard is on the button that brings it back', r.state.at === 'pill');
  r.state.sheet = true; r.state.focused = 0; r.do('restoreAIPanel'); r.wait(1000);
  t('opened again with a sheet: the keyboard is in the sheet', r.state.at === 'sheet' && r.state.focused === 0);
}
t('one place hides the panel', js.split("_aiPanelEl.style.display = 'none'").length === 2);

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
