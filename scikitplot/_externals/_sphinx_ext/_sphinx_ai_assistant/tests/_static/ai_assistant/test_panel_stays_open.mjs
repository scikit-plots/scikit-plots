// An open panel comes along to the next page of the tab. Until 2026-12 it closed
// on every page, so a reader who followed an answer had to open it each time.
import fs from 'node:fs';
import vm from 'node:vm';
import { shipped } from './_shipped.mjs';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function is(name, got, want) { if (JSON.stringify(got) === JSON.stringify(want)) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name + '\n  got  ' + JSON.stringify(got) + '\n  want ' + JSON.stringify(want)); fail++; } }
const line = (start) => js.slice(js.indexOf(start), js.indexOf('\n', js.indexOf(start)));

/** One page of a tab: `kept` is the storage of the tab. */
function page(kept, { width = 1280, height = 900, cfg = {} } = {}) {
  const did = [], classes = new Set(), timers = [];
  const input = { focus: () => did.push('keyboard in the panel') };
  const panel = {
    style: { display: 'none', get transition() { return this.t || ''; }, set transition(v) { this.t = v; } }, offsetHeight: 1,
    classList: { add: (c) => { classes.add(c); if (panel.style.transition === 'none') did.push('there at once'); }, remove: (c) => classes.delete(c) },
    getAttribute: () => null, setAttribute() {}, removeAttribute() {}, contains: () => false,
  };
  const c = shipped(js, ['_panelState', '_panelComesAlong', '_syncOpenPanel', '_openAIPanel', 'minimizeAIPanel', 'closeAIPanel', '_hidePanelAfter'], {
    _cfg: () => cfg, _aiPanelEl: null, _panelHideTimer: null, _panelOpener: null, _aiTriggerEl: null,
    _takeMarkedText() {}, createAIPanel: () => { did.push('built'); return panel; }, _refreshModelCatalog() {}, _closeAttachmentPreview() {}, _stopListening() {}, _giveKeyboard() {}, _applyPanelTriggerVisibility() {},
    _autoResizeInput: () => did.push('draft in full height'),
    _ssGet: (k) => (k in kept ? kept[k] : null), _ssSet: (k, v) => { kept[k] = v; }, _ssDel: (k) => { delete kept[k]; },
    window: { matchMedia: (q) => ({ matches: [...q.matchAll(/\(min-(width|height): (\d+)px\)/g)].every(([, side, n]) => (side === 'width' ? width : height) >= +n) && /min-width/.test(q) }) },
    document: { body: {}, activeElement: null, getElementById: (id) => (id === 'ai-assistant-panel-input' ? input : null) },
    setTimeout: (run) => { timers.push(run); return timers.length; }, clearTimeout() {},
  });
  vm.runInContext(line('    var _PANEL_OPEN_KEY'), c);
  return { do: (name, ...all) => { c[name](...all); while (timers.length) timers.shift()(); }, did, get open() { return classes.has('ai-assistant-panel--open') && panel.style.display === 'flex'; }, panel };
}
const next = (kept, how) => { const p = page(kept, how); p.do('_syncOpenPanel'); return p; };

let tab = {};
let p = next(tab);
is('nothing is built on a page where the panel was never opened', [p.open, p.did], [false, []]);
p.do('_openAIPanel');
is('the reader opens it: the keyboard is in it', [p.open, p.did], [true, ['built', 'keyboard in the panel', 'draft in full height']]);
p = next(tab);
is('the next page: there at once, and the keyboard stays with the page', [p.open, p.did], [true, ['built', 'there at once', 'draft in full height']]);
is('from then on it slides as before', p.panel.style.transition, '');
is('and the page after that', next(tab).open, true);

for (const leave of ['closeAIPanel', 'minimizeAIPanel']) {
  tab = {}; p = next(tab); p.do('_openAIPanel'); p.do(leave);
  is(leave + ' ends it', [next(tab).open, tab], [false, {}]);
}

tab = {}; next(tab).do('_openAIPanel');
is('a phone: the page is what the reader asked for', next(tab, { width: 390, height: 844 }).open, false);
is('a phone that is turned', next(tab, { width: 932, height: 430 }).open, false);
is('a tablet', next(tab, { width: 768, height: 1024 }).open, true);
is('a site that does not want it', next(tab, { cfg: { panelStayOpen: false } }).open, false);
is('none of these forgets it', next(tab).open, true);

// "Back" can bring a page exactly as it was left.
tab = {}; p = next(tab); p.do('_openAIPanel'); next(tab).do('closeAIPanel'); p.do('_syncOpenPanel');
is('back to a page where it was open, closed since', p.open, false);
tab = {}; p = next(tab); next(tab).do('_openAIPanel'); p.do('_syncOpenPanel');
is('back to a page where it was closed, opened since', p.open, true);

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
