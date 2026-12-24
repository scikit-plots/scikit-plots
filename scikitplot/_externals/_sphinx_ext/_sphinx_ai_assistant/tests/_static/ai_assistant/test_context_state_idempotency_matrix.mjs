// The settings about pages and the conversation when storage is blocked, when
// they are pressed twice, and when a page is pinned while something else happens.
// What goes with a question: test_pages_go_along.mjs.
import fs from 'node:fs';
import { extract as cut, shipped } from './_shipped.mjs';
const src = fs.readFileSync(process.argv[2], 'utf8');
let passed = 0, failed = 0;
function ok(cond, name) { if (cond) passed++; else { failed++; console.error('FAIL ' + name); } }
const extract = (name) => cut(src, name);

const enabledSrc = extract('_currentPageContextEnabled');
const setCurrentSrc = extract('_setCurrentPageContextInTab');
const pinSrc = extract('_pinCurrentPageContext');
const removePinSrc = extract('_removePinnedPageContext');
const clearSrc = extract('_closeOpenChat');

ok(src.includes('var _currentPageContextPermissionMemory = null'), 'current-page preference has an in-memory fallback');
ok(enabledSrc.includes('_currentPageContextPermissionMemory'), 'current-page enabled resolver consults the in-memory fallback');
ok(setCurrentSrc.includes('_currentPageContextPermissionMemory = on'), 'every explicit current-page toggle updates in-memory authority first');
ok(src.includes('var _pageContextConversationGeneration = 0'), 'page-context mutations have a conversation generation');
ok(src.includes('var _pageContextPinRevisions = Object.create(null)'), 'page pinning has URL-scoped mutation revisions');
ok(pinSrc.includes('expectedConversationGeneration') && pinSrc.includes('expectedPinRevision'), 'async pin captures both conversation and URL revision guards');
ok(pinSrc.includes("throw new Error('PAGE_CONTEXT_PIN_STALE')"), 'stale async pin completion is explicitly cancellable');
ok(removePinSrc.includes('_invalidatePageContextPin(target)'), 'unpin invalidates an in-flight pin for the same page');
ok(clearSrc.includes('_pageContextConversationGeneration += 1'), 'New Chat invalidates every prior async page-context mutation');
ok(clearSrc.includes('_pageContextPinRevisions = Object.create(null)'), 'New Chat resets URL-scoped pin revisions');
ok(src.includes("err.message === 'PAGE_CONTEXT_PIN_STALE'"), 'stale pin cancellation does not produce a false failure toast');

// ----- Storage-unavailable preference fallback -----
{
let storedValue = null;
let storageThrows = true;
const c = shipped(src, ['_currentPageContextEnabled', '_setCurrentPageContextInTab'], {
  sessionStorage: {
    getItem() { if (storageThrows) throw new Error('blocked'); return storedValue; },
    setItem(_k, v) { if (storageThrows) throw new Error('blocked'); storedValue = v; }
  },
  _CURRENT_PAGE_CONTEXT_PERMISSION_KEY: 'ctx', _currentPageContextPermissionMemory: null,
  _cfg: () => ({ panelCurrentPageContext: true }),
  _currentContextPageUrl: () => 'https://docs.test/A.html',
  _setCurrentPageContextExcluded: () => false,
  _prepareCurrentPageContextItem: () => Promise.resolve({}),
  _renderComposerAttachments() {},
  document: { getElementById: () => null },
});
const enabledFn = c._currentPageContextEnabled, setCurrentFn = c._setCurrentPageContextInTab;
ok(enabledFn() === true, 'storage blocked: site default still initializes current-page context');
setCurrentFn(false);
ok(enabledFn() === false, 'storage blocked: explicit OFF remains effective in memory');
setCurrentFn(false);
ok(enabledFn() === false, 'storage blocked: repeated OFF is idempotent');
setCurrentFn(true);
ok(enabledFn() === true, 'storage blocked: explicit ON remains effective in memory');
setCurrentFn(true);
ok(enabledFn() === true, 'storage blocked: repeated ON is idempotent');
storageThrows = false;
storedValue = 'false';
ok(enabledFn() === false, 'when storage becomes readable, explicit stored tab preference becomes authoritative');
}

// ----- What the tab keeps, when the reader wants something kept and when not -----
{
  const storage = new Map([['ctx-pref','false']]);
  let keeps=true, loads=0, saves=0, deletes=[];
  const load = (value) => () => { loads++; return value; }, save = () => { saves++; };
  const c = shipped(src, ['_syncTabStorage'], {
    sessionStorage: {
      setItem(k,v){ storage.set(k,String(v)); },
      removeItem(k){ storage.delete(k); },
      getItem(k){ return storage.has(k) ? storage.get(k) : null; }
    },
    _OPEN_CHAT_KEY: 'open', _ACTIVE_CONTRIBUTION_REVIEW_KEY: 'given', _ACTIVE_FEEDBACK_REVIEW_KEY: 'review', _tabIsRead: true,
    _CONVERSATION_ID_KEY: 'conv', _TRANSCRIPT_KEY: 'transcript', _DRAFT_KEY: 'ai-assistant-draft', _FEEDBACK_STATE_KEY: 'feedback',
    _TRANSCRIPT_COUNT_KEY: 'ai-assistant-transcript-count',
    _PINNED_PAGE_CONTEXT_KEY: 'pins', _CURRENT_PAGE_CONTEXT_EXCLUSIONS_KEY: 'exclusions',
    _conversationId: 'conv-live',
    _transcript: [], _unkeepAnswerFiles() {}, _answerFileKeys: () => [], _withVersions: (all) => all,
    _persistEnabled: () => keeps,
    _loadPinnedPageContexts: load([{sourceUrl:'A'}]), _loadCurrentPageContextExclusions: load([]),
    _saveTranscript: save, _saveFeedbackState: save, _savePinnedPageContexts: save, _saveCurrentPageContextExclusions: save,
    _ssSet(k,v){ storage.set(k,String(v)); },
    _ssDel(k){ storage.delete(k); deletes.push(k); },
    _renderComposerAttachments() {},
  });
  const sync = c._syncTabStorage;
  sync();
  ok(loads===2 && saves===4, 'something is kept: the pins and the pages left out are read before anything is saved');
  sync();
  ok(saves===8 && deletes.length===0, 'a second time is harmless');
  ok(storage.get('ctx-pref')==='false', 'the choice about the page itself is another one');
  ['pins','exclusions','transcript','open','given','review'].forEach(k=>storage.set(k,'x'));
  keeps=false; sync();
  ok([...storage.keys()].join()==='ctx-pref', 'nothing is kept: all that belongs to the chat leaves the tab, the codes to take something back too');
  // A marker that stays would make the next chat look as if messages were lost.
  ok(deletes.includes('ai-assistant-transcript-count') && deletes.includes('ai-assistant-draft'), 'with the count of its messages and the unsent question');
  keeps=true; c._tabIsRead=false; sync();
  ok(saves===8, 'a page that has not read the chat of the tab does not write over it');
  keeps=false;
  const before=deletes.length; sync();
  ok(deletes.length===before*2 && saves===8, 'a second time is harmless here too');
}

function norm(v){ return String(v || '').split('#')[0].split('?')[0]; }
// ----- Async pin race runtime using the production functions -----
{
let currentUrl = 'https://docs.test/A.html';
let deferredResolve = null;
let renderCount = 0;
let saveCount = 0;
const c = shipped(src, ['_pageContextPinRevision', '_invalidatePageContextPin', '_pinCurrentPageContext'], {
  _pageContextConversationGeneration: 0,
  _pageContextPinRevisions: Object.create(null),
  _pinnedPageContexts: [],
  _PINNED_PAGE_CONTEXT_MAX_ITEMS: 6,
  _currentPageContextCache: null,
  _normalizeContextPageUrl: norm,
  _loadPinnedPageContexts: () => c._pinnedPageContexts,
  _currentContextPageUrl: () => currentUrl,
  _prepareCurrentPageContextItem: () => new Promise(resolve => { deferredResolve = resolve; }),
  _findPinnedPageContext: (url) => c._pinnedPageContexts.find(x=>norm(x.sourceUrl)===norm(url)) || null,
  _sanitizePinnedPageContext(raw) {
    if (!raw || !raw.sourceUrl || !raw.text) return null;
    return { ...raw, id:'page:'+norm(raw.sourceUrl), kind:'page', contextRole:'pinned', sourceUrl:norm(raw.sourceUrl), previewText:raw.text };
  },
  _savePinnedPageContexts() { saveCount++; },
  _renderComposerAttachments() { renderCount++; },
});
const pinFn = c._pinCurrentPageContext;
function preparedA(text='A markdown') { return {name:'A',title:'A',sourceUrl:'https://docs.test/A.html',markdownUrl:'https://docs.test/A.md',text}; }

// Normal completion.
let p = pinFn();
deferredResolve(preparedA());
let result = await p;
ok(result && c._pinnedPageContexts.length === 1, 'async pin: normal completion adds exactly one pin');
ok(saveCount === 1 && renderCount === 1, 'async pin: normal completion saves/renders once');

// Repeated pin is idempotent by URL (replace, never duplicate).
deferredResolve = null;
p = pinFn();
deferredResolve(preparedA('A refreshed'));
await p;
ok(c._pinnedPageContexts.length === 1 && c._pinnedPageContexts[0].text === 'A refreshed', 'async pin: repeated pin refreshes same URL without duplicate');

// In-flight pin invalidated by later remove/unpin revision.
c._pinnedPageContexts = [];
deferredResolve = null;
p = pinFn();
c._invalidatePageContextPin('https://docs.test/A.html');
deferredResolve(preparedA('stale remove race'));
let staleRemove = null;
try { await p; } catch (e) { staleRemove = e; }
ok(staleRemove?.message === 'PAGE_CONTEXT_PIN_STALE' && c._pinnedPageContexts.length === 0, 'async pin: later remove/unpin wins and stale completion cannot resurrect page');

// In-flight pin invalidated by New Chat conversation generation.
deferredResolve = null;
p = pinFn();
c._pageContextConversationGeneration += 1;
c._pageContextPinRevisions = Object.create(null);
c._pinnedPageContexts = [];
deferredResolve(preparedA('stale new chat race'));
let staleChat = null;
try { await p; } catch (e) { staleChat = e; }
ok(staleChat?.message === 'PAGE_CONTEXT_PIN_STALE' && c._pinnedPageContexts.length === 0, 'async pin: New Chat wins and stale completion cannot mutate fresh conversation');

// Latest of two overlapping requests owns the URL revision.
c._pinnedPageContexts = [];
let resolveFirst, resolveSecond;
let call = 0;
c._prepareCurrentPageContextItem = function(){
  call++;
  return new Promise(resolve => { if (call === 1) resolveFirst = resolve; else resolveSecond = resolve; });
};
const first = pinFn();
const second = pinFn();
resolveFirst(preparedA('older'));
resolveSecond(preparedA('newer'));
let firstErr = null;
try { await first; } catch(e) { firstErr = e; }
await second;
ok(firstErr?.message === 'PAGE_CONTEXT_PIN_STALE', 'async pin: overlapping older request is cancelled by newer request');
ok(c._pinnedPageContexts.length === 1 && c._pinnedPageContexts[0].text === 'newer', 'async pin: newest overlapping request is the sole committed snapshot');
}

console.log(`${passed} passed, ${failed} failed`);
if (failed) process.exit(1);
