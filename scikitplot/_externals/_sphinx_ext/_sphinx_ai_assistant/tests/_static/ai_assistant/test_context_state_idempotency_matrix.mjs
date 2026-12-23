// The settings about pages and the conversation when storage is blocked, when
// they are pressed twice, and when a page is pinned while something else happens.
// What goes with a question: test_pages_go_along.mjs.
import fs from 'node:fs';
const src = fs.readFileSync(process.argv[2], 'utf8');
let passed = 0, failed = 0;
function ok(cond, name) { if (cond) passed++; else { failed++; console.error('FAIL ' + name); } }
function extract(name) {
  const i = src.indexOf('function ' + name + '(');
  if (i < 0) throw new Error('missing ' + name);
  let d = 0, started = false;
  for (let j = i; j < src.length; j++) {
    if (src[j] === '{') { d++; started = true; }
    else if (src[j] === '}') { d--; if (started && d === 0) return src.slice(i, j + 1); }
  }
  throw new Error('unbalanced ' + name);
}

const enabledSrc = extract('_currentPageContextEnabled');
const setCurrentSrc = extract('_setCurrentPageContextInTab');
const pinRevisionSrc = extract('_pageContextPinRevision');
const invalidatePinSrc = extract('_invalidatePageContextPin');
const pinSrc = extract('_pinCurrentPageContext');
const removePinSrc = extract('_removePinnedPageContext');
const clearSrc = extract('clearConversation');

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
var sessionStorage = {
  getItem() { if (storageThrows) throw new Error('blocked'); return storedValue; },
  setItem(_k, v) { if (storageThrows) throw new Error('blocked'); storedValue = v; }
};
var _CURRENT_PAGE_CONTEXT_PERMISSION_KEY = 'ctx';
var _currentPageContextPermissionMemory = null;
function _cfg(){ return { panelCurrentPageContext: true }; }
function _currentContextPageUrl(){ return 'https://docs.test/A.html'; }
function _setCurrentPageContextExcluded(){ return false; }
function _prepareCurrentPageContextItem(){ return Promise.resolve({}); }
function _renderComposerAttachments(){}
var document = { getElementById(){ return null; } };
const enabledFn = eval('(' + enabledSrc + ')');
const setCurrentFn = eval('(' + setCurrentSrc + ')');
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

// ----- Remember ON/OFF authority and idempotency -----
{
  const rememberSrc = extract('_setRememberConversationInTab');
  const storage = new Map([['ctx-pref','false']]);
  var sessionStorage = {
    setItem(k,v){ storage.set(k,String(v)); },
    removeItem(k){ storage.delete(k); },
    getItem(k){ return storage.has(k) ? storage.get(k) : null; }
  };
  var _TRANSCRIPT_PERSIST_PERMISSION_KEY = 'remember-pref';
  var _CONVERSATION_ID_KEY='conv';
  var _TRANSCRIPT_KEY='transcript', _DRAFT_KEY = 'ai-assistant-draft', _FEEDBACK_STATE_KEY = 'feedback';
  var _TRANSCRIPT_COUNT_KEY = 'ai-assistant-transcript-count';
  var _PINNED_PAGE_CONTEXT_KEY='pins', _CURRENT_PAGE_CONTEXT_EXCLUSIONS_KEY='exclusions';
  var _conversationId='conv-live';
  let loads=0, saves=0, deletes=[];
  function _cfg(){ return {panelPersist:true}; }
  function _loadPinnedPageContexts(){ loads++; return [{sourceUrl:'A'}]; }
  function _loadCurrentPageContextExclusions(){ loads++; return []; }
  function _saveTranscript(){ saves++; }
  const _transcript = []; function _unkeepAnswerFiles(){} function _answerFileKeys(){ return []; } function _withVersions(all){ return all; }
  function _saveFeedbackState(){ saves++; }
  function _savePinnedPageContexts(){ saves++; }
  function _saveCurrentPageContextExclusions(){ saves++; }
  function _ssSet(k,v){ storage.set(k,String(v)); }
  function _ssDel(k){ storage.delete(k); deletes.push(k); }
  var document={getElementById(){return null;}};
  function _renderComposerAttachments(){}
  const setRememberFn=eval('('+rememberSrc+')');
  setRememberFn(true);
  ok(storage.get('remember-pref')==='true', 'Remember OFF→ON stores explicit ON permission');
  ok(loads===2 && saves===4, 'Remember ON reads the pins and the pages left out before it saves');
  ok(storage.get('ctx-pref')==='false', 'Remember toggle does not mutate independent current-page ON/OFF preference');
  const savesAfterFirstOn=saves;
  setRememberFn(true);
  ok(storage.get('remember-pref')==='true' && saves===savesAfterFirstOn+4, 'repeated Remember ON is state-idempotent and safely refreshes persistence');
  setRememberFn(false);
  ok(storage.get('remember-pref')==='false', 'Remember ON→OFF stores explicit OFF permission');
  ok(!storage.has('pins') && !storage.has('exclusions'), 'Remember OFF removes the pins and the pages left out');
  ok(storage.get('ctx-pref')==='false', 'Remember OFF leaves current-page preference untouched');
  const deleteCount=deletes.length;
  setRememberFn(false);
  // Eight: the unsent question goes too. The transcript integrity marker is pruned with the
  // transcript it describes. A marker left behind would make the next restore
  // compare a fresh conversation against a stale expected length and report a
  // shortfall that never happened.
  ok(storage.get('remember-pref')==='false' && deletes.length===deleteCount+8 && deletes.includes('ai-assistant-draft'), 'repeated Remember OFF remains state-idempotent while pruning persisted conversation state');
  ok(deletes.includes('ai-assistant-transcript-count'), 'the transcript integrity marker is pruned alongside the transcript');
  setRememberFn(true);
  ok(storage.get('remember-pref')==='true', 'Remember OFF→ON can be re-enabled after repeated OFF without corrupting control state');
}

function norm(v){ return String(v || '').split('#')[0].split('?')[0]; }
// ----- Async pin race runtime using the production functions -----
{
var _pageContextConversationGeneration = 0;
var _pageContextPinRevisions = Object.create(null);
var _pinnedPageContexts = [];
var _PINNED_PAGE_CONTEXT_MAX_ITEMS = 6;
var _currentPageContextCache = null;
let currentUrl = 'https://docs.test/A.html';
let deferredResolve = null;
let renderCount = 0;
let saveCount = 0;
function _normalizeContextPageUrl(v){ return norm(v); }
function _loadPinnedPageContexts(){ return _pinnedPageContexts; }
function _currentContextPageUrl(){ return currentUrl; }
function _prepareCurrentPageContextItem(){ return new Promise(resolve => { deferredResolve = resolve; }); }
function _findPinnedPageContext(url){ return _pinnedPageContexts.find(x=>norm(x.sourceUrl)===norm(url)) || null; }
function _sanitizePinnedPageContext(raw){
  if (!raw || !raw.sourceUrl || !raw.text) return null;
  return { ...raw, id:'page:'+norm(raw.sourceUrl), kind:'page', contextRole:'pinned', sourceUrl:norm(raw.sourceUrl), previewText:raw.text };
}
function _savePinnedPageContexts(){ saveCount++; }
function _renderComposerAttachments(){ renderCount++; }
const _pageContextPinRevision = eval('(' + pinRevisionSrc + ')');
const _invalidatePageContextPin = eval('(' + invalidatePinSrc + ')');
const pinFn = eval('(async ' + pinSrc + ')');
function preparedA(text='A markdown') { return {name:'A',title:'A',sourceUrl:'https://docs.test/A.html',markdownUrl:'https://docs.test/A.md',text}; }

// Normal completion.
let p = pinFn();
deferredResolve(preparedA());
let result = await p;
ok(result && _pinnedPageContexts.length === 1, 'async pin: normal completion adds exactly one pin');
ok(saveCount === 1 && renderCount === 1, 'async pin: normal completion saves/renders once');

// Repeated pin is idempotent by URL (replace, never duplicate).
deferredResolve = null;
p = pinFn();
deferredResolve(preparedA('A refreshed'));
await p;
ok(_pinnedPageContexts.length === 1 && _pinnedPageContexts[0].text === 'A refreshed', 'async pin: repeated pin refreshes same URL without duplicate');

// In-flight pin invalidated by later remove/unpin revision.
_pinnedPageContexts = [];
deferredResolve = null;
p = pinFn();
_invalidatePageContextPin('https://docs.test/A.html');
deferredResolve(preparedA('stale remove race'));
let staleRemove = null;
try { await p; } catch (e) { staleRemove = e; }
ok(staleRemove?.message === 'PAGE_CONTEXT_PIN_STALE' && _pinnedPageContexts.length === 0, 'async pin: later remove/unpin wins and stale completion cannot resurrect page');

// In-flight pin invalidated by New Chat conversation generation.
deferredResolve = null;
p = pinFn();
_pageContextConversationGeneration += 1;
_pageContextPinRevisions = Object.create(null);
_pinnedPageContexts = [];
deferredResolve(preparedA('stale new chat race'));
let staleChat = null;
try { await p; } catch (e) { staleChat = e; }
ok(staleChat?.message === 'PAGE_CONTEXT_PIN_STALE' && _pinnedPageContexts.length === 0, 'async pin: New Chat wins and stale completion cannot mutate fresh conversation');

// Latest of two overlapping requests owns the URL revision.
_pinnedPageContexts = [];
let resolveFirst, resolveSecond;
let call = 0;
_prepareCurrentPageContextItem = function(){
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
ok(_pinnedPageContexts.length === 1 && _pinnedPageContexts[0].text === 'newer', 'async pin: newest overlapping request is the sole committed snapshot');
}

console.log(`${passed} passed, ${failed} failed`);
if (failed) process.exit(1);
