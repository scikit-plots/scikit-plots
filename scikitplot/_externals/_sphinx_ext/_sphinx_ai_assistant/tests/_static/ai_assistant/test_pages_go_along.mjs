// The pages that go with the questions. The service keeps nothing between two
// questions, so what is not sent with the second question is not known there.
// Every check runs the panel's own functions; a "document" is one load of a
// page in a tab, and the documents of a tab share its storage.
import fs from 'node:fs';
const src = fs.readFileSync(process.argv[2], 'utf8');
let passed = 0, failed = 0;
function eq(got, want, name) {
  const [a, b] = [JSON.stringify(got), JSON.stringify(want)];
  if (a === b) passed++; else { failed++; console.error(`FAIL ${name}\n  got  ${a}\n  want ${b}`); }
}
function extract(name) {
  const at = src.search(new RegExp(`(?:async )?function ${name}\\(`));
  if (at < 0) throw new Error('missing ' + name);
  return src.slice(at, src.indexOf('\n    }\n', at) + 6);
}
const state = src.slice(src.indexOf('    var _CURRENT_PAGE_CONTEXT_PERMISSION_KEY'), src.indexOf('    function _normalizeContextPageUrl('));
const names = ['_normalizeContextPageUrl', '_currentContextPageUrl', '_currentPageContextEnabled',
  '_loadCurrentPageContextExclusions', '_saveCurrentPageContextExclusions', '_isCurrentPageContextExcluded',
  '_setCurrentPageContextExcluded', '_currentPageContextActive', '_setCurrentPageContextInTab',
  '_sanitizePinnedPageContext', '_mergePinnedPageContextSets', '_loadPinnedPageContexts', '_pinnedPagesToKeep', '_savePinnedPagesInTab', '_savePinnedPageContexts',
  '_pageContextPinRevision', '_invalidatePageContextPin', '_findPinnedPageContext', '_removePinnedPageContext',
  '_leavePageOut', '_currentPageContextPlaceholder', '_prepareCurrentPageContextItem', '_pinCurrentPageContext',
  '_contextShelfItems', '_effectivePanelContextLimit', '_assembleDocumentationContextSources',
  '_privacyPrepareDocumentationContext', '_refreshPinnedPageContextShelf'];

const SITE = 'https://docs.test/';
/** One load of *page* in the tab that *storage* belongs to. */
function load(storage, page, { remember = true, cfg = {}, text = 'Text of ' + page, makes = '' } = {}) {
  return new Function('storage', 'page', 'remember', 'cfg', 'text', 'makes', `
    var location = { href: '${SITE}' + page }, window = {}, document = { getElementById: function () { return null; } };
    var sessionStorage = {
      getItem: function (k) { return k in storage ? storage[k] : null; },
      setItem: function (k, v) { storage[k] = String(v); }, removeItem: function (k) { delete storage[k]; } };
    function _ssGet(k) { return sessionStorage.getItem(k); }
    function _ssSet(k, v) { sessionStorage.setItem(k, v); return true; }
    function _ssDel(k) { sessionStorage.removeItem(k); }
    function _persistEnabled() { return remember; }
    function _keepOpenChat() {}
    function _cfg() { return cfg; }
    function _pageUrl() { return location.href; }
    function _currentContextPageTitle() { return page; }
    function getMarkdownUrl() { return location.href.replace('.html', '.md'); }
    function _attachmentLineCount(t) { return t.split('\\n').length; }
    function _privacyPreparePageContext() { return Promise.resolve({ text: text }); }
    function _renderComposerAttachments() {}
    function _getActiveModel() { return null; }
    function _safeInt(v, low, high, other) { v = Number(v); return v >= low && v <= high ? v : other; }
    function _answerKind() { return makes; }
    function _log() {}
    var _composerAttachments = [];
    ${state}
    ${names.map(extract).join('\n')}
    return {
      chips: function () { return _contextShelfItems().map(function (x) { return x.contextRole + ' ' + x.name; }); },
      sent: function (pages) { return _privacyPrepareDocumentationContext(cfg, pages); },
      leaveOut: function (p) { return _leavePageOut('${SITE}' + p); },
      add: function () { return _setCurrentPageContextExcluded(location.href, false); },
      setting: _setCurrentPageContextInTab, pin: _pinCurrentPageContext, refresh: _refreshPinnedPageContextShelf,
      unpin: function (p) { return _removePinnedPageContext('${SITE}' + p); },
    };`)(storage, page, remember, cfg, text, makes);
}
const texts = async (doc, pages) => (await doc.sent(pages)).sources.map(x => x.text);

// -- one page, several questions
{
  const tab = {}, a = load(tab, 'a.html');
  for (const question of ['first', 'second', 'third']) {
    eq(await texts(a), ['Text of a.html'], `the ${question} question has the page`);
    eq(a.chips(), ['current a.html'], `the ${question} question shows it`);
  }
  eq((await a.sent()).text.includes('Text of a.html'), true, 'the text itself is in the request');
  eq(await texts(load(tab, 'a.html')), ['Text of a.html'], 'and after a reload');
  eq(await texts(load(tab, 'b.html')), ['Text of b.html'], 'on another page, that page goes and not the one before');
}
// -- a page that the reader leaves out
{
  const tab = {}, a = load(tab, 'a.html');
  eq([a.leaveOut('a.html'), a.leaveOut('a.html')], [true, false], 'leaving out the same page twice changes nothing');
  eq([a.chips(), await texts(a)], [[], []], 'what is left out is neither shown nor sent');
  eq(await texts(load(tab, 'a.html')), [], 'nor after a reload');
  eq(await texts(load(tab, 'b.html')), ['Text of b.html'], 'other pages still go');
  const again = load(tab, 'a.html#part');
  again.add();
  eq(await texts(again), ['Text of a.html#part'], 'it can be added again, from any place on the page');
}
// -- pins
{
  const tab = {}, a = load(tab, 'a.html');
  await a.pin();
  await a.pin();
  eq([a.chips(), await texts(a)], [['current a.html'], ['Text of a.html']], 'on its own page a pinned page goes once');
  const b = load(tab, 'b.html');
  eq(b.chips(), ['current b.html', 'pinned a.html'], 'elsewhere it goes along');
  for (const question of ['first', 'second']) {
    eq(await texts(b), ['Text of b.html', 'Text of a.html'], `with the ${question} question too`);
  }
  b.leaveOut('b.html');
  eq(await texts(b), ['Text of a.html'], 'it goes also when the page itself is left out');
  b.leaveOut('a.html');
  eq([b.chips(), await texts(b)], [[], []], 'its button unpins it');
  eq(load(tab, 'c.html').chips(), ['current c.html'], 'for good');
}
{
  const tab = {}, a = load(tab, 'a.html');
  await a.pin();
  a.leaveOut('a.html');
  eq([a.chips(), load(tab, 'b.html').chips()], [[], ['current b.html']], 'leaving out a pinned page does not bring its pin back');
}
{
  const tab = {};
  for (let i = 0; i < 6; i++) await load(tab, `p${i}.html`).pin();
  const more = load(tab, 'p6.html');
  eq(await more.pin().then(() => '', e => e.message), 'PINNED_PAGE_CONTEXT_LIMIT', 'the seventh pin is refused');
  eq(more.chips().length, 7, 'and the six stay, with the page itself');
  const forgetful = load({}, 'a.html', { remember: false });
  await forgetful.pin();
  forgetful.refresh();
  eq(forgetful.chips(), ['current a.html'], 'without a memory a pin lasts as long as the page');
}
// -- the setting
{
  const tab = {}, a = load(tab, 'a.html');
  await a.pin();
  const b = load(tab, 'b.html');
  b.leaveOut('b.html');
  b.setting(false);
  eq(load(tab, 'c.html').chips(), ['pinned a.html'], 'switched off, only what is pinned goes');
  load(tab, 'b.html').setting(true);
  eq(load(tab, 'b.html').chips(), ['current b.html', 'pinned a.html'], 'switched on, the page that the reader sees goes');
  eq(load({}, 'a.html', { cfg: { panelCurrentPageContext: false } }).chips(), [], 'a site can switch it off');
}
// -- the rest of an answer gets the pages of its question
{
  const tab = {};
  await load(tab, 'a.html').pin();
  const b = load(tab, 'b.html');
  eq(await texts(b, [SITE + 'a.html']), ['Text of a.html'], 'and not the page that is open now');
  b.leaveOut('b.html');
  eq(await texts(b, [SITE + 'b.html']), ['Text of b.html'], 'also when that page was left out since');
}
// -- a model that makes files, storage that somebody changed, two long pages
{
  eq(await texts(load({}, 'a.html', { makes: 'image' })), [], 'a model that makes files gets no page');
  eq(load({}, 'a.html', { makes: 'image' }).chips(), [], 'and none is shown as if');
  const tab = {
    'ai-assistant-pinned-page-contexts-v1': JSON.stringify({ schemaVersion: 1, items: [
      { sourceUrl: 'javascript:alert(1)', text: 'x', name: 'bad' }, { sourceUrl: SITE + 'ok.html', text: 'y', name: 'ok' }, 7] }),
    'ai-assistant-current-page-context-exclusions-v1': '{"schemaVersion":1,"items":[null,{}]',
  };
  eq(load(tab, 'a.html').chips(), ['current a.html', 'pinned ok'], 'only pages with a web address come back');
  const long = {};
  await load(long, 'a.html', { text: 'A'.repeat(9000) }).pin();
  const both = (await load(long, 'b.html', { text: 'B'.repeat(9000), cfg: { panelContextLimit: 4000 } }).sent()).text;
  eq([both.length <= 4000, /A{1500}/.test(both), /B{1500}/.test(both)], [true, true, true], 'two long pages share the room');
}

console.log(`${passed} passed, ${failed} failed`);
if (failed) process.exit(1);
