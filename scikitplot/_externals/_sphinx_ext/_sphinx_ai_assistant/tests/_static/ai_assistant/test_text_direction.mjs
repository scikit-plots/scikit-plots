// The direction of a text that a reader or a model wrote. Until 2026-12 nothing
// said it: Arabic, Hebrew and Persian were laid out from left to right.
//
// A browser finds the direction of an element with dir="auto" in its first
// letter, and passes over the parts inside it that have a `dir` of their own.
// So a list, a quote or a table must be the only one that asks: with a `dir` on
// each of its parts the browser finds no letter, and its numbers, its bar and
// its first column stay on the left.
import fs from 'node:fs';
import vm from 'node:vm';
import { shipped } from './_shipped.mjs';

const js = fs.readFileSync(process.argv[2], 'utf8'), css = fs.readFileSync(process.argv[3], 'utf8');
let pass = 0, fail = 0;
function is(name, got, want) { if (JSON.stringify(got) === JSON.stringify(want)) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name + '\n  got  ' + JSON.stringify(got) + '\n  want ' + JSON.stringify(want)); fail++; } }

const c = shipped(js, ['_escapeHtml', '_mdPlain', '_unescapeHtml', '_isOwnPage', '_wholeAddress', '_parseCodeFenceInfo', '_exportCss'], {
  URL, window: {}, location: { href: 'https://docs.example/a.html', origin: 'https://docs.example' }, _pageUrl: () => 'https://docs.example/a.html',
  document: { getElementById: () => null }, _generatedArtifactSafePath: (path) => path,
});
// Its expressions hold single brackets, which extract() would count.
const from = js.indexOf('    function _mdToHtml(');
vm.runInContext(/^ {4}var _MD_FENCE_RE = .*$/m.exec(js)[0] + js.slice(from, js.indexOf('\n    }\n', from) + 7), c);
/** Each tag that says a direction, in its order. */
const said = (text, ...rest) => (c._mdToHtml(text, ...rest).match(/<[^>]* dir="[^"]*"/g) || []).map((tag) => /^<(\w+)/.exec(tag)[1] + ':' + / dir="([^"]*)"/.exec(tag)[1]);

const YES = '\u0646\u0639\u0645';                       // "yes" in Arabic

// ── An answer ───────────────────────────────────────────────────────────────

for (const [name, text, want] of [
  ['a paragraph', YES, ['p:auto']],
  ['each paragraph for itself', YES + '\n\nyes', ['p:auto', 'p:auto']],
  ['a heading', '## ' + YES, ['h2:auto']],
  ['a list, not its items', '- ' + YES + '\n- ROC ' + YES, ['ul:auto']],
  ['a list with space between, not its paragraphs', '1. ' + YES + '\n\n2. ' + YES, ['ol:auto']],
  ['a list, not the one in it', '- ' + YES + '\n  1. ' + YES, ['ul:auto']],
  ['tasks', '- [x] ' + YES, ['ul:auto']],
  ['a quote, not what is in it', '> # ' + YES + '\n> ' + YES + '\n> - ' + YES, ['blockquote:auto']],
  ['a table with its frame, not its cells', '|' + YES + '|b|\n|-|-|\n|1|2|', ['div:auto']],
]) is('asks for its direction: ' + name, said(text), want);

for (const [name, text, want] of [
  ['code in a sentence', '`f(x)` ' + YES, ['p:auto', 'code:ltr']],
  ['a piece of code', '```py\nx\n```', ['pre:ltr']],
  ['a piece of code that is still written', '```py\nx', ['pre:ltr']],
  ['code in a list', '- ' + YES + '\n  ```\n  x\n  ```', ['ul:auto', 'pre:ltr']],
  ['formulas', YES + ' \\(a+b\\)\n\n\\[x\\]', ['p:auto', 'span:ltr', 'p:auto', 'span:ltr']],
  ['an address', YES + ' https://x.example/a/', ['p:auto', 'a:ltr']],
]) is('from left to right: ' + name, said(text), want);

is('the words of a link follow their sentence', said('[' + YES + '](https://x.example/)'), ['p:auto']);
is('a file says the same', said('- ' + YES + ' `x`', '', true), ['ul:auto', 'code:ltr']);

// ── The file with the conversation ──────────────────────────────────────────

const turns = shipped(js, ['_escapeHtml', '_buildConvHtmlString'], {
  navigator: { language: 'en' }, _resourceManifestHtml: () => '', _htmlTimeFmt: () => '', _providerColor: () => '',
  _ratingDisplay: () => ({ emoji: '' }), _mdToHtml: () => '<p dir="auto">x</p>', _buildExportHtmlDoc: (given) => given.turnsHtml,
  _jsonForHtmlRawText: () => '{}',
})._buildConvHtmlString({ session: {}, records: [
  { role: 'user', text: YES }, { role: 'assistant', text: YES, feedback_rating_label: 'helpful', feedback_message: YES + '.' },
] });
is('the question asks for its direction', /<div class="msg__bubble" dir="auto">[^<]+<\/div>/.test(turns), true);
is('the comment of a rating stands for itself', turns.includes('<bdi>' + YES + '.</bdi>'), true);

// ── What the page builds itself ─────────────────────────────────────────────

/** The direction that the function *name* gives to its *variable*. */
const given = (name, variable) => { const at = js.indexOf('function ' + name + '('); return (new RegExp('\\b' + variable + "\\.dir = '(\\w+)';").exec(js.slice(at, js.indexOf('\n    }\n', at))) || [])[1]; };
for (const [name, variable, what] of [
  ['createAIPanel', 'input', 'the question field'], ['_renderBubble', 'questionText', 'the question'], ['_editQuestion', 'field', 'the question while it is changed'],
  ['_makeSectionsCollapsible', 'titleSpan', 'the head of a section'], ['_rebuildFeedbackFormIn', 'ta', 'the comment of a rating'],
  ['_buildDatasetContributionSheet', 'noteInput', 'the note to a contribution'], ['_buildDatasetContributionSheet', 'feedbackNoteInput', 'the note to a rating'],
  ['_offerEarlierChats', 'chip', 'the name of an earlier chat'], ['_buildChatsSheet', 'field', 'the name of a chat while it is changed'],
]) is('asks for its direction: ' + what, given(name, variable), 'auto');
for (const [name, variable, what] of [
  ['_enhanceCodeBlocks', 'wrap', 'the frame of a piece of code'], ['_enhanceCodeBlocks', 'stepEl', 'its number'],
  ['_buildLineNumberedSheet', 'sheet', 'the numbers of its lines'], ['_collapseArtifactPreBlocks', 'head', 'the head of a folded file'],
]) is('from left to right: ' + what, given(name, variable), 'ltr');

// ── The side where something stands ─────────────────────────────────────────

/** The declarations of the first rule that begins with *selector*. */
const rule = (sheet, selector) => sheet.slice(sheet.indexOf('{', sheet.indexOf(selector)) + 1, sheet.indexOf('}', sheet.indexOf(selector)));
/** What names left or right: also "a b c d", when b and d are different. */
const sides = (text) => text.split(';').map((one) => one.replace(/\/\*[^]*?\*\//g, '').trim()).filter((one) => {
  const four = /^(?:margin|padding):\s*(\S+) (\S+) (\S+) (\S+)$/.exec(one);
  return /^(?:margin|padding|border)-(?:left|right)\b/.test(one) || /^text-align:\s*(?:left|right)/.test(one) || (four && four[2] !== four[4]);
});
const answer = '.ai-assistant-panel-bubble--assistant ';
for (const selector of [answer + '.ai-md-ul,', answer + '.ai-md-task > input {', answer + '.ai-md-quote {', answer + '.ai-md-table th,', answer + '.ai-md-table .ai-md-cell--end']) is('panel: ' + selector.slice(answer.length), sides(rule(css, selector)), []);
const file = c._exportCss();
for (const selector of ['\nul,ol{', '\nblockquote{', '\nth{', '.ai-md-cell--end{']) is('file: ' + selector.trim(), sides(rule(file, selector)), []);
is('each line of a question for itself, as in the field', [rule(css, '\n.ai-assistant-panel-user-turn-question {'), rule(file, '.msg--user .msg__bubble{')].map((text) => /unicode-bidi:\s*plaintext/.test(text)), [true, true]);

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
