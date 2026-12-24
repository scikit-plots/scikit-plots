// A problem looks and sounds like one, and good news does not.
//
// A bare true or false at each call meant "is it an error?". Many calls gave "did it work?":
// a broken ZIP was told in green, one that was read in red.
import fs from 'node:fs';
import { shipped } from './_shipped.mjs';
const src = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
const t = (name, got, want = true) => { if (JSON.stringify(got) === JSON.stringify(want)) { pass++; console.log('ok   ' + name); } else { fail++; console.log(`  FAIL ${name}\n       got  ${JSON.stringify(got)}\n       want ${JSON.stringify(want)}`); } };

/** The arguments of every call of *name*, as written. */
function calls(name, text = src) {
  const found = [];
  for (const { index } of text.matchAll(new RegExp('(?<![\\w.])' + name.replace(/[()?]/g, '\\$&') + '\\(', 'g'))) {
    if (text.slice(0, index).endsWith('function ')) continue;
    let i = index + name.length + 1, depth = 1, quote = '', from = i; const args = [];
    for (; depth; i++) {
      const c = text[i];
      if (quote) { if (c === '\\') i++; else if (c === quote) quote = ''; }
      else if ('\'"`'.includes(c)) quote = c;
      else if ('([{'.includes(c)) depth++;
      else if (')]}'.includes(c)) { if (!--depth) args.push(text.slice(from, i)); }
      else if (c === ',' && depth === 1) { args.push(text.slice(from, i)); from = i + 1; }
    }
    found.push(args.map((one) => one.replace(/\s+/g, ' ').trim()));
  }
  return found;
}
const news = calls('showNotification'), problems = calls('showProblem');
t('the reader of the calls works', calls('say', "say('a, (b', true); say(x ? 'c' : f(1, 2)); function say(z) {}"), [["'a, (b'", 'true'], ["x ? 'c' : f(1, 2)"]]);
t('there are many of both', [news.length > 50, problems.length > 90], [true, true]);
t('news has a text and at most a time', news.filter((args) => args.length > 1 && !(args.length === 2 && /^(\d+|duration)$/.test(args[1]))), []);
t('a problem has a text and nothing else', problems.filter((args) => args.length !== 1), []);
t('nobody goes around the two', calls('_showMessage').map((args) => args[1]).sort(), ['false', 'true']);

// The words tell on which side a message belongs. An exception is named here, with its reason.
const FAILED = /\b(failed|could not|cannot|did not|was not|were blocked|was blocked|blocked|disabled|exceed|Only the first|still being|limited to|limits this)\b/i;
const fine = [
  'Removed from this list. The link itself was not deleted.',            // asked for: the list
  'Removed from this list. Copies you have sent cannot be taken back.',
];
t('no failure among the news', news.map((args) => args[0]).filter((text) => FAILED.test(text) && !fine.some((one) => text.includes(one))), []);
t('no success among the problems', problems.map((args) => args[0]).filter((text) => /\b(is ready|inventory ready|verified|opened with|Saved as|copied\.?'|staged for this turn|deleted\.?')/i.test(text) && !/could not be verified/.test(text)), []);

// Both arrive where they belong.
const told = [];
const page = shipped(src, ['showNotification', 'showProblem'], { _showMessage: (...args) => told.push(args) });
page.showNotification('Done'); page.showNotification('Later', 10000); page.showProblem('Broken', 10000);
t('news, news with a time, a problem', told, [['Done', false, null], ['Later', false, 10000], ['Broken', true]]);

// In part is a problem, too.
const parts = src.slice(src.indexOf("parts.push(skipped + (skipped === 1"));
t('files that are left out are a problem, also when others went along', /^[\s\S]{0,300}?\(skipped \? showProblem : showNotification\)\(parts\.join/.test(parts));
t('a skill with errors or without some sources is one', src.includes("(validationResult.errors.length || skipped ? showProblem : showNotification)('Skill draft generated"));
console.log(`\n${pass} passed, ${fail} failed`); process.exit(fail ? 1 : 0);
