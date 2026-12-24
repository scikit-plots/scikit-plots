// Run 89 regression: feedback popup owns feedback context only; answer utilities
// are in the menu "More": test_answer_menu.mjs.
import fs from 'node:fs';

const src = fs.readFileSync(process.argv[2], 'utf8');
const css = fs.readFileSync(process.argv[3], 'utf8');
let pass = 0, fail = 0;
function t(name, got, want=true) {
  if (got === want) pass++;
  else { fail++; console.log(`FAIL ${name}\n  got: ${JSON.stringify(got)}\n want: ${JSON.stringify(want)}`); }
}
function extract(name) {
  const i = src.indexOf('function ' + name + '(');
  if (i < 0) throw new Error('not found: ' + name);
  let depth = 0, started = false;
  for (let j = i; j < src.length; j++) {
    if (src[j] === '{') { depth++; started = true; }
    else if (src[j] === '}') {
      depth--;
      if (started && depth === 0) return src.slice(i, j + 1);
    }
  }
  throw new Error('unbalanced: ' + name);
}

const fbk = extract('_buildFbkFloat');
const readBookmarks = extract('_readAnswerBookmarkIds');
const setBookmark = extract('_setAnswerBookmarked');

const detailAt = fbk.indexOf("label: 'Detailed feedback'");
const centerAt = fbk.indexOf("label: 'Feedback center\\u2026'");
const contributeAt = fbk.indexOf("label: 'Contribute this Q&A\\u2026'");
t('feedback popup order is detail -> center -> contribution', detailAt >= 0 && centerAt > detailAt && contributeAt > centerAt);
t('feedback popup no longer owns Bookmark', !fbk.includes('Bookmark answer'));
t('feedback popup no longer owns Home', !fbk.includes("label: 'Home'"));
t('feedback popup no longer owns a nested More control', !fbk.includes('ai-assistant-fbk-more-trigger') && !fbk.includes('ai-assistant-fbk-more-body'));
t('feedback popup still routes to Feedback center', fbk.includes("new CustomEvent('ai-assistant-open-feedback-center'"));
t('the full workspace is named clearly', fbk.includes("ariaLabel: 'Open feedback center for privacy, review, and submission status'") && !fbk.includes('Manage feedback & sharing'));
t('feedback popup still routes to Contribution', fbk.includes("new CustomEvent('ai-assistant-open-contribution'"));

t('bookmark storage remains versioned', src.includes("_ANSWER_BOOKMARKS_KEY = 'ai-assistant-answer-bookmarks-v1'"));
t('bookmark storage remains bounded', src.includes('_ANSWER_BOOKMARKS_MAX = 500'));
t('bookmark reader accepts only marker ids', readBookmarks.includes('/^abm-[0-9a-f]{8}-[0-9a-z]+$/i'));
t('bookmark writer persists ids only', setBookmark.includes('ids: ids') && !setBookmark.includes('answerText') && !setBookmark.includes('questionText'));


t('touch menu items retain larger targets', /@media \(pointer: coarse\)[\s\S]*?bubble-action-more-menu[\s\S]*?min-height:\s*2\.5rem/.test(css));
t('obsolete feedback-specific More CSS is removed', !css.includes('.ai-assistant-fbk-more-trigger') && !css.includes('.ai-assistant-fbk-more-body'));

console.log(`${pass} passed, ${fail} failed`);
if (fail) process.exit(1);
