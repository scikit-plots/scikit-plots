/* A text holds what its reader can see: the rule of _readable.py for the browser. tests/test__readable.py compares the two.
 *
 * window.AI_LEARN_READABLE = {
 *   text(words)   the words without the characters that no screen shows. What a language, an emoji or a flag needs stays
 *   json(value)   the same for every text in an object or a list, as a copy
 *   bare(value)   the letters alone, also where a language needs more. Nobody reads this: it is for the look for a key
 * }
 *
 * A field of AI Learn does it with what is pasted into it, and says so below the field. What is sent, copied or published goes
 * through json() once more, because a record, a kept form or an answer can hold such characters too.
 */
(() => {
  'use strict';
  const UNSEEN = '[\\u0080-\\u009f\\u00ad\\u034f\\u061c\\u115f\\u1160\\u17b4\\u17b5\\u180b-\\u180f\\u200b-\\u200f\\u202a-\\u202e\\u2060-\\u206f\\u3164\\ud800-\\udfff\\ufe00-\\ufe0f\\ufeff\\uffa0\\ufff0-\\ufffb\\u{1bca0}-\\u{1bca3}\\u{1d173}-\\u{1d17a}\\u{e0000}-\\u{e0fff}]';
  const FLAG = '\\u{1f3f4}\\u{e0067}\\u{e0062}(?:\\u{e0065}\\u{e006e}\\u{e0067}|\\u{e0073}\\u{e0063}\\u{e0074}|\\u{e0077}\\u{e006c}\\u{e0073})\\u{e007f}';
  const JOINED = '\\u0600-\\u08ff\\u0900-\\u0dff\\u1000-\\u109f\\u1780-\\u17ff\\u1a00-\\u1cff\\ua800-\\ua8ff\\ua980-\\ua9ff\\uaa60-\\uaa7f\\uabc0-\\uabff\\u{11000}-\\u{11fff}';
  const SPACELESS = '\\u0e00-\\u0eff\\u1000-\\u109f\\u1780-\\u17ff\\u1950-\\u19df\\u1a20-\\u1aaf\\ua9e0-\\ua9ff\\uaa60-\\uaadf';
  const PICTURE = '\\u203c\\u2049\\u2122\\u2139\\u2194-\\u21aa\\u231a-\\u23ff\\u24c2\\u25aa-\\u27bf\\u2934\\u2935\\u2b05-\\u2b55\\u3030\\u303d\\u3297\\u3299\\u{1f000}-\\u{1faff}';
  const NEEDED = [FLAG, '[#*0-9]\\ufe0f\\u20e3', '[\\u00a9\\u00ae][\\ufe0e\\ufe0f]', '[\\u1820-\\u18aa](?:[\\u180b-\\u180d\\u180f][\\u180e\\u200c\\u200d]?|[\\u180e\\u200c\\u200d])',
    '\\u115f\\u1160(?=[\\u11a8-\\u11ff\\ud7cb-\\ud7fb])', '\\u115f[\\u1161-\\u11a7\\ud7b0-\\ud7c6]|[\\u1100-\\u115e\\ua960-\\ua97c]\\u1160',
    `(?!${UNSEEN})[${SPACELESS}]\\u200b`, `(?!${UNSEEN})[${JOINED}][\\u200c\\u200d]`, `[${PICTURE}](?:[\\ufe0e\\ufe0f]\\u200d?|\\u200d)`].join('|');
  const DIRECTION = '[\\u061c\\u200e\\u200f]', RIGHT_TO_LEFT = /[\u0590-\u061b\u061d-\u08ff\ufb1d-\ufdff\ufe70-\ufefc\u{10800}-\u{10fff}\u{1e800}-\u{1efff}]/u, LETTER = /[\p{L}\p{M}\p{N}]/u;
  const ANY = new RegExp(UNSEEN, 'u'), ALL = new RegExp(UNSEEN, 'gu'), ONE_WAY = new RegExp(`(${NEEDED})|${UNSEEN}+`, 'gu');
  const BOTH_WAYS = new RegExp(`(${NEEDED})|(${DIRECTION})${UNSEEN}*|${UNSEEN}+`, 'gu');
  // U+0080 to U+009F as Windows wrote them, and the old line end.
  const WINDOWS = '\u20ac\u0081\u201a\u0192\u201e\n\u2020\u2021\u02c6\u2030\u0160\u2039\u0152\u008d\u017d\u008f\u0090\u2018\u2019\u201c\u201d\u2022\u2013\u2014\u02dc\u2122\u0161\u203a\u0153\u009d\u017e\u0178';

  /** Between two letters a direction mark does nothing. */
  function beside(words, start, end) {
    const before = [...words.slice(Math.max(0, start - 2), start)].at(-1) || '', after = end < words.length ? String.fromCodePoint(words.codePointAt(end)) : '';
    return !(LETTER.test(before) && LETTER.test(after));
  }
  function text(given) {
    if (!ANY.test(given)) return given;
    const words = given.replace(/[\u0080-\u009f]/g, sign => WINDOWS[sign.charCodeAt(0) - 0x80]);
    return !RIGHT_TO_LEFT.test(words) ? words.replace(ONE_WAY, (_, needed) => needed ?? '')
      : words.replace(BOTH_WAYS, (all, needed, mark, at) => needed ?? (mark && beside(words, at, at + all.length) ? mark : ''));
  }
  const each = (value, change) => (typeof value === 'string' ? change(value) : Array.isArray(value) ? value.map(inner => each(inner, change))
    : value && typeof value === 'object' ? Object.fromEntries(Object.entries(value).map(([name, inner]) => [name, each(inner, change)])) : value);
  const json = value => each(value, text), bare = value => each(value, words => words.replace(ALL, ''));

  // The fields ---------------------------------------------------------------------------------

  const lines = new WeakMap(), lettersOf = words => [...words].length;
  /** A field for words that stands in a part of AI Learn. The fields of the theme and of other extensions are theirs. */
  const isOurs = node => (node.tagName === 'TEXTAREA' || (node.tagName === 'INPUT' && ['text', 'search', 'url'].includes(node.type)))
    && Boolean(node.closest('[class^="learn-"], [class*=" learn-"]'));
  /** What a field says about itself: one line below it, which goes with the next change. */
  function tell(field, count) {
    let line = lines.get(field);
    if (!line) {
      if (!count) return;
      line = document.createElement('p');
      line.className = 'learn-field-note'; line.setAttribute('role', 'status');
      (field.closest('label') || field).after(line); lines.set(field, line);
    }
    line.hidden = !count;
    line.textContent = !count ? '' : count === 1 ? '1 character that nobody can see was taken out.' : `${count} characters that nobody can see were taken out.`;
  }
  // The field that has just said what went before it was in there.
  let told = null;
  /**
   * What is pasted or typed is read before it is in the field, and put there as an input of the reader. So Ctrl+Z brings back what
   * stood there. What comes in another way (dropped, or from an older browser) is read after it: `read`.
   */
  function expect(event) {
    const field = event.target, {data, inputType: how} = event;
    if (!data || event.isComposing || !['insertFromPaste', 'insertText', 'insertReplacementText'].includes(how) || !ANY.test(data) || !isOurs(field)) return;
    const before = field.value.slice(0, field.selectionStart ?? 0), whole = text(before + data);
    if (typeof field.selectionStart !== 'number' || whole === before + data || !whole.startsWith(before)) return;
    const next = whole.slice(before.length);
    event.preventDefault();
    told = field;
    if ((next || field.selectionStart !== field.selectionEnd) && !document.execCommand(next ? 'insertText' : 'delete', false, next)) {
      field.setRangeText(next, field.selectionStart, field.selectionEnd, 'end');
      field.dispatchEvent(new Event('input', {bubbles: true}));
    }
    tell(field, lettersOf(data) - lettersOf(next));
    setTimeout(() => { told = null; });
  }
  /** Before any other script reads the field. Whoever writes with a method that joins several keys is not disturbed. */
  function read(event) {
    const field = event.target;
    if (event.isComposing || !isOurs(field)) return;
    const was = field.value, now = text(was);
    // The same text once more: the browser tells that it is in the field, and an input method that it has ended.
    if (field === told && now === was) return;
    if (now !== was) {
      // The caret stays behind the letter where it was.
      const at = document.activeElement === field && typeof field.selectionStart === 'number' ? text(was.slice(0, field.selectionStart)).length : -1;
      field.value = now;
      if (at >= 0) field.setSelectionRange(at, at);
    }
    tell(field, lettersOf(was) - lettersOf(now));
  }
  document.addEventListener('beforeinput', expect, true);
  for (const act of ['input', 'compositionend']) document.addEventListener(act, read, true);

  window.AI_LEARN_READABLE = {text, json, bare};
})();
