/* A text holds what its reader can see: the rule of _readable.py for the browser. tests/test__readable.py compares the two.
 *
 * window.AI_LEARN_READABLE = {
 *   text(words)   the words without the characters that no screen shows. What a language, an emoji or a flag needs stays
 *   json(value)   the same for every text in an object or a list, as a copy
 * }
 *
 * A field of AI Learn does it with what is pasted into it, and says so below the field. What is sent, copied or published goes
 * through json() once more, because a record, a kept form or an answer can hold such characters too.
 */
(() => {
  'use strict';
  const UNSEEN = '[\\u0080-\\u009f\\u00ad\\u034f\\u061c\\u17b4\\u17b5\\u180b-\\u180f\\u200b-\\u200f\\u202a-\\u202e\\u2060-\\u206f\\u3164\\ud800-\\udfff\\ufe00-\\ufe0f\\ufeff\\uffa0\\ufff0-\\ufffb\\u{1bca0}-\\u{1bca3}\\u{1d173}-\\u{1d17a}\\u{e0000}-\\u{e0fff}]';
  const FLAG = '\\u{1f3f4}\\u{e0067}\\u{e0062}(?:\\u{e0065}\\u{e006e}\\u{e0067}|\\u{e0073}\\u{e0063}\\u{e0074}|\\u{e0077}\\u{e006c}\\u{e0073})\\u{e007f}';
  const NEEDED = '[#*0-9\\u00a9\\u00ae][\\ufe0e\\ufe0f]|[\\u1820-\\u18aa](?:[\\u180b-\\u180d\\u180f][\\u180e\\u200c\\u200d]?|[\\u180e\\u200c\\u200d])'
    + `|(?!${UNSEEN})[\\u0590-\\u{10ffff}](?:[\\ufe0e\\ufe0f][\\u200c\\u200d]?|[\\u200c\\u200d])`;
  const DIRECTION = '[\\u061c\\u200e\\u200f]', RIGHT_TO_LEFT = /[\u0590-\u061b\u061d-\u08ff\ufb1d-\ufdff\ufe70-\ufefc\u{10800}-\u{10fff}\u{1e800}-\u{1efff}]/u;
  const ANY = new RegExp(UNSEEN, 'u'), ONE_WAY = new RegExp(`(${FLAG}|${NEEDED})|${UNSEEN}+`, 'gu');
  const BOTH_WAYS = new RegExp(`(${FLAG}|${NEEDED})|(${DIRECTION})${UNSEEN}*|${UNSEEN}+`, 'gu');

  const text = words => (!ANY.test(words) ? words : RIGHT_TO_LEFT.test(words)
    ? words.replace(BOTH_WAYS, (_, needed, direction) => needed ?? direction ?? '') : words.replace(ONE_WAY, (_, needed) => needed ?? ''));
  const json = value => (typeof value === 'string' ? text(value) : Array.isArray(value) ? value.map(json)
    : value && typeof value === 'object' ? Object.fromEntries(Object.entries(value).map(([name, inner]) => [name, json(inner)])) : value);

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
  /** Before any other script reads the field. Whoever writes with a method that joins several keys is not disturbed. */
  function read(event) {
    const field = event.target;
    if (event.isComposing || !isOurs(field)) return;
    const was = field.value, now = text(was);
    if (now !== was) {
      // The caret stays behind the letter where it was.
      const at = document.activeElement === field && typeof field.selectionStart === 'number' ? text(was.slice(0, field.selectionStart)).length : -1;
      field.value = now;
      if (at >= 0) field.setSelectionRange(at, at);
    }
    tell(field, lettersOf(was) - lettersOf(now));
  }
  for (const act of ['input', 'compositionend']) document.addEventListener(act, read, true);

  window.AI_LEARN_READABLE = {text, json};
})();
