/* "Was this text helpful?" below each published text of AI Learn.
 *
 * A press keeps the answer in this browser and opens one field for a reason. Sending both
 * to the maintainers is a second press, because what is sent becomes public.
 *
 * An answer belongs to one version of one text. At the first attempt to send it, it gets a
 * random ID, and it keeps that ID until its arrival is confirmed, also when the reader
 * changes the answer meanwhile. The repository holds one file for an ID, so a reply that
 * was lost never makes a reader count twice. A confirmed answer keeps no ID, and no two
 * answers share one: nobody can see that they came from the same reader.
 */
(() => {
  'use strict';
  const ID = /^feedback-[0-9a-f]{48}$/, KEY = 'learn-ai-rating:v1:';
  const QUESTIONS = {'1': 'What helped you?', '-1': 'What was missing or wrong?'};
  const one = (root, selector) => root.querySelector(selector);

  function newId() {
    const bytes = crypto.getRandomValues(new Uint8Array(24));
    return `feedback-${[...bytes].map(byte => byte.toString(16).padStart(2, '0')).join('')}`;
  }

  /** Where this site publishes. Asked when somebody answers, never because a page is read. */
  let asked = null;
  function destination(again = false) {
    if (again || !asked) asked = window.AI_LEARN_STUDIO_STATUS.askPublication();
    return asked;
  }

  function bind(box) {
    const page = box.closest('[data-learn-page]') || one(document, '[data-learn-page]');
    let data = {};
    try { data = JSON.parse(one(page, '.learn-page-data').textContent); } catch { return; }
    const text = {subject_id: data.subject.id, section_id: box.dataset.ratedSection, generation_id: box.dataset.generation};
    const key = KEY + [data.site_id, ...Object.values(text)].join(':');
    const thumbs = [...box.querySelectorAll('[data-rate]')], status = one(box, '[data-rating-status]');
    const say = words => { status.textContent = words; };
    // {rating, reason, id, sent}: `rating` is 0 after the reader took the answer back.
    let answer = null, form = null, sending = false;

    /** What is stored counts: another tab may have changed it. What only this page has stays. */
    function load() {
      if (answer && !answer.stored) return;
      let kept = null;
      try { kept = JSON.parse(localStorage.getItem(key)); } catch { /* Blocked, or damaged. */ }
      answer = [1, 0, -1].includes(kept?.rating) && (!kept.id || ID.test(kept.id)) ? kept : null;
    }
    function keep(next) {
      answer = next && {...next, stored: true};
      try { if (answer) localStorage.setItem(key, JSON.stringify(answer)); else localStorage.removeItem(key); }
      catch { if (answer) answer.stored = false; }
    }
    function show() {
      for (const thumb of thumbs) {
        thumb.setAttribute('aria-pressed', String(Number(thumb.dataset.rate) === answer?.rating));
        if (answer?.sent) thumb.setAttribute('aria-disabled', 'true'); else thumb.removeAttribute('aria-disabled');
      }
    }
    function close() {
      if (!form || form.hidden) return;
      const inside = form.contains(document.activeElement);
      form.hidden = true;
      if (inside) (thumbs.find(thumb => Number(thumb.dataset.rate) === answer?.rating) || thumbs[0]).focus();
    }
    async function open() {
      if (!form) {
        form = one(document, '[data-rating-form]').content.firstElementChild.cloneNode(true);
        form.elements.reason.addEventListener('input', () => keep({...answer, reason: form.elements.reason.value}));
        form.addEventListener('submit', event => { event.preventDefault(); send(); });
        one(form, '[data-rating-later]').addEventListener('click', () => { close(); say('Your answer stays in this browser. Nothing was sent.'); });
        status.before(form);
      }
      one(form, '[data-rating-question]').textContent = QUESTIONS[answer.rating];
      form.elements.reason.value = answer.reason || '';
      form.hidden = false;
      const place = await destination();
      if (form.hidden) return;
      if (place.canPublish === false) refuse();
      else if (place.state === 'test') one(form, '[data-rating-place]').textContent = 'This site is in test mode: nothing is sent.';
      else if (place.repository) one(form, '[data-rating-place]').textContent = `What you send becomes public in ${place.repository} after a review, without your name. Do not write anything private.`;
    }
    function refuse() {
      close();
      say('Thank you. This site cannot receive answers at the moment, so yours stays in this browser.');
    }
    function press(rating) {
      if (sending) return;
      load();
      if (answer?.sent) say('You have already answered this text. Thank you.');
      else if (answer?.rating === rating && form && !form.hidden) {
        // A typed reason and an ID that may be in use are kept for the next answer.
        keep(answer.reason || answer.id ? {...answer, rating: 0} : null);
        close(); say('Your answer is removed.');
      } else { keep({...answer, rating}); say(''); open(); }
      show();
    }
    async function send() {
      load();
      if (sending || answer?.sent || !answer?.rating) return;
      const comment = form.elements.reason.value.replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g, '').trim();
      // Stored before the request leaves: a reload in between still finds the ID.
      keep({...answer, id: answer.id || newId()});
      const {id, rating} = answer, button = one(form, '[type=submit]');
      sending = true; button.setAttribute('aria-disabled', 'true'); say('Sending …');
      try {
        const receipt = await window.AI_LEARN_GENERATION_UI.submitPublication({
          contract: 'learn.publication-request.v1', action: 'feedback', base_revision: data.revision, ...text,
          feedback_id: id, rating, feedback_mode: 'quick', ...(comment ? {comment} : {}),
        });
        if (receipt.mode === 'stub') say('This site is in test mode: nothing was sent.');
        else { keep({rating, sent: new Date().toISOString()}); close(); say('Sent. The maintainers read it before it becomes public. Thank you.'); }
      } catch (error) {
        const refused = error.status >= 400 && error.status < 500 && error.status !== 408;
        if (refused) say(`Not sent. ${error.message}`);
        else if ((await destination(true)).canPublish === false) refuse();
        else say('It is not certain that your answer arrived. Send it again: it counts once.');
      } finally { sending = false; button.removeAttribute('aria-disabled'); show(); }
    }

    for (const thumb of thumbs) thumb.addEventListener('click', () => press(Number(thumb.dataset.rate)));
    load(); show();
    box.hidden = false;
  }
  for (const box of document.querySelectorAll('[data-rating]')) bind(box);
})();
