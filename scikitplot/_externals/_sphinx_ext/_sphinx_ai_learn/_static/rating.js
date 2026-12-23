/* "Was This Helpful?" below each published text of AI Learn.
 *
 * One press on a thumb sends that answer. The arrow opens a form with eleven faces, a text
 * and a name, and sends them together. The maintainers read what arrives before it becomes
 * public and counts.
 *
 * A reader counts once. An attempt has a random ID from before it leaves until its arrival
 * is confirmed, also over a reload and when the reader changes the answer meanwhile. The
 * repository holds one file for an ID, so a reply that was lost does no harm. After an
 * answer arrived its reader can still say why, once: that text carries no second vote. A
 * confirmed answer keeps no ID, and no two share one: nobody can see that they came from
 * the same reader.
 */
(() => {
  'use strict';
  const ID = /^feedback-[0-9a-f]{48}$/, KEY = 'learn-ai-rating:v1:';
  const ANSWERED = 'You have already answered this text. Thank you.';
  const UNCERTAIN = 'It is not certain that your answer arrived. Send it again: it counts once.';
  // What the arrow offers after an answer, and what it asks: for a bad, a neutral and a good one.
  const WHY = {'-1': ['Say what was wrong…', 'What was wrong or missing?'], '0': ['Say why…', 'What should the maintainers know?'], '1': ['Say what helped…', 'What helped you?']};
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
    try { data = JSON.parse(one(page, '.learn-page-data').textContent); } catch { box.hidden = true; return; }
    const text = {subject_id: data.subject.id, section_id: box.dataset.ratedSection, generation_id: box.dataset.generation};
    const key = KEY + [data.site_id, ...Object.values(text)].join(':');
    const thumbs = [...box.querySelectorAll('[data-rate]')], more = one(box, '[data-rating-more]'), status = one(box, '[data-rating-status]');
    const say = words => { status.textContent = words; };
    // What this browser knows: {rating, sent, told, id, reason}. `sent` is when the answer was confirmed, `told` that its
    // text was, too. `id` belongs to an attempt without a reply, `reason` is typed and not sent.
    let answer = {}, form = null, face = null, sending = false;

    /** What is stored counts: another tab may have changed it. What only this page has stays. */
    function load() {
      if (answer.unstored) return;
      let kept = null;
      try { kept = JSON.parse(localStorage.getItem(key)); } catch { /* Blocked, or damaged. */ }
      const whole = kept && (kept.rating === undefined || (Number.isInteger(kept.rating) && Math.abs(kept.rating) <= 5)) && (!kept.id || ID.test(kept.id));
      answer = whole ? kept : {};
    }
    function keep(next) {
      answer = {...next};
      delete answer.unstored;
      try { if (Object.keys(answer).length) localStorage.setItem(key, JSON.stringify(answer)); else localStorage.removeItem(key); }
      catch { answer.unstored = true; }
    }
    function show() {
      const pressed = answer.sent || answer.id ? Math.sign(answer.rating) : 0;
      for (const thumb of thumbs) {
        thumb.setAttribute('aria-pressed', String(Number(thumb.dataset.rate) === pressed));
        thumb.setAttribute('aria-disabled', String(sending || Boolean(answer.sent)));
      }
      const adds = Boolean(answer.sent && !answer.told), word = adds ? WHY[Math.sign(answer.rating)][0] : 'Details';
      one(more, '.learn-rating-word').textContent = word;
      more.setAttribute('aria-label', word);
      more.toggleAttribute('data-why', adds);
      more.setAttribute('aria-disabled', String(sending || Boolean(answer.told)));
    }

    function close() {
      if (!form || form.hidden) return;
      const inside = form.contains(document.activeElement);
      form.hidden = true;
      more.setAttribute('aria-expanded', 'false');
      if (inside) more.focus();
    }
    function choose(value) {
      face = value;
      for (const button of form.querySelectorAll('[data-rating-face]')) button.setAttribute('aria-pressed', String(Number(button.dataset.ratingFace) === face));
    }
    async function open() {
      if (!form) {
        form = one(document, '[data-rating-form]').content.firstElementChild.cloneNode(true);
        form.elements.comment.addEventListener('input', () => keep({...answer, reason: form.elements.comment.value}));
        when(form, 'submit', submit);
        for (const button of form.querySelectorAll('[data-rating-face]')) button.addEventListener('click', () => { choose(Number(button.dataset.ratingFace)); say(''); });
        status.before(form);
      }
      const faces = one(form, '.learn-rating-faces');
      faces.hidden = Boolean(answer.sent);
      one(form, '[data-rating-ask]').textContent = answer.sent ? WHY[Math.sign(answer.rating)][1] : 'Optional details';
      form.elements.comment.value = answer.reason || '';
      if (answer.sent) form.elements.comment.placeholder = '';
      form.hidden = false;
      more.setAttribute('aria-expanded', 'true');
      say('');
      (answer.sent ? form.elements.comment : faces.children[5]).focus();
      const place = await destination();
      if (form.hidden) return;
      if (place.canPublish === false) refuse();
      else if (place.state === 'test') say('This site is in test mode: nothing is sent.');
      else if (place.repository) one(form, '[data-rating-place]').textContent = ` in ${place.repository}`;
    }
    function refuse() {
      close();
      say('This site cannot receive answers at the moment. Nothing was sent.');
    }

    function submit() {
      const {comment, credit} = form.elements, words = comment.value.replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g, '').trim();
      if (!answer.sent && face === null) { say('Choose a face first.'); one(form, '[data-rating-face]').focus(); return; }
      if (answer.sent && !words) { say('Write something first.'); comment.focus(); return; }
      let name = '';
      try { name = window.AI_LEARN_GENERATION_UI.normalizePublicationCredit(credit.value); } catch (error) { say(error.message); credit.focus(); return; }
      send({rating: answer.sent ? 0 : face, feedback_mode: 'detailed', ...(words ? {comment: words} : {}), ...(name ? {contributor: {display_name: name}} : {})});
    }
    async function send(fields) {
      const before = answer, adds = Boolean(answer.sent);
      // Stored before the request leaves: a reload in between still finds the ID.
      keep({...answer, ...(adds ? {} : {rating: fields.rating}), id: answer.id || newId()});
      sending = true; show(); say('Sending …');
      try {
        const receipt = await window.AI_LEARN_GENERATION_UI.submitPublication({
          contract: 'learn.publication-request.v1', action: 'feedback', base_revision: data.revision, ...text, feedback_id: answer.id, ...fields,
        });
        if (receipt.mode === 'stub') { keep(before); say('This site is in test mode: nothing was sent.'); }
        else {
          keep({rating: adds ? before.rating : fields.rating, sent: before.sent || new Date().toISOString(), ...(fields.comment ? {told: true} : {})});
          close();
          say(adds ? 'Sent. Thank you. The maintainers read it before it becomes public.' : 'Sent. Thank you. It counts here after the maintainers have read it.');
        }
      } catch (error) {
        // A refusal is certain: nothing was stored. An ID from an earlier attempt stays.
        if (error.status >= 400 && error.status < 500 && error.status !== 408) { keep({...before, ...(answer.reason ? {reason: answer.reason} : {})}); say(`Not sent. ${error.message}`); }
        else if ((await destination(true)).canPublish === false) { keep(before); refuse(); }
        else say(UNCERTAIN);
      } finally { sending = false; show(); }
    }

    /** What a press does. Nothing starts while an answer is on its way. */
    function when(node, type, work) {
      node.addEventListener(type, event => { event.preventDefault(); if (sending) return; load(); show(); work(); });
    }
    for (const thumb of thumbs) when(thumb, 'click', () => {
      const rating = Number(thumb.dataset.rate);
      if (answer.sent) say(ANSWERED);
      else if (answer.reason?.trim()) {
        // A press sends the rating alone, so it would throw a typed text away.
        if (!form || form.hidden) open();
        choose(rating);
        say('You have typed a text. Press “Send feedback” to send it with this rating.');
      } else send({rating, feedback_mode: 'quick'});
    });
    when(more, 'click', () => { if (form && !form.hidden) close(); else if (answer.told) say(ANSWERED); else open(); });
    load(); show();
    if (answer.id) say(UNCERTAIN);
  }
  for (const box of document.querySelectorAll('[data-rating]')) bind(box);
})();
