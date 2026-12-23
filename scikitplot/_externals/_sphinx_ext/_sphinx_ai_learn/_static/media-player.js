/* What happens when a reader plays a file of a record, and when one does not load.
 *
 * A player names every place of its file, and the browser itself goes on to the next one. A picture
 * has one address, so its other places are in data-copies. When no place is left, the page says so.
 */
(() => {
  'use strict';

  function takeCopy(image) {
    const holder = image.closest('[data-copies]');
    const [copy, ...others] = (holder ? holder.dataset.copies : '').split(' ').filter(Boolean);
    if (!copy) return;
    holder.dataset.copies = others.join(' ');
    image.src = copy;
  }

  // `text` is empty while all is well.
  function say(player, text) {
    player.querySelector('[data-player-problem]').textContent = text;
    player.querySelector('[data-player-again]').hidden = !text;
  }

  function report(source) {
    const player = source.closest('[data-player]');
    if (!player || source !== source.parentElement.lastElementChild) return;  // Another place comes next.
    delete player.dataset.started;
    say(player, navigator.onLine === false
      ? 'You are offline, and this file is not on this device.'
      : 'This file could not be loaded. Check your connection.');
  }

  // Such events do not rise from an element to the page, but they pass on the way down to it.
  document.addEventListener('error', ({target}) => {
    if (target.tagName === 'IMG') takeCopy(target);
    else if (target.tagName === 'SOURCE') report(target);
  }, true);
  document.addEventListener('play', ({target}) => {
    const player = target.closest('[data-player]');
    if (player) { player.dataset.started = ''; say(player, ''); }
  }, true);

  document.addEventListener('click', ({target}) => {
    const player = target.closest('[data-player]'), media = player && player.querySelector('video, audio');
    if (!media) return;
    const again = target.closest('[data-player-again]');
    // After a failure a player takes no more orders until it looks for its file again.
    if (again) media.load();
    // The middle of a film does nothing in some browsers until something is loaded.
    if (again || (target.tagName === 'VIDEO' && media.paused && !media.readyState)) media.play().catch(() => { /* It is said above. */ });
  });

  // A picture may have failed before this script ran.
  document.querySelectorAll('[data-copies] img').forEach(image => {
    if (image.complete && !image.naturalWidth) takeCopy(image);
  });
})();
