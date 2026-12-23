/* A video loads after a press.
 *
 * In the place of a player stands a link, `a.sk-player`: `href` leads to the video, `data-frame` is the
 * address of the player. The build writes it (player.py). A press puts the player into its place, starts the
 * video and takes the keyboard along. Before that, nothing is asked from the server of the video.
 *
 *   SK_PLAYER.link({player, href, title, source, style, told})   the same link, for a card that a script adds;
 *       `told`: the name stands above it already and is only heard
 *   SK_PLAYER.stop(node)                                   ends the video in `node`: its link is back
 *
 * There is one player at a time. The one before becomes its link again, so two videos never sound together, and
 * a page with a thousand videos holds one player. The same happens to a player that nobody can see any more,
 * behind a filter, a tab or a closed box: nobody could stop it there. Whoever moves a node with a player in it
 * calls `stop` first, unless it is moved with `moveBefore`: any other move loads the player again.
 *
 * With Ctrl, Shift or the middle button the link opens in a tab, as everywhere. On a page that is read from a
 * disk it is only a link: YouTube refuses a page that does not say where it is (error 153).
 */
(() => {
  'use strict';
  const PARTS = 'http://www.w3.org/2000/svg';
  let stop = () => {}, playing = null;

  function make(tag, name, text) {
    const node = document.createElement(tag);
    node.className = name;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function link({player, href, title, source, style, told}) {
    const node = make('a', 'sk-player'), sign = document.createElementNS(PARTS, 'svg'), path = document.createElementNS(PARTS, 'path');
    for (const [name, value] of [['class', 'sk-player-sign'], ['viewBox', '0 0 24 24'], ['role', 'img'], ['aria-label', 'Play']]) sign.setAttribute(name, value);
    path.setAttribute('d', 'M12 1a11 11 0 1 0 0 22 11 11 0 0 0 0-22zm0 2a9 9 0 1 1 0 18 9 9 0 0 1 0-18zM10 8v8l6-4z');
    sign.append(path);
    const name = make('span', told ? 'sk-player-title sk-player-told' : 'sk-player-title', title || 'Video');
    name.setAttribute('dir', 'auto');
    node.setAttribute('href', href);
    node.setAttribute('data-frame', player);
    if (style) node.setAttribute('style', style);
    node.append(sign, ' ', name, ' ', make('span', 'sk-player-source', `Plays from ${source}`));
    return node;
  }

  function play(from, address) {
    const frame = make('iframe', 'sk-player-frame');
    address.searchParams.set('autoplay', '1');
    frame.setAttribute('title', from.querySelector('.sk-player-title').textContent);
    frame.setAttribute('allow', 'autoplay; encrypted-media; fullscreen; picture-in-picture');
    frame.setAttribute('allowfullscreen', '');
    frame.setAttribute('referrerpolicy', 'strict-origin-when-cross-origin');
    frame.setAttribute('style', from.getAttribute('style') || '');
    frame.setAttribute('src', address.href);
    // A frame that got the keyboard before its page was there keeps it outside of that page.
    frame.addEventListener('load', () => { if (document.activeElement === frame) { frame.blur(); frame.focus(); } });
    stop();
    // A filter and a tab take the box of the player away, which changes its size. A closed <details> keeps the
    // box, but says that it was closed.
    const look = () => { if (!(frame.checkVisibility ? frame.checkVisibility() : frame.getClientRects().length)) stop(); };
    const watch = new ResizeObserver(look);
    playing = frame;
    stop = () => {
      watch.disconnect();
      document.removeEventListener('toggle', look, true);
      frame.replaceWith(from);
      playing = null;
      stop = () => {};
    };
    from.replaceWith(frame);
    watch.observe(frame);
    document.addEventListener('toggle', look, true);
    frame.focus();
  }

  document.addEventListener('click', event => {
    const from = event.target.closest('a.sk-player');
    if (!from || event.defaultPrevented || event.button || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    if (location.protocol === 'file:') return;
    const address = new URL(from.dataset.frame, document.baseURI);
    if (address.protocol !== 'https:') return;
    event.preventDefault();
    play(from, address);
  });

  window.SK_PLAYER = Object.freeze({link, stop: node => { if (playing && node.contains(playing)) stop(); }});
})();
