/* How a long list goes on, the same for every list and gallery.
 *
 *   const more = SK_SHOW_MORE({button, count, row, way, size, draw})
 *
 * `way` is one of
 *
 *   press               each press of the button shows the next rows
 *   scroll              they come by themselves, one screen before the reader is at the end
 *   press-then-scroll   by themselves after one press
 *
 * `draw(pressed)` shows the first `more.of(total)` rows and calls `more.drawn(shown, total)`, which writes
 * the button and `count`. It returns the first row that is new, or false when it failed; or a promise of
 * that. `more.first()` goes back to the first rows, for another search or another order.
 *
 * They come `size` at a time. A rest of up to half as many comes along: nobody presses for one more row.
 *
 * Nobody who walks from row to row (`row`, a selector) with the Tab key is overtaken: the button stays the
 * next stop after the last row, so they can also leave the list. How many rows were shown is kept with the
 * page in the history of the browser, so Back leads to the row that the reader left.
 */
(() => {
  'use strict';
  let lists = 0;

  window.SK_SHOW_MORE = ({button, count, row, way, size, draw}) => {
    const name = `list-${lists++}`, kept = () => history.state?.skShown || {};
    const upTo = (limit, total) => (total - limit <= size / 2 ? total : limit);
    const more = {limit: Math.max(size, Number(kept()[name]) || 0), of: total => upTo(more.limit, total), drawn, first};
    let flows = way === 'scroll' || (way === 'press-then-scroll' && more.limit > size), busy = false;

    function keep() {
      if ((kept()[name] || size) === more.limit) return;
      try {
        history.replaceState({...history.state, skShown: {...kept(), [name]: more.limit}}, '');
      } catch { /* Some browsers refuse too many calls. Then Back leads to the first rows, no more is lost. */ }
    }

    // Whoever scrolls on, also with the keys, leaves the focus behind. Whoever walks has it in view.
    function walking() {
      const at = document.activeElement;
      if (!at?.matches(':focus-visible') || !(at === button || at.closest(row))) return false;
      const {top, bottom} = at.getBoundingClientRect();
      return bottom > 0 && top < innerHeight;
    }
    const end = new IntersectionObserver(seen => {
      if (!flows || !seen[seen.length - 1].isIntersecting) return;
      if (walking()) addEventListener('scroll', look, {once: true, passive: true, capture: true}); else next(false);
    }, {rootMargin: '0px 0px 100% 0px'});
    // An observer reports only a change, and the end can still be near: so it starts anew.
    function look() {
      end.unobserve(button);
      if (flows) end.observe(button);
    }

    function drawn(shown, total) {
      button.hidden = shown >= total;
      button.textContent = `Show ${upTo(shown + size, total) - shown} more`;
      count.textContent = upTo(size, total) < total ? `${shown} of ${total} shown` : '';
      look();
    }

    function first() {
      more.limit = size;
      keep();
    }

    async function next(pressed) {
      if (busy) return;
      const before = more.limit;
      let fresh = false;
      busy = true;
      more.limit += size;
      if (pressed) flows = way !== 'press';
      try { fresh = await draw(pressed); } finally {
        busy = false;
        if (fresh === false) {
          flows = false;
          if (more.limit === before + size) more.limit = before;
        }
      }
      keep();
      if (!pressed || !fresh) return;
      const goal = fresh.querySelector('a[href]') || fresh;
      if (goal === fresh) fresh.tabIndex = -1;
      goal.focus({preventScroll: true});
    }

    button.addEventListener('click', () => next(true));
    return more;
  };
})();
