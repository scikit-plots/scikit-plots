"""Readers who press whatever comes to hand, in two tabs (``create-form.js``).

``test_create_form_js.py`` asks one question at a time. Here somebody types, chooses, follows links, clears, deletes and takes
back in any order, and after every step the same few things must hold:

1. No word is gone that the reader did not write over, clear or delete. Five forms are kept, so a sixth takes the oldest away.
2. What was cleared or deleted does not come back by itself, and *Undo* brings it back.
3. A page shows what is kept of its form. A reload changes nothing. A wish goes along to another kind, and never with a link.

A walk goes the same way each time. One that fails names its number and its last steps.
"""

from __future__ import annotations

import pytest

from .test_create_form_js import pytestmark, run

__all__ = ["pytestmark"]

WALK = r"""
for (const list of [stored, tabs]) for (const key of Object.keys(list)) delete list[key];
let seed = walk * 7919 + 13, count = 0, here = 'A';
const random = most => { seed = (seed * 1664525 + 1013904223) % 4294967296; return Math.floor(seed / 4294967296 * most); }, pick = list => list[random(list.length)];
const KINDS = Object.keys(pages).filter(kind => kind !== 'section'), P = {}, kindOf = {A: 'video', B: 'topic'}, steps = {A: [], B: []}, log = [];
// Every word is typed once. `may`: words that may be missing now. `gone`: words that must be missing.
const typed = new Set(), may = new Set(), gone = new Set();
const forms = () => JSON.parse(stored[NAME] ?? '{}').forms ?? [], TEXT = '[data-generation-context-prompt]', wordsOf = form => [form?.wish, form?.title, ...Object.values(form?.about ?? {}).map(about => about?.prompt)].filter(Boolean), kept = () => forms().flatMap(wordsOf);
const shown = page => [page.wish(), page.one('[data-form-title]')?.value, page.one(TEXT)?.value].filter(Boolean), theOther = tab => (tab === 'A' ? 'B' : 'A');
const must = (holds, what) => { if (!holds) throw new Error(`walk ${walk}: ${what}\n${log.slice(-15).join('\n')}`); };
// Everything that the page shows is kept, so nothing may change when it is loaded again.
const safe = page => shown(page).every(word => kept().includes(word));
const settle = () => { P[here].leave(); P[theOther(here)].elsewhere(); };
async function load(tab, how) { P[tab].leave(); steps[tab] = []; P[tab] = await open(kindOf[tab], {tab, ...how}); return P[tab]; }
// `all`: also words that were typed over in one place, and that the form still had in another one. Undo brings them, too.
function thrownOut(words, tab, all = words) {
  for (const word of words) { may.add(word); if (!kept().includes(word) && !shown(P[theOther(tab)]).includes(word)) gone.add(word); }
  steps[tab].push({words, all});
}
const ACTS = {
  wish(page) { if (page.wish()) may.add(page.wish()); const word = random(4) ? `w${count += 1}` : ''; page.ask(word); if (word) typed.add(word); return word; },
  title(page) { const field = page.one('[data-form-title]'); if (!field) return null; if (field.value) may.add(field.value); page.type('[data-form-title]', `T${count += 1}`); typed.add(`T${count}`); return `T${count}`; },
  // It waits in its field when a medium is about something else, and an entry can bring another one for the same field.
  text(page) { const field = page.one(TEXT); if (field.value) may.add(field.value); page.type(TEXT, `X${count += 1}`); typed.add(`X${count}`); return `X${count}`; },
  topic(page) { const id = pick(['t1', 't2']); page.topic(id); return id; },
  setting(page) { const field = pick(page.all('[data-form-setting]')); page.set(field.dataset.formSetting, field.type === 'radio' ? field.value : undefined); return field.dataset.formSetting; },
  reader(page) { page.press('[data-form-audience="expert"]'); return ''; },
  async reload(page, tab) { page.leave(); const same = safe(page), before = String(shown(page)), next = await load(tab, {how: 'reload'}); must(!same || String(shown(next)) === before, `the reload changed ${before} to ${shown(next)}`); return ''; },
  back(page) { page.leave(); page.from_memory(); return ''; },
  async kind(page, tab) { page.leave(); const same = safe(page), wish = page.wish(); kindOf[tab] = pick(KINDS); const next = await load(tab); must(!same || next.wish() === wish, `the wish ${wish} did not go along`); return kindOf[tab]; },
  async link(page, tab) {
    const id = pick(['t1', 't2']), next = await load(tab, {link: `mode=topic&id=${id}`}), {about} = next.read(), filled = next.says().startsWith('Filled in');
    must(about.active === 'topic' && String(about.topic_ids) === id, `the link leads to ${JSON.stringify(about)}`); must(!filled || !next.wish(), `the wish ${next.wish()} went along with a link`); return id;
  },
  clear(page, tab) {
    // The title of an entry waits while the tab is on a medium.
    const mine = page.mine(), words = [...new Set([...shown(page), ...wordsOf(mine).filter(word => !may.has(word))])]; page.press('[data-form-clear]'); must(!shown(page).length && !forms().some(form => form.id === mine?.id), `clear left ${shown(page)}`);
    if (page.says().startsWith('The form is empty again')) thrownOut(words, tab, [...words, ...wordsOf(mine)]); return words;
  },
  remove(page, tab) {
    if (!page.left()) return null;
    const before = forms(), mine = page.mine()?.id; page.press('[data-form-delete]'); const now = forms().map(form => form.id), lost = before.filter(form => !now.includes(form.id));
    must(lost.length === 1 && lost[0].id !== mine, `delete took ${lost.length} forms`); thrownOut(wordsOf(lost[0]), tab); return wordsOf(lost[0]);
  },
  undo(page, tab) {
    must(page.undo() === steps[tab].length > 0, 'Undo is there for nothing, or is missing'); if (!page.undo()) return null;
    const {words, all} = steps[tab].pop(), room = forms().length < 20; page.press('[data-form-undo]'); for (const word of all) gone.delete(word); for (const word of words) { must(!room || kept().includes(word), `undo did not bring ${word} back`); } return words;
  },
  open(page) { if (!page.left()) return null; page.reopen(); return shown(page); },
  result(page) { page.sheet.take({wish: `w${count += 1}`}, 'Filled in from a result.'); typed.add(`w${count}`); return `w${count}`; },
  // "Duplicate tab": the second tab begins with what the first one knows.
  async twin() { settle(); P[theOther(here)].leave(); P[here].elsewhere(); tabs.B = {...tabs.A}; P.B = await open(kindOf.B = pick(KINDS), {tab: 'B', how: pick(['reload', 'navigate'])}); steps.B = []; return kindOf.B; },
};
for (const tab of ['A', 'B']) P[tab] = await open(kindOf[tab], {tab});
for (let step = 0; step < 40; step += 1) {
  const tab = pick(['A', 'A', 'B']), act = pick(['wish', 'wish', 'wish', 'wish', 'title', 'text', 'text', 'topic', 'topic', 'setting', 'reader', 'reload', 'back', 'kind', 'link', 'clear', 'clear', 'remove', 'remove', 'undo', 'undo', 'undo', 'open', 'open', 'result', 'twin']);
  // Whoever goes to the other tab leaves this one.
  if (tab !== here) { settle(); here = tab; }
  const what = await ACTS[act](P[tab], tab);
  if (what === null) continue;
  log.push(`${tab} ${act} ${what}`);
  // Sometimes the next press comes before the form was stored.
  if (random(10) < 3) continue;
  settle();
  const all = forms(), words = kept();
  must(all.length <= 25 && new Set(all.map(form => form.id)).size === all.length, `the forms are ${all.map(form => form.id)}`);
  for (const word of typed) if (!words.includes(word)) must(may.has(word), `${word} is lost`);
  for (const word of words) must(!gone.has(word), `${word} is there again`);
  for (const page of Object.values(P)) must(!page.mine() || page.mine().wish === page.wish(), `a page shows ${page.wish()}, and ${page.mine()?.wish} is kept`);
}
"""


@pytest.mark.parametrize("first", range(1, 25, 6))
def test_no_word_is_lost_and_none_comes_back_whatever_somebody_presses(first):
    assert run(f"for (let walk = {first}; walk < {first + 6}; walk += 1) {{ {WALK} }} return 'done';") == "done"
