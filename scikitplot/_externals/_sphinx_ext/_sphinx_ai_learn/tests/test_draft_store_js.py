"""The store of private drafts keeps every generated result.

``draft-store.js`` runs in Node beside a small IndexedDB stand-in: the disk is a
plain object that several "tabs" share, transactions run one after the other, as
in a browser, and a switch makes the disk fail. The studio on top of the store is
tested in a real browser (``tools/maint_tools/docs_stack_ui_data/cases/learn.json``).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

STORE = Path(__file__).resolve().parents[1] / "_static" / "draft-store.js"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

HARNESS = r"""
const fs = require('fs'), vm = require('vm');
const source = fs.readFileSync(process.argv[1], 'utf8');
const disk = {rows: null, broken: false};
const later = work => { const r = {}; setImmediate(() => { try { r.result = work(); r.onsuccess && r.onsuccess(); }
  catch (e) { r.error = e; r.onerror && r.onerror(); } }); return r; };
const wait = ms => new Promise(r => setTimeout(r, ms));
let last = Promise.resolve();                       // one transaction after the other
const database = () => ({
  createObjectStore: () => { disk.rows = {}; return {createIndex() {}}; }, close() {},
  transaction: (name, mode) => {
    const before = last, copy = {}; let open = 0, began = false, release, t;
    last = new Promise(r => { release = r; });
    const ask = work => { const r = {}; open += 1; before.then(() => {
      if (!began) { began = true; Object.assign(copy, disk.rows); }
      setImmediate(() => { try { r.result = work(); r.onsuccess && r.onsuccess(); } catch (e) { r.error = e; r.onerror && r.onerror(); }
        open -= 1; setTimeout(() => { if (open || t.done) return; t.done = true;
          if (disk.broken && mode) { t.error = new Error('QuotaExceededError'); t.onabort && t.onabort(); }
          else { if (mode) disk.rows = {...copy}; t.oncomplete && t.oncomplete(); }
          release(); }, 2); }); }); return r; };
    const clone = v => v && JSON.parse(JSON.stringify(v));
    t = {objectStore: () => ({
      index: () => ({getAll: scope => ask(() => Object.values(copy).filter(r => r.scope === scope).map(clone))}),
      get: id => ask(() => clone(copy[id])), put: row => ask(() => { copy[row.id] = clone(row); }), delete: id => ask(() => { delete copy[id]; })})};
    return t;
  }});
const channels = [];
class BroadcastChannel { constructor() { this.f = []; channels.push(this); } addEventListener(_, f) { this.f.push(f); }
  postMessage(data) { for (const c of channels) if (c !== this) setImmediate(() => c.f.forEach(f => f({data}))); } }
let clock = 1e12;
class Clock extends Date { constructor(...a) { super(...(a.length ? a : [clock])); } static now() { return clock; } }
const old = {};
const localStorage = new Proxy(old, {get: (_, k) => ({getItem: n => old[n] ?? null, removeItem: n => { delete old[n]; }})[k]});
const tab = ({idb = true, channel = true} = {}) => {
  const window = {}, ctx = {window, Map, Set, Promise, JSON, Object, Array, String, Number, Boolean, Math, Error, Date: Clock, localStorage, crypto: globalThis.crypto};
  if (channel) ctx.BroadcastChannel = BroadcastChannel;
  if (idb) ctx.indexedDB = {open: () => { const r = later(() => { r.result = database(); if (!disk.rows) r.onupgradeneeded(); return r.result; }); return r; }};
  ctx.globalThis = ctx; vm.createContext(ctx); vm.runInContext(source, ctx); return window.AI_LEARN_DRAFTS;
};
const brief = rows => rows.map(r => [r.title, r.version, r.state, r.stored]);
const make = (store, title, request = 'same', more = {}) => store.add({title, draft: {title}, request, base_revision: 'r1', ...more});
(async () => { const out = await (async () => { STORY })(); process.stdout.write(JSON.stringify(out)); })().catch(e => { console.error(e); process.exit(1); });
"""


def run(story):
    done = subprocess.run([NODE, "-e", HARNESS.replace("STORY", story), str(STORE)],
                          capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_a_second_result_is_a_second_entry_and_both_survive_a_reload():
    assert run("""
      const s = tab().open('site:topic'); await s.ready;
      await make(s, 'one'); await make(s, 'two'); await make(s, 'other', 'else');
      const again = tab().open('site:topic'); await again.ready;
      return brief(again.rows());
    """) == [["other", 1, "draft", True], ["two", 2, "draft", True], ["one", 1, "draft", True]]


def test_each_studio_and_each_site_has_its_own_drafts():
    assert run("""
      const all = tab(), a = all.open('site:topic'), b = all.open('site:skill');
      await make(a, 'one'); await b.ready; return [brief(a.rows()).length, b.rows().length];
    """) == [1, 0]


def test_two_tabs_add_and_see_each_other():
    # Both write at the same moment; the numbers still differ and nothing is lost.
    out = run("""
      const a = tab().open('s'), b = tab().open('s'); await a.ready; await b.ready;
      let told = 0; a.onChange(() => { told += 1; });
      await Promise.all([make(a, 'from a'), make(b, 'from b')]); await wait(60);
      return {a: brief(a.rows()), b: brief(b.rows()), told: told > 0};
    """)
    assert out["a"] == out["b"]
    assert sorted(row[0] for row in out["a"]) == ["from a", "from b"]
    assert sorted(row[1] for row in out["a"]) == [1, 2]
    assert out["told"]


def test_the_newest_is_first_even_when_the_clock_goes_back():
    assert run("""
      const s = tab().open('s'); await make(s, 'first'); clock -= 1e9; await make(s, 'second');
      const again = tab().open('s'); await again.ready; return brief(again.rows()).map(r => r[0]);
    """) == ["second", "first"]


@pytest.mark.parametrize("broken", ["idb: false", "idb: true"])
def test_without_storage_the_result_stays_on_the_page_and_says_so(broken):
    assert run(f"""
      const s = tab({{{broken}}}).open('s'); await s.ready; disk.broken = true;
      const row = await make(s, 'one'); await make(s, 'two');
      const kept = brief(s.rows()); await s.update(row.id, {{state: 'archived'}}); const archived = brief(s.rows());
      await s.remove(row.id); return {{stored: row.stored, full: row.full, kept, archived, left: brief(s.rows())}};
    """) == {
        "stored": False, "full": False,
        "kept": [["two", 2, "draft", False], ["one", 1, "draft", False]],
        "archived": [["two", 2, "draft", False], ["one", 1, "archived", False]],
        "left": [["two", 2, "draft", False]],
    }


def test_a_result_that_could_not_be_stored_survives_news_from_another_tab():
    assert run("""
      const a = tab().open('s'), b = tab().open('s'); await a.ready; await b.ready;
      disk.broken = true; await make(a, 'only here'); disk.broken = false;
      await make(b, 'stored'); await wait(60); return a.rows().map(r => r.title).sort();
    """) == ["only here", "stored"]


def test_a_full_studio_drops_nothing_and_says_that_it_is_full():
    out = run("""
      const all = tab(), s = all.open('s'); await s.ready;
      disk.rows = {}; for (let i = 1; i <= all.MAX_ROWS; i += 1) disk.rows['r' + i] = {contract: 'learn.local-draft.v1', id: 'r' + i, scope: 's', order: i, state: 'draft', draft: {}};
      const row = await make(s, 'one more');
      return {stored: row.stored, full: row.full, disk: Object.keys(disk.rows).length, max: all.MAX_ROWS};
    """)
    assert out == {"stored": False, "full": True, "disk": out["max"], "max": out["max"]}


def test_a_very_large_draft_is_kept_on_the_page_only():
    assert run("""
      const s = tab().open('s'); const row = await s.add({title: 'big', draft: {t: 'x'.repeat(1100000)}});
      return [row.stored, Object.keys(disk.rows || {}).length, s.rows().length];
    """) == [False, 0, 1]


def test_the_same_settings_are_found_unless_archived():
    assert run("""
      const s = tab().open('s'); const one = await make(s, 'one', 'A'); const two = await make(s, 'two', 'A');
      const found = [s.same('A').title, s.same('B')];
      await s.update(two.id, {state: 'archived'}); found.push(s.same('A').title);
      await s.update(one.id, {state: 'archived'}); found.push(s.same('A')); return found;
    """) == ["two", None, "one", None]


def test_a_change_is_stored_and_only_known_fields_change():
    assert run("""
      const s = tab().open('s'); const one = await make(s, 'one');
      await s.update(one.id, {state: 'sent', message: 'Queued', title: 'x', draft: null}); await s.update(one.id, {state: 'nonsense'});
      const row = disk.rows[one.id]; return [row.state, row.message, row.title, row.draft, 'stored' in row];
    """) == ["sent", "Queued", "one", {"title": "one"}, False]


def test_a_deleted_draft_does_not_come_back():
    # The second tab hears nothing of the deletion (no channel) and then changes the draft.
    assert run("""
      const a = tab().open('s'), one = await make(a, 'one'); const b = tab({channel: false}).open('s'); await b.ready;
      const gone = await a.remove(one.id); const changed = await b.update(one.id, {state: 'archived'});
      return [gone, changed, Object.keys(disk.rows).length, b.rows().length];
    """) == [True, False, 0, 0]


def test_a_deletion_that_fails_is_not_claimed():
    assert run("""
      const s = tab().open('s'), one = await make(s, 'one'); disk.broken = true;
      return [await s.remove(one.id), s.rows().length, await s.update(one.id, {state: 'archived'}), s.rows()[0].state];
    """) == [False, 1, False, "draft"]


def test_entries_of_an_unknown_kind_are_left_alone():
    assert run("""
      const s = tab().open('s'); await make(s, 'one');
      disk.rows.new_ = {contract: 'learn.local-draft.v9', id: 'new_', scope: 's', order: 9, state: 'draft', draft: {}};
      disk.rows.bad = {contract: 'learn.local-draft.v1', id: 'bad', scope: 's', order: 'x', state: 'draft', draft: {}};
      const again = tab().open('s'); await again.ready; await make(again, 'two');
      return [again.rows().map(r => r.title), Object.keys(disk.rows).length];
    """) == [["two", "one"], 4]


def test_an_edit_does_not_overwrite_the_edit_of_another_tab():
    out = run("""
      const a = tab().open('s'), one = await make(a, 'one'); const b = tab().open('s'); await b.ready;
      const mine = {title: 'mine'}, first = await a.update(one.id, {draft: {title: 'theirs'}, was: one.draft}); await wait(40);
      const second = await b.update(one.id, {draft: mine, was: one.draft});
      return {first, second, title: disk.rows[one.id].title, seen: b.rows()[0].draft};
    """)
    assert out == {"first": True, "second": False, "title": "theirs", "seen": {"title": "theirs"}}


def test_a_change_of_state_keeps_the_newer_text_of_another_tab():
    # The second tab hears nothing of the edit and marks the draft as sent.
    assert run("""
      const a = tab().open('s'), one = await make(a, 'one'); const b = tab({channel: false}).open('s'); await b.ready;
      await a.update(one.id, {draft: {title: 'edited'}}); await b.update(one.id, {state: 'sent'});
      const row = disk.rows[one.id]; return [row.draft.title, row.state, b.rows()[0].draft.title];
    """) == ["edited", "sent", "edited"]


TAKE = """
  Object.assign(old, {'p:r1:x': '{"t":"kept","generated_at":"2026-12-01T00:00:00Z"}', 'p:r2:x': 'damaged', 'p:r3:y': '{"t":"other place"}'});
  const s = tab().open('s'), take = () => s.takeOver('p:', ':x', v => v.t ? {title: v.t, draft: v} : null);
"""


def test_old_drafts_are_taken_over_once_with_their_build():
    assert run(TAKE + """
      await take(); await take(); return [s.rows().map(r => [r.title, r.base_revision, r.created_at]), Object.keys(old)];
    """) == [[["kept", "r1", "2026-12-01T00:00:00Z"]], ["p:r3:y"]]


def test_an_old_draft_stays_where_it_is_when_the_store_fails():
    assert run(TAKE + """
      disk.broken = true; await take(); return [s.rows()[0].stored, Object.keys(old).sort()];
    """) == [False, ["p:r1:x", "p:r3:y"]]


def test_a_draft_without_its_end_is_marked_until_the_reader_edits_it():
    assert run("""
      const s = tab().open('s'), one = await make(s, 'one', 'A', {cut: true}), two = await make(s, 'two', 'A', {cut: 'yes'});
      const marks = [one.cut, two.cut]; await s.update(one.id, {state: 'archived'}); marks.push(disk.rows[one.id].cut);
      await s.update(one.id, {draft: {title: 'complete'}}); return [...marks, disk.rows[one.id].cut];
    """) == [True, False, True, False]
