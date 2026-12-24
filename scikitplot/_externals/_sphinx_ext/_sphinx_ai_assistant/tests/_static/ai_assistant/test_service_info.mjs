// What the endpoint sheet shows about the service. Until 2026-12 it was asked
// for twice on every page with a panel, although nobody had opened the sheet.
import fs from 'node:fs';
import { shipped } from './_shipped.mjs';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function is(name, got, want) { if (JSON.stringify(got) === JSON.stringify(want)) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name + '\n  got  ' + JSON.stringify(got) + '\n  want ' + JSON.stringify(want)); fail++; } }

const MINUTE = 60000, tab = {}, asked = [];
let now = 1e12;
const c = shipped(js, ['_askServiceInfo'], {
  _SERVICE_INFO_KEY: 'info:', _MODEL_CATALOG_TTL_MS: 5 * MINUTE, _serviceInfoAsked: {}, Date: { now: () => now },
  _ssGet: (k) => tab[k] ?? null, _ssSet: (k, v) => { tab[k] = v; },
  _fetchProxyDatasetInfo: (base, cb) => asked.push({ base, cb }),
});
const got = [];
const ask = (who, again, base = 'https://a') => c._askServiceInfo(base, (info) => got.push(who + ':' + (info.error || info.repoId)), again);
const answer = (info) => asked.shift().cb(info);

ask('one'); ask('two');
is('two at once: one request', asked.length, 1);
answer({ repoId: 'r1', error: null });
is('both get the answer', got.splice(0), ['one:r1', 'two:r1']);

now += 4 * MINUTE; ask('next page');
is('it comes later, as from the network', got.length, 0);
await null; await null;
is('some minutes later: no request', [asked.length, got.splice(0)], [0, ['next page:r1']]);
ask('Refresh', true);
is('Refresh asks', asked.length, 1);
answer({ repoId: 'r2', error: null }); got.length = 0;
ask('other', false, 'https://b');
is('another service has its own answer', asked.length, 1);
answer({ error: 'timeout' });
is('a failure is told', got.splice(0), ['other:timeout']);
ask('other', false, 'https://b');
is('and not kept', asked.length, 1); answer({ error: 'timeout' }); got.length = 0;
now += 6 * MINUTE; ask('late');
is('an old answer is asked for again', asked.length, 1); answer({ repoId: 'r3', error: null });
now -= 60 * MINUTE; ask('clock');
is('also when the clock was wrong', asked.length, 1); answer({ repoId: 'r4', error: null }); got.length = 0;
tab['info:https://a'] = '{broken'; ask('broken');
is('a broken entry is asked for again', asked.length, 1);

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
