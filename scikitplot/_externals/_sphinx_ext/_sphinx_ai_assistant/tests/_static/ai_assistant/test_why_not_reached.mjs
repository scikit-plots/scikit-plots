// A question that does not reach the AI service: why, what the panel does by
// itself, and the card in place of the answer. Until 2026-12 one sentence stood
// for all reasons, between the buttons that rate and copy an answer.
import fs from 'node:fs';
import { shipped } from './_shipped.mjs';

const js = fs.readFileSync(process.argv[2], 'utf8');
let pass = 0, fail = 0;
function is(name, got, want) { if (JSON.stringify(got) === JSON.stringify(want)) { console.log('ok - ' + name); pass++; } else { console.error('not ok - ' + name + '\n  got  ' + JSON.stringify(got) + '\n  want ' + JSON.stringify(want)); fail++; } }

const world = { online: true, page: 'https://docs.example/en/a.html', cors: false, plain: false, asked: [] };
const heard = new Map();
const c = shipped(js, ['_answerError', '_serviceError', '_serviceAnswers', '_waitForService', '_pause'], {
  _safeErrorDiagnostic: (e) => (e.name === 'AbortError' ? { code: 'AI_ABORTED' } : { code: e.message === 'Failed to fetch' ? 'AI_NETWORK_ERROR' : e.message }),
  _pageUrl: () => world.page, navigator: { get onLine() { return world.online; } }, URL, AbortController, Promise, Date,
  setTimeout, clearTimeout, setInterval: (go) => setInterval(go, 1), clearInterval,      // a second lasts a millisecond
  window: { addEventListener: (k, go) => heard.set(k, go), removeEventListener: (k) => heard.delete(k) },
  _localError: async () => new Error('AI_LOCAL_UNREACHABLE'),
  _fetch: async (url, o) => {
    world.asked.push([url, o.mode, o.method, o.credentials]);
    if (world.hang) return new Promise((_, no) => { if (o.signal.aborted) no(new Error('late')); o.signal.addEventListener('abort', () => no(new Error('late'))); });
    if (o.mode === 'cors' ? world.cors : world.plain) return {};
    throw new TypeError('Failed to fetch');
  },
  document: { getElementById: () => world.body, createElement: () => ({ setAttribute() {} }), get activeElement() { return world.at; } },
  _SERVICE_WAITS: [4, 8, 12, 16, 20], _stopActivePanelResponse: 'stop', _keepEnd: (_, go) => go(),
  _failureCard: (title, detail, way, kind) => { const small = { appendChild: (n) => { world.note = n; } }; return (world.card = { title, detail, way, kind, querySelector: () => small, contains: (x) => x === 'button', remove() { world.gone = true; } }); },
  _activityAddStep: (_, step) => world.steps.push(step.state + ' ' + step.label),
});
const service = 'https://ai.example/v1/chat/completions';
const why = async (now, error = new TypeError('Failed to fetch'), model = {}, to = service, ago = 0) => {
  Object.assign(world, { online: true, page: 'https://docs.example/en/a.html', cors: false, plain: false, hang: false, asked: [] }, now);
  why.last = await c._answerError(error, to, model, Date.now() - ago);
  return why.last.message;
};

is('the service is off', [await why({}), why.last.notSent], ['AI_SERVICE_OFF', true]);
is('it answers, but not to this site', [await why({ plain: true }), why.last.notSent], ['AI_SITE_REFUSED', true]);
is('small requests without anything of the reader', world.asked, [['https://ai.example/health', 'cors', 'GET', 'omit'], ['https://ai.example/health', 'no-cors', 'GET', 'omit']]);
is('a question that failed after a while may have arrived', [await why({}, undefined, {}, service, 5000), why.last.notSent], ['AI_SERVICE_OFF', false]);
is('the service is there: the question may have arrived', [await why({ cors: true, plain: true }), why.last.notSent], ['Failed to fetch', undefined]);
is('and that is known after one request', world.asked.length, 1);
is('the connection went away meanwhile', [await why({ online: false }), why.last.notSent], ['AI_OFFLINE', undefined]);
is('a service on this computer needs no connection', await why({ online: false, cors: true }), 'Failed to fetch');
is('a page from a disk', [await why({ plain: true, page: 'file:///home/me/docs/a.html' }), why.last.notSent], ['AI_PAGE_ON_DISK', undefined]);
is('an address on the site itself', [await why({}, undefined, {}, '/ai/chat'), world.asked[0][0]], ['AI_SERVICE_OFF', 'https://docs.example/health']);
is('a refusal in words stays', [await why({}, new Error('UPSTREAM_OUT_OF_CREDIT')), world.asked.length], ['UPSTREAM_OUT_OF_CREDIT', 0]);
is('a stopped question too', await why({}, Object.assign(new Error('stopped'), { name: 'AbortError' })), 'stopped');
is('a server of this computer has its own reasons', await why({}, undefined, { local: 'http://localhost:11434' }), 'AI_LOCAL_UNREACHABLE');
is('a provider with the key of the reader is asked for nothing else', [await why({ plain: true }, undefined, { own_key: 'openai' }), world.asked.length], ['Failed to fetch', 0]);
{
  const stop = new AbortController();
  Object.assign(world, { hang: true, asked: [] });
  const answer = c._serviceAnswers(service, 'cors', stop.signal);
  const since = Date.now();
  stop.abort();
  is('a look ends with the question', [await answer, Date.now() - since < 1000], [false, true]);
}

const rest = (n = 6) => new Promise((go) => setTimeout(go, n));
const begin = (code, now) => {
  Object.assign(world, { online: true, page: 'https://docs.example/en/a.html', cors: false, plain: false, hang: false, asked: [], steps: [], gone: false, at: null, focus: 0 }, now);
  world.body = { appendChild: () => { world.shown = true; }, focus: () => { world.focus += 1; } };
  const stop = new AbortController(), activity = { root: { hidden: false } }, run = { stop, activity, end: null };
  run.done = c._waitForService(code, service, activity, stop.signal).then((v) => { run.end = v; return v; });
  return run;
};
let run = begin('', { online: false });
await rest(80);
is('offline: it waits without an end', [run.end, world.asked.length, world.card.title, world.card.way.name, world.card.way.press], [null, 0, 'You are offline.', 'Cancel', 'stop']);
is('"Working" is not said meanwhile', run.activity.root.hidden, true);
heard.get('online')();
await rest();
is('a message while still offline changes nothing', run.end, null);
world.online = true; heard.get('online')();
is('back online it goes', await run.done, true);
is('and leaves nothing behind', [world.gone, run.activity.root.hidden, heard.size, world.steps], [true, false, 0, ['running Waiting for the connection', 'done Waited for the connection']]);

run = begin('AI_SERVICE_OFF', {});
is('it says when it looks again', world.note.textContent, 'Trying again in 4 s.');
is('after a minute it gives up', await run.done, false);
is('and has looked five times', [world.asked.length, new Set(world.asked.map((a) => a[1])).size, heard.size], [5, 1, 0]);
is('what it says', world.card.title + ' ' + world.card.detail, 'The AI service does not answer yet. It may be starting. ');

run = begin('AI_SITE_REFUSED', { at: 'button' });
is('the owner sees which address is missing', world.card.detail, 'It may be starting, or it does not know docs.example. ');
world.cors = true; world.card.way.press();
for (let i = 0; i < 9; i++) await null;
is('"Try now" does not wait for the count', world.asked.length, 1);
is('"Try now"', [await run.done, world.asked.length], [true, 1]);
is('the keyboard is at the text field', world.focus, 1);

run = begin('', { online: false });
run.stop.abort();
await rest();
is('"Stop" ends a wait that has no end', [run.end, world.gone], [false, true]);
run = begin('AI_SERVICE_OFF', { cors: true });
run.stop.abort();
is('stopped: it does not go', [await run.done, world.asked.length, heard.size, world.focus], [false, 0, 0, 0]);

class El {
  constructor(tag) { this.tag = tag; this.kids = []; this.on = {}; this.at = {}; this.textContent = ''; }
  appendChild(k) { this.kids.push(k); return k; } append(...all) { this.kids.push(...all); } addEventListener(k, f) { this.on[k] = f; } setAttribute(k, v) { this.at[k] = v; }
  all() { return this.kids.flatMap((k) => [k, ...k.all()]); }
}
const did = [];
const w = shipped(js, ['_wayOut', '_failureCard', '_renderFailure'], {
  document: { createElement: (tag) => new El(tag) }, ICONS: { offline: 'off', info: 'i' }, _cfg: () => w.cfg, _askAgain: (q) => did.push('again ' + q.text), _editQuestion: (q) => did.push('edit ' + q.text), _answerCount: () => 3,
  _openOwnKeyForm: (m) => did.push('form ' + JSON.stringify(m)), _openModelChoice: () => did.push('models'), _getActiveModel: () => w.active, _ownKeyService: () => true,
  _quickModelCandidates: () => w.models, _MODEL_FAILURE_RE: new RegExp(/_MODEL_FAILURE_RE = \/(.*)\/;/.exec(js)[1]),
});
const fresh = () => Object.assign(w, { cfg: {}, active: {}, models: [1, 2] });
const way = (code, now, asked = { text: 'Hello?' }) => { fresh(); Object.assign(w, now); const one = w._wayOut(code, asked); if (one) one.press(); return one && [one.name, did.pop()]; };
is('most failures: once more', way('AI_NETWORK_ERROR'), ['Try again', 'again Hello?']);
is('a failure of an old conversation', way(undefined), ['Try again', 'again Hello?']);
is('no question, nothing to do', way('AI_SERVICE_OFF', {}, null), null);
is('no credit', way('UPSTREAM_OUT_OF_CREDIT'), ['Change model', 'models']);
is('no credit, and no other model', way('UPSTREAM_OUT_OF_CREDIT', { models: [1] }), ['Try again', 'again Hello?']);
is('a service that does not let the question in', ['AI_HTTP_401', 'AI_HTTP_403', 'AI_HTTP_404'].map((code) => way(code)[0]), ['Change model', 'Change model', 'Change model']);
is('a question that is too long', way('AI_HTTP_413'), ['Edit question', 'edit Hello?']);
is('... of an old conversation', way('AI_HTTP_413', {}, null), null);
const failed = (more) => shipped(js, ['_failureCode'], { _safeErrorDiagnostic: (one) => one })._failureCode(more);
is('the status goes along where it says what helps', [401, 403, 404, 413, 422, 503].map((status) => failed({ code: 'AI_HTTP_ERROR', status })), ['AI_HTTP_401', 'AI_HTTP_403', 'AI_HTTP_404', 'AI_HTTP_413', 'AI_HTTP_ERROR', 'AI_HTTP_ERROR']);
is('a code of the service stays', [failed({ code: 'UPSTREAM_OUT_OF_CREDIT', status: 402 }), failed(null)], ['UPSTREAM_OUT_OF_CREDIT', undefined]);
is('from a disk', way('AI_PAGE_ON_DISK'), ['Use a model on this computer', 'form {"local":""}']);
is('from a disk, without own servers', way('AI_PAGE_ON_DISK', { cfg: { panelLocalModels: false } }), ['Try again', 'again Hello?']);
is('a server that is off', way('AI_LOCAL_UNREACHABLE', { active: { local: 'x' } }), ['Check the server', 'form {"local":"x"}']);
is('a server that takes no files', way('AI_LOCAL_FILES', { active: { local: 'x' } }), ['Change model', 'models']);
is('a key is missing', way('AI_OWN_KEY_NEEDED', { active: { own_key: 'openai' } }), ['Enter your key', 'form {"own_key":"openai"}']);
is('a key without credit', way('OWN_KEY_OUT_OF_CREDIT', { active: { own_key: 'openai' } }), ['Change model', 'models']);

const show = (text, code) => { fresh(); const body = new El('body'); w._renderFailure(body, text, { text: 'Hello?' }, code); return body.kids[0]; };
let card = show('This account (HTTP 402) is empty. Top it up. Or wait.', 'UPSTREAM_OUT_OF_CREDIT');
const say = (one, tag) => one.all().filter((k) => k.tag === tag).map((k) => k.textContent);
is('the first sentence is the title', [say(card, 'strong'), say(card, 'small'), say(card, 'button')], [['This account (HTTP 402) is empty.'], ['Top it up. Or wait.'], ['Change model']]);
is('it is told to a screen reader, and counted', [card.at.role, card.at['data-answer-row']], ['status', '3']);
is('one sentence', [say(show('It failed.'), 'strong'), say(show('It failed.'), 'small')], [['It failed.'], []]);
is('text of a server is never markup', say(show('<img src=x>. <b>no</b>'), 'strong').concat(say(show('<img src=x>. <b>no</b>'), 'small')), ['<img src=x>.', '<b>no</b>']);

console.log(`${pass} passed, ${fail} failed`);
if (fail) process.exit(1);
