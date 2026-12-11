// Authors: The scikit-plots developers
// SPDX-License-Identifier: BSD-3-Clause
/**
 * Tests for .github/scripts/pr_labeler.cjs, with stand-ins for github-script's
 * `github`, `context` and `core`. Run: node --test .github/scripts/tests/
 * (also run by test_pr_labeler.py).
 */

'use strict';

const assert = require('node:assert/strict');
const path = require('node:path');
const {test} = require('node:test');

const labeler = require(path.join(__dirname, '..', 'pr_labeler.cjs'));

const {BOT_LOGIN, CHECKLIST, DRAFT_HINT, findPullRequests, hasComment, main, notify} = labeler;

const SHA = 'a'.repeat(40);
const OTHER_SHA = 'b'.repeat(40);
const BASE = {owner: 'scikit-plots', repo: 'scikit-plots'};

/** A github-script `github` stand-in; created comments join `comments`. */
function fakeGitHub({pulls = [], pull = null, comments = []} = {}) {
  const calls = [];
  const created = [];
  return {
    calls,
    created,
    paginate: async (method, params) => (await method(params)).data,
    rest: {
      pulls: {
        list: async (params) => {
          calls.push(['pulls.list', params]);
          return {data: pulls};
        },
        get: async (params) => {
          calls.push(['pulls.get', params]);
          return {data: pull};
        },
      },
      issues: {
        listComments: async (params) => {
          calls.push(['issues.listComments', params]);
          return {data: comments.slice()};
        },
        createComment: async (params) => {
          calls.push(['issues.createComment', params]);
          created.push(params);
          comments.push({user: {login: BOT_LOGIN}, body: params.body});
          return {data: {}};
        },
      },
    },
  };
}

function fakeCore() {
  const messages = [];
  const keep = (level) => (message) => messages.push({level, message: String(message)});
  return {messages, debug: () => {}, info: keep('info'), notice: keep('notice'), warning: keep('warning')};
}

function runContext(run = {}) {
  return {
    repo: BASE,
    payload: {
      workflow_run: {
        event: 'pull_request',
        head_repository: {full_name: 'scikit-plots/scikit-plots', owner: {login: 'scikit-plots'}},
        head_branch: 'feature',
        head_sha: SHA,
        ...run,
      },
    },
  };
}

function pullAt(number, {sha = SHA, repo = 'scikit-plots/scikit-plots'} = {}) {
  return {number, head: {sha, repo: repo === null ? null : {full_name: repo}}};
}

// ---------------------------------------------------------------- findPullRequests

test('a pull request from a branch of this repository is found by its head', async () => {
  const github = fakeGitHub({pulls: [pullAt(1140)]});
  const numbers = await findPullRequests({github, context: runContext(), core: fakeCore()});
  assert.deepEqual(numbers, [1140]);
  assert.deepEqual(github.calls, [
    ['pulls.list', {...BASE, state: 'open', head: 'scikit-plots:feature', per_page: 100}],
  ]);
});

test('a pull request from a fork is found through the fork owner', async () => {
  const github = fakeGitHub({pulls: [pullAt(42, {repo: 'Someone/scikit-plots'})]});
  const context = runContext({
    head_repository: {full_name: 'Someone/scikit-plots', owner: {login: 'Someone'}},
    head_branch: 'main',
  });
  const numbers = await findPullRequests({github, context, core: fakeCore()});
  assert.deepEqual(numbers, [42]);
  assert.equal(github.calls[0][1].head, 'Someone:main');
});

test('repository and commit compare without regard to case', async () => {
  const github = fakeGitHub({pulls: [pullAt(7, {sha: SHA.toUpperCase(), repo: 'SOMEONE/Scikit-Plots'})]});
  const context = runContext({
    head_repository: {full_name: 'someone/scikit-plots', owner: {login: 'someone'}},
  });
  assert.deepEqual(await findPullRequests({github, context, core: fakeCore()}), [7]);
});

test('a newer push leaves the older run nothing to label', async () => {
  const github = fakeGitHub({pulls: [pullAt(5, {sha: OTHER_SHA})]});
  const core = fakeCore();
  assert.deepEqual(await findPullRequests({github, context: runContext(), core}), []);
  assert.equal(core.messages.length, 1);
  assert.equal(core.messages[0].level, 'notice');
  assert.match(core.messages[0].message, /newer commits/);
});

test('a pull request whose head is in another repository is not matched', async () => {
  const github = fakeGitHub({pulls: [pullAt(5, {repo: 'Other/scikit-plots'}), pullAt(6, {repo: null})]});
  assert.deepEqual(await findPullRequests({github, context: runContext(), core: fakeCore()}), []);
});

test('two open pull requests from one branch are both returned, ascending', async () => {
  const github = fakeGitHub({pulls: [pullAt(9), pullAt(7), pullAt(8, {sha: OTHER_SHA})]});
  assert.deepEqual(await findPullRequests({github, context: runContext(), core: fakeCore()}), [7, 9]);
});

test('a deleted fork has nothing to label and lists nothing', async () => {
  const github = fakeGitHub();
  const core = fakeCore();
  assert.deepEqual(await findPullRequests({github, context: runContext({head_repository: null}), core}), []);
  assert.deepEqual(github.calls, []);
  assert.match(core.messages[0].message, /deleted fork/);
});

test('a run from another event has nothing to label', async () => {
  const github = fakeGitHub();
  const core = fakeCore();
  assert.deepEqual(await findPullRequests({github, context: runContext({event: 'push'}), core}), []);
  assert.deepEqual(github.calls, []);
  assert.match(core.messages[0].message, /'push'/);
});

test('a run without a head branch has nothing to label', async () => {
  for (const head_branch of [null, '', undefined]) {
    const github = fakeGitHub();
    assert.deepEqual(await findPullRequests({github, context: runContext({head_branch}), core: fakeCore()}), []);
    assert.deepEqual(github.calls, []);
  }
});

test('a SHA-256 head commit is accepted', async () => {
  const sha = 'c'.repeat(64);
  const github = fakeGitHub({pulls: [pullAt(3, {sha})]});
  assert.deepEqual(await findPullRequests({github, context: runContext({head_sha: sha}), core: fakeCore()}), [3]);
});

test('an event without workflow_run, or with a malformed head commit, is an error', async () => {
  const github = fakeGitHub();
  await assert.rejects(
    findPullRequests({github, context: {repo: BASE, payload: {}}, core: fakeCore()}),
    /no workflow_run/,
  );
  for (const head_sha of ['', 'abc', 'g'.repeat(40), null, 42]) {
    await assert.rejects(
      findPullRequests({github, context: runContext({head_sha}), core: fakeCore()}),
      /is not a commit/,
    );
  }
  assert.deepEqual(github.calls, []);
});

// ---------------------------------------------------------------- notify

function openPull(overrides = {}) {
  return {number: 1, state: 'open', draft: false, body: 'Template text', ...overrides};
}

test('a new pull request gets the checklist once, with its marker first', async () => {
  const github = fakeGitHub({pull: openPull()});
  const result = await notify({github, context: {repo: BASE}, core: fakeCore(), number: 1});
  assert.deepEqual(result, {posted: ['reviewer checklist'], present: []});
  assert.equal(github.created.length, 1);
  assert.deepEqual(Object.keys(github.created[0]).sort(), ['body', 'issue_number', 'owner', 'repo']);
  assert.equal(github.created[0].issue_number, 1);
  assert.ok(github.created[0].body.startsWith(`${CHECKLIST.marker}\n`));
  assert.ok(github.created[0].body.includes(CHECKLIST.legacy));
});

test('a draft also gets the hint; a second run posts nothing', async () => {
  const comments = [];
  const github = fakeGitHub({pull: openPull({draft: true}), comments});
  const context = {repo: BASE};
  const first = await notify({github, context, core: fakeCore(), number: 1});
  assert.deepEqual(first, {posted: ['reviewer checklist', 'draft hint'], present: []});
  assert.ok(github.created[1].body.startsWith(`${DRAFT_HINT.marker}\n`));
  const second = await notify({github, context, core: fakeCore(), number: 1});
  assert.deepEqual(second, {posted: [], present: ['reviewer checklist', 'draft hint']});
  assert.equal(github.created.length, 2);
});

test('comments the pull_request_target workflow posted count as posted', async () => {
  const comments = [
    {user: {login: BOT_LOGIN}, body: "Thank you!\n\n  ## Maintainer's Pull Request Review Checklist\n  - [ ] ..."},
    {user: {login: BOT_LOGIN}, body: '\u{1F44B} Thank you for your draft pull request!\n  Do you know ...'},
  ];
  const github = fakeGitHub({pull: openPull({draft: true}), comments});
  const result = await notify({github, context: {repo: BASE}, core: fakeCore(), number: 1});
  assert.deepEqual(result, {posted: [], present: ['reviewer checklist', 'draft hint']});
  assert.equal(github.created.length, 0);
});

test('a copy of the checklist by anyone else does not count', async () => {
  const comments = [
    {user: {login: 'contributor'}, body: `${CHECKLIST.marker}\n${CHECKLIST.text}`},
    {user: null, body: CHECKLIST.legacy},
    {user: {login: BOT_LOGIN}, body: null},
    null,
  ];
  const github = fakeGitHub({pull: openPull(), comments});
  const result = await notify({github, context: {repo: BASE}, core: fakeCore(), number: 1});
  assert.deepEqual(result.posted, ['reviewer checklist']);
});

test('a closed pull request gets no comment', async () => {
  const github = fakeGitHub({pull: openPull({state: 'closed', body: null})});
  const core = fakeCore();
  const result = await notify({github, context: {repo: BASE}, core, number: 1});
  assert.deepEqual(result, {posted: [], present: []});
  assert.deepEqual(github.calls.map(([name]) => name), ['pulls.get']);
  assert.deepEqual(core.messages.map(({level}) => level), ['notice']);
});

test('a pull request without a description logs why it has no title label', async () => {
  for (const body of [null, undefined]) {
    const github = fakeGitHub({pull: openPull({body})});
    const core = fakeCore();
    const result = await notify({github, context: {repo: BASE}, core, number: 1});
    assert.deepEqual(result.posted, ['reviewer checklist']);
    const warnings = core.messages.filter(({level}) => level === 'warning');
    assert.equal(warnings.length, 1);
    assert.match(warnings[0].message, /no description/);
  }
  const core = fakeCore();
  await notify({github: fakeGitHub({pull: openPull({body: ''})}), context: {repo: BASE}, core, number: 1});
  assert.equal(core.messages.filter(({level}) => level === 'warning').length, 0);
});

test('notify refuses anything but a positive integer', async () => {
  for (const number of [0, -1, 1.5, NaN, '1', null, undefined, Number.MAX_SAFE_INTEGER + 1]) {
    await assert.rejects(
      notify({github: fakeGitHub(), context: {repo: BASE}, core: fakeCore(), number}),
      TypeError,
    );
  }
});

test('hasComment matches the marker or the legacy line, by the bot only', () => {
  const bot = (body) => ({user: {login: BOT_LOGIN}, body});
  assert.equal(hasComment([bot(`x ${CHECKLIST.marker} y`)], CHECKLIST), true);
  assert.equal(hasComment([bot(`x ${CHECKLIST.legacy} y`)], CHECKLIST), true);
  assert.equal(hasComment([bot(DRAFT_HINT.marker)], CHECKLIST), false);
  assert.equal(hasComment([], CHECKLIST), false);
});

test('the comment texts are as before and the markers are distinct', () => {
  assert.ok(CHECKLIST.text.startsWith('Thank you for your contribution to scikit-plots\u{1F44B}!'));
  assert.ok(CHECKLIST.text.includes(CHECKLIST.legacy));
  assert.ok(DRAFT_HINT.text.includes(DRAFT_HINT.legacy));
  assert.notEqual(CHECKLIST.marker, DRAFT_HINT.marker);
  for (const {marker} of [CHECKLIST, DRAFT_HINT]) {
    // One line, an HTML comment: invisible in the rendered comment.
    assert.ok(marker.startsWith('<!-- ') && marker.endsWith(' -->'), marker);
    assert.ok(!marker.includes('\n'), marker);
  }
});

// ---------------------------------------------------------------- preview CLI

function sink() {
  const chunks = [];
  return {chunks, write: (chunk) => chunks.push(chunk), text: () => chunks.join('')};
}

function fakeApi(routes) {
  const seen = [];
  const api = (route, query = {}, options = {}) => {
    seen.push({route, query, paginate: Boolean(options.paginate)});
    if (!(route in routes)) throw new Error(`HTTP 404: ${route}`);
    return routes[route];
  };
  api.seen = seen;
  return api;
}

const PULL_7 = {
  number: 7,
  state: 'open',
  draft: true,
  body: 'text',
  head: {ref: 'topic', sha: SHA, repo: {full_name: 'Someone/r', owner: {login: 'Someone'}}},
};

test('the preview reports, reads only, and posts nothing', async () => {
  const api = fakeApi({
    'repos/o/r/pulls/7': PULL_7,
    'repos/o/r/pulls': [{number: 7, head: {sha: SHA, repo: {full_name: 'Someone/r'}}}],
    'repos/o/r/issues/7/comments': [],
  });
  const stdout = sink();
  const status = await main(['7', '--repo', 'o/r', '--json'], {api, stdout, stderr: sink()});
  assert.equal(status, 0);
  const report = JSON.parse(stdout.text());
  assert.deepEqual(report.found, [7]);
  assert.deepEqual(report.comments, {7: {posted: ['reviewer checklist', 'draft hint'], present: []}});
  assert.equal(report.head, 'Someone/r:topic');
  assert.deepEqual(api.seen[1], {route: 'repos/o/r/pulls', query: {state: 'open', head: 'Someone:topic', per_page: 100}, paginate: true});
  const text = sink();
  assert.equal(await main(['7', '--repo', 'o/r'], {api, stdout: text, stderr: sink()}), 0);
  assert.match(text.text(), /The labeler would label #7\./);
  assert.match(text.text(), /would post the reviewer checklist and the draft hint/);
});

test('the preview of a closed pull request labels nothing', async () => {
  const api = fakeApi({'repos/o/r/pulls/7': {...PULL_7, state: 'closed'}, 'repos/o/r/pulls': []});
  const stdout = sink();
  assert.equal(await main(['7', '--repo', 'o/r'], {api, stdout, stderr: sink()}), 0);
  assert.match(stdout.text(), /would label nothing/);
  assert.match(stdout.text(), /notice: No open pull request/);
});

test('the preview reports a GitHub error with status 1', async () => {
  const stderr = sink();
  assert.equal(await main(['8', '--repo', 'o/r'], {api: fakeApi({}), stdout: sink(), stderr}), 1);
  assert.match(stderr.text(), /HTTP 404: repos\/o\/r\/pulls\/8/);
});

test('the preview refuses bad arguments with status 2', async () => {
  for (const argv of [[], ['x'], ['0'], ['01'], ['7', '8'], ['7', '--repo'], ['7', '--repo', 'bad'], ['7', '--nope']]) {
    const stderr = sink();
    assert.equal(await main(argv, {api: fakeApi({}), stdout: sink(), stderr}), 2, JSON.stringify(argv));
    assert.match(stderr.text(), /^usage: /);
  }
  const stdout = sink();
  assert.equal(await main(['--help'], {api: fakeApi({}), stdout, stderr: sink()}), 0);
  assert.match(stdout.text(), /^usage: /);
});

test('ghApi passes GET, the query and pagination to gh, and flattens pages', () => {
  const runs = [];
  const spawn = (command, args) => {
    runs.push([command, args]);
    return {status: 0, stdout: JSON.stringify([[1, 2], [3]]), stderr: ''};
  };
  assert.deepEqual(labeler.ghApi('repos/o/r/pulls', {head: 'a:b&c'}, {paginate: true, spawn}), [1, 2, 3]);
  assert.deepEqual(runs[0], ['gh', ['api', '--method', 'GET', 'repos/o/r/pulls', '-f', 'head=a:b&c', '--paginate', '--slurp']]);
  const failing = () => ({status: 1, stdout: '', stderr: 'HTTP 403: nope\n'});
  assert.throws(() => labeler.ghApi('repos/o/r', {}, {spawn: failing}), /failed: HTTP 403: nope/);
  const missing = () => ({error: new Error('spawnSync gh ENOENT')});
  assert.throws(() => labeler.ghApi('repos/o/r', {}, {spawn: missing}), /could not be run/);
});
