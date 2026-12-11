// Authors: The scikit-plots developers
// SPDX-License-Identifier: BSD-3-Clause
/**
 * Pull-request labeler/notifier: find the pull request, post the comments.
 *
 * Used by .github/workflows/pr_labeler.yml. That workflow runs on
 * `workflow_run` when .github/workflows/pr_labeler_trigger.yml (a
 * `pull_request` workflow that does nothing else) is requested. GitHub has
 * blocked `pull_request_target` by default in public repositories since
 * 2026-12-02, so the labeler no longer receives the pull request in its
 * event; this file finds it from what GitHub reports about the triggering
 * run.
 *
 * User notes
 * ----------
 * - Every open pull request gets the reviewer checklist once; a draft also
 *   gets the "[skip ci]" hint once. A later push, edit or reopen posts
 *   nothing new. Comments posted before these markers existed count as
 *   posted.
 * - A pull request with no description gets no title label (a limit of
 *   github/issue-labeler v3.5, see `notify`); the run logs a warning.
 * - Preview, read-only, what the labeler would do for pull request N (needs
 *   the GitHub CLI, `gh`, logged in):
 *
 *       node .github/scripts/pr_labeler.cjs N [--repo OWNER/NAME] [--json]
 *
 * Developer notes
 * ---------------
 * - Trust: the workflow runs this file from the default branch, with a token
 *   that can write labels and comments. It never reads code, files or
 *   artifacts from the pull request; its only inputs are the fields GitHub
 *   sets on the event and the REST API's answers. Keep it that way.
 * - Matching: an open pull request in this repository whose head repository,
 *   head branch and head commit are the triggering run's. After a newer push
 *   the head has moved, so the older run finds nothing and the newer run
 *   labels. Two open pull requests from one branch (to two base branches)
 *   are both returned.
 * - `workflow_run.pull_requests` is empty for pull requests from forks, so
 *   it is not used; the REST `head=OWNER:BRANCH` filter works for both.
 * - Tests: .github/scripts/tests/pr_labeler.test.cjs (`node --test`), run
 *   with the CLI tests by .github/scripts/tests/test_pr_labeler.py.
 */

'use strict';

/** Login that comments made with the workflow's GITHUB_TOKEN carry. */
const BOT_LOGIN = 'github-actions[bot]';

/** A head commit is a hexadecimal SHA-1 (40) or SHA-256 (64) object name. */
const SHA_PATTERN = /^(?:[0-9a-f]{40}|[0-9a-f]{64})$/;

/** Repository given to the CLI: OWNER/NAME. */
const REPOSITORY_PATTERN = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;

const GUIDELINES = 'https://scikit-plots.github.io/dev/devel/index.html';

/**
 * Comments posted at most once per pull request. ``marker`` (invisible in
 * the rendered comment) identifies a comment this file posted; ``legacy`` is
 * a line of the same comment as the earlier ``pull_request_target`` workflow
 * posted it, without the marker.
 */
const CHECKLIST = Object.freeze({
  kind: 'reviewer checklist',
  marker: '<!-- scikit-plots pr-labeler: reviewer-checklist -->',
  legacy: "## Maintainer's Pull Request Review Checklist",
  text: [
    'Thank you for your contribution to scikit-plots\u{1F44B}!',
    '',
    '✍️ This checklist is meant to remind the package maintainers who will review this pull request of some common things to look for.',
    '',
    "## Maintainer's Pull Request Review Checklist",
    '',
    '- [ ] Do the proposed changes actually accomplish desired goals?',
    `- [ ] Do the proposed changes follow the [scikit-plots coding guidelines](${GUIDELINES})?`,
    `- [ ] Are tests added/updated as required? If so, do they follow the [scikit-plots testing guidelines](${GUIDELINES})?`,
    `- [ ] Are docs added/updated as required? If so, do they follow the [scikit-plots documentation guidelines](${GUIDELINES})?`,
    `- [ ] Is rebase and/or squash necessary? If so, please provide the author with appropriate instructions. Also see instructions for [rebase](${GUIDELINES}) and [squash](${GUIDELINES}).`,
    `- [ ] Did the CI pass? If no, are the failures related? Codestyle issues can be fixed by the [bot](${GUIDELINES}).`,
    '- [ ] Is a change log needed? If yes, did the change log check pass? If no, add the "no-changelog-entry-needed" label. If this is a manual backport, use the "skip-changelog-checks" label unless special changelog handling is necessary.',
    '- [ ] Is this a big PR that makes a "What\'s new?" entry worthwhile and if so, is (1) a "what\'s new" entry included in this PR and (2) the "whats_new-needed" label applied?',
    '- [ ] At the time of adding the milestone, if the milestone set requires a backport to release branch(es), apply the appropriate "backport-X.Y.x" label(s) *before* merge.',
  ].join('\n'),
});

const DRAFT_HINT = Object.freeze({
  kind: 'draft hint',
  marker: '<!-- scikit-plots pr-labeler: draft-hint -->',
  legacy: 'Thank you for your draft pull request!',
  text: [
    '\u{1F44B} Thank you for your draft pull request!',
    'Do you know that you can use `[ci skip]` or `[skip ci]` in your commit messages to skip running continuous integration tests until you are ready?',
  ].join('\n'),
});

/**
 * Whether *comments* hold the comment *spec* describes.
 *
 * Parameters
 * ----------
 * comments : object[]
 *     Issue comments as the REST API returns them.
 * spec : {marker: string, legacy: string}
 *     ``CHECKLIST`` or ``DRAFT_HINT``.
 *
 * Returns
 * -------
 * boolean
 *     True when a comment by ``BOT_LOGIN`` contains the marker or the legacy
 *     line. Comments by anyone else never count, so a contributor cannot
 *     suppress the checklist by quoting it.
 */
function hasComment(comments, spec) {
  return comments.some(
    (comment) =>
      comment != null &&
      comment.user != null &&
      comment.user.login === BOT_LOGIN &&
      typeof comment.body === 'string' &&
      (comment.body.includes(spec.marker) || comment.body.includes(spec.legacy)),
  );
}

/**
 * Return the open pull requests the triggering run was for.
 *
 * Parameters
 * ----------
 * github : Octokit
 *     github-script's authenticated client; needs ``pull-requests: read``.
 * context : object
 *     github-script's ``context``; ``context.payload.workflow_run`` is the
 *     triggering run.
 * core : object
 *     github-script's ``core`` (``info``, ``notice``).
 *
 * Returns
 * -------
 * Promise<number[]>
 *     Pull-request numbers, ascending. Empty (with a notice) when the run did
 *     not come from a ``pull_request`` event, its head repository is gone, or
 *     no open pull request still has its head commit.
 *
 * Raises
 * ------
 * Error
 *     When the event has no ``workflow_run``, or the run's head commit is not
 *     an object name (GitHub always sets one; anything else is a bug).
 */
async function findPullRequests({github, context, core}) {
  const run = context.payload ? context.payload.workflow_run : undefined;
  if (run == null || typeof run !== 'object') {
    throw new Error(
      'findPullRequests: the event has no workflow_run; run it from a workflow_run workflow',
    );
  }
  if (run.event !== 'pull_request') {
    core.notice(`The triggering run came from a '${run.event}' event, not 'pull_request': nothing to label.`);
    return [];
  }
  const headSha = typeof run.head_sha === 'string' ? run.head_sha.toLowerCase() : '';
  if (!SHA_PATTERN.test(headSha)) {
    throw new Error(`findPullRequests: the triggering run's head_sha ${JSON.stringify(run.head_sha)} is not a commit`);
  }
  const headRepo = run.head_repository;
  const headOwner = headRepo && headRepo.owner ? headRepo.owner.login : undefined;
  if (typeof headOwner !== 'string' || headOwner === '' || typeof headRepo.full_name !== 'string') {
    core.notice('The pull request\'s head repository no longer exists (a deleted fork): nothing to label.');
    return [];
  }
  const headBranch = run.head_branch;
  if (typeof headBranch !== 'string' || headBranch === '') {
    core.notice('The triggering run has no head branch: nothing to label.');
    return [];
  }

  const {owner, repo} = context.repo;
  const pulls = await github.paginate(github.rest.pulls.list, {
    owner,
    repo,
    state: 'open',
    head: `${headOwner}:${headBranch}`,
    per_page: 100,
  });
  const wantedRepo = headRepo.full_name.toLowerCase();
  const numbers = pulls
    .filter(
      (pull) =>
        pull.head != null &&
        typeof pull.head.sha === 'string' &&
        pull.head.sha.toLowerCase() === headSha &&
        pull.head.repo != null &&
        typeof pull.head.repo.full_name === 'string' &&
        pull.head.repo.full_name.toLowerCase() === wantedRepo,
    )
    .map((pull) => pull.number)
    .sort((a, b) => a - b);

  const head = `${headRepo.full_name}:${headBranch} at ${headSha.slice(0, 12)}`;
  if (numbers.length === 0) {
    core.notice(
      `No open pull request has head ${head}: it was closed, or it has newer commits ` +
        'and the run for those labels it. Nothing to label.',
    );
  } else {
    core.info(`Head ${head}: pull request(s) ${numbers.map((n) => `#${n}`).join(', ')}.`);
  }
  return numbers;
}

/**
 * Post the reviewer checklist, and on a draft the CI hint, each at most once.
 *
 * Parameters
 * ----------
 * github : Octokit
 *     github-script's authenticated client; needs ``pull-requests: write``
 *     and ``issues: write``.
 * context : object
 *     github-script's ``context`` (``context.repo``).
 * core : object
 *     github-script's ``core`` (``info``, ``notice``, ``warning``).
 * number : number
 *     Pull-request number, as ``findPullRequests`` returned it.
 *
 * Returns
 * -------
 * Promise<{posted: string[], present: string[]}>
 *     Kinds of comment posted now, and kinds already there. Both empty for a
 *     pull request that is no longer open.
 *
 * Raises
 * ------
 * TypeError
 *     When *number* is not a positive integer.
 *
 * Notes
 * -----
 * A pull request without a description has a null body. github/issue-labeler
 * v3.5 then stops before reading the title ("Could not get issue or PR body"):
 * it falls back to the event's pull request, which a ``workflow_run`` event
 * does not carry. This function cannot change that, so it says so in a
 * warning; the pull-request template gives every pull request a body.
 */
async function notify({github, context, core, number}) {
  if (!Number.isSafeInteger(number) || number <= 0) {
    throw new TypeError(`notify: expected a pull-request number, got ${JSON.stringify(number)}`);
  }
  const {owner, repo} = context.repo;
  const {data: pull} = await github.rest.pulls.get({owner, repo, pull_number: number});
  const result = {posted: [], present: []};
  if (pull.state !== 'open') {
    core.notice(`#${number} is ${pull.state}: no comment posted.`);
    return result;
  }
  if (pull.body == null) {
    core.warning(
      `#${number} has no description, so github/issue-labeler v3.5 adds no title label ` +
        '(it needs a body when the event carries no pull request). ' +
        'A description makes the next push or edit label it.',
    );
  }
  const comments = await github.paginate(github.rest.issues.listComments, {
    owner,
    repo,
    issue_number: number,
    per_page: 100,
  });
  for (const spec of pull.draft ? [CHECKLIST, DRAFT_HINT] : [CHECKLIST]) {
    if (hasComment(comments, spec)) {
      result.present.push(spec.kind);
      core.info(`#${number}: the ${spec.kind} is already there.`);
      continue;
    }
    await github.rest.issues.createComment({
      owner,
      repo,
      issue_number: number,
      body: `${spec.marker}\n${spec.text}`,
    });
    result.posted.push(spec.kind);
    core.info(`#${number}: posted the ${spec.kind}.`);
  }
  return result;
}

// ------------------------------------------------------------------ preview CLI

/**
 * Run ``gh api`` with GET and return the parsed JSON.
 *
 * Parameters
 * ----------
 * path : string
 *     REST path, e.g. ``repos/OWNER/NAME/pulls``.
 * query : object, optional
 *     Query parameters; ``gh`` encodes them.
 * options : {paginate?: boolean, spawn?: Function}, optional
 *     ``paginate`` fetches every page and returns one array; ``spawn``
 *     replaces ``child_process.spawnSync`` in tests.
 *
 * Raises
 * ------
 * Error
 *     When ``gh`` cannot be run or the request fails.
 */
function ghApi(path, query = {}, {paginate = false, spawn} = {}) {
  const run = spawn || require('node:child_process').spawnSync;
  const args = ['api', '--method', 'GET', path];
  for (const [key, value] of Object.entries(query)) {
    args.push('-f', `${key}=${value}`);
  }
  if (paginate) {
    args.push('--paginate', '--slurp');
  }
  const done = run('gh', args, {encoding: 'utf8', maxBuffer: 256 * 1024 * 1024});
  if (done.error) {
    throw new Error(`gh could not be run (${done.error.message}); install the GitHub CLI and log in`);
  }
  if (done.status !== 0) {
    throw new Error(`gh api ${path} failed: ${String(done.stderr || '').trim() || `exit ${done.status}`}`);
  }
  const data = JSON.parse(done.stdout);
  return paginate ? data.flat() : data;
}

/**
 * A client with the calls this file makes: reads go to *api*, comments are
 * recorded in ``planned`` instead of posted.
 */
function previewClient(api = ghApi) {
  const planned = [];
  return {
    planned,
    paginate: async (method, params) => (await method(params)).data,
    rest: {
      pulls: {
        list: async ({owner, repo, ...query}) => ({
          data: api(`repos/${owner}/${repo}/pulls`, query, {paginate: true}),
        }),
        get: async ({owner, repo, pull_number: number}) => ({
          data: api(`repos/${owner}/${repo}/pulls/${number}`),
        }),
      },
      issues: {
        listComments: async ({owner, repo, issue_number: number, ...query}) => ({
          data: api(`repos/${owner}/${repo}/issues/${number}/comments`, query, {paginate: true}),
        }),
        createComment: async (params) => {
          planned.push(params);
          return {data: {}};
        },
      },
    },
  };
}

/** A ``core`` stand-in that keeps the messages. */
function recordingCore() {
  const messages = [];
  const keep = (level) => (message) => messages.push({level, message: String(message)});
  return {messages, debug: () => {}, info: keep('info'), notice: keep('notice'), warning: keep('warning')};
}

const USAGE = 'usage: node .github/scripts/pr_labeler.cjs NUMBER [--repo OWNER/NAME] [--json]';

/**
 * Preview, read-only, what .github/workflows/pr_labeler.yml would do.
 *
 * Parameters
 * ----------
 * argv : string[]
 *     ``NUMBER [--repo OWNER/NAME] [--json]``; the repository defaults to
 *     scikit-plots/scikit-plots.
 * io : {api?: Function, stdout?: Writable, stderr?: Writable}, optional
 *     Replacements for tests.
 *
 * Returns
 * -------
 * Promise<number>
 *     0 on success, 1 when GitHub could not be read, 2 on a usage error.
 */
async function main(argv = process.argv.slice(2), {api = ghApi, stdout = process.stdout, stderr = process.stderr} = {}) {
  let number;
  let repository = 'scikit-plots/scikit-plots';
  let json = false;
  const fail = (message) => {
    stderr.write(`${USAGE}\npr_labeler: ${message}\n`);
    return 2;
  };
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg === '-h' || arg === '--help') {
      stdout.write(`${USAGE}\n`);
      return 0;
    } else if (arg === '--json') {
      json = true;
    } else if (arg === '--repo') {
      index += 1;
      if (index >= argv.length) return fail('--repo needs OWNER/NAME');
      repository = argv[index];
    } else if (arg.startsWith('-')) {
      return fail(`unknown option ${arg}`);
    } else if (number !== undefined) {
      return fail(`one pull-request number, got ${number} and ${arg}`);
    } else if (/^[1-9][0-9]*$/.test(arg) && Number.isSafeInteger(Number(arg))) {
      number = Number(arg);
    } else {
      return fail(`not a pull-request number: ${arg}`);
    }
  }
  if (number === undefined) return fail('a pull-request number is required');
  if (!REPOSITORY_PATTERN.test(repository)) return fail(`--repo must be OWNER/NAME, got ${repository}`);

  const [owner, repo] = repository.split('/');
  try {
    const pull = api(`repos/${owner}/${repo}/pulls/${number}`);
    const context = {
      repo: {owner, repo},
      payload: {
        workflow_run: {
          event: 'pull_request',
          head_repository: pull.head.repo,
          head_branch: pull.head.ref,
          head_sha: pull.head.sha,
        },
      },
    };
    const github = previewClient(api);
    const core = recordingCore();
    const found = await findPullRequests({github, context, core});
    const comments = {};
    for (const each of found) {
      comments[each] = await notify({github, context, core, number: each});
    }
    const report = {
      repository,
      pull_request: number,
      head: pull.head.repo ? `${pull.head.repo.full_name}:${pull.head.ref}` : null,
      head_sha: pull.head.sha,
      found,
      comments,
      messages: core.messages,
    };
    if (json) {
      stdout.write(`${JSON.stringify(report, null, 2)}\n`);
    } else {
      const lines = [`#${number} in ${repository}: head ${report.head || '(deleted fork)'} at ${pull.head.sha.slice(0, 12)}`];
      lines.push(found.length ? `The labeler would label ${found.map((n) => `#${n}`).join(', ')}.` : 'The labeler would label nothing.');
      for (const each of found) {
        const {posted, present} = comments[each];
        if (posted.length) lines.push(`#${each}: would post the ${posted.join(' and the ')}.`);
        if (present.length) lines.push(`#${each}: already has the ${present.join(' and the ')}.`);
      }
      for (const {level, message} of core.messages) {
        if (level !== 'info') lines.push(`${level}: ${message}`);
      }
      stdout.write(`${lines.join('\n')}\n`);
    }
    return 0;
  } catch (error) {
    stderr.write(`pr_labeler: ${error.message}\n`);
    return 1;
  }
}

module.exports = {
  BOT_LOGIN,
  CHECKLIST,
  DRAFT_HINT,
  findPullRequests,
  ghApi,
  hasComment,
  main,
  notify,
  previewClient,
};

if (require.main === module) {
  main().then((status) => {
    process.exitCode = status;
  });
}
