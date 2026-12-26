---
title: "_sphinx_ext: an optional sign-in with Google for the assistant, AI Learn and feedback"
status: blocked
kind: "other"
area: "scikitplot/_externals/_sphinx_ext"
decision: "What do you answer to the five questions under 'Decisions before the first line of code'?"
discovered_during: "request of the maintainer (2026-12-23)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "feature"
towncrier_fragment: ""
---

# _sphinx_ext: an optional sign-in with Google for the assistant, AI Learn and feedback

## Summary

Nobody can sign in today, in none of the three extensions. That protects readers, but
some things that belong to a person hang on one browser or one network address. The
maintainer wants an **optional** sign-in with Google for all three.

This note says what the sign-in is for, what it must do and must never do, how it works,
in which steps to build it, and how to review each step. Nothing of it is built.

It is **blocked** by the five decisions below. When they are made, set `status: planned`.

"Gmail" is the everyday word. What Google offers to websites is *Sign in with Google*. It
works with every Google account, also without a Gmail address, and it cannot open the mail.

## Why it matters

| Who | Today | With the sign-in |
|---|---|---|
| A class or a company behind one network address | shares one limit: 30 chat requests an hour by default (`CHAT_RATE_LIMIT_PER_HOUR`) | everybody has a limit of their own |
| A reader with a laptop and a phone | can change or delete a share or a contribution only in the browser that made it, because the right to do so is a token in that browser | can do it on both |
| Somebody who sends feedback or an AI Learn draft | types a name for the public credit, and may type any name | the name is filled in, and can still be changed or left out |
| The owner of the proxy | pastes a secret of 32 characters to open the paid window (`PROXY_ADMIN_TOKEN`) | signs in with an account that is on the owner's list |

It is not a wall. Everything that works without an account today keeps working without one.

## Current evidence

On `main` at `add5799f`:

- `_hf_spaces_proxy/_space/_server.py`: every limit is counted for `_client_ip(request)`,
  through `_consume_rate_limit`. No other identity exists.
- The rights to change something later are bearer tokens: `X-Share-Edit-Token`,
  `X-Contribution-Delete-Token`, `X-Feedback-Review-Token`. The browser keeps them.
- `_sphinx_feedback/_static/sphinx-feedback.js`, `normalizeCredit`: the public credit is
  free text of up to 80 characters. AI Learn has the same field for its drafts.
- `_utils/_paid_access.py`: the owner is whoever knows `PROXY_ADMIN_TOKEN`.
- Requests to the proxy omit cookies (`credentials: 'omit'`), and no code in the three
  extensions knows OAuth or OpenID.
- `_space/site_profiles.json` already decides for each site what it may use. That is the
  place for the sign-in of a site, too.

## What Google requires

Read on 2026-12-23:

- The script comes only from `https://accounts.google.com/gsi/client`; a copy on the own
  site is not supported. A site with a Content Security Policy needs
  `script-src https://accounts.google.com/gsi/client`, `frame-src` and `connect-src
  https://accounts.google.com/gsi/`, and `style-src https://accounts.google.com/gsi/style`
  ([setup](https://developers.google.com/identity/one-tap/web/guides/get-google-api-clientid)).
- Each site is an *authorized JavaScript origin*: scheme and host, without a path and
  without wildcards. For tests both `http://localhost` and `http://localhost:<port>`.
- The consent screen needs a home page and a **privacy policy** on an authorized domain,
  and a support address that everybody sees (same page).
- With only `openid`, `email` and `profile`, any Google user can sign in once the app is
  published. The app's name and logo appear only after *brand verification*
  ([overview](https://developers.google.com/identity/protocols/oauth2/production-readiness/overview)).
- The server checks the signature, `aud`, `iss` and `exp`. The person is `sub`, never the
  address, which can change. The public keys change, and their `Cache-Control` says when to
  fetch them again. The `tokeninfo` address is for debugging only
  ([verification](https://developers.google.com/identity/gsi/web/guides/verify-google-id-token)).
- The browser's own dialog (FedCM) does not work in a frame from another domain
  ([migration](https://developers.google.com/identity/gsi/web/guides/fedcm-migration)).
  The assistant's isolated mode (`ai_assistant_isolation_origin`) is such a frame.
- Google refuses its sign-in inside the browser windows of other apps, with
  `disallowed_useragent`
  ([announcement](https://developers.googleblog.com/2021/06/upcoming-security-changes-to-googles-oauth-2.0-authorization-endpoint.html)).

## Expected behavior

**For the reader**

1. The sign-in is off until the owner of a site sets it up, and optional when it is on.
2. Nothing is loaded from Google, and nothing is told to Google, before the reader presses
   the button. There is no pop-up on arrival ("One Tap") and no automatic sign-in.
3. Before the button there are three lines: what gets better, what the site learns (the
   name, the address and the picture of the account), and what it keeps.
4. One sign-in is enough for the assistant, AI Learn and feedback on that site, in that tab, for
   at most eight hours. Each of them shows the name and **Sign out**.
5. A name is put into a credit field, never into a record by itself. The address and the
   picture never leave the page.
6. **Forget me** deletes everything that the proxy keeps about the account, at once.
7. When Google, the proxy or the browser refuses, one sentence says so, and the reader goes
   on without an account. No question that is being typed is lost.

**For the owner**

8. One setting for all three extensions, `docs_sign_in = {"google": "<client id>"}`, and one
   entry in the profile of the site at the proxy. A site that lacks one of them shows no button.
9. The proxy says in `/health` for each site whether it takes the sign-in.
10. Limits for signed-in readers are numbers in the profile. The limit for each address stays
    as the outer limit, because Google accounts cost nothing.

**Never**

11. No part of a reader's own API key, of a question or of an answer goes to Google.
12. The session never goes to a model provider, to GitHub or into a dataset. A contribution is
    the same, byte for byte, signed in or not.
13. No scope beyond `openid`, `email` and `profile`.
14. No address, name, picture or `sub` in a log, a store, a pull request or an error text.

## Proposed direction

**Parts**

- `docs-sign-in.js`, one small script with one interface (`state`, `signIn`, `signOut`,
  `onChange`, `authorize`). The three extensions are shipped apart, so each holds the same
  file, byte for byte, as they already do with `_credentials.py`. A page runs it once.
- `_space/_utils/_sign_in.py` at the proxy: checks a token and keeps the sessions. Pure
  functions with an injected clock and injected keys, as `_paid_access.py` has them.
- Routes: `POST /v1/sign-in/nonce`, `POST /v1/sign-in`, `DELETE /v1/sign-in` (sign out),
  `DELETE /v1/account` (forget me).

**The way of a sign-in**

1. The reader presses the button. The script asks the proxy for a nonce: random, for this
   site, valid once and for five minutes.
2. Now Google's script is loaded, and shows its own button with that nonce.
3. Google gives the page an ID token. The page sends it once to `POST /v1/sign-in`.
4. The proxy checks: signature with a key of Google and `RS256` only; `iss`; `aud` is the
   client of **this** site; `exp` with one minute of tolerance; the nonce is known and unused.
5. It forms an account number: HMAC-SHA256 of `google:<sub>` with a secret of its own
   (`SIGN_IN_IDENTITY_SECRET`, not shared with the one for the limits).
6. It returns a session: 32 random bytes, for eight hours, bound to the site. It keeps only
   the hash of it. The page takes the name from the token and forgets the token.
7. Requests carry the session in a header, `X-Docs-Session`. No cookies: the proxy is another
   site than the documentation, and browsers block such cookies.

**Where the session is kept.** Documentation has many pages, so memory alone would end the
session at every link. `sessionStorage` keeps it for one tab. Every script of the same origin
can read it, and on `scikit-plots.github.io` all projects of the organization are one origin.
That is why a session has little power: more questions, and changes to what the same account has
made. It cannot publish, spend without limit, or act as the owner.

**The owner** signs in only on the page of the proxy itself, within the last five minutes, with
an account number from `PROXY_OWNER_ACCOUNTS`. `PROXY_ADMIN_TOKEN` stays, for the day when
Google cannot be reached.

**What is kept at the proxy**

| What | How long |
|---|---|
| account number with its counters | the window of the limit, one hour |
| hash of the session, site, end | until it ends or the reader signs out |
| account number with the IDs of its shares and contributions, only if the reader asks for it | as long as they exist, or until **Forget me** |

**Another provider fits the same interface.** Hugging Face deserves a look before Google is
built: it lets a static page sign a reader in without a server secret
([documentation](https://huggingface.co/docs/hub/en/oauth)), the proxy already lives there, and
with the scope `inference-api` readers could ask on their own account. Google says who somebody
is; Hugging Face could also pay for the answer.

## Decisions before the first line of code

1. **What is wanted first?** Suggested: limits for each account, then the credit, then the
   owner, then "my shares on my other devices".
2. **Who owns the Google Cloud project**, and which support address may everybody see?
3. **Where is the privacy page** of each documentation site, and who writes it? Google does not
   accept the sign-in without one, and neither should we.
4. **How many questions** for a signed-in reader, and for one address in all? Suggested: 60 and
   300 an hour, with `PAID_REQUESTS_PER_DAY` as the end of it.
5. **Google only, or Hugging Face as well or first?**

## Steps

Each is a pull request of its own that can be merged, switched off and reverted alone.

1. Proxy: tokens, sessions, forget me. Off by default. No button anywhere.
2. Assistant: the button, the line with the name, limits for each account.
3. Feedback and AI Learn: the same script, the name in the credit field.
4. Proxy page: the owner opens the paid window with the account.
5. Shares and contributions on another device.

Not part of this: conversations and bookmarks on all devices. They could be kept in the
reader's own Drive (`drive.appdata`, a folder that only the app sees), without a store of ours.
That needs a scope of its own and a note of its own.

### Later: a start page of the panel

Idea of the maintainer (2026-12-24): the panel gets a page to start from, with the sign-in, some
links and help. Put off the same day, until the three extensions work on every kind of site:
online, offline, on the own computer and in the cloud. Two things to keep when it is taken up:

- It is no step before the first question. The empty panel already offers the last chats and
  questions to ask.
- It is useful without the sign-in, too.

## Affected paths and ownership

- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/_space/`:
  `_server.py`, `_utils/_sign_in.py` (new), `_utils/_site_profiles.py`, `site_profiles.json`,
  `requirements.txt` with its lock file (`cryptography` for the signature)
- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/`, `_sphinx_ai_learn/`,
  `_sphinx_feedback/`: `__init__.py`, `_static/docs-sign-in.js` (new)
- `tools/maint_tools/docs_stack_ui_data/stack/issuer.py` (new): stands for Google in the tests
- `maintenances/_externals/_sphinx_ext/_notes/`: the area records of the three extensions

## Constraints and non-goals

- No reader needs an account, and no text pushes towards one.
- No user names, passwords, profiles or roles beyond "owner".
- An own API key stays in the browser. The sign-in does not carry it to another device.
- The Cloudflare worker does not take the sign-in. Its `/health` says so, and no button shows.
- Sphinx refuses a setting that two extensions register. Each checks first whether
  `docs_sign_in` exists.
- No old form of anything has to keep working.

## Edge cases to cover

- the script of Google is blocked (Content Security Policy, content blocker, no network)
- the pop-up is blocked, or closed without a choice
- Safari and Firefox, which have no browser dialog for it; an iPhone; the browser inside
  another app
- the session ends while an answer is written: the answer goes on, the next question says it
- signed out in one tab while another one is open; two accounts in two tabs
- two sites with two client IDs at one proxy; the same reader on both
- the proxy restarts, and all sessions with it; the paid window is closed
- a preview of a pull request, `file://`, an isolated panel: an origin that Google does not
  know. No button.
- the keys of Google change; Google cannot be reached for a day
- a clock that is wrong by minutes
- a name with 200 characters, right-to-left text, emoji or invisible characters
- an account of a school that blocks other apps
- forty readers behind one address, ten of them signed in

## How to review

**Every step: refuse it if one answer is "no"**

1. Does everything still work signed out? Run the browser cases with the sign-in off: same
   results as before the pull request.
2. Is a page without a client ID unchanged? No new request, no new script.
3. Does the network list of the browser show no request to Google before the press?
4. Does a search of the log, the store and the pull requests of the test find no address, no
   name, no `sub` and no token?
5. Is every refusal one plain sentence, and does the reader keep what they typed?
6. Is the new code smaller than what it replaces or needs? One script, one module.
7. Is each new secret named in the README of the proxy, checked at the start and never logged?

**Step 1, the proxy.** `issuer.py` signs tokens with a key of its own. The proxy takes another
issuer than Google only from an environment variable, and refuses to start with it on a Space.
Send each of these; all but the first must be refused, with one code and without a detail:

| Token | What it tries |
|---|---|
| good | the normal way |
| signed with another key; `alg: none`; `HS256` with the public key as secret | a forged one |
| `aud` of another app; `aud` of another site at the same proxy | one that was meant for somebody else |
| `iss` with another host | another issuer |
| expired; issued in the future | an old one |
| without the nonce; with a used nonce; with the nonce of another site | a stolen one |
| the same token twice | a repeated one |
| 1 MB long; no JSON; a list where a text belongs | a broken one |

Then: 1,000 sign-ins with an unknown `kid` fetch the keys of Google at most once a minute. A
session of one site does not work on the other. After **Sign out** the next request is refused.
After **Forget me** the store holds nothing with that number. Mutation spec: remove one check at
a time; a test must fail for each.

**Step 2 and 3, the pages.** Cases for main, learn and template, on a computer and a phone:
sign in, ask, reload, go to another page, sign out; the blocked script; the closed pop-up; the
ended session in the middle of an answer. By keyboard: the button is reached, has a name, and the
focus comes back to it. A contribution made signed in and one made signed out are compared byte
for byte.

**Step 4, the owner.** The right account opens the window. The right account after six minutes,
a wrong account and a session from a documentation page do not.

**By hand, only the maintainer can do it.** A real account in Chrome, Firefox, Safari and on a
phone, on the published test site: the name on Google's screen, the links to the home page and the
privacy page, a second sign-in, **Forget me**, and removing the site from the list of connected
apps in the Google account.

**Security review S1–S8** of the pull request template, with the table of tokens as evidence.
Something that can be used against a public site goes the way of `SECURITY.md`, not into a pull
request.

## Verification / acceptance criteria

- With the sign-in off, the built pages of all three sites do not change.
- All tokens of the table get their answer, and every mutation of a check is found.
- No request to Google before the press, in the network list of every case.
- Forty readers behind one address: each signed-in one can use the own limit.
- The new browser cases pass on all sites, and all old ones still do.
- The maintainer has done the part by hand once, on all four browsers.

## Documentation impact

- README of the three extensions: the setting, what readers see, what is kept.
- README of the proxy: the entry in the profile, the secrets, the routes, forgetting.
- Every site that switches it on: a privacy page. A text to start from belongs to step 1.

## Release-note promotion

Required for each step that readers or owners see, in the section of the extension it changes.
