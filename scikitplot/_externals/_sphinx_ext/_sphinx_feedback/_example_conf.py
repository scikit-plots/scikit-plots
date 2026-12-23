# scikitplot/_externals/_sphinx_ext/_sphinx_feedback/_example_conf.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Example Sphinx ``conf.py`` settings for the page-feedback extension.

Every ``feedback_*`` value the extension registers is assigned below, with
its default, its allowed values and what it is for. The live assignments
describe one complete, generic site that uses this extension **on its own**
(no AI assistant, any theme). The sections after it show what changes for a
site that also loads the AI assistant, for the two Scikit-Plots sites, and
for the service each site posts to.

Usage
-----
Copy the settings you need into your project's ``conf.py``. The extension is
named by where it is imported from:

* installed library: ``"scikitplot._externals._sphinx_ext._sphinx_feedback"``
* vendored stack in a documentation source tree:
  ``"_sphinx_ext._sphinx_feedback"``

Use one form for every ``_sphinx_ext`` member of a build; mixing the two is
refused at setup.

Quick start
-----------
The smallest configuration that renders working controls::

    extensions = ["scikitplot._externals._sphinx_ext._sphinx_feedback"]
    feedback_page_enabled = True
    feedback_site_id = "my-docs"
    feedback_endpoint = "https://feedback.example.org/v1/feedback"

All three are required: an enabled page with quick or detailed controls and
no ``feedback_endpoint`` stops the build with a configuration error. No
counters are shown until ``feedback_events_dir`` names the folder your
storage writes reviewed events to.

Notes
-----
**What every site must get right.** Three values must agree for submissions
to be accepted, and two for the build to succeed:

1. ``feedback_site_id`` (here) must be listed in the service's
   ``FEEDBACK_ALLOWED_SITE_IDS`` whenever that allowlist is set; otherwise the
   service answers ``422 site_not_allowed``.
2. The site's origin (scheme + host, no path: ``https://user.github.io``,
   not ``https://user.github.io/dev/``) must be in the service's CORS
   allowlist; otherwise the browser blocks the response.
3. ``feedback_events_dir`` must name the folder the service's storage route
   writes this site's events to, as seen from this ``conf.py``; otherwise
   every page shows zero.

**Privacy.** No request is made on page view, and the browser keeps no
cookies or visitor IDs. ``conf.py`` values are published in every page's HTML,
so never put a token or secret here; service credentials live only in the
service's environment.

**Developer note.** This module is documentation that happens to be valid
Python. ``tests/test_feedback_site_builds.py`` builds a site from its ``feedback_*``
values, so an example that drifts from what the extension accepts fails the
test suite.

See Also
--------
README.md : Design, contracts, service deployment and threat model.
scikitplot._externals._sphinx_ext._sphinx_ai_assistant._example_conf :
    The AI-assistant settings; independent of everything here.
"""

# ---------------------------------------------------------------------------
# 1. Extension
# ---------------------------------------------------------------------------
# The page-feedback extension imports nothing from the AI assistant or AI
# Learn, so it can be listed alone. Listing the AI assistant as well is
# supported; see section 7.
extensions = [
    # ... your other extensions ...
    "scikitplot._externals._sphinx_ext._sphinx_feedback",
]

# ---------------------------------------------------------------------------
# 2. Switch and identity
# ---------------------------------------------------------------------------
# bool, default False. Nothing is rendered and no asset is added while False.
feedback_page_enabled = True

# str, default "docs". A stable ASCII identifier for this logical site. It
# is event data, the key the service's FEEDBACK_ALLOWED_SITE_IDS and routes
# are checked against, and the site whose events are counted. Give every public site its own
# value; two sites that share a value share counters.
feedback_site_id = "my-docs"

# str, default "". The docs line this build publishes; it is event data, and
# only events of this channel are counted. Blank derives it from Sphinx
# ``release``: "0.5.dev0" -> "dev", "0.5.1" or "0.5.0rc1" -> "0.5". A release
# that is not canonical PEP 440 ("" or "v0.5") stops the build, so an
# unversioned site sets a fixed value, for example "latest". Name a line that
# keeps its meaning ("0.5"), never a moving alias ("stable").
feedback_channel = ""

# str, default "". When set, only events given on this page revision are
# counted, so feedback on an older revision is not shown as current.
feedback_page_revision = ""

# ---------------------------------------------------------------------------
# 3. Feedback service
# ---------------------------------------------------------------------------
# str, default "". Required while feedback_page_enabled is True (the build
# stops without it). Three forms:
#   "/v1/feedback"                              same origin as the docs: no
#                                               CORS; intranet, offline, one
#                                               server behind a reverse proxy
#   "https://feedback.example.org/v1/feedback"  hosted service
#   "http://feedback.internal:8080/v1/feedback" intranet (needs the
#                                               "private-network" policy)
# No credentials, query or fragment. Never inherited from AI-assistant endpoint
# profiles, so a chat-only service cannot become feedback authority by accident.
feedback_endpoint = "https://feedback.example.org/v1/feedback"

# "strict" | "private-network" | "any"; default "strict".
#   strict           HTTPS on 443, loopback HTTP(S), same-origin path
#   private-network  + HTTPS on any port, HTTP to private hosts: RFC 1918 /
#                    CGNAT / link-local / unique-local IPs, single-label names,
#                    *.internal, *.local, *.localhost, *.home.arpa
#   any              + HTTP to any host (comments travel unencrypted)
# A browser blocks http:// from an https:// page whatever this says.
feedback_endpoint_policy = "strict"

# list[str], default []. Extra private name suffixes for "private-network",
# for example [".corp.example"]. Matching is lexical; no DNS lookup is made.
feedback_private_host_suffixes = []

# ---------------------------------------------------------------------------
# 4. Placement (theme-tolerant)
# ---------------------------------------------------------------------------
# "auto" | "sidebar" | "main-bottom" | "floating" | "none"; default "sidebar".
feedback_position = "sidebar"

# bool, default True. Also mirror the controls at the end of the main
# content. Both views share one controller, one request and one state.
feedback_page_main = True

# "main-bottom" | "none"; default "main-bottom". Used when no sidebar
# selector matches, so an unknown theme still shows the controls.
feedback_position_fallback = "main-bottom"

# list[str] or None, default None (built-in list). Tried in order. The
# built-in lists are:
#   sidebar: aside[role="complementary"], .bd-sidebar-secondary, .bd-toc,
#            .toc-sidebar, .toc-drawer, .sphinxsidebar
#   main:    article[role="main"], article.bd-article, div.rst-content,
#            [role="main"], main, div.document, div.body, article
# Set a list only for a theme none of these match; a non-empty list of at
# most 32 selectors replaces the built-in list.
feedback_sidebar_selectors = None
feedback_main_selectors = None

# Escape hatch: put ``.. feedback::`` (option ``:layout: compact|full``) in a
# page to mount the controls exactly there.

# ---------------------------------------------------------------------------
# 5. Which pages
# ---------------------------------------------------------------------------
# fnmatch patterns over Sphinx page names. Exclude wins.
feedback_include = ["**"]
feedback_exclude = ["search", "genindex", "py-modindex", "404"]
# A site that also enables AI Learn adds its pages here, for example
# "learn/**", because those pages own their section/generation feedback.

# ---------------------------------------------------------------------------
# 6. Controls and reviewed counters
# ---------------------------------------------------------------------------
feedback_quick_enabled = True  # thumbs up/down
feedback_detailed_enabled = True  # -5..+5 rating panel
feedback_comment_enabled = True  # optional comment in the panel
feedback_contributor_enabled = True  # optional credit in the panel

# Per-button count side: "left" | "right" for each key.
feedback_buttons_ratings = {
    "left_button_rating": "left",
    "right_button_rating": "right",
}

# bool, default True; "embedded" | "none", default "embedded". Counters are
# counted from reviewed event files at build time; nothing is fetched on
# page view.
feedback_counter_enabled = True
feedback_counter_source = "embedded"

# str, default "". The folder of reviewed event files the build counts,
# relative to this conf.py's directory. It may use {site_id} and {channel}:
#
#   ""                      no counters (hidden, unknown).
#   "_feedback/{channel}"   the folder a route per channel writes to, e.g. a
#                           route with paths.feedback
#                           "docs/source/_feedback/{channel}" and this file
#                           in docs/source.
#
# The folder holds the files the git providers write after a review is
# merged (pages/<digest>/<feedback id>.json), so it is the complete reviewed
# set: a page with no event shows 0 / 0, and a channel with no folder yet
# shows 0 everywhere. Events of other sites or channels in it are skipped.
# It may not leave this directory. Answers in a repository of their own are
# cloned into it before the build:
#   git clone --depth 1 https://github.com/lab/course-feedback docs/source/_feedback
# A database is exported into it:
#   python -m scikitplot._externals._sphinx_ext._sphinx_feedback export \
#       --site-id my-docs --channel dev --sqlite feedback.sqlite3 \
#       --out docs/source/_feedback/dev
feedback_events_dir = ""

# ---------------------------------------------------------------------------
# 7. With the AI assistant
# ---------------------------------------------------------------------------
# Nothing above changes. List both extensions; they share no state and no
# configuration. When one public proxy hosts both, derive both URLs from one
# base so they move together, and still set feedback_endpoint explicitly:
#
#   import os
#
#   extensions += ["scikitplot._externals._sphinx_ext._sphinx_ai_assistant"]
#   _PROXY_BASE = (os.environ.get("AI_PROXY_BASE") or "https://proxy.example.org").rstrip("/")
#   ai_assistant_endpoint_profiles = {"default": {"label": "Default", "base": _PROXY_BASE}}
#   feedback_endpoint = (os.environ.get("FEEDBACK_PROXY_BASE") or _PROXY_BASE).rstrip("/") + "/v1/feedback"
#
# The AI assistant's own "Was this helpful?" panel feedback is a separate
# feature (ai_assistant_panel_feedback) and does not replace page feedback.

# ---------------------------------------------------------------------------
# 8. The two Scikit-Plots sites (one shared proxy)
# ---------------------------------------------------------------------------
# Both post to https://scikit-plots-ai.hf.space/v1/feedback. The proxy's
# shipped routes store each site's reviewed events in its own repository under
# docs/source/_feedback/<channel>, and both origins are in its CORS list.
#
#   https://scikit-plots-learn.readthedocs.io/en/latest/
#       feedback_site_id = "scikit-plots-learn"
#       feedback_channel = "latest"                                 # unversioned
#       feedback_events_dir = "_feedback/{channel}"   # scikit-plots/learn
#
#   https://scikit-plots.github.io/dev/
#       feedback_site_id = "scikit-plots"
#       feedback_channel = ""          # from release 0.5.devN: "dev"
#       feedback_events_dir = "_feedback/{channel}"   # scikit-plots/scikit-plots

# ---------------------------------------------------------------------------
# 9. Your own service (environment of the service, never conf.py)
# ---------------------------------------------------------------------------
# Generate both halves for your site, validated:
#
#   python -m scikitplot._externals._sphinx_ext._sphinx_feedback init \
#       --site-id my-docs --endpoint /v1/feedback --site https://github.com/lab/course
#
# Standalone ASGI adapter shipped with the extension:
#
#   uvicorn scikitplot._externals._sphinx_ext._sphinx_feedback._service.app:app
#
# Where answers are kept. The address of the repository of the site is enough:
#
#   FEEDBACK_SITE=https://github.com/lab/course     # -> lab/course-feedback
#   FEEDBACK_GITHUB_TOKEN=...                       # its key, in the secret store
#
# Another place, in one word; more after a comma are copies:
#
#   FEEDBACK_STORAGE=github, gitlab                 # and lab/course-feedback-backup
#   FEEDBACK_STORAGE=site@main:docs/_feedback/{channel}      # a folder of the site
#   FEEDBACK_STORAGE=gitlab:https://git.example.org/lab/answers   # an own server
#   FEEDBACK_STORAGE=sqlite:/srv/feedback/feedback.sqlite3   # no network
#   FEEDBACK_STORAGE=/srv/feedback/repo             # a commit per event, no network
#   FEEDBACK_STORAGE=https://ingest.example/v1/events        # (+ signing secret
#       FEEDBACK_WEBHOOK_TOKEN): Cloudflare Worker + D1 (reference receiver in
#       _service/receivers/), pipelines, intranet systems
#   FEEDBACK_STORAGE=[{"id": ..., "provider": ...}]  # written out, for a Python
#       adapter of your own or a Bitbucket Data Center (README, "Storage providers")
#   FEEDBACK_ROUTES_FILE=/srv/feedback/routes.json  # instead: many sites, one service
#
# Common settings:
#
#   FEEDBACK_ALLOWED_SITE_IDS=my-docs,my-other-docs     # blank = any site_id
#   FEEDBACK_ALLOWED_ORIGINS=https://docs.example.org   # not needed same-origin
#   FEEDBACK_ORIGIN_POLICY=strict                       # or private-network / any
#   FEEDBACK_PRIVATE_HOST_SUFFIXES=.corp.example
#   FEEDBACK_PAGE_AUTHORITY_FILE=/srv/feedback/page-authority.json  # optional
#   FEEDBACK_TRUSTED_PROXY_CIDRS=10.0.0.0/8             # only behind your proxy
#
# Logs: logger "sphinx_feedback.service"; comments, credit, addresses and
# secrets are never logged (README, "Logging").
#
# Before enabling a forge, check it read-only with the service's environment:
#
#   python -m scikitplot._externals._sphinx_ext._sphinx_feedback check-provider
#
# Counters: a merged review adds an event file that the next build counts
# (feedback_events_dir, section 6).
#
# On the Scikit-Plots Hugging Face proxy the same FEEDBACK_ALLOWED_SITE_IDS
# variable overrides its default, and ALLOWED_ORIGINS adds browser origins.
