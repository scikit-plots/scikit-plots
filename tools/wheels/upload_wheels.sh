#!/bin/bash

# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
#
# Adapted from NumPy's wheel upload helper and extended with
# exponential-backoff retry logic (originally in upload_with_retry.sh,
# now merged here so a single `source` is all callers need).
# https://github.com/numpy/numpy/blob/main/tools/wheels/upload_wheels.sh
# https://docs.anaconda.com/anacondaorg/user-guide/packages/standard-python-packages/
#
# WHY RETRY EXISTS
# ────────────────
# Anaconda.org returns HTTP 503 Service Unavailable when its API is under
# high load.  The anaconda CLI propagates that as a Python ServerError and
# exits non-zero, aborting the entire upload even though every artifact is
# perfectly valid.  The failure is 100% transient (the server recovers in
# seconds to minutes), so the correct fix is an exponential-backoff retry
# loop applied per-artifact, NOT a rebuild.
#
# RETRY DESIGN CONSTRAINTS
# ─────────────────────────
# • Retry ONLY on transient server/gateway failures (see
#   _upload_error_is_transient): 408, 425, 429, 502, 503, 504 and the Cloudflare
#   520-524 range in an HTTP status position, or the matching phrases
#   (Service Unavailable, high load, Bad Gateway, Gateway Timeout, Too Many
#   Requests, connection reset/aborted, timed out). Anaconda.org sits behind
#   Cloudflare: a 524 ("origin timed out") failed a win_arm64 upload on
#   2026-12-12 as "non-retryable" when only 503 was recognised.
#   Auth (401/403), bad-request (400/422), 500 and local I/O errors are
#   permanent and must surface immediately — never masked by retrying.
#   `upload --force` replaces a file the server may have stored before it
#   timed out, so a retry is idempotent.
# • Per-artifact retry budget: one slow file cannot starve the rest.
# • Each artifact is uploaded independently; a 503 on one never aborts others.
# • find + NUL delimiters for safe enumeration (handles spaces in filenames,
#   no shell glob-expansion surprises, deterministic sort order).
#
# ARTIFACT DISCOVERY (in priority order)
# ───────────────────────────────────────
# 1. $ARTIFACTS_PATH env var (set by CI job)       → search that directory
# 2. Auto-detect: ./dist contains *.gz             → sdist path
# 3. Auto-detect: ./wheelhouse contains *.whl      → wheel path
#
# TUNEABLE VIA ENVIRONMENT (optional — sane defaults apply)
# ──────────────────────────────────────────────────────────
#   UPLOAD_MAX_ATTEMPTS  = 5    total attempts per artifact before giving up
#   UPLOAD_RETRY_DELAY   = 30   initial back-off delay in seconds
#   UPLOAD_MAX_DELAY     = 300  back-off ceiling in seconds (5 min)
#   ANACONDA_LABEL       = ""   (optional) Anaconda.org label/channel to upload
#                                to, e.g. "main-pyodide-0.29.4". Passed as
#                                `anaconda upload --label <value>` when set.
#                                Unset or empty (the default) ⇒ no --label
#                                flag at all ⇒ anaconda-client's own default
#                                label ("main") is used — IDENTICAL to this
#                                script's behavior before ANACONDA_LABEL
#                                existed. Callers that never set this variable
#                                (any other CI workflow sourcing this file)
#                                are completely unaffected — this is an
#                                additive, opt-in parameter, not a new
#                                required input.
#
# TIMING PROFILE (defaults)
# ─────────────────────────
#   attempt 1  → fail → wait  30 s
#   attempt 2  → fail → wait  60 s
#   attempt 3  → fail → wait 120 s
#   attempt 4  → fail → wait 240 s
#   attempt 5  → fail → give up  (worst-case ≈ 7.5 min per artifact)

set -Eeuo pipefail

# Initialise trigger flags so `set -u` never fires on unbound variables.
# The POSIX no-op `:` assigns a default without overriding a value already
# exported by the caller (CI matrix env, Travis, etc.).
: "${IS_PUSH:="false"}"
: "${IS_SCHEDULE_DISPATCH:="false"}"

# ANACONDA_LABEL: optional, defaults to empty. Empty ⇒ no --label flag is
# passed to `anaconda upload` ⇒ anaconda-client's own default ("main") is
# used, exactly as before this variable existed. A caller (e.g. a CI matrix
# row) opts in by exporting ANACONDA_LABEL before calling upload_wheels;
# anything that doesn't export it gets the unchanged, pre-existing behavior.
: "${ANACONDA_LABEL:=}"

# ANACONDA_CLI: the argv prefix used for EVERY anaconda-client invocation
# (version probe, upload, and any future diagnostic).  It is an array, not a
# string, so that a multi-word launcher such as
#   (conda run --no-capture-output -n upload anaconda)
# is expanded as separate argv entries rather than being re-split by the shell.
#
# WHY THIS EXISTS
# ───────────────
# upload_wheels() may obtain the client in one of two ways (conda env, or pip
# into whatever interpreter is first on PATH).  Previously the install step and
# the upload step chose independently: the script created a conda env named
# "upload", then called a BARE `anaconda`, which PATH resolved to the base
# Miniconda installation instead.  On runners where those two resolve to
# different anaconda-client versions the uploader silently used a client that
# was never probed.  ANACONDA_CLI removes that ambiguity: whichever branch
# succeeds in upload_wheels() sets this array, and every later call uses it.
#
# Default: the bare command, preserving the previous behavior for any caller
# that invokes anaconda_upload_with_retry() without calling upload_wheels().
declare -a ANACONDA_CLI=(anaconda)

# ANACONDA_PY: the interpreter that owns the anaconda-client installation
# selected above. Used only for probes that must be CLI-generation-agnostic
# (package metadata, API reachability), never for the upload itself.
declare -a ANACONDA_PY=(python)

# ── set_travis_vars ──────────────────────────────────────────────────────────
# Translates Travis-CI event variables into the IS_PUSH / IS_SCHEDULE_DISPATCH
# flags consumed by set_upload_vars.
set_travis_vars() {
    echo "TRAVIS_EVENT_TYPE is $TRAVIS_EVENT_TYPE"
    echo "TRAVIS_TAG is $TRAVIS_TAG"
    if [[ "$TRAVIS_EVENT_TYPE" == "push" && "$TRAVIS_TAG" == v* ]]; then
        IS_PUSH="true"
    else
        IS_PUSH="false"
    fi
    if [[ "$TRAVIS_EVENT_TYPE" == "cron" ]]; then
        IS_SCHEDULE_DISPATCH="true"
    else
        IS_SCHEDULE_DISPATCH="false"
    fi
}

# ── set_upload_vars ──────────────────────────────────────────────────────────
# Exports ANACONDA_UPLOAD, USERNAME, and TOKEN based on event type.
# Must be called before upload_wheels.
set_upload_vars() {
    echo "IS_PUSH is $IS_PUSH"
    echo "IS_SCHEDULE_DISPATCH is $IS_SCHEDULE_DISPATCH"
    if [[ "$IS_PUSH" == "true" ]]; then
        echo "EVENT: push and tag event"
        export ANACONDA_UPLOAD="true"
        export USERNAME="scikit-plots-wheels-staging"
        export TOKEN="$SKPLT_STAGING_UPLOAD_TOKEN"
    elif [[ "$IS_SCHEDULE_DISPATCH" == "true" ]]; then
        echo "EVENT: scheduled or dispatched event"
        export ANACONDA_UPLOAD="true"
        export USERNAME="scikit-plots-wheels-staging-nightly"
        export TOKEN="$SKPLT_STAGING_UPLOAD_TOKEN_NIGHTLY"
    else
        echo "EVENT: non-dispatch event"
        export ANACONDA_UPLOAD="false"
    fi
}

# ── _upload_error_is_transient ──────────────────────────────────────────────
# Decide, from anaconda-client's output, whether a failed upload may succeed
# when retried. Deterministic: a fixed list of HTTP statuses, matched only
# where the client prints a status ("-> 524", ", 524)", "HTTP 503",
# "status 502"), so a number inside a file name or hash never matches; plus a
# fixed list of phrases. A bare "503" anywhere still counts, as it did before.
#
# Parameters
# ----------
# $1 : the client's combined stdout and stderr
#
# Returns
# -------
# 0 when the failure is transient (retry), 1 otherwise.
_UPLOAD_TRANSIENT_STATUS='408|425|429|502|503|504|520|521|522|523|524'
_upload_error_is_transient() {
    local text="$1"
    local codes="$_UPLOAD_TRANSIENT_STATUS"
    if printf '%s\n' "$text" | grep -qE \
        "(-> |, |HTTP(/[0-9.]+)? |[Ss]tatus( code)?[ :=]+)(${codes})([^0-9]|\$)"; then
        return 0
    fi
    if printf '%s\n' "$text" | grep -qiE \
        'service.unavailable|high.load|bad.gateway|gateway.time-?out|too.many.requests|connection (reset|aborted)|timed.out|(^|[^0-9])503([^0-9]|$)'; then
        return 0
    fi
    return 1
}

# ── anaconda_upload_with_retry ───────────────────────────────────────────────
# Upload a single artifact with exponential-backoff retry on transient
# server/gateway failures (_upload_error_is_transient).
#
# All other failure codes (401, 403, 400/422, 500, local I/O) are surfaced
# immediately: retrying them can never succeed and would only delay the error.
#
# Parameters
# ----------
# $1 : path to the artifact (.whl, .tar.gz, or .gz)
#
# Environment (exported by set_upload_vars)
# -----------
# TOKEN               : Anaconda.org API token
# USERNAME            : Anaconda.org target user or organisation
# ANACONDA_LABEL      : (optional) label/channel to upload to. Empty/unset
#                        ⇒ no --label flag ⇒ anaconda-client's default
#                        ("main"). Non-empty ⇒ `--label "$ANACONDA_LABEL"`.
# ANACONDA_CLI        : argv array for the anaconda-client launcher, resolved
#                        by upload_wheels(). Defaults to (anaconda).
#
# Tuneable (optional env vars with sane defaults)
# --------
# UPLOAD_MAX_ATTEMPTS : total attempts per artifact  (default: 5)
# UPLOAD_RETRY_DELAY  : initial back-off in seconds  (default: 30)
# UPLOAD_MAX_DELAY    : back-off ceiling in seconds  (default: 300)
#
# Returns
# -------
# 0 on success; non-zero on permanent failure or exhausted retry budget.
anaconda_upload_with_retry() {
    local artifact="$1"
    local basename_f; basename_f="$(basename "$artifact")"
    local max_attempts="${UPLOAD_MAX_ATTEMPTS:-5}"
    local delay="${UPLOAD_RETRY_DELAY:-30}"
    local max_delay="${UPLOAD_MAX_DELAY:-300}"
    local attempt=1
    local rc=0
    local out=""
    local next_delay=0  # declared once here; assigned inside the loop below

    # Build the --label arg ONCE per artifact (not per attempt) — the value
    # never changes across retries of the same upload.
    # Empty ANACONDA_LABEL (the default) ⇒ no --label flag ⇒ anaconda-client
    # uploads to its own default label ("main"), matching pre-existing
    # behavior for every caller that doesn't set this variable.
    local -a label_args=()
    local label_display="main"  # (default)
    if [[ -n "${ANACONDA_LABEL:-}" ]]; then
        label_args=(--label "$ANACONDA_LABEL")
        label_display="$ANACONDA_LABEL"
    fi

    while (( attempt <= max_attempts )); do
        echo "⏫  [${attempt}/${max_attempts}] ${basename_f}  →  label: ${label_display}"

        # Temporarily disable errexit so we can capture both stdout+stderr
        # and the exit code in a single step.  set -e is restored immediately
        # afterwards so the outer errexit contract is never broken.
        set +e
        out=$("${ANACONDA_CLI[@]}" --verbose -q -t "$TOKEN" upload --force \
            ${label_args[@]+"${label_args[@]}"} \
            -u "$USERNAME" "$artifact" 2>&1)
        rc=$?
        set -e

        echo "$out"

        # ── Success ──────────────────────────────────────────────────────────
        if (( rc == 0 )); then
            echo "✅  Uploaded: ${basename_f}  →  label: ${label_display}"
            return 0
        fi

        # ── Permanent failure — surface immediately ───────────────────────────
        # Only a transient server/gateway failure is worth retrying (see
        # _upload_error_is_transient). Auth (401/403) and request errors
        # (400/422) will never succeed on retry and must not be swallowed.
        if ! _upload_error_is_transient "$out"; then
            echo "❌  Non-retryable failure for ${basename_f} (exit ${rc})"
            return $rc
        fi

        # ── Retry budget exhausted ────────────────────────────────────────────
        if (( attempt >= max_attempts )); then
            echo "❌  Giving up after ${max_attempts} attempt(s)" \
                 "(transient server error persists): ${basename_f}"
            return $rc
        fi

        # ── Back-off then retry ───────────────────────────────────────────────
        # Arithmetic substitution $((…)) always exits 0, so it is safe under
        # set -e.  It also avoids the separate `local` + assignment pattern
        # because next_delay is already declared above.
        next_delay=$(( delay * 2 < max_delay ? delay * 2 : max_delay ))
        echo "⚠️   Anaconda.org transient server error — retrying in ${delay}s" \
             "(attempt ${attempt}/${max_attempts}; next back-off ${next_delay}s)"
        sleep "$delay"
        delay=$next_delay

        # Use arithmetic substitution rather than (( attempt++ )).
        # Under set -e, a standalone (( expr )) exits 1 when the expression
        # evaluates to 0.  attempt starts at 1 so (( attempt++ )) would never
        # actually evaluate to 0 here, but $((…)) is unconditionally safe and
        # expresses the intent without relying on that invariant.
        attempt=$(( attempt + 1 ))
    done
}

# ── upload_wheels ────────────────────────────────────────────────────────────
# Install anaconda-client, resolve the artifact directory, then upload each
# file individually via anaconda_upload_with_retry.
#
# A transient 503 on one artifact no longer aborts the rest: all failures are
# collected and a non-zero exit is returned only after every file has been
# attempted.
#
# Environment (set by set_upload_vars and CI job env)
# -----------
# ANACONDA_UPLOAD : must equal "true" to proceed — anything else skips upload
# TOKEN           : Anaconda.org API token         (from set_upload_vars)
# USERNAME        : Anaconda.org target user/org   (from set_upload_vars)
# ARTIFACTS_PATH  : (optional) directory containing artifacts  (set by CI job)
# ANACONDA_LABEL  : (optional) label/channel to upload to. Empty/unset is the
#                    default and preserves the exact pre-existing behavior
#                    (no --label flag). See file header for details. A caller
#                    that wants to upload the SAME artifacts to multiple
#                    labels calls upload_wheels() multiple times, re-exporting
#                    ANACONDA_LABEL to a different value between calls.
# CONDA           : (optional) path to conda installation base (set by runner)
upload_wheels() {
    echo "PWD: ${PWD}"
    ls -lah

    # ── Guard: only upload when explicitly enabled ───────────────────────────
    # Checked BEFORE installing anaconda-client: a PR / non-dispatch job has
    # nothing to upload, so provisioning a conda environment there is pure cost
    # and pure risk (network, solver, disk) for an operation that returns 0
    # immediately afterwards.
    if [[ "${ANACONDA_UPLOAD:-false}" != "true" ]]; then
        echo "ANACONDA_UPLOAD is not 'true' — skipping upload"
        return 0
    fi

    if [[ -z "${TOKEN:-}" ]]; then
        echo "TOKEN is not set — skipping upload"
        return 0
    fi

    # ── Resolve anaconda-client (exactly one source, never a mix) ────────────
    # Two supported provisioning models, tried in order:
    #
    #   1. conda env "upload"  → invoked via `conda run`, NOT `conda activate`.
    #      `conda activate` needs `etc/profile.d/conda.sh` to have been sourced
    #      into the current shell; in a non-interactive CI step that is not
    #      guaranteed, and when it fails the subsequent bare `anaconda` silently
    #      resolves to whatever is first on PATH — i.e. the base installation.
    #      `conda run` requires no shell initialisation and is unambiguous.
    #
    #   2. pip into the current interpreter → fallback for runners where
    #      anaconda-client is not installable via conda (e.g. win-arm64).
    #
    # Whichever branch wins sets ANACONDA_CLI, and the SAME argv is used for the
    # version probe printed below and for the real upload. There is no longer a
    # path where the probed client and the invoked client can differ.
    if [[ -n "${CONDA:-}" ]]; then
        # Guard against set -u: CONDA may be unset on pip-only runners.
        export PATH="${CONDA}/bin:${PATH}"
    fi

    # `conda create` fails when the env already exists (re-run of a job, warm
    # runner image), so fall through to `conda install` for idempotency rather
    # than treating "already provisioned" as a failure.
    if command -v conda > /dev/null 2>&1 \
        && { conda create -y -n upload -c conda-forge anaconda-client \
             || conda install -y -n upload -c conda-forge anaconda-client; }
    then
        # --no-capture-output makes `conda run` pass the child's stdout/stderr
        # straight through to this shell's fds. That keeps the existing
        # `out=$(... 2>&1)` capture and `$?` propagation in
        # anaconda_upload_with_retry byte-for-byte accurate.
        ANACONDA_CLI=(conda run --no-capture-output -n upload anaconda)
        ANACONDA_PY=(conda run --no-capture-output -n upload python)
        echo "anaconda-client source: conda env 'upload'"
    else
        python -m pip install --quiet --no-cache-dir anaconda-client
        ANACONDA_CLI=(anaconda)
        ANACONDA_PY=(python)
        echo "anaconda-client source: pip (current interpreter)"
    fi

    # ── Client usability + identity probe ────────────────────────────────────
    # NOT `anaconda --version`: that option does not exist in ANY currently
    # released anaconda-client. Verified locally against both CLI generations:
    #
    #   anaconda-client 1.14.1 (argparse CLI) : `--version` → exit 2
    #   anaconda-client 1.15.0 (click CLI)    : `--version` → exit 2,
    #                                           "No such option: --version"
    #
    # (1.15.0's own `--help` lists `--version`, but the top-level group rejects
    # it before the plugin that provides it is loaded. The help text is wrong;
    # the exit code is not.)  `--help` exits 0 on both, so it is the portable
    # "is this entry point invocable" gate.
    #
    # The version STRING comes from package metadata via the matching
    # interpreter, which is stable across CLI rewrites and is the diagnostic
    # that actually matters here — it names the client that will do the upload.
    "${ANACONDA_PY[@]}" --version
    if ! "${ANACONDA_CLI[@]}" --help > /dev/null; then
        echo "❌  anaconda-client entry point is not invocable via:" \
             "${ANACONDA_CLI[*]}"
        return 1
    fi
    "${ANACONDA_PY[@]}" -c \
        'import importlib.metadata as m; print("anaconda-client:", m.version("anaconda-client"))'

    # ── Pre-flight API reachability diagnostic (non-fatal) ───────────────────
    # anaconda-client performs an unauthenticated `HEAD https://api.anaconda.org`
    # before every upload (binstar_client.Binstar.check_server). When that HEAD
    # raises — TLS/CA failure, DNS, proxy — or returns 404, the client reports
    # only "API server is unavailable." and discards the underlying exception
    # into __cause__, which never reaches the CI log.
    #
    # That opaque message is precisely what a failing runner emits, so this
    # probe re-runs the same check and prints the full exception chain BEFORE
    # the upload. It never gates the upload: a transient blip here is handled
    # by anaconda_upload_with_retry, and a false negative must not fail a job
    # that would otherwise succeed.
    "${ANACONDA_PY[@]}" -c '
import sys
try:
    from binstar_client import Binstar
except Exception as exc:  # client too old/new for this import path
    print("api probe: skipped (%s: %s)" % (type(exc).__name__, exc))
    sys.exit(0)
try:
    Binstar().check_server()
    print("api probe: https://api.anaconda.org reachable")
except Exception as exc:
    print("api probe: UNREACHABLE -> %s: %s" % (type(exc).__name__, exc))
    cause = exc.__cause__
    while cause is not None:
        print("  caused by: %s: %s" % (type(cause).__name__, cause))
        cause = cause.__cause__
' || true

    echo "TOKEN found, scanning for artifacts..."

    # ── Artifact directory resolution ─────────────────────────────────────────
    # Priority 1: $ARTIFACTS_PATH from the CI job env (e.g. "wheelhouse",
    #             "dist").  Relative values are resolved against $PWD so that
    #             find receives an absolute path regardless of working directory.
    # Priority 2: Auto-detect ./dist (sdist) or ./wheelhouse (wheels).
    local artifacts_dir=""

    if [[ -n "${ARTIFACTS_PATH:-}" ]]; then
        if [[ "$ARTIFACTS_PATH" == /* ]]; then
            artifacts_dir="$ARTIFACTS_PATH"
        else
            artifacts_dir="${PWD}/${ARTIFACTS_PATH}"
        fi
        echo "Using ARTIFACTS_PATH: ${artifacts_dir}"
    elif compgen -G "./dist/*.gz" > /dev/null 2>&1; then
        echo "Auto-detected sdist(s) in ./dist"
        artifacts_dir="${PWD}/dist"
    elif compgen -G "./wheelhouse/*.whl" > /dev/null 2>&1; then
        echo "Auto-detected wheel(s) in ./wheelhouse"
        artifacts_dir="${PWD}/wheelhouse"
    else
        echo "❌  No artifacts found: ARTIFACTS_PATH is unset and no" \
             "*.gz in ./dist or *.whl in ./wheelhouse"
        return 1
    fi

    if [[ ! -d "$artifacts_dir" ]]; then
        echo "❌  Artifact directory does not exist: ${artifacts_dir}"
        return 1
    fi

    # ── Per-artifact upload loop ──────────────────────────────────────────────
    # find -print0 + IFS= read -r -d '' : NUL-safe; handles filenames with
    #   spaces or special characters without word-splitting or glob expansion.
    # sort -z                            : deterministic, reproducible order.
    # Failures are accumulated (any_failure=1) so that one bad artifact never
    # aborts the rest of the queue.
    local any_failure=0
    local count=0

    while IFS= read -r -d '' artifact; do
        [[ -f "$artifact" ]] || continue
        anaconda_upload_with_retry "$artifact" || any_failure=1
        # $((…)) always exits 0, so it is safe under set -e.
        # (( count++ )) would exit 1 when count==0, which set -e would treat
        # as a failure and abort the script.
        count=$(( count + 1 ))
    done < <(
        find "$artifacts_dir" -maxdepth 1 \
            \( -name '*.whl' -o -name '*.tar.gz' -o -name '*.gz' \) \
            -print0 \
        | sort -z
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    if (( count == 0 )); then
        echo "⚠️   No .whl or .gz files found in ${artifacts_dir}"
        return 1
    fi

    if (( any_failure )); then
        echo "❌  ${count} artifact(s) attempted; one or more failed (see above)"
        return 1
    fi

    echo "✅  All ${count} artifact(s) uploaded successfully  →  label: ${ANACONDA_LABEL:-main}"
    echo "PyPI-style index: https://pypi.anaconda.org/${USERNAME}/simple"
    return 0
}

# upload_wheels() {
#     echo PWD: "${PWD}"
#     # echo "$(ls -lah)"
#     printf "%s\n" "$(ls -lah)"
#     # Ensure conda is available
#     # if ! command -v conda >/dev/null 2>&1; then
#     #     echo "conda not found" >&2
#     #     exit 1
#     # fi
#     # Initialize shell (CRITICAL)
#     # CONDA_BASE="$(conda info --base)"
#     # shellcheck disable=SC1090
#     # source "${CONDA_BASE}/etc/profile.d/conda.sh"
#     # ---------------------------
#     # CHANNEL FIX (IMPORTANT)
#     # ---------------------------
#     # conda config --add channels conda-forge  # primary source (newer builds, ARM support)
#     # conda config --add channels defaults  # (Anaconda channel) → fallback for legacy packages
#     # conda config --set channel_priority strict  # → prevents mixing incompatible builds
#     ## https://github.com/marketplace/actions/build-and-upload-conda-packages
#     ## https://docs.anaconda.com/anacondaorg/user-guide/packages/standard-python-packages/
#     # conda install -qy anaconda-client
#     export PATH=$CONDA/bin:$PATH
#     conda create -n upload -y anaconda-client || true
#     conda activate upload || true  # source activate upload
#     # conda's libmamba sharded repodata cache causes sqlite3 lock races on linux
#     # anaconda-client is unavailable via conda on win-arm64
#     pip install --no-cache-dir anaconda-client || true
#     # -----------------------------
#     # UPLOAD
#     # -----------------------------
#     if [[ "${ANACONDA_UPLOAD:-false}" == true ]]; then
#         if [[ -z "${TOKEN:-}" ]]; then
#             echo "no token set, not uploading"
#             return 0
#         fi
#         echo "TOKEN found, looking files..."
#         # local artifacts_path="${ARTIFACTS_PATH:?ARTIFACTS_PATH must be set}"
#         ## sdists are located under dist folder when built through setup.py
#         ## compgen is a Bash built-in that generates possible completions (filenames, commands, etc.).
#         ## -G uses a glob pattern (like *.gz) and returns matching filenames.
#         ## if ls ./dist/*.gz 1> /dev/null 2>&1; then
#         if compgen -G "./dist/*.gz" > /dev/null; then
#             echo "Found sdist..."
#             ## No quotes if you want globbing (e.g., *.gz) This will expand the glob correctly $ARTIFACTS_PATH/*
#             anaconda -t "${TOKEN}" upload --force -u "${USERNAME}" ./dist/*.gz
#         elif compgen -G "./wheelhouse/*.whl" > /dev/null; then
#             echo "Found wheel..."
#             ## Force a replacement if the remote file already exists -
#             ## nightlies will not have the commit ID in the filename, so
#             ## are named the same (1.X.Y.dev0-<platform/interpreter-tags>)
#             ## No quotes if you want globbing (e.g., *.gz) This will expand the glob correctly $ARTIFACTS_PATH/*
#             anaconda -q -t "${TOKEN}" upload --force -u "${USERNAME}" ./wheelhouse/*.whl
#         else
#             echo "Files do not exist"
#             return 1
#         fi
#         ## Your package is now available at http://anaconda.org/<USERNAME>/<PACKAGE>
#         # export PACKAGE="scikit-plots*"
#         echo "PyPI-style index: https://pypi.anaconda.org/$USERNAME/simple"
#     fi
# }
