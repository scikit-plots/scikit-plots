# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
A readable status page for the proxy, and the owner's settings report.

``GET /`` answers JSON to programs (the studios and the panel send
``Accept: application/json``) and this page to a browser that asks for HTML,
for example the Space's own page on Hugging Face. ``?format=json`` and
``/health`` always give the raw JSON.

The public page shows only what the JSON already shows: the service, each
studio's state and whether real models are paused. The settings report,
coloured by risk, is for the owner: it is fetched with the owner token after
sign-in, because a public list of weak settings is a map for an attacker.

User notes
----------
Open the Space. Paste ``PROXY_ADMIN_TOKEN`` into the owner box: it stays in
the page's memory only (never stored, never sent anywhere but this Space).
Then open real models for 15, 30, 45 or 60 minutes, close them, and read the
settings report. Red rows are dangerous on a public deployment, orange need a
look, blue are information, green are safe.

Developer notes
---------------
Pure functions: :func:`settings_report` reads a plain mapping of effective
settings, :func:`render_status_page` returns a complete HTML document. Every
value is escaped; the page loads nothing from elsewhere and runs one inline
script allowed by a per-response nonce (see :func:`content_security_policy`).
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "LEVELS",
    "content_security_policy",
    "render_status_page",
    "settings_report",
    "wants_html",
]

#: Risk levels, most severe first, with their colours (text is always shown
#: too, so colour is never the only signal).
LEVELS: dict[str, tuple[str, str]] = {
    "critical": ("#8f2d20", "Critical"),  # brick red
    "warning": ("#b35c00", "Check"),  # dark orange
    "notice": ("#8a6d00", "Note"),  # dark yellow
    "info": ("#1f5f8b", "Info"),  # blue
    "safe": ("#3f6b1f", "Safe"),  # olive green
}


def wants_html(accept: str, query_format: str) -> bool:
    """
    Whether a ``GET /`` should get the HTML page instead of JSON.

    Only an explicit ``text/html`` in ``Accept`` (what a browser sends when it
    navigates) selects HTML; ``*/*``, JSON and an empty header keep JSON, and
    ``?format=json`` always does.
    """
    if str(query_format or "").strip().lower() == "json":
        return False
    return "text/html" in str(accept or "").lower()


def _row(name: str, value: str, level: str, note: str) -> dict[str, str]:
    return {"name": name, "value": value, "level": level, "note": note}


def settings_report(cfg: Mapping[str, Any]) -> list[dict[str, str]]:
    """
    Classify the effective settings by risk, most severe first.

    Parameters
    ----------
    cfg : Mapping
        Effective settings (already parsed): ``paid_access_mode``,
        ``owner_token_set``, ``paid_requests_per_day``, ``require_origin``,
        ``local_dev_origin_count``, ``allowed_origins_mode``,
        ``allowed_origin_count``, ``allowed_models_count``,
        ``backend_model_catalog``, ``billed_backend`` (bool),
        ``trust_x_forwarded_for``, ``share_opaque_write``, ``stub_enabled``,
        ``rate_limit_backend``, ``image_allow_private``, ``record_places``
        (for each place its state and whether it takes records).

    Returns
    -------
    list of dict
        ``name``, ``value``, ``level`` (a key of :data:`LEVELS`) and ``note``.
        Values are counts, modes and yes/no, never secrets or addresses.
    """
    rows: list[dict[str, str]] = []
    billed = bool(cfg.get("billed_backend"))
    mode = str(cfg.get("paid_access_mode") or "window")
    cap = int(cfg.get("paid_requests_per_day") or 0)
    token = bool(cfg.get("owner_token_set"))

    if mode == "open":
        level = "critical" if billed and not cap else ("warning" if billed else "info")
        rows.append(
            _row(
                "PAID_ACCESS_MODE",
                "open",
                level,
                "real models always reachable"
                + ("; no daily cap set" if billed and not cap else ""),
            )
        )
    else:
        rows.append(
            _row(
                "PAID_ACCESS_MODE",
                "window",
                "safe",
                "real models paused until the owner opens a window",
            )
        )
    if mode == "window":
        rows.append(
            _row(
                "PROXY_ADMIN_TOKEN",
                "set" if token else "not set",
                "safe" if token else "warning",
                (
                    "owner can open windows"
                    if token
                    else "no window can be opened: real models stay paused"
                ),
            )
        )
    rows.append(
        _row(
            "PAID_REQUESTS_PER_DAY",
            str(cap) if cap else "none",
            "safe" if cap else ("warning" if billed else "info"),
            "one cap for the whole deployment" if cap else "no deployment-wide cap",
        )
    )
    rows.append(
        _row(
            "PAID_REQUESTS_REQUIRE_ORIGIN",
            "yes" if cfg.get("require_origin") else "no",
            "safe" if cfg.get("require_origin") else "warning",
            (
                "scripts without a browser origin are refused"
                if cfg.get("require_origin")
                else "scripts may call billed models"
            ),
        )
    )
    dev = int(cfg.get("local_dev_origin_count") or 0)
    rows.append(
        _row(
            "LOCAL_DEV_ORIGINS",
            str(dev),
            "critical" if dev else "safe",
            (
                "loopback sites may use this deployment: remove on production"
                if dev
                else "no loopback origins"
            ),
        )
    )
    rows.append(
        _row(
            "ALLOWED_ORIGINS_MODE",
            str(cfg.get("allowed_origins_mode") or "additive"),
            "info",
            f"{int(cfg.get('allowed_origin_count') or 0)} trusted site origin(s)",
        )
    )
    models = int(cfg.get("allowed_models_count") or 0)
    catalog = str(cfg.get("backend_model_catalog") or "static")
    if billed and catalog == "live" and not models:
        rows.append(
            _row(
                "ALLOWED_MODELS",
                "all",
                "notice",
                "every model the provider lists is allowed, expensive ones too",
            )
        )
    else:
        rows.append(
            _row(
                "ALLOWED_MODELS",
                str(models) if models else "default",
                "info",
                f"model catalog: {catalog}",
            )
        )
    if cfg.get("trust_x_forwarded_for"):
        rows.append(
            _row(
                "TRUST_X_FORWARDED_FOR",
                "yes",
                "warning",
                "only correct behind an ingress that overwrites the header",
            )
        )
    if cfg.get("share_opaque_write"):
        rows.append(
            _row(
                "SHARE_ALLOW_OPAQUE_ORIGIN_WRITE",
                "yes",
                "critical",
                "sandboxed documents may write shares",
            )
        )
    if cfg.get("image_allow_private"):
        rows.append(
            _row(
                "PROVIDER_ARTIFACT_IMAGE_ALLOW_PRIVATE",
                "yes",
                "notice",
                "the image endpoint may be a local or intranet address",
            )
        )
    rows.append(
        _row(
            "STUB_ENABLED",
            "yes" if cfg.get("stub_enabled") else "no",
            "info",
            "free test models" if cfg.get("stub_enabled") else "no test models",
        )
    )
    rows.append(
        _row(
            "RATE_LIMIT_BACKEND",
            str(cfg.get("rate_limit_backend") or "local"),
            "info",
            (
                "limits are per process"
                if cfg.get("rate_limit_backend", "local") == "local"
                else "limits are shared"
            ),
        )
    )
    places = list(cfg.get("record_places") or ())
    shut = sorted({state for state, ready in places if not ready})
    level, note = "info", "nothing that readers give is kept"
    if places:
        level, note = "safe", "what readers give is proposed there"
    if shut:
        level, note = "warning", "a place takes nothing: " + ", ".join(shut)
    rows.append(
        _row(
            "RECORD_STORAGE",
            (
                f"{sum(ready for _, ready in places)} of {len(places)}"
                if places
                else "none"
            ),
            level,
            note,
        )
    )
    order = list(LEVELS)
    rows.sort(key=lambda r: order.index(r["level"]))
    return rows


def content_security_policy(nonce: str) -> str:
    """CSP for the page: nothing external, one nonce'd script and style, same-origin fetches only."""
    return (
        "default-src 'none'; "
        f"script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
        "connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'self' https://huggingface.co"
    )


def _e(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _catalog_rows(doc: Mapping[str, Any]) -> Sequence[Mapping[str, Any]]:
    caps = doc.get("capabilities") if isinstance(doc, Mapping) else None
    catalog = caps.get("generation_catalog") if isinstance(caps, Mapping) else None
    mods = catalog.get("modalities") if isinstance(catalog, Mapping) else None
    return [m for m in mods or [] if isinstance(m, Mapping)]


_STATE_LEVEL = {"live": "safe", "test": "info", "unavailable": "notice"}
_ACCESS_LEVEL = {"open": "warning", "active": "safe", "standby": "info"}

_STYLE = """
body{font:15px/1.5 system-ui,sans-serif;margin:0;color:#1d1d1f;background:#f6f6f4}
main{max-width:960px;margin:0 auto;padding:24px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 8px}
.muted{color:#5c5c5c}.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:16px}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid #eee;vertical-align:top}
.badge{display:inline-block;padding:1px 8px;border-radius:10px;color:#fff;font-size:12px;font-weight:600}
input,button{font:inherit;padding:6px 10px;border-radius:6px;border:1px solid #aaa}
button{background:#fff;cursor:pointer}button:hover{background:#eee}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
code{background:#f0f0ee;padding:1px 4px;border-radius:4px}
%LEVEL_CSS%"""

# Same-origin calls to the owner routes; the token lives in a variable only.
_SCRIPT = r"""
(function(){
  var token='';var $=function(id){return document.getElementById(id);};
  var LEVELS=%LEVELS%;
  function badge(level){var l=LEVELS[level]||['#555',level];var s=document.createElement('span');
    s.className='badge lv-'+(LEVELS[level]?level:'info');s.textContent=l[1];return s;}
  function cell(tr,text){var td=document.createElement('td');if(text instanceof Node)td.appendChild(text);else td.textContent=String(text);tr.appendChild(td);}
  function say(text){$('owner-msg').textContent=text;}
  function call(method,path,body){
    return fetch(path,{method:method,credentials:'omit',cache:'no-store',
      headers:Object.assign({'Authorization':'Bearer '+token},body?{'Content-Type':'application/json'}:{}),
      body:body?JSON.stringify(body):undefined}).then(function(r){
        return r.json().catch(function(){return {};}).then(function(j){if(!r.ok)throw new Error((j&&j.detail)||('HTTP '+r.status));return j;});});
  }
  function showStatus(s){
    var mins=Math.ceil((s.remaining_seconds||0)/60);
    $('owner-state').textContent=s.state+(s.state==='active'?' ('+mins+' min left)':'');
    var tb=$('owner-counts');tb.textContent='';
    Object.keys(s.counts||{}).forEach(function(k){var tr=document.createElement('tr');cell(tr,k);cell(tr,s.counts[k]);tb.appendChild(tr);});
    var ev=$('owner-events');ev.textContent='';
    (s.events||[]).slice(0,20).forEach(function(e){var tr=document.createElement('tr');
      cell(tr,new Date(e.t*1000).toLocaleString());cell(tr,e.operation);cell(tr,e.outcome);ev.appendChild(tr);});
  }
  function showReport(rows){var tb=$('owner-report');tb.textContent='';
    var all=$('owner-all').checked;
    rows.forEach(function(r){if(!all&&(r.level==='info'||r.level==='safe'))return;
      var tr=document.createElement('tr');cell(tr,badge(r.level));cell(tr,r.name);cell(tr,r.value);cell(tr,r.note);tb.appendChild(tr);});
    if(!tb.children.length){var tr=document.createElement('tr');cell(tr,'');cell(tr,'Nothing to check');tb.appendChild(tr);}
  }
  var lastReport=[];
  function refresh(){return Promise.all([call('GET','/admin/paid-access'),call('GET','/admin/settings-report')])
    .then(function(v){showStatus(v[0]);lastReport=v[1].settings||[];showReport(lastReport);$('owner-panel').hidden=false;say('');})
    .catch(function(e){say(e.message);});}
  $('owner-form').addEventListener('submit',function(ev){ev.preventDefault();token=$('owner-token').value;$('owner-token').value='';refresh();});
  Array.prototype.forEach.call(document.querySelectorAll('[data-minutes]'),function(b){
    b.addEventListener('click',function(){call('POST','/admin/paid-access',{minutes:parseInt(b.getAttribute('data-minutes'),10)})
      .then(function(s){showStatus(s);say('Saved.');}).catch(function(e){say(e.message);});});});
  $('owner-all').addEventListener('change',function(){showReport(lastReport);});
  $('owner-forget').addEventListener('click',function(){token='';$('owner-panel').hidden=true;say('Token forgotten.');});
})();
"""


def render_status_page(doc: Mapping[str, Any], *, nonce: str) -> str:
    """
    Render the public status page from the ``GET /`` JSON document.

    Parameters
    ----------
    doc : Mapping
        The same document ``GET /`` returns as JSON.
    nonce : str
        Per-response CSP nonce for the inline style and script.

    Returns
    -------
    str
        A complete HTML document. Everything taken from *doc* is escaped.
    """
    caps = (
        doc.get("capabilities") if isinstance(doc.get("capabilities"), Mapping) else {}
    )
    guard = (
        caps.get("spend_guard") if isinstance(caps.get("spend_guard"), Mapping) else {}
    )
    access = guard.get("access") if isinstance(guard.get("access"), Mapping) else {}
    state = str(access.get("state") or "open")
    level = _ACCESS_LEVEL.get(state, "info")
    access_text = {
        "standby": "Real models are paused. Test (stub) models work.",
        "active": "Real models are open for a limited time.",
        "open": "Real models are always reachable.",
    }.get(state, state)
    modality_rows = (
        "".join(
            "<tr><td>{m}</td><td><span class='badge lv-{c}'>{s}</span></td>"
            "<td>{p}</td><td>{n}</td></tr>".format(
                m=_e(row.get("modality", "")),
                c=_STATE_LEVEL.get(str(row.get("state")), "info"),
                s=_e(row.get("state", "")),
                p=_e(row.get("preferred") or "-"),
                n=_e(len(row.get("backends") or [])),
            )
            for row in _catalog_rows(doc)
        )
        or "<tr><td colspan='4'>No generation catalog.</td></tr>"
    )
    levels_js = json.dumps({k: [c, label] for k, (c, label) in LEVELS.items()})
    script = _SCRIPT.replace("%LEVELS%", levels_js)
    # Colours live in classes: a CSP with a style nonce refuses style="" attributes.
    style = _STYLE.replace(
        "%LEVEL_CSS%",
        "".join(f".lv-{k}{{background:{c}}}" for k, (c, _l) in LEVELS.items()),
    )
    n = _e(nonce)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>{_e(doc.get("service", "AI proxy"))}</title>
<style nonce="{n}">{style}</style></head>
<body><main>
<h1>{_e(doc.get("service", "AI proxy"))}</h1>
<p class="muted">version {_e(doc.get("version", "?"))} · status {_e(doc.get("status", "?"))} ·
<a href="/health">/health (JSON)</a> · <a href="/?format=json">/?format=json</a></p>

<h2>Real models</h2>
<div class="card"><span class="badge lv-{level}">{_e(state)}</span>
{_e(access_text)}</div>

<h2>Studios</h2>
<div class="card"><table><thead><tr><th>Studio</th><th>State</th><th>Preferred</th><th>Backends</th></tr></thead>
<tbody>{modality_rows}</tbody></table></div>

<h2>Owner</h2>
<div class="card">
<form id="owner-form" class="row" autocomplete="off">
<label for="owner-token">Owner token</label>
<input id="owner-token" type="password" autocomplete="off" spellcheck="false" size="34">
<button type="submit">Sign in</button></form>
<p id="owner-msg" class="muted" role="status"></p>
<div id="owner-panel" hidden>
<p>State: <strong id="owner-state"></strong></p>
<div class="row">Open real models for
<button data-minutes="15">15 min</button><button data-minutes="30">30 min</button>
<button data-minutes="45">45 min</button><button data-minutes="60">60 min</button>
<button data-minutes="0">Close now</button>
<button id="owner-forget" type="button">Forget token</button></div>
<h2>Settings</h2>
<label><input id="owner-all" type="checkbox"> show all settings</label>
<table><thead><tr><th>Risk</th><th>Setting</th><th>Value</th><th>Meaning</th></tr></thead>
<tbody id="owner-report"></tbody></table>
<h2>Usage</h2>
<table><thead><tr><th>Operation</th><th>Count</th></tr></thead><tbody id="owner-counts"></tbody></table>
<h2>Recent events</h2>
<table><thead><tr><th>Time</th><th>Operation</th><th>Outcome</th></tr></thead><tbody id="owner-events"></tbody></table>
</div></div>
<p class="muted">The token stays in this page's memory only; reloading forgets it.</p>
</main><script nonce="{n}">{script}</script></body></html>
"""
