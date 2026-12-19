# Security and abuse

Categories: Security, Abuse, Cost

Rules keep the global number they were given; a new rule takes the next
free number (see [`../SKILL.md`](../SKILL.md)).

### Rule 177: Security - every review of a public AI service re-checks its layered defences and usage limits
- **When:** reviewing or changing the HF Spaces proxy (`_sphinx_ai_assistant/_hf_spaces_proxy`), the Cloudflare worker, the AI Assistant panel or the AI Learn studios: any code that can reach a billed backend or holds a secret.
- **Then:** assume the source and every default are public and the caller is a skilled attacker who hides their traffic, and check each layer, each against a different attack; add or tighten one where a gap shows:
  1. **Who may call**: exact origin allowlist (`ALLOWED_ORIGINS`, additive built-ins only for the project's own sites), no `LOCAL_DEV_ORIGINS` on production, scripted calls refused (`PAID_REQUESTS_REQUIRE_ORIGIN`).
  2. **When**: billed backends closed by default and opened by the owner for a bounded window (`PAID_ACCESS_MODE=window`).
  3. **How much**: a deployment-wide cap that address rotation cannot split (`PAID_REQUESTS_PER_DAY`), per-address limits, a cheap-model allowlist (`ALLOWED_MODELS`).
  4. **Secrets**: kept only on the server, stored as digests where only comparison is needed, compared in constant time, never logged, echoed or written into HTML; error messages never repeat a rejected value.
  5. **Authentication**: owner routes take a bearer secret only, are rate limited per address and lock after repeated failures from all addresses.
  6. **Identity**: rate identities come from `_client_ip` only; forwarded headers are trusted only by explicit declaration.
  7. **Encapsulation**: the browser and the docs build never hold a key; outbound URLs are operator-configured and validated (scheme, host class, no credentials, no redirects); replies are size-bounded and never followed to provider-chosen URLs.
  8. **Visibility**: `/health` and the owner view report the policy in force (counts, states, caps), never secrets or client identities; refusals are logged as bounded codes.
  9. **Defaults**: every new setting fails closed, and stub models keep a free test path open.
- **Verified by:** the pull request's description lists the nine layers with "unchanged", "tightened" or "n/a"; `tests/_integration/test_release_security_boundary.py` and `tests/_hf_spaces_proxy/_space/_cases/server/spend_guard.py` pass.
- **Added:** 2026-12-19. Root cause: the proxy is public source and was probed for free model access; each layer had been added for one incident, so no review checked that the layers together still bounded cost and protected secrets.
