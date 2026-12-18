---
paths:
  - "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/**"
  - "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/**"
---

# Public AI service security review

Apply whenever you review or change the HF Spaces proxy, the Cloudflare
worker, the AI Assistant panel or the AI Learn studios.

1. Assume the source and every default are public and the caller is a
   skilled attacker hiding their traffic.
2. Check the nine layers: who may call (origins, scripted calls), when
   (owner-opened window), how much (deployment cap, per-address limits,
   cheap models), secrets (server-only, digests, constant time, never
   logged), owner authentication (bearer, rate limit, lockout), identity
   (`_client_ip` only), encapsulation (no key in the browser or build,
   validated outbound URLs, bounded replies), visibility (policy, never
   secrets) and fail-closed defaults with a free stub path.
3. In the pull request, mark each layer "unchanged", "tightened" or "n/a".

Full rule: engineering Rule 177
(`plugins/_shared/skills/scikitplot-engineering-rules/rules/security.md`).
