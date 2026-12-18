- Billed backends of the AI proxy are closed unless the owner opens them. In
  the new default ``PAID_ACCESS_MODE=window`` the proxy starts in standby:
  requests that would reach a real model are refused before anything is
  forwarded, while ``stub/...`` models keep working. The owner opens a window
  of N minutes with ``POST /admin/paid-access`` and the ``PROXY_ADMIN_TOKEN``
  secret; it closes when the window ends or, with ``PAID_ACCESS_IDLE_MINUTES``,
  after a stretch without use. ``GET /admin/paid-access`` shows per-operation
  counts and recent events. Owner attempts are rate limited per address and
  lock after repeated failures. ``PAID_REQUESTS_REQUIRE_ORIGIN`` now defaults
  to ``true``. Set ``PAID_ACCESS_MODE=open`` to keep the previous behaviour.
