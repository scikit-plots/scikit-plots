- Opening the AI proxy's Space in a browser now shows a status page instead
  of raw JSON: each studio's state and whether real models are paused, plus
  owner controls behind ``PROXY_ADMIN_TOKEN`` to open real models for 15-60
  minutes, read a risk-coloured settings report (critical, check, note, info,
  safe) and see usage counts and recent events. Programs still get JSON
  (``Accept: application/json``, ``/health``, ``/?format=json``).
