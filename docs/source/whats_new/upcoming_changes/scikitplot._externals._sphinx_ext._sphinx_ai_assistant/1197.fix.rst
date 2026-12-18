- The AI Assistant's redactors (proxy and model logs, the Cloudflare worker,
  the browser's secret filter and diagnostics) treat GitHub tokens as opaque.
  The new stateless installation tokens (``ghs_<app id>_<JWT>``, about 520
  characters) were not redacted, because the patterns expected letters and
  digits only; a pasted token could reach logs or a model.
