- While real models are paused, the AI proxy reads at most
  ``STANDBY_MAX_REQUEST_BYTES`` (1 MiB by default) of a chat request, JSON or
  multipart, before refusing it; previously a caller could make a paused Space
  read uploads of up to the normal 1 GiB limit that only a stub could answer.
