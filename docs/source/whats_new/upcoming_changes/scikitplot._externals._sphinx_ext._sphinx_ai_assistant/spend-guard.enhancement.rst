- The AI proxy has a spend guard. ``PAID_REQUESTS_PER_DAY`` caps, for the
  whole deployment, the requests that reach a real chat, document, image,
  audio or video backend; rotating client addresses does not split it, and
  stub models never count. ``PAID_REQUESTS_REQUIRE_ORIGIN=true`` refuses those
  requests when they carry no browser ``Origin``. Both are off by default;
  ``/health`` reports them under ``capabilities.spend_guard``, and the README
  has a threat-to-setting table for public Spaces.
