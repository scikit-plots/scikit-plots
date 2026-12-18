- The AI proxy can generate images through any OpenAI-images-compatible
  endpoint the operator names (``PROVIDER_ARTIFACT_OUTPUT_ADAPTERS=compatible``
  with ``PROVIDER_ARTIFACT_IMAGE_URL`` and ``PROVIDER_ARTIFACT_IMAGE_MODEL``),
  such as another hosted service or a self-deployed model, not only OpenAI. A
  public URL must be ``https``; a local or intranet one needs
  ``PROVIDER_ARTIFACT_IMAGE_ALLOW_PRIVATE``. The token stays on the server, a
  ``url``-only reply is refused, and the backend appears in the generation
  catalog.
