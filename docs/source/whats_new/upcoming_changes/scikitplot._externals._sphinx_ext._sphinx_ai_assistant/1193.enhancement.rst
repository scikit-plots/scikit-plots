- The shipped ``_sphinx_ai_assistant`` tests skip, with the package named, when
  an optional dependency of the extension or its proxy (``fastapi``, ``httpx``,
  ``cryptography``, ``bs4`` and the rest of the ``ai-assistant`` and ``proxy``
  extras) is not installed, instead of failing collection.
  ``SKPLT_AI_ASSISTANT_REQUIRE_OPTIONAL=1`` makes a missing one an error again.
