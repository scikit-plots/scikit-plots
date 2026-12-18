- With the ``endpoint`` runtime and an empty ``models`` list, the Learn
  studios now list the proxy's live models. The runtime read the generation
  catalog from the top of the proxy's status document instead of under
  ``capabilities``, so only the stub models were offered.
