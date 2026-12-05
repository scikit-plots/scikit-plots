.. _preprocessing-get-dummies:

GetDummies
==========

:class:`GetDummies` wraps dummy/indicator expansion in an estimator-style
object. Important choices include selected columns, category separator,
prefix/column naming, dropped level, sparse output, dtype and unknown-category
policy.

Naming is part of downstream schema. If encoded feature names are persisted or
consumed by a model/service, treat separator/prefix/drop policy as versioned
configuration rather than presentation.

``fit`` validates the parameters the scikit-learn way: an unsupported
``handle_unknown`` (anything but ``"error"`` or ``"ignore"``) or ``drop`` value
raises ``InvalidParameterError``.

``drop="first"`` (or ``True``) drops the first *fitted* label of each column,
in sorted order. A later batch is aligned to the fitted columns, so it gets the
same columns whether or not it contains that label, and the dropped label is
known: it encodes as zeros rather than being reported as unknown.
