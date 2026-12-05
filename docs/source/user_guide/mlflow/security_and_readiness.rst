.. _mlflow-security-and-readiness:

Security and readiness
======================

Security policy
---------------

The module exposes :class:`SecurityPolicy` and two ready-made policies,
``DEFAULT_SECURITY_POLICY`` for shared environments and
``RELAXED_SECURITY_POLICY`` for isolated local development. No policy is
active by default; activate one globally with ``set_security_policy`` or for a
block with ``security_policy``:

.. code-block:: python

   from scikitplot.mlflow import (
       DEFAULT_SECURITY_POLICY,
       ServerConfig,
       SessionConfig,
       security_policy,
       session,
   )

   with security_policy(DEFAULT_SECURITY_POLICY):
       with session(
           config=SessionConfig(experiment_name="demo"),
           server=ServerConfig(host="127.0.0.1", port=5000),
           start_server=True,
       ) as h:
           ...

While a policy is active, it is checked at two points:

- ``session()`` checks the ``SessionConfig`` (tracking and registry URIs,
  the ``env_file`` path and the variables it sets, and ``extra_env``), the
  ``ServerConfig`` when ``start_server=True``, and ``allow_spawn_server`` *before* it changes the
  environment, imports MLflow or starts a process. After resolving URIs it
  checks them again, because a URI can also come from
  ``MLFLOW_TRACKING_URI`` or the env file.
- ``spawn_server()`` checks the ``ServerConfig`` and ``allow_spawn_server``
  when you call it directly.

A rejected value raises ``SecurityPolicyViolationError`` (a
``PermissionError``) naming the field and the policy setting, and the
environment is left unchanged.

Readiness
---------

Readiness has several layers: MLflow package installed, CLI flags compatible,
store paths usable, server process started, and tracking endpoint ready. Report
those separately instead of one undifferentiated “available” flag.
