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

Scope of a policy
~~~~~~~~~~~~~~~~~

``set_security_policy`` sets the process-wide policy: every thread and asyncio
task sees it outside a ``security_policy`` block. A ``security_policy`` block
applies to the thread or task that opens it, until the block exits; another
thread's block (``security_policy(None)`` included) never changes it, so
parallel workers cannot switch each other's checks off. Work handed to a new
thread or a thread pool from inside a block sees the process-wide policy, not
the block's: set the policy process-wide for such work, or run it with
``contextvars.copy_context().run`` to carry the block along.

Readiness
---------

Readiness has several layers: MLflow package installed, CLI flags compatible,
store paths usable, server process started, and tracking endpoint ready. Report
those separately instead of one undifferentiated “available” flag.
