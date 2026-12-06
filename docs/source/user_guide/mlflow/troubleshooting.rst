.. _mlflow-troubleshooting:

Troubleshooting
===============

MLflow is not installed
   The integration layer can exist without the upstream package. Install a
   compatible MLflow distribution in the runtime environment where tracking is
   required.

"MLflow X is older than 2.8.0, the oldest version scikit-plots tests"
   scikit-plots declares no lower bound on MLflow, so older releases install
   and may work; this warning (logger ``scikitplot.mlflow._compat``, once per
   process) names the known failure for the release in use:

   * MLflow 2.0 to 2.7 start their server launcher (``gunicorn``, or
     ``waitress-serve`` on Windows) from ``PATH``. A managed server
     (``session(start_server=True)`` or ``spawn_server()``) then exits at
     start unless the environment's ``bin`` (``Scripts`` on Windows) folder is
     on ``PATH``: activate the environment, or add that folder to ``PATH``. IDEs
     and Jupyter kernels often run an environment's Python without activating
     it. Sessions against an existing tracking server are not affected.
   * MLflow 1.x cannot run as ``python -m mlflow``, which scikit-plots uses to
     start a managed server and to read ``mlflow server --help``; that read now
     fails with a message naming this instead of reporting a CLI flag.

   Upgrade with ``pip install -U "mlflow>=2.8.0"``, or silence the warning with
   ``logging.getLogger("scikitplot.mlflow._compat").setLevel(logging.ERROR)``.
   Releases 2.8.0 to 3.18 were checked: unit tests and a real managed server,
   each with the dependencies of its own release date.

CLI flag rejected
   Inspect ``get_mlflow_server_cli_caps`` rather than hard-coding flags from a
   different MLflow release.

Server starts but readiness fails
   Check bind host/port, backend store, artifact root, process stderr and proxy or
   container networking. Process creation alone is not readiness.

Project root is wrong
   Inspect marker configuration and the ``start`` path. Keep project discovery
   deterministic rather than depending on the shell's current directory.

Security policy
   See :ref:`mlflow-security-and-readiness` for the current enforcement caveat.
