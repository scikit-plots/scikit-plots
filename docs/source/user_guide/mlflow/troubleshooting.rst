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
     ``waitress-serve`` on Windows) from ``PATH``, so a managed server failed
     when the environment was not activated (IDEs and Jupyter kernels often
     run an environment's Python without activating it). ``spawn_server()``
     (and ``session(start_server=True)``) now puts this interpreter's scripts
     folder first on the server's ``PATH`` for these releases and logs that at
     INFO. The same helper is public for your own subprocesses:

     .. code-block:: python

        import subprocess
        from scikitplot.mlflow import interpreter_scripts_env

        subprocess.run(["gunicorn", "--version"], env=interpreter_scripts_env(), check=True)

     It is idempotent and adds only folders of the running interpreter that
     exist and are not on ``PATH`` already.
   * MLflow 1.x cannot run as ``python -m mlflow``, which scikit-plots uses to
     start a managed server and to read ``mlflow server --help``; that read now
     fails with a message naming this instead of reporting a CLI flag.

   Upgrade with ``pip install -U "mlflow>=2.8.0"``, or silence the warning with
   ``logging.getLogger("scikitplot.mlflow._compat").setLevel(logging.ERROR)``.
   Releases 2.8.0 to 3.18 were checked: unit tests and a real managed server,
   each with the dependencies of its own release date; 2.0.1 and 2.7.1 pass the
   same checks with the ``PATH`` fix, without an activated environment.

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
