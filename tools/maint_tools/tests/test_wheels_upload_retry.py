"""
Tests for the transient-error classifier of ``tools/wheels/upload_wheels.sh``.

The wheel workflows source that script and upload each artifact with
``anaconda_upload_with_retry``. Which failures it retries decides whether a
server-side blip (an Anaconda.org 503, a Cloudflare 524) fails a release run.
These tests run the real script with bash and a fake ``anaconda`` client; no
network and no build.
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "tools" / "wheels" / "upload_wheels.sh"
BASH = shutil.which("bash")


def _bash(code, env=None):
    """Run ``code`` in bash after sourcing the upload script; return the result."""
    full = f'source "{SCRIPT}"\nset +e\n{code}\n'
    return subprocess.run(
        [BASH, "-c", full],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=dict(os.environ, **(env or {})),
        timeout=60,
        check=False,
    )


@unittest.skipIf(BASH is None, "bash is not available")
class TransientTests(unittest.TestCase):
    """``_upload_error_is_transient``: which client outputs are retried."""

    def _transient(self, text):
        done = _bash('_upload_error_is_transient "$TEXT"; echo "rc=$?"', {"TEXT": text})
        return done.stdout.decode().strip().endswith("rc=0")

    def test_server_and_gateway_failures_are_transient(self):
        for text in (
            # The run that motivated this: Cloudflare 524 from anaconda-client.
            "[ERROR] ('?: Undefined error ([HEAD] https://api.anaconda.org/ -> 524)', 524)",
            "binstar_client.errors.ServerError: ('Service Unavailable', 503)",
            "server under high load, try later",
            "HTTP 502 Bad Gateway",
            "HTTP/1.1 504 Gateway Time-out",
            "status code: 429",
            "Status=408",
            "ConnectionResetError: Connection reset by peer",
            "requests.exceptions.ReadTimeout: Read timed out. (read timeout=60)",
            "-> 520)",
            "-> 521)",
            "-> 522)",
            "-> 523)",
            "upload failed: 503",
        ):
            with self.subTest(text=text):
                self.assertTrue(self._transient(text))

    def test_permanent_failures_are_not_retried(self):
        for text in (
            "('Unauthorized', 401)",
            "[ERROR] ('?: Forbidden ([POST] https://api.anaconda.org/ -> 403)', 403)",
            "-> 400)",
            "-> 422)",
            "-> 500)",
            "-> 404)",
            "FileNotFoundError: wheelhouse/x.whl",
            "",
            # Status digits inside a name or hash are not a status.
            "scikit_plots-0.5.dev0-cp314-cp314-win_arm64.whl sha256=a5240b5249",
            "-> 5240)",
            "HTTP 5030",
        ):
            with self.subTest(text=text):
                self.assertFalse(self._transient(text))


@unittest.skipIf(BASH is None, "bash is not available")
class RetryLoopTests(unittest.TestCase):
    """``anaconda_upload_with_retry`` with a fake client."""

    def _run(self, outputs):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            artifact = tmp / "pkg-0.1-py3-none-any.whl"
            artifact.write_bytes(b"wheel")
            # The fake client prints the next scripted output; "ok" succeeds.
            script = tmp / "fake_anaconda.sh"
            lines = "\n".join(outputs)
            script.write_text(
                "#!/bin/bash\n"
                f'n=$(cat "{tmp}/count" 2>/dev/null || echo 0)\n'
                f'echo $((n + 1)) > "{tmp}/count"\n'
                f"line=$(sed -n \"$((n + 1))p\" <<'EOF'\n{lines}\nEOF\n)\n"
                'echo "$line"\n'
                '[ "$line" = ok ]\n'
            )
            script.chmod(0o755)
            done = _bash(
                # The function turns errexit back on, so its status is read
                # in an `if`, where errexit does not apply.
                f'ANACONDA_CLI=("{script}")\n'
                f'if anaconda_upload_with_retry "{artifact}"; then echo "rc=0"; else echo "rc=$?"; fi',
                {"TOKEN": "t", "USERNAME": "u", "UPLOAD_RETRY_DELAY": "0", "UPLOAD_MAX_ATTEMPTS": "3"},
            )
            count = int((tmp / "count").read_text())
            return done.stdout.decode(), count

    def test_a_524_is_retried_until_it_succeeds(self):
        out, count = self._run(["-> 524)', 524)", "ok"])
        self.assertTrue(out.strip().endswith("rc=0"), out)
        self.assertEqual(count, 2)
        self.assertIn("transient server error", out)

    def test_a_403_is_not_retried(self):
        out, count = self._run(["-> 403)', 403)", "ok"])
        self.assertTrue(out.strip().endswith("rc=1"), out)
        self.assertEqual(count, 1)
        self.assertIn("Non-retryable failure", out)

    def test_the_budget_ends_a_persistent_503(self):
        out, count = self._run(["('Service Unavailable', 503)"] * 3)
        self.assertTrue(out.strip().endswith("rc=1"), out)
        self.assertEqual(count, 3)
        self.assertIn("Giving up after 3 attempt(s)", out)


if __name__ == "__main__":
    unittest.main()
