"""
A fake AI provider and a fake GitHub for ``docs_stack_ui.py``.

Each model shows one situation a real provider causes::

    demo/writer    a good answer, and the overview of an entry when a form asks for one
    demo/short     cut off in the middle (``finish_reason: length``)
    demo/thinker   reasoning only, no text
    demo/broke     only at the provider without credit (402)
    demo/hostile   scripts, tracking pictures and script links in the answer
    demo/extra     answers like demo/writer; no page names it

The address below ``/empty/`` is a second provider whose account has no credit:
it refuses everything. It offers ``demo/broke``, which nobody else has, and
``demo/writer``, which the first provider has too.

The addresses below ``/own/`` are the providers of a reader's own key. They take
:data:`OWN_KEY` (or :data:`EMPTY_KEY`, an account without credit) and offer
``own/small`` and ``own/large``; ``own/picture-image``, which makes images: blue
ones, and orange ones when it changes an image; ``own/voice-tts``, which makes a
short tone; and ``own/film-video``, which makes ``clip.webm`` as a job of three
seconds (``sample:slow``: one that never ends). ``sample:decline``, ``sample:quota`` and ``sample:svg`` (a
script in place of the file) in a text show what else happens.

The addresses below ``/v1/`` also stand for a server on the reader's computer, such
as Ollama: a page of this computer may ask them. Their answer begins with two
seconds of reasoning and says how many messages came.

A question that holds a word of :data:`SAMPLES`, such as ``sample:table``, gets
that answer: Markdown, code or files, as real models write them. ``sample:long``
is a page of steps with code, written over some seconds; ``sample:fast`` is five
times as much, as fast as this computer can. ``sample:recall`` says whether the end
of such an answer came with the question. ``sample:script`` is a file,
``sample:whole`` one of more than 100,000 letters, and ``sample:lost`` breaks off
in the middle without a word why. Asked for the rest, ``sample:stuck`` only says its
last line again. ``sample:find word`` answers with the
line of the documentation that holds the word, if it came with the question.

``sample:fenced`` in the wish for a new entry puts words and a code fence around the
overview, ``sample:example`` is a text around an example, ``sample:notes`` begins with
notes that the model wrote to itself, and ``sample:endless`` is longer than a page takes.

Asked for the rest of an answer, every model repeats its last line and goes on to
the end, as real ones do.

An answer that is asked for as a stream comes in small pieces, as from every real
provider.

Asked for "exactly 5 questions", as *Continue Learning* does, it writes a list of five.

GitHub starts every publication. A request that holds ``sample:refuse`` gets 403,
as a token without the right permission does. Nothing here leaves this computer.
"""

import base64
import io
import json
import math
import re
import struct
import sys
import time
import wave
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

OWN_KEY, EMPTY_KEY = "test-key-of-a-reader", "test-key-without-credit"
MODELS = ("demo/writer", "demo/short", "demo/thinker", "demo/hostile", "demo/extra")
HOSTILE = "\n\n".join([
    "Here is the answer.",
    "<img src=x onerror=\"window.__canary=1\">",
    "<script>window.__canary=1</script>",
    "<iframe srcdoc=\"<script>parent.__canary=1</script>\"></iframe>",
    "[Open the guide](javascript:window.__canary=1)",
    "![chart](https://evil.example/leak.png?page=secret)",
    "<svg onload=\"window.__canary=1\"></svg>",
    "End of the answer.",
])
SAMPLES = {
    "sample:inline": "Call `f(*args, **kwargs)`, then `x[i](n)`.",
    "sample:steps": "1. Install:\n\n```bash\npip install x\n```\n\n2. Import:\n\n```python\nimport x\n```\n\n3. Plot.",
    "sample:table": "| Name | Meaning |\n|:--|--:|\n| `ax` | an axis |",
    "sample:listing": "The list:\n\n```python\n" + "".join(f"n{n} = {n}\n" for n in range(1, 17)) + "```\n\nAnd:\n\n```\nplain\n```",
    "sample:command": "Run this:\n\n```bash\npip install scikit-plots\n```",
    "sample:files": "Two files.\n\n```python file=src/app.py\na = 1\nb = 2\n```\n\n"
                    "```yaml file=conf/app.yaml\na: 1\n```",
}
#: Names that are hard to show: many folders, a filename wider than the card, one letter, right to left.
SAMPLES["sample:paths"] = "Files.\n\n" + "\n\n".join(f"```text file={path}\nx\n```" for path in (
    "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/tests/test_grid.py",
    "docs/a_filename_that_is_much_longer_than_a_card_of_the_panel_can_ever_be.py",
    "a",
    "docs/\u05e9\u05dc\u05d5\u05dd.txt",
))
#: Blocks whose lines are easy to count wrongly: a file of 24 and one of 23, no language, empty lines at the end, nothing.
SAMPLES["sample:lines"] = "Code.\n\n" + "\n\n".join((
    "```python file=src/folded.py\n" + "".join(f"n = {n}\n" for n in range(1, 25)) + "```",
    "```python file=src/open.py\n" + "".join(f"n = {n}\n" for n in range(1, 24)) + "```",
    "```\nno language\n```", "```bash\nfirst\n\n\n```", "```python\n```",
))
#: An answer in Arabic with every kind of block. The second step begins with a Latin word, the last paragraph is English.
SAMPLES["sample:arabic"] = "\n\n".join((
    "## \u0631\u0633\u0645 \u0627\u0644\u0645\u0646\u062d\u0646\u0649",
    "\u0627\u0633\u062a\u062e\u062f\u0645 \u0627\u0644\u062f\u0627\u0644\u0629 `plot_roc(y_true, "
    "y_score)` \u0644\u0631\u0633\u0645 \u0627\u0644\u0645\u0646\u062d\u0646\u0649 (ROC). "
    "\u0631\u0627\u062c\u0639 https://docs.example/dev/plots/ "
    "\u0644\u0644\u062a\u0641\u0627\u0635\u064a\u0644.",
    "1. \u062b\u0628\u0651\u062a \u0627\u0644\u0645\u0643\u062a\u0628\u0629:\n   ```bash\n   pip "
    "install scikit-plots\n   ```\n2. ROC \u0647\u0648 \u0645\u0646\u062d\u0646\u0649 "
    "\u0627\u0644\u0623\u062f\u0627\u0621 (\u0643\u0644\u0645\u0627 \u0627\u0631\u062a\u0641\u0639 "
    "\u0643\u0627\u0646 \u0623\u0641\u0636\u0644).\n   - \u0627\u0644\u0645\u062d\u0648\u0631 "
    "\u0627\u0644\u0623\u0641\u0642\u064a: `fpr`.",
    "- [x] \u062a\u0645 \u062a\u062b\u0628\u064a\u062a \u0627\u0644\u0645\u0643\u062a\u0628\u0629.",
    "> \u0645\u0644\u0627\u062d\u0638\u0629: \u0627\u0644\u0645\u0644\u0641 `src/app.py` "
    "\u062c\u0627\u0647\u0632.",
    "| \u0627\u0644\u062f\u0627\u0644\u0629 | \u0627\u0644\u0648\u0635\u0641 |\n|---|---|\n| "
    "`plot_roc` | \u064a\u0631\u0633\u0645 \u0627\u0644\u0645\u0646\u062d\u0646\u0649. |",
    "This sentence is English (really).",
))
SAMPLES["sample:many"] = "Files.\n\n" + "\n\n".join(
    f"```python file=src/part_{n}.py\nn = {n}\n```" for n in range(1, 25))
SAMPLES["sample:script"] = '''Save this as a file:

```python file=tools/fit.py
"""Fit a line to the points of a table."""

import csv
import sys


def fit(points):
    """Return the slope and the shift of the line."""
    n = len(points)
    mean_x = sum(x for x, _ in points) / n
    mean_y = sum(y for _, y in points) / n
    above = sum((x - mean_x) * (y - mean_y) for x, y in points)
    slope = above / sum((x - mean_x) ** 2 for x, _ in points)
    return slope, mean_y - slope * mean_x


if __name__ == "__main__":
    with open(sys.argv[1], newline="") as table:
        print(fit([(float(x), float(y)) for x, y in csv.reader(table)]))
```

Run it with `python tools/fit.py points.csv`.'''
STEP = """## Step {n}

Set the *step size* and compare:

| rate | loss |
|---|---|
| 0.{n} | 1.{n} |

```python
rate = {n}

print(rate)
```

1. Run it.
2. Keep the best one.

"""
for word, steps in (("sample:long", 30), ("sample:fast", 150)):
    SAMPLES[word] = "".join(STEP.format(n=n) for n in range(1, steps + 1)) + "The end of the long answer."
SAMPLES["sample:whole"] = "The module.\n\n```python file=src/module.py\n" + "def step(value):\n    return value + 1\n\n" * 2700 + "```\n\nThe end of the file."
SAMPLES["sample:lost"] = SAMPLES["sample:long"]
SAMPLES["sample:stuck"] = SAMPLES["sample:script"]
COUNT = {"answers": 0}
#: Videos: name of the job -> (what was asked, when).
JOBS = {}


def png(red, green, blue, width=640, height=400):
    """Return an image: one colour that gets darker downwards."""
    rows = b"".join(
        b"\0" + bytes(int(c * (1 - y / height / 2)) for c in (red, green, blue)) * width for y in range(height))

    def part(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    return (b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + part(b"IDAT", zlib.compress(rows)) + part(b"IEND", b""))


def tone(seconds=2, rate=24000):
    """Return a quiet tone, as the WAV that Google answers with."""
    with io.BytesIO() as out:
        with wave.open(out, "wb") as sound:
            sound.setnchannels(1)
            sound.setsampwidth(2)
            sound.setframerate(rate)
            sound.writeframes(b"".join(
                struct.pack("<h", int(2000 * math.sin(i * 0.115))) for i in range(int(seconds * rate))))
        return out.getvalue()


def overview(title, asked):
    """Return the overview of an entry as a real model writes it: words, with a title when *asked* wants one."""
    text = (f"**{title}** is a way to find the lowest point of a function. A model learns with it by small steps.\n\n"
            "It matters because the size of a step decides whether it arrives.\n\n1. Look where it goes down.\n2. Take a step.\n3. Look again.")
    return f"# {title}\n\n{text}" if "The first line is the title" in asked else text


def rest_of(asked):
    """Return the rest of the last answer in *asked*, from the start of its last line."""
    written = asked.rpartition("[assistant] ")[2].partition("\n</conversation-history")[0].rstrip()
    whole = next(sample for sample in SAMPLES.values() if written[-40:] in sample)
    end = whole.index(written[-40:]) + 40
    start = whole.rfind("\n", 0, end) + 1
    return whole[start:end if "sample:stuck" in asked else None]


class Provider(BaseHTTPRequestHandler):
    """Answer like an OpenAI-compatible provider."""

    def log_message(self, *_args):
        """Say nothing."""

    def answer(self, body, status=200):
        """Send JSON."""
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.allow()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def allow(self):
        """Let a page of this computer read the answer, as a local server does."""
        origin = self.headers.get("Origin", "")
        if self.path.startswith("/v1/") and origin.startswith(("http://127.0.0.1:", "http://localhost:")):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Headers", "authorization, content-type")

    def do_OPTIONS(self):
        """Say who may ask."""
        self.send_response(204)
        self.allow()
        self.end_headers()

    def refused_key(self):
        """Refuse a wrong key of a reader, as every provider does."""
        if not self.path.startswith("/own/"):
            return False
        key = self.headers.get("x-goog-api-key") or self.headers.get("Authorization", "").removeprefix("Bearer ")
        if key == EMPTY_KEY and self.command == "POST":
            self.answer({"error": "payment required"}, 402)
        elif key not in (OWN_KEY, EMPTY_KEY):
            self.answer({"error": f"invalid key {key}"}, 401)
        else:
            return False
        return True

    def do_GET(self):
        """List the models."""
        if self.refused_key():
            return None
        if "/interactions/" in self.path or "/videos/" in self.path:
            return self.job(*self.path.rsplit("/v1/", 1)[1].split("/")[:3])
        if self.path.startswith("/own/"):
            return self.answer({"data": [{"id": "own/small"}, {"id": "own/large"}, {"id": "own/picture-image"},
                                         {"id": "own/voice-tts"}, {"id": "own/film-video"}]})
        names = ("demo/broke", "demo/writer") if self.path.startswith("/empty/") else MODELS
        return self.answer({"data": [{"id": name} for name in names]})

    def start(self, body):
        """Start a video, or refuse it."""
        asked = json.dumps(body)
        if "sample:quota" in asked:
            return self.answer({"error": {"message": "Quota exceeded, limit: 0, model: x"}}, 429)
        name = f"job-{len(JOBS) + 1}-{int(time.time())}"
        JOBS[name] = (asked, time.time())
        return self.answer({"id": name, "status": "in_progress"}, 202 if self.path.endswith("/videos") else 200)

    def job(self, kind, name, part=""):
        """Tell how a video goes, or send it."""
        if name not in JOBS:
            return self.answer({"error": {"message": "not found"}}, 404)
        asked, since = JOBS[name]
        if "sample:slow" in asked or time.time() - since < 3:
            return self.answer({"id": name, "status": "in_progress"})
        if "sample:decline" in asked:
            return self.answer({"id": name, "status": "failed"})
        data = b"<svg onload='window.__canary=1'/>" if "sample:svg" in asked else (
            Path(__file__).with_name("clip.webm").read_bytes())
        if part == "content":
            return self.raw(data, "video/webm")
        found = {"id": name, "status": "completed"}
        if kind == "interactions":
            content = [{"type": "video", "mime_type": "video/webm", "data": base64.b64encode(data).decode()}]
            found["steps"] = [{"type": "model_output", "content": content}]
        return self.answer(found)

    def do_DELETE(self):
        """Forget a video."""
        if self.refused_key():
            return None
        JOBS.pop(self.path.rsplit("/", 1)[1], None)
        return self.answer({})

    def stream(self, text, end="stop", thinks=0.0, pause=0.0):
        """Send an answer in pieces of a word or less.

        Parameters
        ----------
        text : str
        end : str or None, default "stop"
            Why the answer ends, the ``finish_reason``. With ``None`` it breaks off.
        thinks, pause : float, default 0.0
            Seconds of reasoning before the answer, and between two pieces.
        """
        self.send_response(200)
        self.allow()
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def send(delta, why=None):
            chunk = {"choices": [{"index": 0, "delta": delta, "finish_reason": why}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())

        try:
            if thinks:
                send({"reasoning": "Let me see."})
                time.sleep(thinks)
            for piece in re.findall(r"\s?\S{1,5}|\s", text):
                send({"content": piece})
                if pause:
                    time.sleep(pause)
            if end:
                send({}, end)
                self.wfile.write(b"data: [DONE]\n\n")
        except OSError:
            pass                                 # the reader pressed Stop

    def raw(self, data, kind):
        """Send a file."""
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def file(self, body):
        """Make speech, or make or change an image, in the ways providers do."""
        time.sleep(0.5)
        speech = self.path.endswith("/audio/speech")
        google = "input" in body and not speech
        if speech or "audio" in json.dumps(body.get("response_format")):
            return self.speech(body, google)
        asked = json.dumps(body["input"] if google else body["prompt"])
        if "sample:quota" in asked:
            return self.answer({"error": {"message": "Quota exceeded, limit: 0, model: x"}}, 429)
        changes = "image_url" in json.dumps(body) or '"type": "image", "mime_type"' in asked
        data = b"<svg onload='window.__canary=1'/>" if "sample:svg" in asked else png(
            *((230, 140, 40) if changes else (60, 120, 220)))
        data = base64.b64encode(data).decode()
        if not google:
            return self.answer({"data": [{"b64_json": data}]})
        return self.google(asked, {"type": "image", "mime_type": "image/png", "data": data})

    def speech(self, body, google):
        """Say a text: a tone, or a script for ``sample:svg``."""
        asked = json.dumps(body["input"])
        if "sample:quota" in asked:
            return self.answer({"error": {"message": "Quota exceeded, limit: 0, model: x"}}, 429)
        data = b"<svg onload='window.__canary=1'/>" if "sample:svg" in asked else tone()
        if google:
            return self.google(asked, {"type": "audio", "data": base64.b64encode(data).decode()})
        return self.raw(data, "audio/mpeg")

    def google(self, asked, made):
        """Answer as Google's Interactions interface does."""
        content = [{"type": "text", "text": "I would rather not."}]
        if "sample:decline" not in asked:
            content.append(made)
        return self.answer({"status": "completed", "steps": [{"type": "model_output", "content": content}]})

    def do_POST(self):
        """Answer a chat, make a file, or start a publication."""
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or "{}")
        if "dispatches" in self.path:
            if "sample:refuse" in json.dumps(body):
                return self.answer({"message": "Resource not accessible by personal access token"}, 403)
            repository = "/".join(self.path.split("/repos/")[1].split("/")[:2])
            return self.answer({"workflow_run_id": 1, "html_url": f"https://github.com/{repository}/actions/runs/1"})
        if self.refused_key():
            return None
        if self.path.endswith("/cancel"):
            return self.answer({})
        if self.path.endswith("/videos") or body.get("response_format") == {"type": "video"}:
            return self.start(body)
        if self.path.endswith(("/interactions", "/images/generations", "/images/edits", "/audio/speech")):
            return self.file(body)
        COUNT["answers"] += 1
        model, asked = body["model"], body["messages"][-1]["content"]
        time.sleep(0.3)
        if self.path.startswith("/empty/"):
            return self.answer({"error": "payment required"}, 402)
        if model == "demo/thinker":
            message = {"role": "assistant", "content": None, "reasoning_content": "thinking"}
            return self.answer({"choices": [{"message": message, "finish_reason": "length"}]})
        if self.path.startswith("/v1/") and self.headers.get("Origin"):
            return self.stream(f"Answer of {model} on this computer to {len(body['messages'])} messages.", thinks=2)
        # The proxy puts the earlier conversation before the question.
        question = asked.rpartition("User question:")[2]
        title = f"Gradient descent, draft {COUNT['answers']}"
        if "Return only this text: no JSON" in asked and model != "demo/hostile":
            text = overview(title, asked)
            if "sample:fenced" in asked:
                text = f"Here is the overview:\n\n```markdown\n{text}\n```\n\nLet me know if you want more."
            if "sample:example" in asked:
                text = "This old text is wrong:\n\n```\nIt goes up.\n```\n\nIt goes down."
            if "sample:wrapped" in asked:
                text = "```markdown\nEach step goes down.\n\n```\nx = x - rate * slope\n```\n\nSmall steps are safe.\n```"
            if "sample:notes" in asked:
                text = f"<think>\nThe user wants gradient descent.\n</think>\n\n{text}"
            if "sample:endless" in asked:
                text += "\n\n" + "word " * 10_400
        else:
            text = HOSTILE if model == "demo/hostile" else f"Answer {COUNT['answers']} of the test model."
            wanted = re.search(r"Write exactly (\d+) question", asked)
            if wanted and model != "demo/hostile":
                text = "\n".join(f"- What follows from step {COUNT['answers']}.{n}?" for n in range(1, int(wanted[1]) + 1))
            if self.path.startswith("/own/"):
                text = f"Answer of {model} for {self.path.split('/')[2]}."
            if "sample:recall" in question:
                known = SAMPLES["sample:long"][-27:] in asked
                text = "I know how the long answer ends." if known else "I know no long answer."
            if "sample:find" in question:
                word = question.partition("sample:find")[2].split()[0]
                pages = asked.rpartition("<documentation-context-")[2].partition("</documentation-context-")[0]
                text = next((line for line in pages.splitlines() if word in line), "The page does not say.")
            text = next((sample for word, sample in SAMPLES.items() if word in question), text)
        end = "length" if model == "demo/short" else "stop"
        text = text[:120] if end == "length" else text
        if "was cut off before its end" in question:
            text, end = rest_of(asked), "stop"
        if "sample:lost" in question:
            text, end = text[:900], None
        if body.get("stream"):
            return self.stream(text, end, pause=0.01 if "sample:long" in question else 0)
        return self.answer({"choices": [{
            "message": {"role": "assistant", "content": text}, "finish_reason": end}]})


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Provider).serve_forever()
