"""LLMate code_interpreter executor: the one process of a sandbox pod.

Keeps one Python namespace for the life of the pod (a container of the OpenAI API) and runs the code LLMate posts:

  POST /exec   {"code": "...", "timeout": 60}  with  Authorization: Bearer $SANDBOX_TOKEN
           ->  {"logs": "...", "images": ["<png base64>"], "error": null | "...", "timed_out": false}
  GET  /healthz                                (readiness probe)

stdout and stderr are captured together; matplotlib figures left open are returned as PNG and closed. When the code
runs past its timeout the answer says so and the process exits: the pod ends (restartPolicy Never) and its state is lost.
The pod's isolation (gVisor, non-root, read-only root fs, no egress, no service account) is set by LLMate when it creates it.
"""

import base64
import contextlib
import hmac
import io
import json
import os
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOKEN = os.environ.get("SANDBOX_TOKEN", "")
PORT = int(os.environ.get("SANDBOX_PORT", "8080"))
MAX_LOG_CHARS = int(os.environ.get("SANDBOX_MAX_LOG_CHARS", "1000000"))
MAX_BODY_BYTES = 1_000_000

NAMESPACE = {"__name__": "__main__"}
EXEC_LOCK = threading.Lock()


class _Capped(io.StringIO):
    """stdout/stderr buffer that stops growing past MAX_LOG_CHARS."""

    def write(self, s):
        room = MAX_LOG_CHARS - self.tell()
        if room > 0:
            super().write(s[:room])
        return len(s)


def _figures():
    """PNG (base64) of every open matplotlib figure, which are then closed; [] without matplotlib."""
    if "matplotlib.pyplot" not in sys.modules:
        return []
    plt = sys.modules["matplotlib.pyplot"]
    out = []
    for num in plt.get_fignums():
        buf = io.BytesIO()
        plt.figure(num).savefig(buf, format="png", bbox_inches="tight")
        out.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    plt.close("all")
    return out


def run(code, timeout):
    """Runs code in the shared namespace; returns the answer dict and whether the process must end (timeout)."""
    logs = _Capped()
    result = {"error": None}

    def target():
        try:
            with contextlib.redirect_stdout(logs), contextlib.redirect_stderr(logs):
                exec(compile(code, "<code>", "exec"), NAMESPACE)
        except BaseException:  # noqa: BLE001 - the user's code may raise anything, SystemExit included
            etype, value, tb = sys.exc_info()
            # the user's frames only: the first one is this executor's exec call
            result["error"] = "".join(traceback.format_exception(etype, value, tb.tb_next if tb else None)).strip()

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        return {"logs": logs.getvalue(), "images": [], "error": None, "timed_out": True}, True
    try:
        images = _figures()
    except Exception:  # noqa: BLE001
        images = []
    return {"logs": logs.getvalue(), "images": images, "error": result["error"], "timed_out": False}, False


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status, body):
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()

    def do_GET(self):
        if self.path == "/healthz":
            self._send(200, {"ok": True})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/exec":
            self._send(404, {"error": "not found"})
            return
        auth = self.headers.get("Authorization", "")
        if not TOKEN or not hmac.compare_digest(auth, "Bearer " + TOKEN):
            self._send(401, {"error": "unauthorized"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_BODY_BYTES:
            self._send(400, {"error": "bad body size"})
            return
        try:
            req = json.loads(self.rfile.read(length))
            code = str(req["code"])
            timeout = max(1.0, min(float(req.get("timeout", 60)), 3600.0))
        except (ValueError, KeyError, TypeError):
            self._send(400, {"error": "expected {\"code\": str, \"timeout\": seconds}"})
            return
        # one execution at a time (stdout redirection and the namespace are shared); /healthz stays answered meanwhile
        if not EXEC_LOCK.acquire(blocking=False):
            self._send(409, {"error": "an execution is already running"})
            return
        answer, must_exit = run(code, timeout)
        try:
            self._send(200, answer)
        finally:
            if must_exit:
                # the runaway thread cannot be stopped: end the pod, LLMate reports the container as gone. Also when
                # the answer could not be sent (LLMate gave up on the request), or the runaway code would spin on.
                os._exit(3)
            EXEC_LOCK.release()


if __name__ == "__main__":
    if not TOKEN:
        sys.exit("SANDBOX_TOKEN is not set")
    try:
        import matplotlib

        matplotlib.use("Agg")
    except ImportError:
        pass
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    server.daemon_threads = True
    server.serve_forever()
