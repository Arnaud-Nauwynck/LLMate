"""LLMate code_interpreter executor: the one process of a sandbox pod.

Keeps one Python namespace for the life of the pod (a container of the OpenAI API) and runs the code LLMate posts:

  POST   /exec   {"code": "...", "timeout": 60}  with  Authorization: Bearer $SANDBOX_TOKEN
             ->  {"logs": "...", "images": ["<png base64>"], "error": null | "...", "timed_out": false,
                  "files": [{"path": "/mnt/data/out.csv", "bytes": 12}]}      (files the code created or changed)
  GET    /files                    ->  {"files": [{"path": ..., "bytes": ..., "mtime": <s>}]}   (all of /mnt/data)
  GET    /files/content?path=P     ->  the file's bytes
  PUT    /files?path=P   <bytes>   ->  {"path": ..., "bytes": ...}   (parent folders created)
  DELETE /files?path=P             ->  {"deleted": true}
  GET    /healthz                                (readiness probe)

Every route but /healthz needs the token. Paths are absolute under /mnt/data or relative to it; others are refused.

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
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOKEN = os.environ.get("SANDBOX_TOKEN", "")
PORT = int(os.environ.get("SANDBOX_PORT", "8080"))
MAX_LOG_CHARS = int(os.environ.get("SANDBOX_MAX_LOG_CHARS", "1000000"))
MAX_BODY_BYTES = 1_000_000
MAX_FILE_BYTES = int(os.environ.get("SANDBOX_MAX_FILE_BYTES", str(512 * 1024 * 1024)))
MAX_LISTED = 10_000
DATA_DIR = os.path.realpath(os.environ.get("SANDBOX_DATA_DIR", "/mnt/data"))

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


def _safe(path):
    """The real path of a file under DATA_DIR (absolute, or relative to it); None for anything outside."""
    if not path or "\x00" in path:
        return None
    full = os.path.realpath(path if os.path.isabs(path) else os.path.join(DATA_DIR, path))
    return full if full.startswith(DATA_DIR + os.sep) else None


def _snapshot():
    """{path: (bytes, mtime_ns)} of the regular files under DATA_DIR (at most MAX_LISTED)."""
    out = {}
    for root, _dirs, names in os.walk(DATA_DIR):
        for name in names:
            full = os.path.join(root, name)
            try:
                st = os.stat(full, follow_symlinks=False)
            except OSError:
                continue
            if os.path.isfile(full) and not os.path.islink(full):
                out[full] = (st.st_size, st.st_mtime_ns)
                if len(out) >= MAX_LISTED:
                    return out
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

    before = _snapshot()
    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        return {"logs": logs.getvalue(), "images": [], "error": None, "timed_out": True, "files": []}, True
    try:
        images = _figures()
    except Exception:  # noqa: BLE001
        images = []
    after = _snapshot()
    files = [{"path": p, "bytes": v[0]} for p, v in sorted(after.items()) if before.get(p) != v]
    return {"logs": logs.getvalue(), "images": images, "error": result["error"], "timed_out": False, "files": files}, False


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

    def _authorized(self):
        auth = self.headers.get("Authorization", "")
        if not TOKEN or not hmac.compare_digest(auth, "Bearer " + TOKEN):
            self._send(401, {"error": "unauthorized"})
            return False
        return True

    def _route(self):
        """(path, file under DATA_DIR or None) of the request."""
        url = urllib.parse.urlsplit(self.path)
        q = urllib.parse.parse_qs(url.query)
        return url.path, _safe(q.get("path", [""])[0])

    def do_GET(self):
        route, target = self._route()
        if route == "/healthz":
            self._send(200, {"ok": True})
            return
        if route not in ("/files", "/files/content"):
            self._send(404, {"error": "not found"})
            return
        if not self._authorized():
            return
        if route == "/files":
            files = [{"path": p, "bytes": v[0], "mtime": v[1] / 1e9} for p, v in sorted(_snapshot().items())]
            self._send(200, {"files": files})
            return
        if target is None or not os.path.isfile(target):
            self._send(404, {"error": "no such file"})
            return
        size = os.path.getsize(target)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(size))
        self.end_headers()
        with open(target, "rb") as f:
            while chunk := f.read(65536):
                self.wfile.write(chunk)
        self.wfile.flush()

    def do_PUT(self):
        route, target = self._route()
        if route != "/files":
            self._send(404, {"error": "not found"})
            return
        if not self._authorized():
            return
        if target is None:
            self._send(400, {"error": "path must be under " + DATA_DIR})
            return
        length = int(self.headers.get("Content-Length", "-1"))
        if length < 0 or length > MAX_FILE_BYTES:
            self._send(413, {"error": "bad file size"})
            return
        os.makedirs(os.path.dirname(target), exist_ok=True)
        left = length
        with open(target, "wb") as f:
            while left > 0:
                chunk = self.rfile.read(min(65536, left))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        self._send(200, {"path": target, "bytes": length - left})

    def do_DELETE(self):
        route, target = self._route()
        if route != "/files":
            self._send(404, {"error": "not found"})
            return
        if not self._authorized():
            return
        if target is None or not os.path.isfile(target):
            self._send(404, {"error": "no such file"})
            return
        os.remove(target)
        self._send(200, {"deleted": True})

    def do_POST(self):
        if self.path != "/exec":
            self._send(404, {"error": "not found"})
            return
        if not self._authorized():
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
