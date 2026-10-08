"""A stand-in serving engine for tests (a real process, like SGLang): GET /health and a streaming
POST /v1/chat/completions. Decode slows down with the number of requests in flight, like a real
memory-bound engine: step = decode_s × (1 + active / slowdown_at), so it has a finite capacity.
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int)
ap.add_argument("--delay", type=float, default=0.0, help="seconds before /health turns 200")
ap.add_argument("--prefill-s", type=float, default=0.02)
ap.add_argument("--decode-s", type=float, default=0.005)
ap.add_argument("--slowdown-at", type=float, default=4.0)
a, _ = (
    ap.parse_known_args()
)  # engine flags of other variants (e.g. --kv-cache-dtype) are accepted and ignored
ready_at = time.time() + a.delay
lock, active = threading.Lock(), [0]


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        ok = self.path == "/health" and time.time() >= ready_at
        self.send_response(200 if ok else 503)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body.get("logprobs") and not body.get("stream"):  # quality check: greedy tokens + top-k logprobs
            return self._logprobs(body)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def send(data: str):
            raw = f"data: {data}\n\n".encode()
            self.wfile.write(f"{len(raw):x}\r\n".encode() + raw + b"\r\n")
            self.wfile.flush()

        with lock:
            active[0] += 1
        try:
            time.sleep(a.prefill_s)
            for i in range(body.get("max_tokens", 16)):
                if i:
                    time.sleep(a.decode_s * (1 + active[0] / a.slowdown_at))
                send(json.dumps({"choices": [{"index": 0, "delta": {"content": f"t{i} "}}]}))
            send("[DONE]")
            self.wfile.write(b"0\r\n\r\n")
        finally:
            with lock:
                active[0] -= 1

    def _logprobs(self, body):
        top_k = body.get("top_logprobs", 2)
        content = [
            {
                "token": f"t{i}",
                "top_logprobs": [{"token": f"t{i}", "logprob": -0.1}]
                + [{"token": f"alt{i}-{j}", "logprob": -2.5 - j} for j in range(top_k - 1)],
            }
            for i in range(body.get("max_tokens", 16))
        ]
        raw = json.dumps({"choices": [{"index": 0, "logprobs": {"content": content}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *_):
        pass


ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
