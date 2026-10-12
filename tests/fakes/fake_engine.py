"""A stand-in serving engine for tests (a real process, like SGLang): GET /health and a streaming
POST /v1/chat/completions. Decode slows down with the number of requests in flight, like a real
memory-bound engine: step = decode_s × (1 + active / slowdown_at), so it has a finite capacity.

For the quality pack it also answers vLLM's POST /v1/completions (prompt_logprobs: 1 →
choices[0].prompt_logprobs = [None, {token_id: {logprob, rank, decoded_token}}, …]; plain prompts → text)
and SGLang's POST /generate (prompt logprobs, one "token" per word; raw completion "x = 1") and non-stream
chat (needle → the code, quote → the sentence, else a short deterministic answer). --quality-noise p > 0
spoils about a share p of the answers and top-1 tokens, so a "candidate" engine scores worse than the
reference.

Prefill / decode disaggregation (note 17), like SGLang 0.5.20: --disaggregation-mode prefill | decode makes
every POST require bootstrap_host / bootstrap_port / bootstrap_room (400 without, as a PD server cannot serve
it alone). prefill: --prefill-s, then a one-token answer (the router drops it); decode: --transfer-s (the
"KV transfer") instead of the prefill, then the normal stream.
"""

import argparse
import json
import re
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int)
ap.add_argument("--delay", type=float, default=0.0, help="seconds before /health turns 200")
ap.add_argument("--prefill-s", type=float, default=0.02)
ap.add_argument("--decode-s", type=float, default=0.005)
ap.add_argument("--slowdown-at", type=float, default=4.0)
ap.add_argument("--quality-noise", type=float, default=0.0, help="share of spoiled answers / top-1 tokens")
ap.add_argument("--disaggregation-mode", default="null", choices=["null", "prefill", "decode"])
ap.add_argument("--transfer-s", type=float, default=0.005, help="decode role: KV wait instead of prefill")
ap.add_argument(
    "--lora-modules", nargs="*", default=None, help="vLLM name=path adapters: only these models answer"
)
a, _ = (
    ap.parse_known_args()
)  # engine flags of other variants (e.g. --kv-cache-dtype) are accepted and ignored
ready_at = time.time() + a.delay
# vLLM serves an adapter as a model name: with --lora-modules any other model name is a 404 (as vLLM answers)
served = None if a.lora_modules is None else {"default", *(m.split("=", 1)[0] for m in a.lora_modules)}
lock, active = threading.Lock(), [0]


def _spoiled(key: str) -> bool:
    """Deterministic coin with probability --quality-noise."""
    return zlib.crc32(key.encode()) % 1000 < a.quality_noise * 1000


def _token_id(word: str) -> int:
    return zlib.crc32(word.encode()) % 50000


def generate(body: dict) -> dict:
    """SGLang /generate: input_token_logprobs = [[logprob, id, text], …] (first None), input_top_logprobs."""
    if not body.get("return_logprob"):
        return {"text": "x = = 1" if _spoiled(body["text"]) else "x = 1", "meta_info": {}}
    tokens, tops = [], []
    for i, word in enumerate(body["text"].split()):
        tid = _token_id(word)
        hit = i % 7 != 0 and not _spoiled(f"{i}:{word}")
        tokens.append([None if i == 0 else (-0.2 if hit else -2.0), tid, word])
        tops.append(None if i == 0 else [[-0.2, tid if hit else tid + 1, word]])
    return {"text": "", "meta_info": {"input_token_logprobs": tokens, "input_top_logprobs": tops}}


def completions(body: dict) -> dict:
    """vLLM /v1/completions: the same fake words as generate(), in vLLM's shape. With prompt_logprobs=1 each
    position holds the real token and, when it is not the top-1, the top-1 token as rank 1."""
    if not body.get("prompt_logprobs"):
        stop = body.get("stop") or []
        text = "x = = 1" if _spoiled(body["prompt"]) else "x = 1"
        return {"choices": [{"index": 0, "text": text, "finish_reason": "stop" if stop else "length"}]}
    out: list = []
    for i, word in enumerate(body["prompt"].split()):
        tid = _token_id(word)
        if i == 0:
            out.append(None)
            continue
        hit = i % 7 != 0 and not _spoiled(f"{i}:{word}")
        if hit:
            out.append({str(tid): {"logprob": -0.2, "rank": 1, "decoded_token": word}})
        else:
            out.append(
                {
                    str(tid): {"logprob": -2.0, "rank": 2, "decoded_token": word},
                    str(tid + 1): {"logprob": -0.2, "rank": 1, "decoded_token": word},
                }
            )
    return {"choices": [{"index": 0, "text": "", "prompt_logprobs": out}]}


def chat_answer(prompt: str) -> str:
    noisy = _spoiled(prompt)
    if m := re.search(r"The secret code is (\S+)\.", prompt):
        return "I could not find it." if noisy else m.group(1)
    if m := re.search(r'contains the word "(\w+)"', prompt):
        doc = prompt.split("<document>", 1)[1].split("</document>", 1)[0]
        hit = next((s for s in re.split(r"(?<=[.!?])\s+|\n+", doc) if m.group(1) in s), "")
        return " ".join(hit.split()[: len(hit.split()) // 2]) if noisy else hit.strip()
    if "```python" in prompt:
        return "```python\ndef f(:\n```" if noisy else "```python\ndef f():\n    return 1\n```"
    words = prompt.split()[:12]
    return " ".join(reversed(words)) + " (spoiled)" if noisy else "Sure: " + " ".join(words)


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        ok = self.path == "/health" and time.time() >= ready_at
        self.send_response(200 if ok else 503)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if a.disaggregation_mode != "null" and any(
            k not in body for k in ("bootstrap_host", "bootstrap_port", "bootstrap_room")
        ):
            return self._json({"error": {"message": "PD server: request without bootstrap info"}}, 400)
        if a.disaggregation_mode == "prefill":  # the KV "goes" to decode; the answer here is dropped
            time.sleep(a.prefill_s)
            return self._json({"choices": [{"index": 0, "message": {"role": "assistant", "content": "t0"}}]})
        if served is not None and body.get("model", "default") not in served:
            return self._json({"error": {"message": f"The model `{body['model']}` does not exist."}}, 404)
        if self.path == "/generate":  # SGLang native API (quality pack)
            return self._json(generate(body))
        if self.path == "/v1/completions":  # vLLM raw completion (quality pack, --api vllm)
            return self._json(completions(body))
        if body.get("logprobs") and not body.get("stream"):  # quality check: greedy tokens + top-k logprobs
            return self._logprobs(body)
        if not body.get("stream"):  # quality pack: one plain greedy answer
            answer = chat_answer(body["messages"][-1]["content"])
            return self._json(
                {"choices": [{"index": 0, "message": {"role": "assistant", "content": answer}}]}
            )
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
            time.sleep(a.transfer_s if a.disaggregation_mode == "decode" else a.prefill_s)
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
        self._json({"choices": [{"index": 0, "logprobs": {"content": content}}]})

    def _json(self, obj, status=200):
        raw = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *_):
        pass


ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
