"""A stand-in serving engine for tests (a real process, like SGLang): GET /health and a streaming
POST /v1/chat/completions (+ POST /v1/embeddings: a fixed vector after --prefill-s, the embedding sidecar of
note 26; chat content may hold image_url parts = the VLM sidecar, base64 data URLs only). Decode slows down
with the number of requests in flight, like a real memory-bound engine: step = decode_s × (1 + active /
slowdown_at), so it has a finite capacity.

A /v1/completions prompt of token ids (side-channel probes) goes through a toy prefix cache
(token_completion).
For the quality pack it also answers vLLM's POST /v1/completions (prompt_logprobs: 1 →
choices[0].prompt_logprobs = [None, {token_id: {logprob, rank, decoded_token}}, …]; plain prompts → text)
and SGLang's POST /generate (prompt logprobs, one "token" per word; raw completion "x = 1") and non-stream
chat (needle → the code, quote → the sentence, else a short deterministic answer). --quality-noise p > 0
spoils about a share p of the answers and top-1 tokens, so a "candidate" engine scores worse than the
reference.

Prefill / decode disaggregation (note 17), like SGLang 0.5.20: --disaggregation-mode prefill | decode makes
every POST require bootstrap_host / bootstrap_port / bootstrap_room (400 without, as a PD server cannot serve
it alone). prefill: --prefill-s, then a one-token answer (the router drops it); decode: --transfer-s (the
"KV transfer") instead of the prefill, then the normal stream. A prefill with
--disaggregation-transfer-backend fake exits at launch (SGLang's assert); bootstrap_host 2.2.2.2 (SGLang's
fake KV path) prints FakeKVSender / FakeKVReceiver and skips the transfer wait.

vLLM PD (note 19), like vLLM 0.30.0: --kv-transfer-config '{"kv_connector": …, "kv_role": kv_producer |
kv_consumer}'. Producer: a POST needs kv_transfer_params.do_remote_decode (NIXL: also stream false +
max_tokens 1, the toy proxy's prefill request; Mooncake: a transfer_id), then answers JSON with
kv_transfer_params for the decode side (NIXL; Mooncake returns none). Consumer: a POST needs
kv_transfer_params.do_remote_prefill + remote_engine_id (Mooncake: + remote_bootstrap_addr, transfer_id),
waits --transfer-s, then streams. A Mooncake producer also serves GET /query on
$VLLM_MOONCAKE_BOOTSTRAP_PORT. GET /metrics: the NIXL Prometheus series the PD matrix reads (bytes / xfer
time on the side that moves the KV: producer for push, consumer for pull) + two SGLang gauges (queue,
running).
"""

import argparse
import json
import os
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
ap.add_argument("--disaggregation-transfer-backend", default="mooncake")
ap.add_argument("--transfer-s", type=float, default=0.005, help="decode role: KV wait instead of prefill")
ap.add_argument(
    "--lora-modules", nargs="*", default=None, help="vLLM name=path adapters: only these models answer"
)
ap.add_argument("--kv-transfer-config", default=None, help="vLLM PD: kv_connector + kv_role (JSON)")
a, _ = (
    ap.parse_known_args()
)  # engine flags of other variants (e.g. --kv-cache-dtype) are accepted and ignored
if a.disaggregation_mode == "prefill":  # SGLang 0.5.20 pd_disaggregation_hook: an assert at launch
    assert a.disaggregation_transfer_backend != "fake", (
        "Prefill server does not support 'fake' as the transfer backend"
    )
FAKE_BOOTSTRAP_HOST = "2.2.2.2"  # SGLang: such a request takes FakeKVSender / FakeKVReceiver (no KV moves)
kv_cfg = json.loads(a.kv_transfer_config) if a.kv_transfer_config else None
kv_role = (kv_cfg or {}).get("kv_role")
mooncake = (kv_cfg or {}).get("kv_connector") == "MooncakeConnector"
push = (kv_cfg or {}).get("kv_connector") == "NixlPushConnector"
nixl = {"bytes": 0.0, "secs": 0.0, "n": 0}  # what a real engine exports as vllm:nixl_* (fake numbers)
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


prefix_cache: set[tuple] = set()  # (cache_salt, length, crc of the first `length` token ids)


def token_completion(body: dict) -> dict:
    """/v1/completions with token ids (plan l40s-box-side-channel): a toy prefix cache like SGLang's radix
    tree (page 1) — the longest already-seen prefix of the SAME cache_salt is cached; prefill sleeps
    --prefill-s per 256 uncached tokens; usage reports cached_tokens (SGLang / vLLM cache report)."""
    ids, salt = body["prompt"], body.get("cache_salt")
    keys, crc = [], 0
    for n, t in enumerate(ids, 1):
        crc = zlib.crc32(t.to_bytes(4, "little"), crc)
        keys.append((salt, n, crc))
    with lock:
        cached = max((k[1] for k in keys if k in prefix_cache), default=0)
        prefix_cache.update(keys)
    time.sleep(a.prefill_s * (len(ids) - cached) / 256)
    usage = {
        "prompt_tokens": len(ids),
        "completion_tokens": 1,
        "prompt_tokens_details": {"cached_tokens": cached},
    }
    return {"choices": [{"index": 0, "text": "t0", "finish_reason": "length"}], "usage": usage}


def completions(body: dict) -> dict:
    """vLLM /v1/completions: the same fake words as generate(), in vLLM's shape. With prompt_logprobs=1 each
    position holds the real token and, when it is not the top-1, the top-1 token as rank 1."""
    if isinstance(body.get("prompt"), list) and all(isinstance(t, int) for t in body["prompt"]):
        return token_completion(body)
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


def bad_image(messages: list) -> str:
    """Why a chat request's image parts would fail on a VLM ("" = fine; text-only requests are fine):
    each image_url must be a base64 PNG / JPEG data URL, as the VLM sidecar sends (note 26)."""
    for m in messages:
        for part in m.get("content") if isinstance(m.get("content"), list) else []:
            if part.get("type") == "image_url":
                url = (part.get("image_url") or {}).get("url", "")
                if not url.startswith(("data:image/png;base64,", "data:image/jpeg;base64,")):
                    return f"unsupported image url {url[:40]!r}"
    return ""


def has_image(messages: list) -> bool:
    return any(
        part.get("type") == "image_url"
        for m in messages
        for part in (m.get("content") if isinstance(m.get("content"), list) else [])
    )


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


def _kv_check(body: dict) -> str | None:
    """Why a vLLM PD engine refuses this request (None = fine)."""
    kv = body.get("kv_transfer_params") or {}
    if kv_role == "kv_producer":
        if not kv.get("do_remote_decode"):
            return "producer: kv_transfer_params.do_remote_decode missing"
        if mooncake and not kv.get("transfer_id"):
            return "producer: transfer_id missing"
        if not mooncake and (body.get("stream") or body.get("max_tokens") != 1):
            return "producer: the prefill request must be stream false, max_tokens 1"
    if kv_role == "kv_consumer":
        need = ["do_remote_prefill", "remote_engine_id"] + (
            ["remote_bootstrap_addr", "transfer_id"] if mooncake else []
        )
        if [k for k in need if not kv.get(k)]:
            return f"consumer: kv_transfer_params without {[k for k in need if not kv.get(k)]}"
    return None


def _count_transfer(body: dict) -> None:
    with lock:
        nixl["bytes"] += 73728 * max(1, len(json.dumps(body.get("messages", ""))) // 4)  # 72 KiB per "token"
        nixl["secs"] += a.transfer_s
        nixl["n"] += 1


def metrics() -> str:
    lab = '{engine="0",model_name="default"}'
    rows = [
        ("vllm:nixl_bytes_transferred_sum", nixl["bytes"]),
        ("vllm:nixl_bytes_transferred_count", nixl["n"]),
        ("vllm:nixl_xfer_time_seconds_sum", nixl["secs"]),
        ("vllm:nixl_xfer_time_seconds_count", nixl["n"]),
        ("vllm:nixl_num_failed_transfers_total", 0.0),
        ("vllm:nixl_num_kv_expired_reqs_total", 0.0),
        # SGLang --enable-metrics series the routing plan samples (43b); this fake queues nothing
        ("sglang:num_queue_reqs", 0.0),
        ("sglang:num_running_reqs", float(active[0])),
    ]
    return "".join(f"{name}{lab} {value}\n" for name, value in rows)


class Bootstrap(BaseHTTPRequestHandler):
    """Mooncake bootstrap server of a producer: GET /query → {dp rank: {engine_id}}."""

    def do_GET(self):
        raw = json.dumps({"0": {"engine_id": f"fake-{a.port}", "worker_addr": {}}}).encode()
        self.send_response(200 if self.path == "/query" else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *_):
        pass


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        if self.path == "/metrics":
            raw = metrics().encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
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
        if kv_role and (why := _kv_check(body)):
            return self._json({"error": {"message": why}}, 400)
        if kv_role == "kv_producer":  # vLLM PD prefill: one token + where the decode side finds the KV
            time.sleep(a.prefill_s)
            if push:
                _count_transfer(body)
            out = {"choices": [{"index": 0, "message": {"role": "assistant", "content": "t0"}}]}
            if not mooncake:
                out["kv_transfer_params"] = {
                    "do_remote_prefill": True,
                    "do_remote_decode": False,
                    "remote_engine_id": f"fake-{a.port}",
                    "remote_block_ids": [[1, 2]],
                    "remote_host": os.environ.get("VLLM_NIXL_SIDE_CHANNEL_HOST", "localhost"),
                    "remote_port": int(os.environ.get("VLLM_NIXL_SIDE_CHANNEL_PORT", "5600")),
                    "transfer_mode": "push" if push else "pull",
                }
            return self._json(out)
        if kv_role == "kv_consumer" and not push and not mooncake:
            _count_transfer(body)
        fake_kv = a.disaggregation_mode != "null" and body.get("bootstrap_host") == FAKE_BOOTSTRAP_HOST
        if fake_kv:
            print("FakeKVSender" if a.disaggregation_mode == "prefill" else "FakeKVReceiver", flush=True)
        if a.disaggregation_mode == "prefill":  # the KV "goes" to decode; the answer here is dropped
            time.sleep(a.prefill_s)
            return self._json({"choices": [{"index": 0, "message": {"role": "assistant", "content": "t0"}}]})
        if served is not None and body.get("model", "default") not in served:
            return self._json({"error": {"message": f"The model `{body['model']}` does not exist."}}, 404)
        if self.path == "/v1/embeddings":  # SGLang --is-embedding (sidecar note 26, probe note 29): a fixed
            time.sleep(a.prefill_s)  # 8-dim vector per input (a list input = a batch of inputs)
            inputs = body["input"] if isinstance(body.get("input"), list) else [body.get("input")]
            data = [{"index": i, "embedding": [0.125] * 8} for i in range(len(inputs))]
            return self._json({"data": data, "usage": {}})
        if bad := bad_image(body.get("messages") or []):  # VLM sidecar (note 26): image parts are data URLs
            return self._json({"error": {"message": bad}}, 400)
        if has_image(
            body.get("messages") or []
        ):  # tests read server.log: the images really arrived (note 28)
            print("fake: image request", flush=True)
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
            pd_decode = a.disaggregation_mode == "decode" or kv_role == "kv_consumer"
            time.sleep(0.0 if fake_kv else a.transfer_s if pd_decode else a.prefill_s)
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


if kv_role == "kv_producer" and mooncake:
    boot = ThreadingHTTPServer(
        ("127.0.0.1", int(os.environ.get("VLLM_MOONCAKE_BOOTSTRAP_PORT", "8998"))), Bootstrap
    )
    threading.Thread(target=boot.serve_forever, daemon=True).start()
ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
