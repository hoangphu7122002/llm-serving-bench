"""Which replica serves a request: the routing policies of the replica router (G3, 2xL4, note 16). PURE.

    router = Router(n=2, policy="length_aware", long_threshold_tokens=3000)
    i = router.pick(router.info(body))     # body = the request's JSON (None when not needed / not JSON)
    router.started(i) ... router.finished(i)   # in-flight accounting, done by the HTTP side

Policies (name → rule):
  round_robin   0, 1, 0, 1, …  (ignores load and length)
  least_loaded  the replica with the fewest requests in flight; a tie goes round robin
  length_aware  estimated prompt >= long_threshold_tokens → the "long" group (replicas 0 .. long_replicas-1),
                else the "short" group (the others); least loaded inside the group. Long prefills then never
                sit in front of short requests on the short replica (head-of-line, note 11 §A).
                within_group "prefix_hash" (n >= 3): in a group of >= 2 replicas the replica is chosen by the
                conversation's prefix key (its prefix cache stays on one replica, note 20); least loaded when
                it has more than within_group_margin requests in flight above the group's least loaded.
  prefix_hash   the same first message → the same replica (a conversation keeps its prefix cache)
  pd            (with prefill_sticky: the prefill is chosen by the conversation's prefix key, as
                prefix_hash, unless overloaded by more than prefill_sticky_margin; decode stays least loaded)
                prefill / decode disaggregation (note 17): every replica has a role; a request goes to one
                prefill AND one decode replica (least loaded inside each role) with the same bootstrap fields
                (with_bootstrap), SGLang's PD protocol; the decode replica's stream is the answer.
                `"pd_protocol": "vllm"` in the spec: vLLM's connectors and protocol instead
                (gateway/vllm_pd.py, note 19); the routing rule is the same
Admission control (length_aware only, `admit` in the spec, off by default; note 16 §9.2): after pick(),
  router.admit(i, info) is False when the picked replica's group (long / short) already has its cap of
  requests in flight (max_in_flight_long / max_in_flight_short, summed over the group); the HTTP side then
  answers 503 with Retry-After (retry_after_s) and never calls started() / finished(). `rejected` counts them.
Prompt tokens are estimated as characters / chars_per_token (measured 3.65-4.2 on the corpus with the Qwen3
tokenizer: rag 3.65, chat 3.85, code 4.2; note 16) — cheap, no tokenizer in the request path.

The experiment / plan form of the same settings (`replicas:` in an experiment, VALIDATE_REPLICAS in a plan):
replica_spec() checks and fills it.
"""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass

from gateway import vllm_pd

POLICIES = ("round_robin", "least_loaded", "length_aware", "prefix_hash", "pd")
NEEDS_BODY = {"length_aware", "prefix_hash"}  # the others never parse the request body
DEFAULT_THRESHOLD = 3000
DEFAULT_CHARS_PER_TOKEN = 3.8
REPLICA_KEYS = {"n", "gpus", "policy", "long_threshold_tokens", "long_replicas", "chars_per_token"}
# policy length_aware only (note 16 §9): how a group of >= 2 replicas picks one
REPLICA_KEYS |= {"within_group", "within_group_margin"}
WITHIN_GROUP = ("least_loaded", "prefix_hash")
# policy length_aware only (note 16 §9.2): admission control, a cap on the in-flight requests of each group
REPLICA_KEYS |= {"admit"}
ADMIT_CAPS = ("max_in_flight_long", "max_in_flight_short")
ADMIT_KEYS = {*ADMIT_CAPS, "retry_after_s"}
# plan l40s-box-routing (43b): metrics_every_s = the run samples every replica's GET /metrics this often
# during a level (measure/prom_io.py; the engines need --enable-metrics); router "sglang" = SGLang's own
# router (sglang_router, policy cache_aware) replaces cli.route. Both absent by default
# (older specs stay identical).
REPLICA_KEYS |= {"metrics_every_s", "router"}
ROUTERS = (
    "triton",
    "sglang",
)  # triton = cli.route (this module's policies); sglang = sglang_router cache_aware
DEFAULT_RETRY_AFTER_S = 3  # Retry-After of a rejected request (seconds): the client backs off this long
# policy pd only (note 17): role of each replica, KV transfer backend, first bootstrap port (prefill k gets
# bootstrap_port + k), RDMA device (none on L4 hosts), extra engine flags per role, extra environment of
# every engine process (e.g. MC_TCP_ENABLE_CONNECTION_POOL for mooncake_tcp, note 17)
PD_KEYS = {"roles", "transfer_backend", "bootstrap_port", "ib_device", "role_args", "engine_env"}
# both protocols: sticky prefill choice (a conversation keeps its prefill replica's prefix cache; least loaded
# when that replica has more than prefill_sticky_margin requests in flight above the least loaded prefill)
# and per-role engine flags that override the shared ones (e.g. chunked-prefill-size per role)
PD_KEYS |= {"prefill_sticky", "prefill_sticky_margin", "role_engine_args"}
# SGLang protocol only: no KV moves. SGLang 0.5.20 refuses --disaggregation-transfer-backend fake on a prefill
# (an assert at launch, 16b), but both sides take the FakeKVSender / FakeKVReceiver path for a request whose
# bootstrap_host is FAKE_BOOTSTRAP_HOST (sglang/srt/disaggregation/utils.py) whatever their backend: the
# engines keep transfer_backend and the router sends that host (note 18)
PD_KEYS |= {"fake_transfer"}
FAKE_BOOTSTRAP_HOST = "2.2.2.2"
DEFAULT_STICKY_MARGIN = 4
ROLE_OWNED_FLAGS = {"disaggregation-mode", "disaggregation-transfer-backend", "disaggregation-bootstrap-port",
                    "disaggregation-ib-device"}  # fmt: skip
PD_KEYS |= vllm_pd.KEYS  # pd_protocol vllm (note 19): kv_connector, kv_extra, side_channel_port, …
PD_PROTOCOLS = ("sglang", "vllm")  # whose engines / KV connectors the pd replicas run (note 17 / note 19)
ROLES = ("prefill", "decode")
TRANSFER_BACKENDS = ("mooncake", "nixl", "ascend", "fake", "mori", "mooncake_tcp")  # SGLang 0.5.20 --help
DEFAULT_TRANSFER_BACKEND = "mooncake"  # SGLang's own default (RDMA); the plans set mooncake_tcp
DEFAULT_BOOTSTRAP_PORT = 8998  # SGLang's default --disaggregation-bootstrap-port


@dataclass(frozen=True)
class RequestInfo:
    """What a policy may look at: estimated prompt tokens and a key of the conversation's first message."""

    prompt_tokens: int | None = None
    prefix_key: int | None = None


def _text(content) -> str:
    """Message content as text: a string, or OpenAI content parts [{"type": "text", "text": …}, …]."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def estimate_tokens(messages: list[dict], chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> int:
    """Prompt tokens of a chat request ≈ characters of every message / chars_per_token (whole history)."""
    chars = sum(len(_text(m.get("content"))) for m in messages if isinstance(m, dict))
    return int(chars / chars_per_token)


def prefix_key(messages: list[dict]) -> int | None:
    """crc32 of the first message: equal for every turn of one conversation (the client resends history)."""
    if not messages or not isinstance(messages[0], dict):
        return None
    return zlib.crc32(_text(messages[0].get("content")).encode())


class Router:
    """One policy + the in-flight count of each replica. Not thread-safe: one event loop owns it."""

    def __init__(
        self,
        n: int,
        policy: str = "round_robin",
        long_threshold_tokens: int = DEFAULT_THRESHOLD,
        long_replicas: int = 1,
        chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
        roles: list[str] | None = None,
        prefill_sticky: bool = False,
        prefill_sticky_margin: int = DEFAULT_STICKY_MARGIN,
        within_group: str = "least_loaded",
        within_group_margin: int = DEFAULT_STICKY_MARGIN,
        admit: dict | None = None,
    ):
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy!r} (known: {', '.join(POLICIES)})")
        if n < 1:
            raise ValueError(f"need at least one replica, got n = {n}")
        if policy == "length_aware" and not 1 <= long_replicas < n:
            raise ValueError(f"length_aware needs 1 <= long_replicas < n, got {long_replicas} of {n}")
        if long_threshold_tokens < 1 or chars_per_token <= 0:
            raise ValueError("long_threshold_tokens must be >= 1 and chars_per_token > 0")
        if (policy == "pd") != (roles is not None):
            raise ValueError("roles go with policy pd (and pd needs roles)")
        if roles is not None:
            if len(roles) != n or set(roles) - set(ROLES):
                raise ValueError(f"pd: need {n} roles from {ROLES}, got {roles}")
            if not {"prefill", "decode"} <= set(roles):
                raise ValueError(f"pd: need at least one prefill and one decode replica, got {roles}")
        if within_group not in WITHIN_GROUP:
            raise ValueError(f"within_group must be one of {WITHIN_GROUP}, got {within_group!r}")
        if within_group_margin < 0:
            raise ValueError(f"within_group_margin must be >= 0, got {within_group_margin}")
        if within_group == "prefix_hash" and (policy != "length_aware" or n < 3):
            raise ValueError("within_group prefix_hash goes with policy length_aware and n >= 3")
        self.within_group, self.group_margin = within_group, within_group_margin
        self.group_fallbacks = 0  # within-group sticky picks that went to the least loaded replica instead
        if prefill_sticky and policy != "pd":
            raise ValueError("prefill_sticky goes with policy pd")
        if prefill_sticky_margin < 0:
            raise ValueError(f"prefill_sticky_margin must be >= 0, got {prefill_sticky_margin}")
        self.prefill_sticky, self.sticky_margin = prefill_sticky, prefill_sticky_margin
        self.sticky_fallbacks = 0  # sticky picks that went to the least loaded prefill instead
        self.roles = list(roles) if roles is not None else None
        self.n, self.policy = n, policy
        self.threshold, self.long_replicas, self.chars_per_token = (
            long_threshold_tokens,
            long_replicas,
            chars_per_token,
        )
        if admit is not None and policy != "length_aware":
            raise ValueError("admit (admission control) goes with policy length_aware")
        self.admit_spec = admit_spec(admit) if admit is not None else None
        self.rejected = 0  # requests refused by admission control (503)
        self.in_flight = [0] * n
        self.served = [0] * n  # requests sent to each replica so far
        self.long_sent = 0  # requests length_aware classed as long
        self._next = 0  # round-robin cursor (also breaks least-loaded ties)

    @property
    def needs_body(self) -> bool:
        return self.policy in NEEDS_BODY or (self.policy == "pd" and self.prefill_sticky)

    def info(self, body: dict | None) -> RequestInfo:
        """RequestInfo of a parsed JSON body (chat `messages`, or a completion `prompt`); empty otherwise."""
        if not self.needs_body or not isinstance(body, dict):
            return RequestInfo()
        messages = body.get("messages")
        if not isinstance(messages, list):
            prompt = body.get("prompt") if isinstance(body.get("prompt"), str) else ""
            messages = [{"content": prompt}] if prompt else []
        return RequestInfo(estimate_tokens(messages, self.chars_per_token), prefix_key(messages))

    def is_long(self, info: RequestInfo) -> bool:
        return info.prompt_tokens is not None and info.prompt_tokens >= self.threshold

    def _rotate(self) -> int:
        i = self._next
        self._next = (self._next + 1) % self.n
        return i

    def _least_loaded(self, group: range | list[int]) -> int:
        start = self._rotate()  # ties: the first one at or after the cursor
        order = sorted(group, key=lambda i: (self.in_flight[i], (i - start) % self.n))
        return order[0]

    def _pick_in_group(self, group: range, info: RequestInfo) -> int:
        """least_loaded, or (within_group prefix_hash, group of >= 2, key known) the conversation's replica
        unless it is overloaded by more than the margin."""
        if self.within_group == "prefix_hash" and len(group) > 1 and info.prefix_key is not None:
            members = list(group)
            i = members[info.prefix_key % len(members)]
            if self.in_flight[i] - min(self.in_flight[j] for j in members) <= self.group_margin:
                return i
            self.group_fallbacks += 1
        return self._least_loaded(group)

    def group(self, role: str) -> list[int]:
        """Replica indices of one role (policy pd)."""
        return [i for i, r in enumerate(self.roles or []) if r == role]

    def pick_pd(self, info: RequestInfo | None = None) -> tuple[int, int]:
        """(prefill, decode) replica of one request: the least loaded of each role (ties rotate). With
        prefill_sticky and >= 2 prefill replicas, the prefill is info.prefix_key % (number of prefills),
        unless its in-flight count exceeds the least loaded prefill's by more than the margin."""
        if self.policy != "pd":
            raise ValueError(f"pick_pd needs policy pd, not {self.policy}")
        prefills = self.group("prefill")
        if self.prefill_sticky and len(prefills) > 1 and info is not None and info.prefix_key is not None:
            p = prefills[info.prefix_key % len(prefills)]
            if self.in_flight[p] - min(self.in_flight[i] for i in prefills) <= self.sticky_margin:
                return p, self._least_loaded(self.group("decode"))
            self.sticky_fallbacks += 1
        return self._least_loaded(prefills), self._least_loaded(self.group("decode"))

    def pick(self, info: RequestInfo | None = None) -> int:
        info = info or RequestInfo()
        if self.policy == "pd":  # a request that is not PD-able (no JSON body): a decode replica answers
            return self._least_loaded(self.group("decode"))
        if self.policy == "round_robin":
            return self._rotate()
        if self.policy == "least_loaded":
            return self._least_loaded(range(self.n))
        if self.policy == "length_aware":
            long = self.is_long(info)
            self.long_sent += long
            group = range(self.long_replicas) if long else range(self.long_replicas, self.n)
            return self._pick_in_group(group, info)
        # prefix_hash: no key (not a chat request) → round robin
        return self._rotate() if info.prefix_key is None else info.prefix_key % self.n

    @property
    def retry_after_s(self) -> int:
        return (self.admit_spec or {}).get("retry_after_s", DEFAULT_RETRY_AFTER_S)

    def group_of(self, i: int) -> str:
        """The length_aware group replica i belongs to: long (0 .. long_replicas-1) or short (the others)."""
        return "long" if i < self.long_replicas else "short"

    def admit(self, i: int, info: RequestInfo | None = None) -> bool:
        """May the request picked for replica i go on? False (and counted in `rejected`) when admission
        control is on and i's group already has its cap of requests in flight. Always True when it is off."""
        if self.admit_spec is None:
            return True
        group = self.group_of(i)
        cap = self.admit_spec.get(f"max_in_flight_{group}")
        members = range(self.long_replicas) if group == "long" else range(self.long_replicas, self.n)
        if cap is not None and sum(self.in_flight[j] for j in members) >= cap:
            self.rejected += 1
            return False
        return True

    def started(self, i: int) -> None:
        self.in_flight[i] += 1
        self.served[i] += 1

    def finished(self, i: int) -> None:
        if self.in_flight[i] <= 0:
            raise RuntimeError(f"replica {i}: finished() without started()")
        self.in_flight[i] -= 1

    def stats(self) -> dict:
        return {
            "policy": self.policy,
            "in_flight": list(self.in_flight),
            "served": list(self.served),
            "long_sent": self.long_sent,
            **({"roles": list(self.roles)} if self.roles else {}),
            **({"sticky_fallbacks": self.sticky_fallbacks} if self.prefill_sticky else {}),
            **({"group_fallbacks": self.group_fallbacks} if self.within_group == "prefix_hash" else {}),
            **({"admit": dict(self.admit_spec), "rejected": self.rejected} if self.admit_spec else {}),
        }


def admit_spec(admit) -> dict:
    """`admit` of a replica spec, checked: {"max_in_flight_long": N, "max_in_flight_short": M,
    "retry_after_s": S}; at least one cap (a missing cap = that group is not capped), caps >= 1,
    retry_after_s >= 0 (default DEFAULT_RETRY_AFTER_S)."""
    if not isinstance(admit, dict):
        raise ValueError(f"admit must be a mapping, got {admit!r}")
    bad = set(admit) - ADMIT_KEYS
    if bad:
        raise ValueError(f"admit: unknown keys {sorted(bad)} (allowed: {sorted(ADMIT_KEYS)})")
    if not set(admit) & set(ADMIT_CAPS):
        raise ValueError(f"admit: needs at least one of {list(ADMIT_CAPS)}")
    out = {}
    for k in ADMIT_CAPS:
        if k in admit:
            v = admit[k]
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"admit: {k} must be an integer >= 1, got {v!r}")
            out[k] = v
    retry = admit.get("retry_after_s", DEFAULT_RETRY_AFTER_S)
    if isinstance(retry, bool) or not isinstance(retry, int) or retry < 0:
        raise ValueError(f"admit: retry_after_s must be an integer >= 0, got {retry!r}")
    return out | {"retry_after_s": retry}


class StreamWatch:
    """Reads a chat answer's bytes as the router forwards them and says whether it really succeeded. PURE.

    An HTTP 200 is not enough (note 18): SGLang reports a failed KV transfer INSIDE the stream, as an `error`
    object or a finish_reason abort, and a stream can also end with no content at all. feed() every chunk,
    then result() is None for a good answer, else a short reason; `tokens` counts content chunks.
    Handles SSE (`data: {...}` lines) and a plain JSON body (stream false)."""

    MAX_RAW = 1 << 20  # a non-stream body is parsed whole, up to this size

    def __init__(self):
        self.tokens, self.done, self._err = 0, False, None
        self._buf, self._raw, self._sse = b"", b"", False

    def feed(self, data: bytes) -> None:
        if len(self._raw) < self.MAX_RAW:
            self._raw += data
        self._buf += data
        *lines, self._buf = self._buf.split(b"\n")
        for line in lines:
            self._line(line.decode(errors="replace").strip())

    def _line(self, line: str) -> None:
        if not line.startswith("data:"):
            return
        self._sse = True
        text = line[5:].strip()
        if text == "[DONE]":
            self.done = True
            return
        try:
            self._chunk(json.loads(text))
        except json.JSONDecodeError:
            self._err = self._err or f"bad chunk: {text[:100]}"

    def _chunk(self, chunk) -> None:
        if not isinstance(chunk, dict):
            return
        if "error" in chunk:
            err = chunk["error"]
            msg = err.get("message") if isinstance(err, dict) else err
            self._err = self._err or f"error: {msg}"[:300]
        for c in chunk.get("choices") or []:
            fin = c.get("finish_reason")
            if (isinstance(fin, dict) and fin.get("type") == "abort") or fin == "abort":
                msg = fin.get("message", "") if isinstance(fin, dict) else ""
                self._err = self._err or f"abort: {msg}"[:300]
            part = c.get("delta") or c.get("message") or {}
            if part.get("content") or c.get("text"):  # chat delta / message, or /v1/completions text
                self.tokens += 1

    def result(self) -> str | None:
        """None = a good answer, else why not. Call once, after the last feed()."""
        if self._buf.strip():
            self._line(self._buf.decode(errors="replace").strip())
        if not self._sse:  # a plain JSON body
            try:
                self._chunk(json.loads(self._raw.decode(errors="replace")))
            except json.JSONDecodeError:
                self._err = self._err or "response is neither JSON nor SSE"
        if self._err:
            return self._err
        if self.tokens == 0:
            return "empty answer"
        if self._sse and not self.done:
            return "stream ended without [DONE]"
        return None


def with_bootstrap(body: dict, host: str, port: int, room: int) -> dict:
    """The request as SGLang's PD router sends it to BOTH sides: the same JSON plus bootstrap_host / _port
    (the prefill replica's bootstrap server) and bootstrap_room (one random id per request, < 2**63)."""
    if not 0 <= room < 2**63:
        raise ValueError(f"bootstrap_room must be in [0, 2**63), got {room}")
    return {**body, "bootstrap_host": host, "bootstrap_port": int(port), "bootstrap_room": int(room)}


def replica_spec(spec: dict) -> dict:
    """VALIDATE_REPLICAS / experiment `replicas:` → checked and filled:
    {"n": 2, "gpus": [0, 1], "policy": "round_robin", "long_threshold_tokens": 3000, "long_replicas": 1,
     "chars_per_token": 3.8}. gpus default 0 .. n-1 (one replica per GPU, CUDA_VISIBLE_DEVICES).
    `admit` (length_aware, optional): admission control caps, checked by admit_spec (absent = off)."""
    bad = set(spec) - REPLICA_KEYS - PD_KEYS
    if bad:
        raise ValueError(f"replicas: unknown keys {sorted(bad)} (allowed: {sorted(REPLICA_KEYS | PD_KEYS)})")
    n = int(spec.get("n", 2))
    gpus = [int(g) for g in spec.get("gpus", range(n))]
    if n < 2:
        raise ValueError(f"replicas: n must be >= 2 (one engine is the plain path), got {n}")
    if len(gpus) != n or len(set(gpus)) != n or min(gpus) < 0:
        raise ValueError(f"replicas: need {n} distinct GPU ids >= 0, got {gpus}")
    out = {
        "n": n,
        "gpus": gpus,
        "policy": spec.get("policy", "round_robin"),
        "long_threshold_tokens": int(spec.get("long_threshold_tokens", DEFAULT_THRESHOLD)),
        "long_replicas": int(spec.get("long_replicas", 1)),
        "chars_per_token": float(spec.get("chars_per_token", DEFAULT_CHARS_PER_TOKEN)),
    }
    margin = spec.get("within_group_margin", DEFAULT_STICKY_MARGIN)
    if not isinstance(margin, int) or isinstance(margin, bool):
        raise ValueError(f"replicas: within_group_margin must be an integer, got {margin!r}")
    if spec.get("within_group", "least_loaded") != "least_loaded" or "within_group_margin" in spec:
        out |= {
            "within_group": spec.get("within_group", "least_loaded"),
            "within_group_margin": margin,
        }  # only when set
    if "admit" in spec:  # only when set: specs without it stay byte-identical
        out["admit"] = admit_spec(spec["admit"])
    if "metrics_every_s" in spec:
        every = spec["metrics_every_s"]
        if isinstance(every, bool) or not isinstance(every, int | float) or every <= 0:
            raise ValueError(f"replicas: metrics_every_s must be a number > 0, got {every!r}")
        out["metrics_every_s"] = float(every)
    router = spec.get("router", "triton")
    if router not in ROUTERS:
        raise ValueError(f"replicas: router must be one of {ROUTERS}, got {router!r}")
    if router == "sglang":  # SGLang's router does its own (cache-aware) routing: none of cli.route's settings
        if out["policy"] != "round_robin" or "admit" in out or "within_group" in out:
            raise ValueError(
                "replicas: router sglang takes no policy / admit / within_group (cli.route only)"
            )
        out["router"] = router
    pd = out["policy"] == "pd"
    if not pd and set(spec) & PD_KEYS:
        raise ValueError(f"replicas: {sorted(set(spec) & PD_KEYS)} only go with policy pd")
    if pd:
        out |= _pd_spec(spec, n)
        out |= _pd_common(spec)
    Router(  # same checks as the running router: a bad plan fails on the laptop, not on the GPU
        n,
        out["policy"],
        out["long_threshold_tokens"],
        out["long_replicas"],
        out["chars_per_token"],
        out.get("roles"),
        out.get("prefill_sticky", False),
        out.get("prefill_sticky_margin", DEFAULT_STICKY_MARGIN),
        out.get("within_group", "least_loaded"),
        out.get("within_group_margin", DEFAULT_STICKY_MARGIN),
        out.get("admit"),
    )
    return out


def _pd_spec(spec: dict, n: int) -> dict:
    """The pd keys of a replica spec, checked and filled (default roles: replica 0 prefill, others decode)."""
    protocol = spec.get("pd_protocol", "sglang")
    if protocol not in PD_PROTOCOLS:
        raise ValueError(f"replicas: pd_protocol {protocol!r} not in {PD_PROTOCOLS}")
    if protocol == "vllm":
        return vllm_pd.pd_spec(spec, n)
    if set(spec) & vllm_pd.ONLY_VLLM:
        raise ValueError(f"replicas: {sorted(set(spec) & vllm_pd.ONLY_VLLM)} need pd_protocol vllm")
    roles = list(spec.get("roles", ["prefill"] + ["decode"] * (n - 1)))
    backend = spec.get("transfer_backend", DEFAULT_TRANSFER_BACKEND)
    if backend not in TRANSFER_BACKENDS:
        raise ValueError(f"replicas: transfer_backend {backend!r} not in {TRANSFER_BACKENDS}")
    if backend == "fake" and "prefill" in roles:
        raise ValueError(
            "replicas: SGLang 0.5.20 refuses transfer_backend 'fake' on a prefill server; keep a real "
            "backend and set fake_transfer: true (the router sends the fake bootstrap host, no KV moves)"
        )
    fake = spec.get("fake_transfer", False)
    if not isinstance(fake, bool):
        raise ValueError(f"replicas: fake_transfer must be true or false, got {fake!r}")
    port = int(spec.get("bootstrap_port", DEFAULT_BOOTSTRAP_PORT))
    if not 1024 <= port <= 65535 - n:
        raise ValueError(f"replicas: bootstrap_port {port} out of range")
    role_args = spec.get("role_args") or {}
    if not isinstance(role_args, dict) or set(role_args) - set(ROLES):
        raise ValueError(f"replicas: role_args must map {ROLES} to engine flags, got {role_args!r}")
    owned = ROLE_OWNED_FLAGS
    for role, args in role_args.items():
        if not isinstance(args, dict) or set(args) & owned:
            raise ValueError(f"replicas: role_args[{role}] must be a dict of flags without {sorted(owned)}")
    return {
        "roles": roles,
        "transfer_backend": backend,
        "fake_transfer": fake,
        "bootstrap_port": port,
        "ib_device": spec.get("ib_device"),
        "role_args": {r: dict(role_args.get(r) or {}) for r in ROLES},
        "engine_env": _engine_env(spec.get("engine_env")),
    }


def _pd_common(spec: dict) -> dict:
    """pd keys of both protocols: prefill_sticky, prefill_sticky_margin, role_engine_args (per-role flags)."""
    sticky = spec.get("prefill_sticky", False)
    if not isinstance(sticky, bool):
        raise ValueError(f"replicas: prefill_sticky must be true or false, got {sticky!r}")
    margin = spec.get("prefill_sticky_margin", DEFAULT_STICKY_MARGIN)
    if isinstance(margin, bool) or not isinstance(margin, int) or margin < 0:
        raise ValueError(f"replicas: prefill_sticky_margin must be an integer >= 0, got {margin!r}")
    rea = spec.get("role_engine_args") or {}
    if not isinstance(rea, dict) or set(rea) - set(ROLES):
        raise ValueError(f"replicas: role_engine_args must map {ROLES} to engine flags, got {rea!r}")
    owned = ROLE_OWNED_FLAGS | vllm_pd.OWNED_FLAGS
    for role, args in rea.items():
        if not isinstance(args, dict) or set(args) & owned:
            raise ValueError(
                f"replicas: role_engine_args[{role}] must be a dict of flags without {sorted(owned)}"
            )
    return {
        "prefill_sticky": sticky,
        "prefill_sticky_margin": margin,
        "role_engine_args": {r: dict(rea.get(r) or {}) for r in ROLES},
    }


def _engine_env(env) -> dict[str, str]:
    env = env or {}
    if not isinstance(env, dict) or not all(isinstance(k, str) and k.isidentifier() for k in env):
        raise ValueError(f"replicas: engine_env must map variable names to values, got {env!r}")
    if "CUDA_VISIBLE_DEVICES" in env:
        raise ValueError("replicas: CUDA_VISIBLE_DEVICES is set per replica from gpus, not engine_env")
    return {k: str(v) for k, v in env.items()}


def bootstrap_ports(spec: dict) -> list[int | None]:
    """Bootstrap port of every replica of a pd spec: prefill k → bootstrap_port + k, decode → None."""
    out: list[int | None] = []
    k = 0
    for role in spec["roles"]:
        out.append(spec["bootstrap_port"] + k if role == "prefill" else None)
        k += role == "prefill"
    return out


def role_engine_args(spec: dict, i: int) -> dict:
    """SGLang flags replica i adds to the shared engine flags (policy pd; {} otherwise): its role, the
    transfer backend, the bootstrap port (prefill), the RDMA device when given, then role_args[role]."""
    if spec.get("policy") != "pd":
        return {}
    role = spec["roles"][i]
    extra = (spec.get("role_engine_args") or {}).get(role) or {}  # last: overrides the shared flags
    if spec.get("pd_protocol") == "vllm":
        return {**vllm_pd.role_engine_args(spec, i), **extra}
    args: dict = {"disaggregation-mode": role, "disaggregation-transfer-backend": spec["transfer_backend"]}
    if role == "prefill":
        args["disaggregation-bootstrap-port"] = bootstrap_ports(spec)[i]
    if spec.get("ib_device"):
        args["disaggregation-ib-device"] = spec["ib_device"]
    return {**args, **spec["role_args"][role], **extra}


def role_engine_env(spec: dict, i: int) -> dict[str, str]:
    """Environment replica i adds to engine_env: per-role / per-replica ports of policy pd with pd_protocol
    vllm (vllm_pd.role_env); {} otherwise."""
    if spec.get("policy") != "pd" or spec.get("pd_protocol") != "vllm":
        return {}
    return vllm_pd.role_env(spec, i)


def router_args(spec: dict) -> list[str]:
    """cli.route flags of a replica_spec (the upstream URLs and the port are added by the launcher)."""
    pd = []
    if spec["policy"] == "pd":
        ports = [str(p) for p in bootstrap_ports(spec) if p is not None]
        pd = ["--roles", ",".join(spec["roles"]), "--bootstrap-ports", ",".join(ports)]
        if spec.get("pd_protocol") == "vllm":
            pd += ["--pd-protocol", vllm_pd.router_protocol(spec)]
        if spec.get("fake_transfer"):
            pd += ["--fake-transfer"]
        if spec.get("prefill_sticky"):
            pd += ["--prefill-sticky", "--prefill-sticky-margin", str(spec["prefill_sticky_margin"])]
    if spec.get("within_group", "least_loaded") != "least_loaded":
        pd += [
            "--within-group",
            spec["within_group"],
            "--within-group-margin",
            str(spec["within_group_margin"]),
        ]
    admit = spec.get("admit")
    if admit:
        for k in ADMIT_CAPS:
            if k in admit:
                pd += ["--" + k.replace("_", "-"), str(admit[k])]
        pd += ["--retry-after-s", str(admit["retry_after_s"])]
    return [
        "--policy",
        spec["policy"],
        "--long-threshold-tokens",
        str(spec["long_threshold_tokens"]),
        "--long-replicas",
        str(spec["long_replicas"]),
        "--chars-per-token",
        str(spec["chars_per_token"]),
        *pd,
    ]
