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
  prefix_hash   the same first message → the same replica (a conversation keeps its prefix cache)
  pd            prefill / decode disaggregation (note 17): every replica has a role; a request goes to one
                prefill AND one decode replica (least loaded inside each role) with the same bootstrap fields
                (with_bootstrap), SGLang's PD protocol; the decode replica's stream is the answer.
                `"pd_protocol": "vllm"` in the spec: vLLM's connectors and protocol instead
                (gateway/vllm_pd.py, note 19); the routing rule is the same
Prompt tokens are estimated as characters / chars_per_token (measured 3.65-4.2 on the corpus with the Qwen3
tokenizer: rag 3.65, chat 3.85, code 4.2; note 16) — cheap, no tokenizer in the request path.

The experiment / plan form of the same settings (`replicas:` in an experiment, VALIDATE_REPLICAS in a plan):
replica_spec() checks and fills it.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

from gateway import vllm_pd

POLICIES = ("round_robin", "least_loaded", "length_aware", "prefix_hash", "pd")
NEEDS_BODY = {"length_aware", "prefix_hash"}  # the others never parse the request body
DEFAULT_THRESHOLD = 3000
DEFAULT_CHARS_PER_TOKEN = 3.8
REPLICA_KEYS = {"n", "gpus", "policy", "long_threshold_tokens", "long_replicas", "chars_per_token"}
# policy pd only (note 17): role of each replica, KV transfer backend, first bootstrap port (prefill k gets
# bootstrap_port + k), RDMA device (none on L4 hosts), extra engine flags per role, extra environment of
# every engine process (e.g. MC_TCP_ENABLE_CONNECTION_POOL for mooncake_tcp, note 17)
PD_KEYS = {"roles", "transfer_backend", "bootstrap_port", "ib_device", "role_args", "engine_env"}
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
        self.roles = list(roles) if roles is not None else None
        self.n, self.policy = n, policy
        self.threshold, self.long_replicas, self.chars_per_token = (
            long_threshold_tokens,
            long_replicas,
            chars_per_token,
        )
        self.in_flight = [0] * n
        self.served = [0] * n  # requests sent to each replica so far
        self.long_sent = 0  # requests length_aware classed as long
        self._next = 0  # round-robin cursor (also breaks least-loaded ties)

    @property
    def needs_body(self) -> bool:
        return self.policy in NEEDS_BODY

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

    def group(self, role: str) -> list[int]:
        """Replica indices of one role (policy pd)."""
        return [i for i, r in enumerate(self.roles or []) if r == role]

    def pick_pd(self) -> tuple[int, int]:
        """(prefill, decode) replica of one request: the least loaded of each role (ties rotate)."""
        if self.policy != "pd":
            raise ValueError(f"pick_pd needs policy pd, not {self.policy}")
        return self._least_loaded(self.group("prefill")), self._least_loaded(self.group("decode"))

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
            return self._least_loaded(group)
        # prefix_hash: no key (not a chat request) → round robin
        return self._rotate() if info.prefix_key is None else info.prefix_key % self.n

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
        }


def with_bootstrap(body: dict, host: str, port: int, room: int) -> dict:
    """The request as SGLang's PD router sends it to BOTH sides: the same JSON plus bootstrap_host / _port
    (the prefill replica's bootstrap server) and bootstrap_room (one random id per request, < 2**63)."""
    if not 0 <= room < 2**63:
        raise ValueError(f"bootstrap_room must be in [0, 2**63), got {room}")
    return {**body, "bootstrap_host": host, "bootstrap_port": int(port), "bootstrap_room": int(room)}


def replica_spec(spec: dict) -> dict:
    """VALIDATE_REPLICAS / experiment `replicas:` → checked and filled:
    {"n": 2, "gpus": [0, 1], "policy": "round_robin", "long_threshold_tokens": 3000, "long_replicas": 1,
     "chars_per_token": 3.8}. gpus default 0 .. n-1 (one replica per GPU, CUDA_VISIBLE_DEVICES)."""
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
    pd = out["policy"] == "pd"
    if not pd and set(spec) & PD_KEYS:
        raise ValueError(f"replicas: {sorted(set(spec) & PD_KEYS)} only go with policy pd")
    if pd:
        out |= _pd_spec(spec, n)
    Router(  # same checks as the running router: a bad plan fails on the laptop, not on the GPU
        n,
        out["policy"],
        out["long_threshold_tokens"],
        out["long_replicas"],
        out["chars_per_token"],
        out.get("roles"),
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
    port = int(spec.get("bootstrap_port", DEFAULT_BOOTSTRAP_PORT))
    if not 1024 <= port <= 65535 - n:
        raise ValueError(f"replicas: bootstrap_port {port} out of range")
    role_args = spec.get("role_args") or {}
    if not isinstance(role_args, dict) or set(role_args) - set(ROLES):
        raise ValueError(f"replicas: role_args must map {ROLES} to engine flags, got {role_args!r}")
    owned = {"disaggregation-mode", "disaggregation-transfer-backend", "disaggregation-bootstrap-port",
             "disaggregation-ib-device"}  # fmt: skip
    for role, args in role_args.items():
        if not isinstance(args, dict) or set(args) & owned:
            raise ValueError(f"replicas: role_args[{role}] must be a dict of flags without {sorted(owned)}")
    return {
        "roles": roles,
        "transfer_backend": backend,
        "bootstrap_port": port,
        "ib_device": spec.get("ib_device"),
        "role_args": {r: dict(role_args.get(r) or {}) for r in ROLES},
        "engine_env": _engine_env(spec.get("engine_env")),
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
    if spec.get("pd_protocol") == "vllm":
        return vllm_pd.role_engine_args(spec, i)
    role = spec["roles"][i]
    args: dict = {"disaggregation-mode": role, "disaggregation-transfer-backend": spec["transfer_backend"]}
    if role == "prefill":
        args["disaggregation-bootstrap-port"] = bootstrap_ports(spec)[i]
    if spec.get("ib_device"):
        args["disaggregation-ib-device"] = spec["ib_device"]
    return {**args, **spec["role_args"][role]}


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
