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
Prompt tokens are estimated as characters / chars_per_token (measured 3.65-4.2 on the corpus with the Qwen3
tokenizer: rag 3.65, chat 3.85, code 4.2; note 16) — cheap, no tokenizer in the request path.

The experiment / plan form of the same settings (`replicas:` in an experiment, VALIDATE_REPLICAS in a plan):
replica_spec() checks and fills it.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

POLICIES = ("round_robin", "least_loaded", "length_aware", "prefix_hash")
NEEDS_BODY = {"length_aware", "prefix_hash"}  # the others never parse the request body
DEFAULT_THRESHOLD = 3000
DEFAULT_CHARS_PER_TOKEN = 3.8
REPLICA_KEYS = {"n", "gpus", "policy", "long_threshold_tokens", "long_replicas", "chars_per_token"}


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
    ):
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy!r} (known: {', '.join(POLICIES)})")
        if n < 1:
            raise ValueError(f"need at least one replica, got n = {n}")
        if policy == "length_aware" and not 1 <= long_replicas < n:
            raise ValueError(f"length_aware needs 1 <= long_replicas < n, got {long_replicas} of {n}")
        if long_threshold_tokens < 1 or chars_per_token <= 0:
            raise ValueError("long_threshold_tokens must be >= 1 and chars_per_token > 0")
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

    def _least_loaded(self, group: range) -> int:
        start = self._rotate()  # ties: the first one at or after the cursor
        order = sorted(group, key=lambda i: (self.in_flight[i], (i - start) % self.n))
        return order[0]

    def pick(self, info: RequestInfo | None = None) -> int:
        info = info or RequestInfo()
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
        }


def replica_spec(spec: dict) -> dict:
    """VALIDATE_REPLICAS / experiment `replicas:` → checked and filled:
    {"n": 2, "gpus": [0, 1], "policy": "round_robin", "long_threshold_tokens": 3000, "long_replicas": 1,
     "chars_per_token": 3.8}. gpus default 0 .. n-1 (one replica per GPU, CUDA_VISIBLE_DEVICES)."""
    bad = set(spec) - REPLICA_KEYS
    if bad:
        raise ValueError(f"replicas: unknown keys {sorted(bad)} (allowed: {sorted(REPLICA_KEYS)})")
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
    Router(  # same checks as the running router: a bad plan fails on the laptop, not on the GPU
        n,
        out["policy"],
        out["long_threshold_tokens"],
        out["long_replicas"],
        out["chars_per_token"],
    )
    return out


def router_args(spec: dict) -> list[str]:
    """cli.route flags of a replica_spec (the upstream URLs and the port are added by the launcher)."""
    return [
        "--policy",
        spec["policy"],
        "--long-threshold-tokens",
        str(spec["long_threshold_tokens"]),
        "--long-replicas",
        str(spec["long_replicas"]),
        "--chars-per-token",
        str(spec["chars_per_token"]),
    ]
