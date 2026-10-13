"""KV prefix reuse across GPU and host pools, for N GPUs, routing policies and PD (note 20). PURE.

    stream = request_stream(spec, n_users, seed, end_s, params)            # predict.domain.kv_stream
    res = simulate(stream, Topology(n_gpu=2, route="prefix_hash", host_tok=466_000, host_shared=True),
                   gpu_tok=199_770, page=16, window=(3600, 7200))
    res.hit_share, res.busy(cost)                                          # token-weighted hits, prefill busy

Cache model (simplified on purpose, see note 20 §limits):
- A pool (PrefixStore) holds whole prompt segments (kv_stream.Segment) with a cached length each, LRU by last
  use, deeper segments first on a tie: a session's newest tokens go first, the shared template head last
  (SGLang's radix tree evicts leaves by LRU the same way). Capacity in tokens.
- A request looks up its segments in order; a segment counts while the GPU pool or the host pool holds it;
  the first segment held by neither (or only partly) ends the match; the hit is rounded down to the page size.
  After the request its whole prompt + answer is inserted in its GPU's pool (host hits are loaded back).
- Host pool: "write_through" (every insert is copied to host: HiCache's default, LMCache, Mooncake store) or
  "write_back" (only what the GPU evicts goes to host). One per GPU (capacity split evenly) or one shared.
- PD: only the prefill GPUs hold a cache (decode GPUs get the full KV by transfer and keep nothing); the
  route policy picks among the prefill GPUs.
- Routing: round_robin / prefix_hash as in gateway.domain.Router; least_loaded is NOT modelled (no load):
  "random" stands in for it (it ignores the session like least_loaded does); length_aware = long prompts
  (>= threshold) to the first long_gpus, short ones to the rest, random inside a group.
- No queueing feedback: hits do not change when requests arrive (the stream is fixed, paired across configs).
"""

from __future__ import annotations

import heapq
import random
import zlib
from dataclasses import dataclass, field

from gateway.domain import RequestInfo, Router
from predict.domain.kv_stream import KvRequest, Segment

ROUTES = ("round_robin", "prefix_hash", "random", "length_aware")
WRITE_MODES = ("write_through", "write_back")


@dataclass
class _Entry:
    cached: int
    last: float
    depth: int
    version: int


class PrefixStore:
    """One KV pool: segment key -> cached tokens, LRU eviction (oldest first, deeper first on a tie)."""

    def __init__(self, capacity_tok: int):
        if capacity_tok < 0:
            raise ValueError("capacity must be >= 0")
        self.capacity = capacity_tok
        self.used = 0
        self._e: dict[tuple, _Entry] = {}
        self._heap: list[tuple[float, int, int, tuple]] = []
        self._ver = 0

    def cached(self, key: tuple) -> int:
        e = self._e.get(key)
        return e.cached if e else 0

    def __len__(self) -> int:
        return len(self._e)

    def _push(self, key: tuple, e: _Entry) -> None:
        self._ver += 1
        e.version = self._ver
        heapq.heappush(self._heap, (e.last, -e.depth, self._ver, key))

    def touch(self, key: tuple, now: float) -> None:
        e = self._e.get(key)
        if e is not None and e.last != now:
            e.last = now
            self._push(key, e)

    def evict_one(self) -> tuple[tuple, int] | None:
        """Drop the least recently used segment; returns (key, cached tokens) or None when empty."""
        while self._heap:
            last, _, ver, key = heapq.heappop(self._heap)
            e = self._e.get(key)
            if e is not None and e.version == ver:
                del self._e[key]
                self.used -= e.cached
                return key, e.cached
        return None

    def put(self, key: tuple, tokens: int, depth: int, now: float, evicted: list | None = None) -> int:
        """Hold `tokens` of the segment (keeps a longer copy); evicts LRU segments to make room.

        Returns the tokens actually held (less when the pool is too small). Evicted (key, tokens) are appended
        to `evicted` (write_back host)."""
        e = self._e.get(key)
        have = e.cached if e else 0
        if e is not None:
            e.last, e.depth = now, depth
            self._push(key, e)  # newest: never evicted below to make room for itself
        need = tokens - have
        if need <= 0:
            return have
        while self.used + need > self.capacity:
            victim = self._peek_victim()
            if victim is None or victim[1] >= now:  # never evict the request being inserted
                break
            k, n = self.evict_one()  # type: ignore[misc]
            if evicted is not None:
                evicted.append((k, n))
        grow = min(need, self.capacity - self.used)
        if grow <= 0:
            return have
        if e is None:
            e = _Entry(0, now, depth, 0)
            self._e[key] = e
            self._push(key, e)
        e.cached += grow
        self.used += grow
        return e.cached

    def _peek_victim(self) -> tuple[tuple, float] | None:
        while self._heap:
            last, _, ver, key = self._heap[0]
            e = self._e.get(key)
            if e is not None and e.version == ver:
                return key, last
            heapq.heappop(self._heap)
        return None


@dataclass(frozen=True)
class Topology:
    n_gpu: int = 1  # GPUs that hold a prefix cache (PD: the prefill GPUs)
    route: str = "round_robin"
    host_tok: int = 0  # total host pool, tokens (0 = no offload)
    host_shared: bool = True  # one host pool for all GPUs, else n_gpu private ones (host_tok split evenly)
    write: str = "write_through"
    pd_decode: int = 0  # decode GPUs (PD); 0 = colocated
    long_threshold: int = 3000  # length_aware
    long_gpus: int = 1  # length_aware: GPUs 0 .. long_gpus-1 serve the long prompts

    def __post_init__(self) -> None:
        if self.route not in ROUTES:
            raise ValueError(f"route must be one of {ROUTES}")
        if self.write not in WRITE_MODES:
            raise ValueError(f"write must be one of {WRITE_MODES}")
        if self.route == "length_aware" and not 1 <= self.long_gpus < self.n_gpu:
            raise ValueError("length_aware needs 1 <= long_gpus < n_gpu")

    @property
    def name(self) -> str:
        layout = f"{self.n_gpu}P+{self.pd_decode}D" if self.pd_decode else f"{self.n_gpu}xGPU"
        if not self.host_tok:
            host = "no host"
        else:
            host = f"host {'shared' if self.host_shared or self.n_gpu == 1 else 'private'} {self.write}"
        return f"{layout} {self.route} {host}"


@dataclass
class Result:
    requests: int = 0
    prompt_tok: int = 0
    gpu_hit_tok: int = 0
    host_hit_tok: int = 0
    window_s: float = 0.0
    computed_per_gpu: list[int] = field(default_factory=list)  # prefill tokens computed, per cache GPU
    reload_per_gpu: list[int] = field(default_factory=list)  # host-hit tokens loaded, per cache GPU

    @property
    def computed_tok(self) -> int:
        return self.prompt_tok - self.gpu_hit_tok - self.host_hit_tok

    @property
    def hit_share(self) -> float:
        return (self.gpu_hit_tok + self.host_hit_tok) / self.prompt_tok if self.prompt_tok else 0.0

    def busy(self, prefill_s_per_tok: float, reload_s_per_tok: float) -> tuple[float, float]:
        """(mean, max) over the cache GPUs of the prefill busy fraction: (compute + host reload) / window."""
        per = [
            (c * prefill_s_per_tok + r * reload_s_per_tok) / self.window_s
            for c, r in zip(self.computed_per_gpu, self.reload_per_gpu, strict=True)
        ]
        return sum(per) / len(per), max(per)

    def busy_no_cache(self, prefill_s_per_tok: float) -> float:
        """Mean prefill busy fraction per cache GPU if every prompt token were computed."""
        return self.prompt_tok * prefill_s_per_tok / self.window_s / len(self.computed_per_gpu)


class _Routing:
    def __init__(self, topo: Topology, seed: int):
        self.t = topo
        self.rng = random.Random(seed)
        self.router = Router(topo.n_gpu, "prefix_hash" if topo.route == "prefix_hash" else "round_robin")

    def pick(self, r: KvRequest) -> int:
        t = self.t
        if t.route == "round_robin":
            return self.router.pick()
        if t.route == "prefix_hash":  # gateway: crc32 of the first message, the same for every turn
            return self.router.pick(RequestInfo(prefix_key=zlib.crc32(str(r.session).encode())))
        if t.route == "random":
            return self.rng.randrange(t.n_gpu)
        long = r.prompt_tok >= t.long_threshold
        lo, hi = (0, t.long_gpus) if long else (t.long_gpus, t.n_gpu)
        return self.rng.randrange(lo, hi)


def _aligned(segs: tuple[Segment, ...] | list[Segment], page: int) -> list[tuple[Segment, int, int]]:
    """(segment, depth, tokens to cache): the whole sequence rounded down to full pages."""
    total = sum(s.tokens for s in segs)
    limit = total - total % page
    out, pos = [], 0
    for d, s in enumerate(segs):
        keep = min(s.tokens, max(0, limit - pos))
        if keep <= 0:
            break
        out.append((s, d, keep))
        pos += s.tokens
    return out


def lookup(
    segs: tuple[Segment, ...], gpu: PrefixStore, host: PrefixStore | None, page: int
) -> tuple[int, int]:
    """(GPU-hit, host-hit) tokens of a prompt: contiguous from the start, rounded down to the page size."""
    g = h = 0
    for s in segs:
        cg = min(gpu.cached(s.key), s.tokens)
        ch = min(host.cached(s.key), s.tokens) if host is not None else 0
        g += cg
        h += max(0, ch - cg)  # the part only the host holds is loaded back
        if max(cg, ch) < s.tokens:
            break
    drop = (g + h) % page
    from_host = min(drop, h)
    return g - (drop - from_host), h - from_host


def simulate(
    stream: list[KvRequest],
    topo: Topology,
    gpu_tok: int,
    page: int,
    window: tuple[float, float],
    seed: int = 0,
) -> Result:
    """Replay the stream through the topology; count requests sent inside `window` (warm from t = 0)."""
    n = topo.n_gpu
    gpus = [PrefixStore(gpu_tok) for _ in range(n)]
    if not topo.host_tok:
        hosts: list[PrefixStore | None] = [None] * n
    elif topo.host_shared or n == 1:
        shared = PrefixStore(topo.host_tok)
        hosts = [shared] * n
    else:
        hosts = [PrefixStore(topo.host_tok // n) for _ in range(n)]
    routing = _Routing(topo, seed)
    res = Result(window_s=window[1] - window[0], computed_per_gpu=[0] * n, reload_per_gpu=[0] * n)
    for r in stream:
        i = routing.pick(r)
        gpu, host = gpus[i], hosts[i]
        g, h = lookup(r.prompt, gpu, host, page)
        if window[0] <= r.t < window[1]:
            res.requests += 1
            res.prompt_tok += r.prompt_tok
            res.gpu_hit_tok += g
            res.host_hit_tok += h
            res.computed_per_gpu[i] += r.prompt_tok - g - h
            res.reload_per_gpu[i] += h
        evicted: list[tuple[tuple, int]] | None = (
            [] if host is not None and topo.write == "write_back" else None
        )
        segs = _aligned((*r.prompt, r.answer), page)
        for s, d, keep in segs:
            gpu.put(s.key, keep, d, r.t, evicted)
            if host is not None and topo.write == "write_through":
                host.put(s.key, keep, d, r.t)
        if evicted and host is not None:
            for k, tok in evicted:
                host.put(k, tok, 0, r.t)
    return res
