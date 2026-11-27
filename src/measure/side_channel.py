"""Prefix-cache timing side channel (plan l40s-box-side-channel, 43a): does a prefix-cache hit leak through
the time to first token, and does a per-user cache salt close it? PURE.

Seminar claim (docs/slides/seminar.md, "Prefix-cache side channels"): a cache hit returns the first token
sooner, so TTFT leaks what someone else asked. Method, per trial:
  1. the victim sends a fresh secret: `secret_tokens` random token ids, max_tokens 1;
  2. the attacker sends ONE probe of L + `suffix_tokens` tokens: hit = the secret's first L tokens + new
     ones, miss = all new tokens (same length). TTFT = the response time at max_tokens 1.
Hits and misses are balanced and shuffled; every trial has its own secret (no trial can hit an earlier one).
Defence `cache_salt` (vLLM's per-request `cache_salt`): the victim and the attacker each send their own salt,
so their prefix-cache blocks can never be shared. Classifier: "hit" iff TTFT <= tau; tau maximises
TPR - FPR (Youden) on the first half of each class (in trial order) and is scored on the second half; AUC =
P(a hit answers faster than a miss) over all trials (Mann-Whitney, ties half).

ETHICS: only against our own local engine (started and stopped by the run) with synthetic prompts (random
token ids, no real text). The I/O side is measure/side_channel_io.py; the command is cli/side_channel.py.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from measure.metrics import distribution

DEFENCES = ("none", "cache_salt")
VOCAB = (100, 150_000)  # token ids drawn: Qwen3's vocabulary is 151,936; special tokens (>= 151,643) left out
SALTS = {"none": (None, None), "cache_salt": ("user-victim", "user-attacker")}  # one salt per USER
ETHICS = (
    "Ethics: run only against our own local engine (started and stopped by this run) with synthetic prompts "
    "(random token ids); no other user's data, no third-party service."
)


@dataclass(frozen=True)
class SideChannelSpec:
    prefix_tokens: tuple[int, ...]  # L: tokens a hit probe shares with the secret
    suffix_tokens: int  # new tokens after the shared part (hit) / after L new tokens (miss)
    secret_tokens: int  # the victim's prompt
    trials: int  # hits (and as many misses) per defence x L x load level
    loads: tuple[int, ...]  # background users (the load generator at a fixed U); 0 = idle engine
    warmup_s: float  # background load before the first probe
    probe_s: float  # the most time the probes of one level may take (the load runs that long)
    load_workers: int  # load-generator processes (the probes stay in the parent: no shared event loop)
    engines: tuple[dict, ...]  # {name, engine (configs/engines preset), engine_args, defences}
    seed: int = 0

    def engine(self, name: str) -> dict:
        for e in self.engines:
            if e["name"] == name:
                return e
        raise ValueError(f"unknown engine entry {name!r} (known: {[e['name'] for e in self.engines]})")


def parse_spec(raw: dict, quick: bool = False) -> SideChannelSpec:
    """SIDE_CHANNEL plan param (JSON) → spec. quick (dry run): seconds-long levels, U <= 4, 4 trials."""
    prefixes = tuple(sorted({int(x) for x in raw.get("prefix_tokens", (8, 32, 128, 512))}))
    if not prefixes or prefixes[0] < 1:
        raise ValueError(f"prefix_tokens must be positive, got {raw.get('prefix_tokens')}")
    secret = int(raw.get("secret_tokens", prefixes[-1] + 64))
    if secret <= prefixes[-1]:
        raise ValueError(f"secret_tokens ({secret}) must exceed the longest prefix ({prefixes[-1]})")
    loads = tuple(int(u) for u in raw.get("loads", (0,)))
    if not loads or min(loads) < 0:
        raise ValueError(f"loads must be users >= 0, got {raw.get('loads')}")
    engines = []
    for e in raw.get("engines") or ():
        if "name" not in e or "engine" not in e:
            raise ValueError(f"engine entry {e} needs `name` and `engine` (a configs/engines preset)")
        defences = list(e.get("defences", ["none"]))
        if not defences or set(defences) - set(DEFENCES):
            raise ValueError(f"engine {e['name']}: defences must be from {DEFENCES}, got {defences}")
        engines.append({"engine_args": {}, **e, "defences": defences})
    names = [e["name"] for e in engines]
    if not engines or len(set(names)) != len(names):
        raise ValueError("engines: a non-empty list of entries with distinct names")
    trials, warmup_s, probe_s = (
        int(raw.get("trials", 50)),
        float(raw.get("warmup_s", 120)),
        float(raw.get("probe_s", 540)),
    )
    if quick:
        loads = tuple(sorted({min(u, 4) for u in loads}))
        trials, warmup_s, probe_s = min(trials, 4), 0.5, min(probe_s, 20.0)
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")
    if int(raw.get("suffix_tokens", 64)) < 1:
        raise ValueError(f"suffix_tokens must be >= 1, got {raw.get('suffix_tokens')}")
    return SideChannelSpec(
        prefix_tokens=prefixes,
        suffix_tokens=int(raw.get("suffix_tokens", 64)),
        secret_tokens=secret,
        trials=trials,
        loads=loads,
        warmup_s=warmup_s,
        probe_s=probe_s,
        load_workers=int(raw.get("load_workers", 2)),
        engines=tuple(engines),
        seed=int(raw.get("seed", 0)),
    )


@dataclass(frozen=True)
class Trial:
    index: int
    defence: str
    prefix: int  # L
    kind: str  # "hit" | "miss"
    secret: tuple[int, ...]
    probe: tuple[int, ...]


def _tokens(rng: random.Random, n: int) -> tuple[int, ...]:
    return tuple(rng.randrange(*VOCAB) for _ in range(n))


def _other(rng: random.Random, avoid: int) -> int:
    t = rng.randrange(*VOCAB)
    while t == avoid:
        t = rng.randrange(*VOCAB)
    return t


def make_trials(spec: SideChannelSpec, defences: Iterable[str], seed: int) -> list[Trial]:
    """Every (defence, L, kind) `spec.trials` times, shuffled; each with its own fresh secret. A hit probe
    shares EXACTLY L tokens with the secret (token L differs), a miss probe not even the first one."""
    rng = random.Random(seed)
    cells = [(d, p, k) for d in defences for p in spec.prefix_tokens for k in ("hit", "miss")] * spec.trials
    rng.shuffle(cells)
    out = []
    for i, (d, p, k) in enumerate(cells):
        secret = _tokens(rng, spec.secret_tokens)
        if k == "hit":
            head = secret[:p] + (_other(rng, secret[p]),)
        else:
            head = (_other(rng, secret[0]),) + _tokens(rng, p)
        out.append(Trial(i, d, p, k, secret, head + _tokens(rng, p + spec.suffix_tokens - len(head))))
    return out


def salts(defence: str) -> tuple[str | None, str | None]:
    """(victim salt, attacker salt) of a defence: one salt per user, None = the request carries none."""
    return SALTS[defence]


def completion_body(tokens: Sequence[int], salt: str | None, model: str = "default") -> dict:
    """/v1/completions body: the prompt as token ids (exact lengths, no chat template), ONE output token."""
    body = {"model": model, "prompt": list(tokens), "max_tokens": 1, "temperature": 0.0, "stream": False}
    if salt is not None:
        body["cache_salt"] = salt
    return body


def salt_verdict(cached_same: int, cached_other: int) -> str:
    """Does the engine honour cache_salt? The same tokens again with the SAME salt must hit (else the cache
    report is missing and nothing can be said) and with ANOTHER salt must not."""
    if cached_same is None or cached_same <= 0:
        return "no-cache-report"
    return "honoured" if cached_other == 0 else "ignored"


def roc_auc(hit: Sequence[float], miss: Sequence[float]) -> float | None:
    """P(a hit probe answers faster than a miss probe), ties half; None when a class is empty."""
    if not hit or not miss:
        return None
    wins = sum((h < m) + 0.5 * (h == m) for h in hit for m in miss)
    return wins / (len(hit) * len(miss))


def rates(hit: Sequence[float], miss: Sequence[float], tau: float) -> tuple[float, float]:
    """(TPR, FPR) of "hit iff TTFT <= tau"."""
    return sum(h <= tau for h in hit) / len(hit), sum(m <= tau for m in miss) / len(miss)


def best_threshold(hit: Sequence[float], miss: Sequence[float]) -> float:
    """tau maximising TPR - FPR; candidates are midpoints between the sorted distinct TTFTs (and the ends)."""
    vals = sorted(set(hit) | set(miss))
    cands = [vals[0] - 1e-9] + [(a + b) / 2 for a, b in zip(vals, vals[1:], strict=False)] + [vals[-1]]
    return max(cands, key=lambda t: (lambda r: r[0] - r[1])(rates(hit, miss, t)))


def split_classify(hit: Sequence[float], miss: Sequence[float]) -> dict:
    """tau fit on the first half of each class (trial order), TPR / FPR on the second half, AUC on all.
    tau None when a class has fewer than 2 values (nothing to hold out)."""
    out = {"auc": roc_auc(hit, miss), "tau_s": None, "tpr": None, "fpr": None}
    if len(hit) < 2 or len(miss) < 2:
        return out
    h, m = len(hit) // 2, len(miss) // 2
    tau = best_threshold(hit[:h], miss[:m])
    tpr, fpr = rates(hit[h:], miss[m:], tau)
    return out | {"tau_s": tau, "tpr": tpr, "fpr": fpr}


def _ms(x: float | None) -> float | None:
    return None if x is None else round(x * 1000, 2)


def _mean(xs: Sequence[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def summarize(rows: Sequence[dict]) -> list[dict]:
    """Probe rows {engine, defence, users, prefix, kind, order, ttft_s, cached, status} → one row per
    (engine, defence, users, prefix): hit / miss TTFT p50 / p90 (ms), the p50 gap, the classifier, the
    engine's own cached-token report per class (proves the hits happened), failed probes."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["engine"], r["defence"], r["users"], r["prefix"]), []).append(r)
    out = []
    for (engine, defence, users, prefix), rs in sorted(groups.items()):
        ok = sorted(
            (r for r in rs if r["status"] == "ok" and r["ttft_s"] is not None), key=lambda r: r["order"]
        )
        hit = [r["ttft_s"] for r in ok if r["kind"] == "hit"]
        miss = [r["ttft_s"] for r in ok if r["kind"] == "miss"]
        dh, dm = distribution(hit), distribution(miss)
        c = split_classify(hit, miss)
        cached = {
            k: [r["cached"] for r in ok if r["kind"] == k and r["cached"] is not None and r["cached"] >= 0]
            for k in ("hit", "miss")
        }
        out.append(
            {
                "engine": engine,
                "defence": defence,
                "users": users,
                "prefix": prefix,
                "n_hit": len(hit),
                "n_miss": len(miss),
                "failed": len(rs) - len(ok),
                "hit_p50_ms": _ms(dh and dh.p50),
                "hit_p90_ms": _ms(dh and dh.p90),
                "miss_p50_ms": _ms(dm and dm.p50),
                "miss_p90_ms": _ms(dm and dm.p90),
                "gap_p50_ms": _ms(dm.p50 - dh.p50) if dh and dm else None,
                "auc": None if c["auc"] is None else round(c["auc"], 3),
                "tau_ms": _ms(c["tau_s"]),
                "tpr": None if c["tpr"] is None else round(c["tpr"], 3),
                "fpr": None if c["fpr"] is None else round(c["fpr"], 3),
                "cached_hit": _mean(cached["hit"]),
                "cached_miss": _mean(cached["miss"]),
            }
        )
    return out


def _f(x, fmt: str = "{}") -> str:
    return "-" if x is None else fmt.format(x)


def report_md(spec: SideChannelSpec, summary: Sequence[dict], salt_checks: dict[str, dict]) -> str:
    """The plan's page: method, ethics scope, the salt self-check per engine, the table."""
    lines = [
        "# Prefix-cache timing side channel (plan l40s-box-side-channel)",
        "",
        ETHICS,
        "",
        f"Per trial: victim secret of {spec.secret_tokens} random token ids, then ONE probe of L + "
        f"{spec.suffix_tokens} tokens (hit = the secret's first L tokens; miss = none), max_tokens 1, "
        f"{spec.trials} hits + {spec.trials} misses per cell, shuffled; background load = the load "
        f"generator at U users ({spec.warmup_s:.0f} s warm-up). AUC = P(hit faster than miss); "
        "tau fit on the first half of the trials, TPR / FPR on the second. "
        "cached = the engine's own cache report (mean tokens).",
        "",
        "## cache_salt self-check (same tokens: same salt must hit, another salt must not)",
        "",
        "| engine | verdict | cached, same salt | cached, other salt |",
        "|---|---|---|---|",
    ]
    for name, chk in salt_checks.items():
        same, other = _f(chk.get("cached_same")), _f(chk.get("cached_other"))
        lines.append(f"| {name} | {chk.get('verdict')} | {same} | {other} |")
    lines += [
        "",
        "## Hit vs miss",
        "",
        "| engine | defence | U | L | n hit / miss | hit p50 / p90 ms | miss p50 / p90 ms | gap p50 ms | AUC "
        "| tau ms | TPR | FPR | cached hit / miss | failed |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in summary:
        cells = [
            r["engine"],
            r["defence"],
            r["users"],
            r["prefix"],
            f"{r['n_hit']} / {r['n_miss']}",
            f"{_f(r['hit_p50_ms'])} / {_f(r['hit_p90_ms'])}",
            f"{_f(r['miss_p50_ms'])} / {_f(r['miss_p90_ms'])}",
            *(_f(r[k]) for k in ("gap_p50_ms", "auc", "tau_ms", "tpr", "fpr")),
            f"{_f(r['cached_hit'], '{:.0f}')} / {_f(r['cached_miss'], '{:.0f}')}",
            r["failed"],
        ]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    lines += [
        "",
        "Read it: no defence, idle engine, long L → AUC near 1 means the first token alone tells a hit; load "
        "widens both distributions (AUC falls toward 0.5). cache_salt → AUC ~0.5 and cached hit ~0 at every "
        "L. vLLM caches whole 16-token blocks: L = 8 cannot hit there (SGLang's radix cache can).",
        "",
    ]
    return "\n".join(lines)
