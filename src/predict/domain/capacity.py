"""Paper model of serving capacity: KV budget, roofline step times, Little's law."""

from __future__ import annotations

from dataclasses import dataclass

from kernel.types import SLO
from predict.domain.hardware import GPU
from predict.domain.model_spec import ModelSpec


def kv_capacity_tokens(model: ModelSpec, gpu: GPU, mem_fraction: float) -> int:
    """Tokens of KV cache that fit in the engine's memory share after the weights."""
    free = gpu.mem_bytes * mem_fraction - model.weight_bytes_total
    return max(0, int(free // model.kv_bytes_per_token))


def _peak_flops(model: ModelSpec, gpu: GPU) -> float:
    return gpu.flops_fp8 if model.weight_bytes <= 1 else gpu.flops_bf16


def decode_step_s(model: ModelSpec, gpu: GPU, batch: int, ctx: int) -> float:
    """One decode iteration for `batch` requests of `ctx` tokens each.

    Roofline: the slower of memory and compute.

    Reads all weights once plus every request's KV; computes ~2 FLOPs per parameter per request.
    """
    bytes_read = model.weight_bytes_total + batch * ctx * model.kv_bytes_per_token
    flops = 2 * model.params * batch
    return max(bytes_read / gpu.bw_bytes_s, flops / _peak_flops(model, gpu))


def prefill_s(model: ModelSpec, gpu: GPU, in_tok: int) -> float:
    """Prefill of one prompt: ~2 FLOPs per parameter per prompt token, at least one full weight read."""
    return max(2 * model.params * in_tok / _peak_flops(model, gpu), model.weight_bytes_total / gpu.bw_bytes_s)


@dataclass(frozen=True)
class Concurrency:
    requests: int  # C: requests the engine can hold at once while meeting the SLO
    limited_by: str  # "tpot" (bandwidth), "kv" (memory) or "ttft" (prefill too slow even alone)


def max_concurrency(
    model: ModelSpec, gpu: GPU, slo: SLO, in_tok: int, out_tok: int, mem_fraction: float
) -> Concurrency:
    """Largest batch whose decode step fits the TPOT limit and whose KV fits in memory.

    Ignores queueing and prefill/decode interference — the measurement shows how much those cost.
    """
    if prefill_s(model, gpu, in_tok) > slo.ttft_s:
        return Concurrency(0, "ttft")
    by_kv = kv_capacity_tokens(model, gpu, mem_fraction) // (in_tok + out_tok)
    avg_ctx = in_tok + out_tok / 2
    by_tpot = 0
    while decode_step_s(model, gpu, by_tpot + 1, avg_ctx) <= slo.tpot_s:
        by_tpot += 1
    return Concurrency(by_tpot, "tpot") if by_tpot <= by_kv else Concurrency(by_kv, "kv")


def users_from_concurrency(concurrency: float, busy_s: float, think_s: float) -> float:
    """Little's law: a user occupies the engine busy_s out of every busy_s + think_s seconds."""
    return concurrency * (busy_s + think_s) / busy_s


@dataclass(frozen=True)
class UserPrediction:
    concurrency: Concurrency
    ttft_s: float  # prefill alone (no queueing)
    tpot_s: float  # decode step at the predicted concurrency
    busy_s: float  # R: time a user waits for one answer
    users: float  # U


def predict_users(
    model: ModelSpec, gpu: GPU, slo: SLO, in_tok: int, out_tok: int, think_s: float, mem_fraction: float
) -> UserPrediction:
    """Paper estimate of concurrent chat users: max concurrency at SLO, then Little's law."""
    c = max_concurrency(model, gpu, slo, in_tok, out_tok, mem_fraction)
    ttft = prefill_s(model, gpu, in_tok)
    tpot = decode_step_s(model, gpu, max(c.requests, 1), in_tok + out_tok / 2)
    busy = ttft + out_tok * tpot
    return UserPrediction(c, ttft, tpot, busy, users_from_concurrency(c.requests, busy, think_s))
