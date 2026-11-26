"""Paper model of serving capacity: KV budget, roofline step times, Little's law."""

from __future__ import annotations

from dataclasses import dataclass

from predict.domain.hardware import GPU
from predict.domain.model_spec import ModelSpec
from shared.types import SLO


def kv_capacity_tokens(model: ModelSpec, gpu: GPU, mem_fraction: float, tp: int = 1) -> int:
    """Tokens of KV cache that fit in the engines' memory share after the weights (over tp GPUs)."""
    free = tp * gpu.mem_bytes * mem_fraction - model.weight_bytes_total
    return max(0, int(free // model.kv_bytes_per_token))


def _peak_flops(model: ModelSpec, gpu: GPU) -> float:
    return gpu.flops_fp8 if model.weight_bytes <= 1 else gpu.flops_bf16


def all_reduce_s(model: ModelSpec, gpu: GPU, tokens: int, tp: int) -> float:
    """Tensor parallel: 2 all-reduces per layer (attention, MLP) of tokens × hidden bf16 values."""
    if tp <= 1:
        return 0.0
    ring = 2 * (tp - 1) / tp  # a ring all-reduce moves this share of the data per GPU
    per = gpu.collective_latency_s + ring * tokens * model.hidden * 2 / gpu.interconnect_bytes_s
    return 2 * model.layers * per


def decode_step_s(model: ModelSpec, gpu: GPU, batch: int, ctx: int, tp: int = 1) -> float:
    """One decode iteration for `batch` requests of `ctx` tokens each, on tp GPUs.

    Roofline (the slower of memory and compute) + tensor-parallel all-reduces. Reads the weights the batch
    needs (all of them when dense; shared + touched experts for MoE) plus every request's KV, split over tp
    GPUs; computes ~2 FLOPs per ACTIVE parameter per request.
    """
    bytes_read = model.weight_bytes_read(batch) + batch * ctx * model.kv_bytes_per_token
    flops = 2 * model.active_params * batch
    roof = max(bytes_read / tp / gpu.bw_bytes_s, flops / tp / _peak_flops(model, gpu))
    return roof + gpu.decode_overhead_s + all_reduce_s(model, gpu, batch, tp)


def prefill_s(model: ModelSpec, gpu: GPU, in_tok: int, tp: int = 1) -> float:
    """Prefill of one prompt: ~2 FLOPs per active parameter per prompt token, at least one read of the weights
    the prompt touches (a long prompt touches every expert), split over tp GPUs, plus the all-reduces.
    The compute part runs at gpu.prefill_eff of the peak (1 by default: datasheet)."""
    compute = 2 * model.active_params * in_tok / tp / (_peak_flops(model, gpu) * gpu.prefill_eff)
    memory = model.weight_bytes_read(in_tok) / tp / gpu.bw_bytes_s
    return max(compute, memory) + all_reduce_s(model, gpu, in_tok, tp)


@dataclass(frozen=True)
class Concurrency:
    requests: int  # C: requests the engine can hold at once while meeting the SLO
    limited_by: str  # "tpot" (bandwidth), "kv" (memory) or "ttft" (prefill too slow even alone)


def max_concurrency(
    model: ModelSpec, gpu: GPU, slo: SLO, in_tok: int, out_tok: int, mem_fraction: float, tp: int = 1
) -> Concurrency:
    """Largest batch whose decode step fits the TPOT limit and whose KV fits in memory.

    Ignores queueing and prefill/decode interference — the measurement shows how much those cost.
    """
    if prefill_s(model, gpu, in_tok, tp) > slo.ttft_s:
        return Concurrency(0, "ttft")
    by_kv = kv_capacity_tokens(model, gpu, mem_fraction, tp) // (in_tok + out_tok)
    avg_ctx = in_tok + out_tok / 2
    by_tpot = 0
    while decode_step_s(model, gpu, by_tpot + 1, avg_ctx, tp) <= slo.tpot_s:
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
    model: ModelSpec,
    gpu: GPU,
    slo: SLO,
    in_tok: int,
    out_tok: int,
    think_s: float,
    mem_fraction: float,
    tp: int = 1,
) -> UserPrediction:
    """Paper estimate of concurrent users on one engine of tp GPUs: max concurrency at SLO, then Little."""
    c = max_concurrency(model, gpu, slo, in_tok, out_tok, mem_fraction, tp)
    ttft = prefill_s(model, gpu, in_tok, tp)
    tpot = decode_step_s(model, gpu, max(c.requests, 1), in_tok + out_tok / 2, tp)
    busy = ttft + out_tok * tpot
    return UserPrediction(c, ttft, tpot, busy, users_from_concurrency(c.requests, busy, think_s))
