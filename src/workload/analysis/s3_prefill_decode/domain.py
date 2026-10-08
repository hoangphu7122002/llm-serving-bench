"""F3 step 3 — prefill vs decode: per-token GPU cost from the paper model, and the two shares (pure)."""

from __future__ import annotations

from dataclasses import dataclass

from predict.domain.capacity import decode_step_s, prefill_s
from predict.domain.hardware import GPU
from predict.domain.model_spec import ModelSpec

DECODE_BATCH = 16  # decode steps are shared by this many requests (= the 16-user baseline)


@dataclass(frozen=True)
class TokenCost:
    """GPU seconds per prompt token (prefill) and per output token (decode, one request's share of a step)."""

    prefill_s_per_tok: float
    decode_s_per_tok: float


def token_cost(
    model: ModelSpec, gpu: GPU, in_tok: float, out_tok: float, batch: int = DECODE_BATCH
) -> TokenCost:
    """Cost per token for a typical request (class median in / out) on `gpu`.

    Prefill: roofline time of the whole prompt ÷ its tokens.
    Decode: one step at `batch` requests with mean context in + out/2, ÷ batch.
    """
    in_tok = max(int(in_tok), 1)
    ctx = in_tok + out_tok / 2
    return TokenCost(prefill_s(model, gpu, in_tok) / in_tok, decode_s_per_tok(model, gpu, batch, ctx))


def decode_s_per_tok(model: ModelSpec, gpu: GPU, batch: int, ctx: float) -> float:
    return decode_step_s(model, gpu, batch, int(ctx)) / batch


def prefill_share(prefill: float, decode: float) -> float:
    """Share of the total taken by prefill (0..1); 0 if both are 0."""
    total = prefill + decode
    return prefill / total if total else 0.0


def dominant(share: float) -> str:
    """Which phase takes more than half."""
    return "prefill" if share > 0.5 else "decode"
