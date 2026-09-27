"""GPU datasheet numbers used by the paper model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GPU:
    name: str
    mem_bytes: float
    bw_bytes_s: float  # peak memory bandwidth
    flops_bf16: float  # peak dense tensor-core FLOP/s
    flops_fp8: float
