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
    interconnect_bytes_s: float = 25e9  # GPU↔GPU for tensor-parallel all-reduce (L4: PCIe 4.0 x16)
    collective_latency_s: float = 15e-6  # fixed cost of one all-reduce
