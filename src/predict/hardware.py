"""GPU datasheet numbers used by the paper model."""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class GPU:
    name: str
    mem_bytes: float
    bw_bytes_s: float  # peak memory bandwidth
    flops_bf16: float  # peak dense tensor-core FLOP/s
    flops_fp8: float
    interconnect_bytes_s: float = 25e9  # GPU↔GPU for tensor-parallel all-reduce (L4: PCIe 4.0 x16)
    collective_latency_s: float = 15e-6  # fixed cost of one all-reduce
    prefill_eff: float = (
        1.0  # share of peak FLOP/s that prefill reaches (1 = datasheet; measured ~0.16, note 12)
    )
    decode_overhead_s: float = 0.0  # fixed cost added to every decode step (scheduler, sampling, launches)

    def calibrated(self, prefill_eff: float = 1.0, decode_overhead_s: float = 0.0) -> GPU:
        """The same GPU with measured prefill efficiency and decode overhead (predict.domain.calibration)."""
        return replace(self, prefill_eff=prefill_eff, decode_overhead_s=decode_overhead_s)
