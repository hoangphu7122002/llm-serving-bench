"""Sample GPU utilization, memory and power every interval in a background thread (NVML).

Where there is no GPU (laptop, CPU Studio) the sampler records nothing and says why — it never fails a run.
Readings feed the energy extension (tokens per joule) and explain throughput plateaus.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from measure.adapters.telemetry import TelemetrySampler


def nvml_read() -> list[dict]:
    import pynvml

    pynvml.nvmlInit()
    rows = []
    for i in range(pynvml.nvmlDeviceGetCount()):
        h = pynvml.nvmlDeviceGetHandleByIndex(i)
        rows.append(
            {
                "gpu_id": i,
                "util": float(pynvml.nvmlDeviceGetUtilizationRates(h).gpu),
                "mem_used_gb": pynvml.nvmlDeviceGetMemoryInfo(h).used / 1e9,
                "power_w": pynvml.nvmlDeviceGetPowerUsage(h) / 1000,
            }
        )
    return rows


class GpuSampler:
    """NVML rows every `interval_s` (rows, unavailable). Optional `telemetry` (measure/adapters/telemetry.py
    TelemetrySampler, experiment key `telemetry`): per-second nvidia-smi clocks / throttle reasons and process
    CPU / RSS in their own thread, entered and left with this sampler; without it nothing else runs."""

    def __init__(
        self,
        interval_s: float = 0.5,
        read: Callable[[], list[dict]] = nvml_read,
        telemetry: TelemetrySampler | None = None,
    ):
        self.interval_s, self._read = interval_s, read
        self.rows: list[dict] = []
        self.unavailable = ""
        self.telemetry = telemetry
        self._stop = threading.Event()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                now = time.perf_counter()
                self.rows += [{"t": now, **r} for r in self._read()]
            except Exception as e:  # no driver / no GPU: record why and stop sampling
                self.unavailable = f"{type(e).__name__}: {e}"
                return
            self._stop.wait(self.interval_s)

    def __enter__(self) -> GpuSampler:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        if self.telemetry is not None:
            self.telemetry.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        if self.telemetry is not None:
            self.telemetry.__exit__(*exc)
