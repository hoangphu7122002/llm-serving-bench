"""GPU sampler: periodic NVML readings in a background thread; a no-op where there is no GPU."""

import time

from measure.adapters.gpu import GpuSampler


def test_sampler_records_readings_until_stopped():
    calls = []

    def read():
        calls.append(time.monotonic())
        return [{"gpu_id": 0, "util": 50.0, "mem_used_gb": 10.0, "power_w": 70.0}]

    with GpuSampler(interval_s=0.02, read=read) as s:
        time.sleep(0.15)
    n = len(s.rows)
    assert n >= 4 and all(r["gpu_id"] == 0 and "t" in r for r in s.rows)
    time.sleep(0.05)
    assert len(s.rows) == n  # stopped


def test_sampler_is_a_no_op_without_a_gpu():
    def no_gpu():
        raise RuntimeError("NVML Shared Library Not Found")

    with GpuSampler(interval_s=0.01, read=no_gpu) as s:
        time.sleep(0.05)
    assert s.rows == [] and "NVML" in s.unavailable
