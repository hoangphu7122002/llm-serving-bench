"""Noise gate: label a run clean / noisy / unchecked; reject A/B pairs on different GPU models."""

from measure.domain.noise import (
    CLEAN,
    NOISY,
    UNCHECKED,
    noise_verdict,
    pair_verdict,
    parity_verdict,
    snapshot_failures,
    summarize_reads,
)
from measure.domain.telemetry import parse_smi

IDLE = "0, GPU-a, NVIDIA L4, 0, 0, 210, 405, 2040, 16.0, 0x1"


def _snap(phase: str, *lines: str) -> dict:
    return {"phase": phase, "idle_s": 5.0, "gpus": summarize_reads([parse_smi(line) for line in lines])}


def test_summarize_reads_ors_the_masks_and_keeps_the_highest_util():
    snap = _snap("before", IDLE, IDLE.replace(", 0, 0, 210", ", 4, 0, 210").replace("0x1", "0x5"))
    (g,) = snap["gpus"]
    assert g["throttle"] == "0x5" and g["util_max"] == 4.0 and g["sm_clock_max_mhz"] == 2040.0
    assert g["throttle_names"] == ["gpu_idle", "sw_power_cap"]


def test_an_idle_unthrottled_gpu_is_clean():
    snaps = [_snap("before", IDLE, IDLE), _snap("after", IDLE)]
    v = noise_verdict(snaps)
    assert v["label"] == CLEAN and v["reasons"] == [] and v["gpu_models"] == ["NVIDIA L4"]
    assert v["gpu_uuids"] == ["GPU-a"] and v["snapshots"] == 2


def test_busy_at_start_is_noisy_but_busy_after_is_not_checked():
    busy = IDLE.replace(", 0, 0, 210", ", 40, 5, 1800")
    assert noise_verdict([_snap("before", IDLE, busy)])["label"] == NOISY
    assert "busy at start" in snapshot_failures(_snap("before", busy))[0]
    assert snapshot_failures(_snap("after", busy)) == []


def test_thermal_or_power_brake_throttle_is_noisy_in_any_phase():
    hot = IDLE.replace("0x1", "0x41")  # idle + hw_thermal
    v = noise_verdict([_snap("before", IDLE), _snap("after", hot)])
    assert v["label"] == NOISY and "hw_thermal" in v["reasons"][0]
    capped_idle = IDLE.replace("0x1", "0x5")
    assert "power-capped while idle" in snapshot_failures(_snap("before", capped_idle))[0]


def test_another_machine_between_snapshots_is_noisy():
    other = IDLE.replace("GPU-a", "GPU-b")
    v = noise_verdict([_snap("before", IDLE), _snap("before", other)])  # a resume onto another container
    assert v["label"] == NOISY and "UUIDs changed" in v["reasons"][0]
    a100 = other.replace("NVIDIA L4", "NVIDIA A100-SXM4-40GB")
    v = noise_verdict([_snap("before", IDLE), _snap("after", a100)])
    assert any("model changed" in r for r in v["reasons"])


def test_no_gpu_read_is_unchecked_not_noisy():
    snaps = [{"phase": "before", "gpus": [], "unavailable": "FileNotFoundError: nvidia-smi"}]
    v = noise_verdict(snaps)
    assert v["label"] == UNCHECKED and "nvidia-smi" in v["reasons"][0] and v["gpu_models"] == []
    assert noise_verdict([])["label"] == UNCHECKED


def test_pair_verdict_rejects_different_gpu_models():
    l4 = {"label": CLEAN, "gpu_models": ["NVIDIA L4"]}
    a100 = {"label": CLEAN, "gpu_models": ["NVIDIA A100-SXM4-40GB"]}
    ok, why = pair_verdict(l4, a100)
    assert not ok and "different GPU models" in why
    assert pair_verdict(l4, dict(l4)) == (True, "same GPU model")
    noisy = {"label": NOISY, "gpu_models": ["NVIDIA L4"]}
    assert pair_verdict(l4, noisy) == (True, "same GPU model; noisy: B")
    assert pair_verdict(l4, {"label": UNCHECKED, "gpu_models": []})[0]


def test_parity_hook_fails_a_variant_below_its_base_at_light_load():
    base = {"standard": 0.99, "strict": 0.95}
    assert parity_verdict(base, {"standard": 0.98, "strict": 0.96}) == (True, [])
    ok, why = parity_verdict(base, {"standard": 0.90, "strict": 0.95})
    assert not ok and why[0].startswith("standard")
