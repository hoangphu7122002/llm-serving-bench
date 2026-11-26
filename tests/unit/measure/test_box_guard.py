"""Shared-box guard: is the box idle before a run, and did anyone else use it during the run?

Rules from docs/research/l40s-box/research_report.md ("Rules the code enforces").
"""

import pytest

from measure.box_guard import (
    CLEAN,
    INTERFERENCE,
    GuardRule,
    idle_failures,
    idle_window,
    interference_events,
    parse_apps,
    parse_gpus,
    verdict,
)

RULE = GuardRule()  # defaults: 30 s idle window, util <= 5 %, memory <= 1024 MiB, hidden 512 MiB …


def _gpu(i: int, util: float = 0.0, mem: float = 300.0) -> dict:
    return {"gpu_id": i, "uuid": f"GPU-{i}", "util_gpu": util, "mem_used_mib": mem}


def _sample(t: float, gpus=None, apps=(), ours=(), load1: float = 1.0, cores: int = 64) -> dict:
    gpus = gpus if gpus is not None else [_gpu(0), _gpu(1)]
    return {"t": t, "gpus": gpus, "apps": list(apps), "ours": list(ours), "load1": load1, "cores": cores}


# ---- parsing nvidia-smi ----


def test_parse_gpus_reads_index_uuid_util_and_memory():
    text = "0, GPU-aa, 95, 11375\n1, GPU-bb, 0, 40187\n"
    assert parse_gpus(text) == [
        {"gpu_id": 0, "uuid": "GPU-aa", "util_gpu": 95.0, "mem_used_mib": 11375.0},
        {"gpu_id": 1, "uuid": "GPU-bb", "util_gpu": 0.0, "mem_used_mib": 40187.0},
    ]


def test_parse_gpus_keeps_unreadable_numbers_as_none():
    assert parse_gpus("0, GPU-aa, [N/A], [Not Supported]")[0]["util_gpu"] is None


def test_parse_apps_reads_compute_apps_and_ignores_empty_output():
    text = "GPU-aa, 4242, 10240\nGPU-bb, 77, [N/A]\n"
    assert parse_apps(text) == [
        {"uuid": "GPU-aa", "pid": 4242, "mem_mib": 10240.0},
        {"uuid": "GPU-bb", "pid": 77, "mem_mib": None},
    ]
    assert parse_apps("") == [] and parse_apps("No running processes found\n") == []


# ---- idle gate (before the run) ----


def test_an_empty_box_passes_one_sample():
    assert idle_failures(_sample(0), RULE) == []


@pytest.mark.parametrize(
    ("sample", "reason"),
    [
        (_sample(0, gpus=[_gpu(0, util=95), _gpu(1)]), "gpu 0 util 95"),
        (_sample(0, gpus=[_gpu(0), _gpu(1, mem=40187)]), "gpu 1 memory 40187"),
        (_sample(0, apps=[{"uuid": "GPU-1", "pid": 9, "mem_mib": 200.0}]), "gpu 1 compute app pid 9"),
        (_sample(0, load1=40, cores=64), "host load 40.0"),
    ],
)
def test_a_busy_sample_names_why(sample, reason):
    (got,) = idle_failures(sample, RULE)
    assert got.startswith(reason)


def test_memory_not_explained_by_listed_apps_counts_as_a_hidden_process():
    # 1,000 MiB used is under the 1,024 cap, but a listed app holds only 100: 900 unexplained > 512
    rule = GuardRule(mem_max_mib=4096)
    s = _sample(0, gpus=[_gpu(0, mem=1000), _gpu(1)], apps=[{"uuid": "GPU-0", "pid": 5, "mem_mib": 100.0}])
    assert any("hidden" in r for r in idle_failures(s, rule))


def test_an_unreadable_gpu_is_not_idle():
    s = _sample(0, gpus=[{"gpu_id": 0, "uuid": "GPU-0", "util_gpu": None, "mem_used_mib": None}])
    assert idle_failures(s, RULE)


def test_idle_window_needs_the_whole_window_clean():
    clean = [_sample(t) for t in range(31)]
    assert idle_window(clean, RULE) == (True, [])
    ok, why = idle_window(clean[:10], RULE)  # only 9 s covered
    assert not ok and "9 s" in why[0]


def test_one_busy_sample_restarts_the_window():
    samples = [_sample(t) for t in range(31)]
    samples[20] = _sample(20, gpus=[_gpu(0, util=60), _gpu(1)])
    ok, why = idle_window(samples, RULE)  # clean only from t=21 to 30
    assert not ok and "10 s" in why[0]


def test_idle_window_reports_the_last_busy_reason():
    samples = [_sample(t, gpus=[_gpu(0, util=95), _gpu(1)]) for t in range(31)]
    ok, why = idle_window(samples, RULE)
    assert not ok and any("gpu 0 util 95" in w for w in why)


def test_no_samples_is_not_idle():
    assert idle_window([], RULE)[0] is False


# ---- interference (during the run) ----


def test_our_own_processes_are_not_interference():
    app = {"uuid": "GPU-0", "pid": 100, "mem_mib": 40000.0}
    samples = [_sample(t, gpus=[_gpu(0, 90, 40000), _gpu(1)], apps=[app], ours=[1, 100]) for t in range(60)]
    assert interference_events(samples, our_gpus={0}, rule=RULE) == []


def test_a_foreign_pid_on_our_gpu_is_one_event_with_its_time_span():
    app = {"uuid": "GPU-1", "pid": 555, "mem_mib": 9000.0}
    samples = [_sample(t, ours=[1]) for t in range(10)]
    samples += [_sample(t, apps=[app], ours=[1]) for t in range(10, 15)]
    (ev,) = interference_events(samples, our_gpus={0, 1}, rule=RULE)
    assert ev["kind"] == "foreign_pid" and ev["pid"] == 555 and ev["gpu"] == "GPU-1"
    assert (ev["t_start"], ev["t_end"]) == (10, 14)


def test_a_sibling_gpu_busy_shorter_than_persist_is_ignored():
    samples = [_sample(t, gpus=[_gpu(0, 90), _gpu(1, 80 if 5 <= t < 10 else 0)]) for t in range(30)]
    assert interference_events(samples, our_gpus={0}, rule=RULE) == []  # 5 s < 10 s


def test_a_sibling_gpu_busy_for_persist_seconds_is_an_event():
    samples = [_sample(t, gpus=[_gpu(0, 90), _gpu(1, 80 if 5 <= t <= 20 else 0)]) for t in range(30)]
    (ev,) = interference_events(samples, our_gpus={0}, rule=RULE)
    assert ev["kind"] == "sibling_busy" and ev["gpu_id"] == 1 and (ev["t_start"], ev["t_end"]) == (5, 20)


def test_a_gpu_we_use_is_never_a_sibling():
    samples = [_sample(t, gpus=[_gpu(0, 90), _gpu(1, 90)]) for t in range(30)]
    assert interference_events(samples, our_gpus={0, 1}, rule=RULE) == []


def test_host_load_above_the_limit_for_persist_seconds_is_an_event():
    samples = [_sample(t, load1=60 if t >= 10 else 2, cores=64) for t in range(25)]
    (ev,) = interference_events(samples, our_gpus={0, 1}, rule=RULE)
    assert ev["kind"] == "host_busy" and ev["t_start"] == 10


# ---- verdict ----


def test_verdict_is_clean_without_events_and_interference_with_any():
    assert verdict([], samples=5)["verdict"] == CLEAN
    v = verdict([{"kind": "foreign_pid", "pid": 1}], samples=5)
    assert v["verdict"] == INTERFERENCE and v["events"][0]["pid"] == 1 and v["samples"] == 5


def test_verdict_without_samples_is_unchecked():
    assert verdict([], samples=0)["verdict"] == "unchecked"


def test_rule_from_mapping_overrides_only_given_keys():
    r = GuardRule.from_mapping({"idle_s": 60, "unknown_key_is_an_error": 1}, strict=False)
    assert r.idle_s == 60 and r.util_max_pct == RULE.util_max_pct
    with pytest.raises(KeyError):
        GuardRule.from_mapping({"idle_sec": 60})


# ---- only the GPUs the run will use (law-rag keeps embed + rerank on GPU 1, a few GB, always) ----


def test_idle_checks_only_the_gpus_the_run_will_use():
    app = {"uuid": "GPU-1", "pid": 7, "mem_mib": 5800}
    busy1 = _sample(0, gpus=[_gpu(0), _gpu(1, util=3, mem=6000)], apps=[app])
    assert idle_failures(busy1, RULE)  # whole box: not idle
    assert idle_failures(busy1, RULE, gpus={0}) == []  # GPU 0 alone: idle
    assert idle_failures(busy1, RULE, gpus={1})


def test_idle_window_passes_the_gpu_filter_through():
    samples = [_sample(t, gpus=[_gpu(0), _gpu(1, mem=6000)]) for t in range(0, 31)]
    assert idle_window(samples, RULE, gpus={0})[0] is True
    assert idle_window(samples, RULE)[0] is False


def test_a_light_foreign_process_on_the_other_gpu_is_not_interference():
    # law-rag embed + rerank stay on GPU 1 (few GB, low util) while we run on GPU 0
    apps = [{"uuid": "GPU-1", "pid": 7, "mem_mib": 4000}]
    gpus = [_gpu(0, util=90, mem=40000), _gpu(1, util=10, mem=4000)]
    samples = [_sample(t, gpus=gpus, apps=apps) for t in range(60)]
    assert interference_events(samples, {0}, RULE) == []


def test_a_foreign_process_on_our_gpu_is_interference():
    apps = [{"uuid": "GPU-0", "pid": 7, "mem_mib": 4000}]
    samples = [_sample(t, apps=apps) for t in range(5)]
    assert [e["kind"] for e in interference_events(samples, {0}, RULE)] == ["foreign_pid"]
