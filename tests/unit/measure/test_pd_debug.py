"""PD debug matrix, pure part (src/measure/domain/pd_debug.py, note 18): variants, probe settings, prompts,
stream classification, phase summaries, log scan of the 16a lines, verdicts, the summary table."""

import json

import pytest

from measure.domain import pd_debug as d

SPEC = {
    "replicas": {"n": 2, "policy": "pd", "roles": ["prefill", "decode"], "transfer_backend": "mooncake_tcp"},
    "engine_args": {"disable-cuda-graph": True, "max-running-requests": 128},
    "variants": [
        {"name": "fake", "fake_transfer": True},
        {"name": "tcp-base", "env": {"MC_TCP_ENABLE_CONNECTION_POOL": "true"}, "restart_decode": True},
        {"name": "tcp-page16", "engine_args": {"page-size": 16, "max-running-requests": 64}},
    ],
}

# the 16a prefill log around the first failure (validate/replica0-prefill.server.log, 2026-10-12)
LOG_16A = """[2026-10-12 11:05:04] Prefill batch, #new-seq: 1, #new-token: 256, #cached-token: 0, token usage: 0.02
W1012 11:05:05.025914  1070 tcp_transport_lane_impl.h:1330] TCP lane queue-full rejection count: 1
W1012 11:05:05.026429  1070 tcp_transport_lane_impl.h:1330] TCP lane queue-full rejection count: 2
W1012 11:05:05.030352  1070 tcp_transport_lane_impl.h:1330] TCP lane queue-full rejection count: 512
[2026-10-12 11:05:05] Session 172.20.8.79:15047 failed.
[2026-10-12 11:05:05] Prefill transfer failed for request rank=0 req.rid='0c78' req.bootstrap_room=695 with exception KVTransferError(bootstrap_room=695): Failed to send kv chunk of 695 to 172.20.8.79:32373
[2026-10-12 11:05:05] Prefill transfer failed for request rank=0 req.rid='3c71' req.bootstrap_room=182 with exception KVTransferError(bootstrap_room=182): Decode instance could be dead, remote mooncake session 172.20.8.79:15047 is not alive
[2026-10-12 11:05:06] Prefill transfer failed for request rank=0 req.rid='57e1' req.bootstrap_room=155 with exception KVTransferError(bootstrap_room=155): Decode instance could be dead, remote mooncake session 172.20.8.79:15047 is not alive
"""  # noqa: E501


def sse(*chunks, done=True):
    lines = [f"data: {json.dumps(c)}" for c in chunks]
    return lines + (["data: [DONE]"] if done else [])


def tok(text="hi", fin=None):
    return {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": fin}]}


# ---- variants / settings ----------------------------------------------------------------------------------


def test_each_variant_gets_a_full_pd_spec_and_merged_flags_and_env():
    vs = d.variants(SPEC)
    assert [v["name"] for v in vs] == ["fake", "tcp-base", "tcp-page16"]
    fake, base, page = vs
    assert fake["replicas"]["fake_transfer"] and not base["replicas"]["fake_transfer"]
    assert fake["replicas"]["transfer_backend"] == base["replicas"]["transfer_backend"] == "mooncake_tcp"
    assert base["replicas"]["engine_env"] == {"MC_TCP_ENABLE_CONNECTION_POOL": "true"}
    assert fake["replicas"]["engine_env"] == {}  # one variant's env never leaks into another
    assert base["restart_decode"] and not fake["restart_decode"]
    assert page["engine_args"] == {"disable-cuda-graph": True, "max-running-requests": 64, "page-size": 16}
    assert fake["engine_args"] == SPEC["engine_args"]
    assert (base["replicas"]["roles"], base["replicas"]["gpus"]) == (["prefill", "decode"], [0, 1])


@pytest.mark.parametrize(
    "bad, match",
    [
        ({"variants": [{"name": "a", "colour": 1}]}, "unknown keys"),
        ({"variants": [{"name": "a"}, {"name": "a"}]}, "repeated"),
        ({"variants": [{"name": "../x"}]}, "unsafe"),
        ({"variants": [{"name": "a", "transfer_backend": "carrier-pigeon"}]}, "transfer_backend"),
        (
            {"variants": [{"name": "a", "transfer_backend": "fake"}]},
            "fake_transfer",
        ),  # SGLang: no fake prefill
        ({"variants": [{"name": "a", "env": {"CUDA_VISIBLE_DEVICES": "0"}}]}, "CUDA_VISIBLE_DEVICES"),
        ({"replicas": {"policy": "least_loaded"}, "variants": [{"name": "a"}]}, "policy must be pd"),
        ({"variants": []}, "no variants"),
    ],
)
def test_a_bad_variant_list_fails_before_any_gpu(bad, match):
    with pytest.raises(ValueError, match=match):
        d.variants({**{k: v for k, v in SPEC.items() if k != "variants"}, **bad})


def test_probe_settings_defaults_overrides_and_quick():
    s = d.probe_settings({"probe": {"rate_rps": 2}})
    assert s["levels"] == [2, 4, 8, 16, 64] and s["rate_rps"] == 2 and s["first_timeout_s"] >= 300
    q = d.probe_settings({"probe": {"rate_rps": 2}}, quick=True)
    assert q["rate_s"] <= 5 and q["levels"] == [2, 4]
    with pytest.raises(ValueError, match="unknown keys"):
        d.probe_settings({"probe": {"rps": 2}})


def test_waves_mix_long_prompts_evenly_and_prompts_are_unique_and_sized():
    assert d.wave_kinds(4, 0.25) == [False, False, False, True]
    assert sum(d.wave_kinds(64, 0.25)) == 16 and sum(d.wave_kinds(2, 0.25)) == 0
    s = d.probe_settings({})
    long, short = d.prompt(7, True, s), d.prompt(8, False, s)
    assert long.startswith("Request 7.") and short.startswith("Request 8.")
    assert abs(len(long) / s["chars_per_token"] - s["long_tokens"]) < 50  # ~3.2k tokens
    assert len(short) < 400
    b = d.body(1, False, s)
    assert b["stream"] is True and b["max_tokens"] == s["max_tokens"]


# ---- one answer -------------------------------------------------------------------------------------------


def test_a_clean_stream_is_ok():
    assert d.classify_stream(200, sse(tok("a"), tok("b"), tok("", "stop"))) == (True, None, 2)


@pytest.mark.parametrize(
    "status, lines, error",
    [
        (
            200,
            sse(tok("a"), {"error": {"message": "KVTransferError: Failed to get kvcache"}}),
            "KVTransferError",
        ),
        (200, sse(tok("", {"type": "abort", "message": "transfer failed"})), "abort"),
        (200, sse(tok("a", "abort")), "finish_reason abort"),
        (200, sse(tok("", "stop")), "empty answer"),
        (200, sse(tok("a"), done=False), "without [DONE]"),
        (502, ['{"error": "decode replica 1 unreachable"}'], "HTTP 502"),
        (200, ["data: {not json"], "bad chunk"),
    ],
)
def test_http_200_is_not_enough_errors_inside_the_stream_count(status, lines, error):
    ok, err, _ = d.classify_stream(status, lines)
    assert not ok and error in err


def test_phase_summary_counts_and_first_error():
    recs = [
        {"t": 0.5, "ok": True, "ttft_s": 0.2, "total_s": 1.0, "long": False},
        {"t": 0.6, "ok": True, "ttft_s": 0.4, "total_s": 2.0, "long": True},
        {"t": 0.9, "ok": False, "error": "later error", "long": True},
        {"t": 0.7, "ok": False, "error": "first error", "long": False},
    ]
    s = d.phase_summary(recs)
    assert (s["n"], s["ok"], s["errors"]) == (4, 2, 2)
    assert s["ttft_p50_s"] == 0.3 and s["ttft_max_s"] == 0.4 and s["first_error"] == "first error"
    assert (s["long_ok"], s["long_n"]) == (1, 2)
    assert d.phase_summary([])["ttft_p50_s"] is None


# ---- logs, verdicts, table --------------------------------------------------------------------------------


def test_scan_log_finds_the_16a_failure_and_what_came_right_before():
    s = d.scan_log(LOG_16A)
    c = s["counts"]
    assert (c["queue_full"], c["session_failed"], c["send_failed"], c["decode_dead"]) == (3, 1, 1, 2)
    assert c["addr_in_use"] == 0 and c["probe_recovered"] == 0
    assert "TCP lane queue-full rejection count: 1" in s["first_error"]
    assert s["before_first_error"] == [LOG_16A.splitlines()[0]]
    assert d.scan_log("all fine\n") == {"counts": {k: 0 for k in d.LOG_PATTERNS}, "first_error": None,
                                         "before_first_error": []}  # fmt: skip


def ph(ok, n=None, err=None):
    n = ok if n is None else n
    return {"n": n, "ok": ok, "errors": n - ok, "ttft_p50_s": 0.1, "first_error": err}


@pytest.mark.parametrize(
    "rec, want",
    [
        ({"skipped": "deadline"}, "SKIPPED (deadline)"),
        ({"ready": False, "error": "EngineError"}, "NO START"),
        ({"ready": True, "phases": {"sequential": ph(0, 3, "x")}}, "SEQUENTIAL FAILS"),
        (
            {"ready": True, "phases": {"sequential": ph(3), "c4": ph(8), "c64": ph(100, 192, "dead")}},
            "FAILS at c64",
        ),
        (
            {"ready": True, "phases": {"sequential": ph(3), "c64": ph(1, 192, "x"), "rate": ph(240)}},
            "FAILS at c64 (recovers)",
        ),  # fmt: skip
        (
            {"ready": True, "phases": {"sequential": ph(3), "c64": ph(1, 192, "x"), "restart": ph(3)}},
            "FAILS at c64 (recovers)",
        ),  # fmt: skip
        (
            {
                "ready": True,
                "phases": {"sequential": ph(3), "c2": ph(4)},
                "error": "variant time bound reached in c4",
            },
            "ABORTED (variant time bound reached in c4)",
        ),  # fmt: skip
        ({"ready": True, "phases": {"sequential": ph(3), "c2": ph(4), "rate": ph(240)}}, "OK"),
    ],
)
def test_verdicts(rec, want):
    assert d.verdict({"name": "v", **rec}) == want


def test_summary_table_has_one_row_per_variant_with_levels_and_log_counts():
    recs = [
        {"name": "fake", "ready": True, "ready_s": 61.0,
         "phases": {"sequential": ph(3), "c4": ph(8), "c64": ph(192), "rate": ph(240)}},
        {"name": "tcp-base", "ready": True, "ready_s": 70.0,
         "phases": {"sequential": ph(3), "c4": ph(8), "c64": ph(20, 192, "Decode instance | dead"),
                    "rate": ph(0, 240)},
         "logs": {"replica0-prefill.server.log": d.scan_log(LOG_16A)}},
        {"name": "mooncake-auto", "skipped": "deadline"},
    ]  # fmt: skip
    t = d.summary_table(recs)
    rows = t.strip().splitlines()
    assert len(rows) == 2 + 3 and "c4" in rows[0] and "c64" in rows[0]
    assert "| fake | OK | 61.00 | 3/3 | 8/8 | 192/192 | 240/240 |" in t
    assert (
        "| tcp-base | FAILS at c64 |" in t and "| 3 | 1 | Decode instance / dead |" in t
    )  # queue-full, failed
    assert "| mooncake-auto | SKIPPED (deadline) | - | - | - | - | - |" in t


def test_tcp_states_counts_time_wait_and_established():
    text = (
        "  sl  local_address rem_address   st tx_queue rx_queue\n"
        "   0: 0100007F:2328 00000000:0000 0A 00000000:00000000\n"
        "   1: 0100007F:9C40 0100007F:2328 01 00000000:00000000\n"
        "   2: 0100007F:9C41 0100007F:2328 06 00000000:00000000\n"
        "   3: 0100007F:9C42 0100007F:2328 06 00000000:00000000\n"
    )
    s = d.tcp_states(text)
    assert (s["listen"], s["established"], s["time_wait"], s["total"]) == (1, 1, 2, 4)
