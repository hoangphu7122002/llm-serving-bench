"""KV-reuse simulation: pool LRU, page rounding, routing locality, shared host pool, PD prefill-only cache."""

import pytest

from predict.domain.kv_reuse import PrefixStore, Topology, lookup, simulate
from predict.domain.kv_stream import KvRequest, Segment

HDR = Segment(("hdr",), 4)


def chat(session: int, turns: int, t0: float = 0.0, gap: float = 10.0, new: int = 100, out: int = 20):
    """One session's requests: turn i resends turn i-1's prompt + answer, then a new message."""
    out_reqs, prompt = [], [HDR]
    for i in range(turns):
        prompt = [*prompt, Segment(("s", session, "m", i), new)]
        answer = Segment(("s", session, "a", i), out)
        out_reqs.append(KvRequest(t0 + i * gap, session, session, i, "chat", tuple(prompt), answer, out))
        prompt = [*prompt, answer]
    return out_reqs


def by_time(*sessions):
    return sorted([r for s in sessions for r in s], key=lambda r: (r.t, r.session))


WINDOW = (0.0, 1e9)


def test_pool_never_exceeds_capacity_and_evicts_the_least_recently_used():
    s = PrefixStore(100)
    s.put(("a",), 60, 0, now=1)
    s.put(("b",), 30, 0, now=2)
    s.put(("c",), 50, 0, now=3)  # needs 40 more than free: a (oldest) goes
    assert s.used <= 100 and s.cached(("a",)) == 0 and s.cached(("b",)) == 30 and s.cached(("c",)) == 50


def test_on_a_tie_the_deeper_segment_is_evicted_first():
    s = PrefixStore(100)
    s.put(("root",), 50, 0, now=1)
    s.put(("leaf",), 50, 1, now=1)
    s.put(("other",), 10, 0, now=2)
    assert s.cached(("root",)) == 50 and s.cached(("leaf",)) == 0


def test_a_touched_segment_survives_and_the_request_never_evicts_itself():
    s = PrefixStore(100)
    s.put(("a",), 50, 0, now=1)
    s.put(("b",), 50, 0, now=2)
    s.touch(("a",), now=3)
    s.put(("c",), 50, 0, now=4)
    assert s.cached(("a",)) == 50 and s.cached(("b",)) == 0
    big = PrefixStore(100)
    assert big.put(("x",), 150, 0, now=1) == 100  # too big: holds what fits


def test_hits_are_contiguous_from_the_start_and_rounded_down_to_the_page():
    gpu = PrefixStore(1000)
    a, b, c = Segment(("a",), 20), Segment(("b",), 20), Segment(("c",), 20)
    gpu.put(a.key, 20, 0, 1)
    gpu.put(c.key, 20, 2, 1)  # c without b: unreachable
    assert lookup((a, b, c), gpu, None, page=1) == (20, 0)
    assert lookup((a, b, c), gpu, None, page=16) == (16, 0)
    host = PrefixStore(1000)
    host.put(b.key, 20, 1, 1)
    assert lookup((a, b, c), gpu, host, page=1) == (40, 20)  # a + c from GPU, b loaded from host
    assert lookup((a, b, c), gpu, host, page=16) == (40, 8)  # 60 -> 48: the cut comes off the host part


def test_one_gpu_reuses_the_whole_history_of_a_session():
    stream = chat(1, 3)
    r = simulate(stream, Topology(), gpu_tok=10_000, page=1, window=WINDOW)
    # turn 1 reuses 4 + 100 + 20, turn 2 reuses 4 + 100 + 20 + 100 + 20; turn 0 has nothing yet
    assert r.gpu_hit_tok == 124 + 244 and r.host_hit_tok == 0
    assert r.computed_tok == r.prompt_tok - 368


def test_round_robin_on_two_gpus_loses_the_history_and_sticky_routing_keeps_it():
    stream = chat(7, 4)
    rr = simulate(stream, Topology(n_gpu=2, route="round_robin"), 10_000, 1, WINDOW)
    sticky = simulate(stream, Topology(n_gpu=2, route="prefix_hash"), 10_000, 1, WINDOW)
    one = simulate(stream, Topology(), 10_000, 1, WINDOW)
    assert sticky.hit_share == pytest.approx(one.hit_share)
    assert rr.hit_share < sticky.hit_share
    # round robin alternates GPUs: turn 2 finds turn 0's prompt + answer (same GPU), never the previous turn
    assert rr.gpu_hit_tok == (4 + 100 + 20) + (4 + 100 + 20 + 100 + 20)


def test_a_shared_host_pool_serves_a_prefix_computed_on_another_gpu():
    stream = chat(3, 2)  # turn 0 on GPU 0, turn 1 on GPU 1 (round robin)
    private = simulate(stream, Topology(n_gpu=2, host_tok=10_000, host_shared=False), 10_000, 1, WINDOW)
    shared = simulate(stream, Topology(n_gpu=2, host_tok=10_000, host_shared=True), 10_000, 1, WINDOW)
    assert private.host_hit_tok == 0 and private.gpu_hit_tok == 0
    assert shared.host_hit_tok == 124 and shared.gpu_hit_tok == 0
    assert shared.reload_per_gpu == [0, 124]


def test_write_back_host_gets_what_the_gpu_evicts():
    a, b = chat(1, 2, t0=0, gap=100), chat(2, 1, t0=50, new=400)
    stream = by_time(a, b)  # session 2 pushes session 1 out of a 500-token GPU pool
    no_host = simulate(stream, Topology(), gpu_tok=500, page=1, window=WINDOW)
    wb = simulate(stream, Topology(host_tok=10_000, write="write_back"), gpu_tok=500, page=1, window=WINDOW)
    assert no_host.gpu_hit_tok + no_host.host_hit_tok < 124
    # session 1's message + answer come back from host; the shared head (4) stays on the GPU (both sessions)
    assert wb.host_hit_tok == 120 and wb.gpu_hit_tok == 4 + 4


def test_pd_one_prefill_gpu_holds_every_session_like_one_gpu():
    stream = by_time(chat(1, 3), chat(2, 3, t0=1), chat(3, 3, t0=2))
    pd = simulate(stream, Topology(n_gpu=1, pd_decode=3), 10_000, 1, WINDOW)
    one = simulate(stream, Topology(), 10_000, 1, WINDOW)
    assert pd.gpu_hit_tok == one.gpu_hit_tok and len(pd.computed_per_gpu) == 1
    assert Topology(n_gpu=1, pd_decode=3).name.startswith("1P+3D")


def test_busy_fraction_counts_compute_and_reload_per_cache_gpu():
    stream = chat(3, 2)
    r = simulate(stream, Topology(n_gpu=2, host_tok=10_000), 10_000, 1, window=(0.0, 100.0))
    mean, peak = r.busy(prefill_s_per_tok=1e-3, reload_s_per_tok=1e-4)
    computed = r.computed_per_gpu
    assert peak == pytest.approx(
        max(c * 1e-3 + h * 1e-4 for c, h in zip(computed, r.reload_per_gpu, strict=True)) / 100
    )
    assert mean == pytest.approx(
        sum(c * 1e-3 + h * 1e-4 for c, h in zip(computed, r.reload_per_gpu, strict=True)) / 200
    )
    assert r.busy_no_cache(1e-3) == pytest.approx(r.prompt_tok * 1e-3 / 100 / 2)


def test_length_aware_sends_long_prompts_to_the_long_group():
    long_session = chat(5, 3, new=4000)
    r = simulate(long_session, Topology(n_gpu=2, route="length_aware"), 100_000, 1, WINDOW)
    assert r.computed_per_gpu[1] == 0  # every prompt >= 3000 tokens: GPU 0 only
    with pytest.raises(ValueError):
        Topology(n_gpu=1, route="length_aware")
