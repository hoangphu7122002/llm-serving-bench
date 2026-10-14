"""Multi-process load generator (measure/domain/workers.py + the parent's bookkeeping in adapters/workers.py).

No processes here (unit): the K workers are run as K run_users calls on user subsets. The real spawn path
is tests/integration/measure/test_workers.py.

Fingerprint: the digest of every user's sends (class, turn, lengths, prompt_sha, adapter) and waits (start
delay, think times) on the real mix, with asyncio.wait_for replaced by a recorder (12 waits per user, no
real time). The two digests were recorded on main (69da5a5) BEFORE multi-process load was added."""

import asyncio
import hashlib
import json
import queue
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from measure.adapters.lag import lag_summary
from measure.adapters.workers import WorkerFailed, _Collector
from measure.domain.users import run_users
from measure.domain.workers import merge_parts, split_users, window_done
from shared.types import RequestRecord
from workload.spec.domain.spec import WorkloadSpec

ROOT = Path(__file__).parents[3]
MIX = WorkloadSpec.from_yaml((ROOT / "workloads/specs/assistant-mix.yaml").read_text())
LORA = {"n": 16, "dist": "zipf", "s": 1.0}
MAIN_DIGEST = {"lora-seed7": ("df8a9101d8856c4a", 72), "stationary-seed3": ("b1676ba1eb7ccda6", 60)}
CASES = {"lora-seed7": (6, 7, False, LORA), "stationary-seed3": (5, 3, True, None)}


class RngPrompts:
    """Consumes the user's rng like PromptBuilder does, so the digest sees the whole random stream."""

    def message(self, kind, n_tok, rng):
        return f"{kind}:{n_tok}:{rng.random():.12f}"


def _per_user(n_users, seed, stationary, lora, uids=None, sends=12):
    waits, order = {}, []
    real = asyncio.wait_for

    async def fake_wait_for(coro, timeout):
        coro.close()
        w = waits.setdefault(asyncio.current_task(), [])
        w.append(round(timeout, 9))
        if len(w) > sends:
            return None  # "stopped": the user leaves
        raise TimeoutError

    async def send(messages, max_tokens, adapter):
        order.append(asyncio.current_task())
        return RequestRecord(0.0, (1.0,), in_tok=0), f"ans{len(messages)}"

    stats: dict = {}
    asyncio.wait_for = fake_wait_for
    try:
        asyncio.run(
            run_users(
                n_users,
                MIX,
                RngPrompts(),
                send,
                0.0,
                0.0,
                seed=seed,
                stats=stats,
                stationary=stationary,
                lora=lora,
                uids=uids,
            )
        )
    finally:
        asyncio.wait_for = real
    out: dict = {}
    for task, r in zip(order, stats["all_records"], strict=True):
        out.setdefault(r.user, {"waits": waits[task], "sends": []})["sends"].append(
            [r.klass, r.turn, r.in_tok, r.out_tok, r.prompt_sha, r.adapter]
        )
    return out


def _digest(per_user: dict) -> tuple[str, int]:
    blob = json.dumps({str(u): per_user[u] for u in sorted(per_user)}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16], sum(len(v["sends"]) for v in per_user.values())


@pytest.mark.parametrize("case", sorted(CASES))
def test_one_process_draws_exactly_the_users_of_main(case):
    assert _digest(_per_user(*CASES[case])) == MAIN_DIGEST[case]


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("k", [2, 4])
def test_k_workers_draw_the_same_users_turns_and_waits_as_one(case, k):
    n_users = CASES[case][0]
    merged: dict = {}
    for uids in split_users(n_users, k):  # each "worker" runs only its users
        part = _per_user(*CASES[case], uids=uids)
        assert set(part) == set(uids)
        merged |= part
    assert _digest(merged) == MAIN_DIGEST[case]


def test_users_are_split_round_robin_and_empty_workers_are_dropped():
    assert split_users(10, 1) == [list(range(10))]
    assert split_users(10, 4) == [[0, 4, 8], [1, 5, 9], [2, 6], [3, 7]]
    assert split_users(3, 4) == [[0], [1], [2]]
    with pytest.raises(ValueError):
        split_users(10, 0)


def test_window_rule_matches_run_users():
    # at least measure_s; then until min_requests in the window, never beyond the cap
    assert not window_done(10.9, 1.0, 10.0, 40.0, in_window=99, min_requests=0)
    assert window_done(11.0, 1.0, 10.0, 40.0, in_window=0, min_requests=0)
    assert not window_done(20.0, 1.0, 10.0, 40.0, in_window=5, min_requests=6)
    assert window_done(20.0, 1.0, 10.0, 40.0, in_window=6, min_requests=6)
    assert window_done(41.0, 1.0, 10.0, 40.0, in_window=5, min_requests=6)


def _rec(t, user, turn=0, status="ok"):
    return RequestRecord(t, (t + 0.1,), in_tok=10, status=status, user=user, turn=turn)


def test_merge_counts_every_worker_and_pools_the_client_lag():
    a = {"all_records": [_rec(0.5, 0), _rec(1.5, 0, 1), _rec(3.5, 2)], "client_lag": [1.0] * 99}
    b = {"all_records": [_rec(1.2, 1), _rec(2.9, 3, status="503")], "client_lag": [80.0]}
    records, stats = merge_parts([a, b], window_start=1.0, window_end=3.0)
    assert [(r.user, r.turn) for r in records] == [(1, 0), (0, 1), (3, 0)]  # by send time, window only
    assert len(stats["all_records"]) == 5 and stats["window_s"] == 2.0
    assert (stats["window_start"], stats["window_end"]) == (1.0, 3.0)
    lag = lag_summary(stats["client_lag"])  # over ALL samples: one slow worker shows
    assert lag["client_lag_max_ms"] == 80.0 and lag["client_lag_p99_ms"] > 1.0


def test_workers_with_a_shared_start_and_end_measure_the_same_window():
    spec = WorkloadSpec.from_yaml(
        "name: t\nclasses:\n  chat: {share: 1.0, first_tok: 5, followup_tok: 3, out_tok: 4}\n"
        "turns: 3\nthink: {fixed_s: 0.02}\n"
    )

    async def send(messages, max_tokens, adapter):
        t = time.perf_counter()
        await asyncio.sleep(0.001)
        return RequestRecord(t, (time.perf_counter(),), in_tok=0), "a"

    async def go():
        t0 = time.perf_counter() + 0.1
        end = t0 + 0.05 + 0.15

        async def wait_end(in_window):
            await asyncio.sleep(max(0.0, end - time.perf_counter()))
            return end

        stats = [{}, {}]
        runs = [
            run_users(
                4,
                spec,
                RngPrompts(),
                send,
                0.05,
                0.15,
                start_spread_s=0.01,
                stats=s,
                uids=u,
                t0=t0,
                wait_end=wait_end,
            )
            for s, u in zip(stats, split_users(4, 2), strict=True)
        ]
        await asyncio.gather(*runs)
        return t0, end, stats

    t0, end, stats = asyncio.run(go())
    for s in stats:
        assert (s["window_start"], s["window_end"]) == (t0 + 0.05, end)
        assert s["all_records"] and min(r.t_send for r in s["all_records"]) >= t0  # nobody starts early
    records, merged = merge_parts(stats, t0 + 0.05, end)
    assert {r.user for r in merged["all_records"]} == {0, 1, 2, 3}
    assert records and all(t0 + 0.05 <= r.t_send < end for r in records)


def _collector(exitcodes):
    ctl = SimpleNamespace(ready=queue.Queue(), out=queue.Queue())
    col = _Collector([SimpleNamespace(exitcode=c) for c in exitcodes], ctl)
    col.exit_grace_s = 0.05
    return col, ctl


def test_a_worker_error_report_fails_the_level_loudly():
    col, ctl = _collector([None, None])
    ctl.out.put(("ok", 0, {"all_records": []}))
    ctl.out.put(("error", 1, "Traceback ... RuntimeError: boom"))
    with pytest.raises(WorkerFailed, match="(?s)worker 1 failed.*boom"):
        col.poll()


def test_a_worker_that_dies_without_a_report_fails_the_level():
    col, ctl = _collector([None, -9])
    ctl.ready.put(0)
    with pytest.raises(WorkerFailed, match="worker 1 exited \\(code -9\\) without a result"):
        col.poll()


def test_a_finished_worker_with_its_result_is_fine():
    col, ctl = _collector([0, None])
    ctl.out.put(("ok", 0, {"all_records": [], "client_lag": []}))
    col.poll()
    assert set(col.parts) == {0}
