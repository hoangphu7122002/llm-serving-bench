"""Router admission control (note 16 §9.2): a cap on the in-flight requests of each length_aware group;
over the cap → 503 + Retry-After, no upstream call, in-flight unchanged; measured as a FAILED request."""

import asyncio
import io
import json

import httpx
import pytest
from fake_llm import FakeLLM

import measure.domain.metrics as m
from cli.route import admit_of, parse_args
from gateway.adapters import Proxy
from gateway.domain import Router, replica_spec, router_args
from measure.adapters.client import stream_chat
from report.domain import level_rows, reject_stats, repeat_level_rows, repeat_tier_rows
from shared.types import SLO, RequestRecord

CAPS = {"max_in_flight_long": 2, "max_in_flight_short": 3}


# ---- Router.admit ----


def test_admit_caps_the_in_flight_requests_of_each_group_summed_over_its_replicas():
    r = Router(4, "length_aware", long_replicas=1, admit=CAPS)  # long: 0 · short: 1, 2, 3
    r.started(0)
    assert r.admit(0)
    r.started(0)
    assert not r.admit(0) and r.rejected == 1  # long group at 2
    r.started(1), r.started(2)
    assert r.admit(3)  # short group at 2 < 3, whichever replica
    r.started(3)
    assert [r.admit(i) for i in (1, 2, 3)] == [False, False, False] and r.rejected == 4
    r.finished(2)
    assert r.admit(1) and r.admit(0) is False  # a slot freed in the short group only


def test_admit_with_one_cap_leaves_the_other_group_open():
    r = Router(2, "length_aware", admit={"max_in_flight_short": 1})
    for _ in range(5):
        r.started(0)
    r.started(1)
    assert r.admit(0) and not r.admit(1)


def test_admission_is_off_by_default_and_the_stats_are_unchanged():
    r = Router(2, "length_aware")
    for _ in range(100):
        r.started(1)
    assert r.admit(1) and r.rejected == 0
    assert "rejected" not in r.stats() and "admit" not in r.stats()
    on = Router(2, "length_aware", admit=CAPS)
    assert on.stats()["rejected"] == 0 and on.stats()["admit"] == CAPS | {"retry_after_s": 1}


def test_admit_goes_with_length_aware_only():
    with pytest.raises(ValueError, match="length_aware"):
        Router(2, "least_loaded", admit=CAPS)


# ---- replica spec / router flags / cli.route ----

LENGTH = {"n": 4, "policy": "length_aware", "long_threshold_tokens": 3000, "long_replicas": 1}


def test_replica_spec_accepts_admit_and_fills_retry_after():
    s = replica_spec(LENGTH | {"admit": CAPS})
    assert s["admit"] == CAPS | {"retry_after_s": 1}
    assert "admit" not in replica_spec(LENGTH)  # absent = off, spec unchanged
    s5 = replica_spec(LENGTH | {"admit": {"max_in_flight_long": 4, "retry_after_s": 5}})
    assert s5["admit"] == {"max_in_flight_long": 4, "retry_after_s": 5}


@pytest.mark.parametrize(
    ("admit", "msg"),
    [
        ({"max_in_flight_long": 2, "max_queue": 9}, "unknown keys"),
        ({"retry_after_s": 1}, "at least one"),
        ({"max_in_flight_long": 0}, ">= 1"),
        ({"max_in_flight_short": True}, ">= 1"),
        ({"max_in_flight_short": "3"}, ">= 1"),
        ({"max_in_flight_short": 3, "retry_after_s": -1}, "retry_after_s"),
        ([2, 3], "mapping"),
    ],
)
def test_replica_spec_rejects_a_bad_admit(admit, msg):
    with pytest.raises(ValueError, match=msg):
        replica_spec(LENGTH | {"admit": admit})


def test_replica_spec_rejects_admit_on_another_policy():
    with pytest.raises(ValueError, match="length_aware"):
        replica_spec({"n": 2, "policy": "round_robin", "admit": CAPS})


def test_router_args_carry_the_caps_and_cli_route_reads_them_back():
    spec = replica_spec(LENGTH | {"admit": CAPS | {"retry_after_s": 5}})
    args = router_args(spec)
    assert args[-6:] == ["--max-in-flight-long", "2", "--max-in-flight-short", "3", "--retry-after-s", "5"]
    a = parse_args(["--upstream", "http://x", *args])
    assert admit_of(a) == spec["admit"]
    assert "--max-in-flight-long" not in router_args(replica_spec(LENGTH))
    assert admit_of(parse_args(["--upstream", "http://x"])) is None


# ---- Proxy: 503 at the cap ----


def chat(content: str) -> bytes:
    return json.dumps(
        {"messages": [{"role": "user", "content": content}], "max_tokens": 3, "stream": True}
    ).encode()


class Recorder:
    def __init__(self):
        self.status, self.headers, self.data, self.ended = None, [], b"", False

    async def start(self, status, headers):
        self.status, self.headers = status, headers

    async def write(self, data):
        self.data += data

    async def end(self):
        self.ended = True


def test_proxy_answers_503_with_retry_after_at_the_cap_and_never_touches_in_flight():
    fakes = [FakeLLM(prefill_s=0.0, decode_s=0.0), FakeLLM(prefill_s=0.2, decode_s=0.0)]
    log = io.StringIO()
    router = Router(2, "length_aware", admit={"max_in_flight_short": 1, "retry_after_s": 7})
    proxy = Proxy(router, ["http://r0", "http://r1"], [f.transport() for f in fakes], log)
    headers = [("Content-Type", "application/json")]
    first, second = Recorder(), Recorder()
    seen: dict = {}

    async def go():
        busy = asyncio.create_task(proxy.handle("POST", "/v1/chat/completions", headers, chat("a"), first))
        await asyncio.sleep(0.05)  # the first short request is in flight on replica 1
        seen["before"] = list(router.in_flight)
        await proxy.handle("POST", "/v1/chat/completions", headers, chat("b"), second)
        seen["after"] = list(router.in_flight)
        seen["served"] = list(router.served)
        await busy

    asyncio.run(go())
    assert first.status == 200 and second.status == 503 and second.ended
    assert ("retry-after", "7") in second.headers and b"overloaded" in second.data
    assert seen["before"] == seen["after"] == [0, 1]  # the rejected request never counted as in flight
    assert seen["served"] == [0, 1] and len(fakes[1].requests) == 1  # no upstream call
    assert router.in_flight == [0, 0] and router.stats()["rejected"] == 1
    lines = [json.loads(x) for x in log.getvalue().splitlines()]
    rejected = [x for x in lines if x.get("rejected")]
    assert len(rejected) == 1 and rejected[0]["status"] == 503 and rejected[0]["replica"] == 1
    assert rejected[0]["group"] == "short" and rejected[0]["in_flight"] == [0, 1]


# ---- measurement honesty: a rejected request is a FAILED request ----


def test_client_records_a_503_as_status_503_and_it_never_meets_the_slo():
    fake = FakeLLM(fail_with=503)

    async def go():
        async with httpx.AsyncClient(transport=fake.transport(), base_url="http://fake") as http:
            return await stream_chat(
                http, model="m", messages=[{"role": "user", "content": "x"}], max_tokens=3
            )

    record, _ = asyncio.run(go())
    assert record.status == "503"
    assert not m.meets(record, SLO("loose", ttft_s=1e9, tpot_s=1e9))


def test_rejects_stay_in_the_denominator_count_as_failed_and_give_the_reject_rate():
    slo = SLO("standard", ttft_s=1.0, tpot_s=0.1)
    good = RequestRecord(0.0, (0.1, 0.15, 0.2), in_tok=10)
    rejected = RequestRecord(0.0, (), in_tok=0, status="503", retry_after_s=1.0)
    timeout = RequestRecord(0.0, (), in_tok=0, status="ReadTimeout")
    s = m.summarize([good, good, rejected, timeout], [slo], window_s=1.0)
    assert (s.n, s.n_failed, s.n_rejected) == (4, 2, 1)
    assert s.reject_rate == pytest.approx(0.25)
    assert s.attainment["standard"] == pytest.approx(0.5)  # 2 of 4, NOT 2 of 3 admitted
    assert m.reject_rate([]) == 0.0
    none = m.summarize([good], [slo], window_s=1.0)
    assert (none.n_rejected, none.reject_rate) == (0, 0.0)


# ---- report: reject rate next to attainment ----


def test_report_rows_show_the_reject_rate_next_to_attainment_only_when_measured():
    old = {"users": 800, "attainment": {"standard": 0.93}, "n": 100}
    new = old | {"users": 1200, "reject_rate": 0.125, "n_rejected": 12}
    head, rows = level_rows([old, new])
    assert head[:3] == ["U", "standard", "reject rate"] and rows[1][2] == "0.125" and rows[0][2] is None
    assert "reject rate" not in level_rows([old])[0]
    reps = [new | {"seed": 1}, new | {"seed": 2, "reject_rate": 0.175}]
    head, rows = repeat_level_rows(reps)
    assert head[3] == "reject rate" and [r[3] for r in rows] == ["0.125", "0.175"]
    stats = {1200: {"standard": {"n": 2, "mean": 0.9, "sd": 0.01, "min": 0.89, "max": 0.91}}}
    head, rows = repeat_tier_rows(stats, 2, reject_stats(reps))
    assert head[4] == "reject rate" and rows[0][4] == "0.150 ± 0.035"
    assert "reject rate" not in repeat_tier_rows(stats, 2, reject_stats([old]))[0]
