"""A user backs off after a failed turn (Retry-After, else think time) instead of retrying at once."""

import asyncio
import hashlib
import random
from pathlib import Path

import httpx
import pytest
from fake_llm import FakeLLM

import measure.domain.users as users
from measure.adapters.client import retry_after_s, stream_chat
from measure.domain.users import failure_backoff_s, run_users
from shared.types import RequestRecord
from workload.spec.domain.spec import WorkloadSpec

ROOT = Path(__file__).resolve().parents[3]


class WordPrompts:
    def message(self, kind, n_tok, rng):
        return f"{kind}-{n_tok}-{rng.random():.6f}"


def spec(think_s: float) -> WorkloadSpec:
    return WorkloadSpec.from_yaml(f"""
name: t
classes:
  chat: {{share: 1.0, first_tok: 5, followup_tok: 3, out_tok: 4}}
turns: 3
think: {{fixed_s: {think_s}}}
""")


def run(send, workload, measure_s):
    return asyncio.run(run_users(1, workload, WordPrompts(), send, 0.0, measure_s, start_spread_s=0.0))


def test_backoff_is_retry_after_when_given_else_the_think_time():
    assert failure_backoff_s(RequestRecord(0.0, (), 0, status="503", retry_after_s=2.0), 30.0) == 2.0
    assert failure_backoff_s(RequestRecord(0.0, (), 0, status="503", retry_after_s=0.0), 30.0) == 0.0
    assert failure_backoff_s(RequestRecord(0.0, (), 0, status="timeout"), 30.0) == 30.0


@pytest.mark.parametrize(
    ("header", "want"), [(None, -1.0), ("3", 3.0), ("0.5", 0.5), ("-1", -1.0), ("soon", -1.0)]
)
def test_retry_after_header_parsing(header, want):
    assert retry_after_s(header) == want


def test_client_records_the_status_and_retry_after_of_a_refused_request():
    transport = httpx.MockTransport(lambda req: httpx.Response(503, headers={"Retry-After": "2"}, json={}))

    async def go():
        async with httpx.AsyncClient(transport=transport, base_url="http://fake") as http:
            return await stream_chat(
                http, model="m", messages=[{"role": "user", "content": "x"}], max_tokens=4
            )

    record, answer = asyncio.run(go())
    assert (record.status, record.retry_after_s, answer) == ("503", 2.0, "")


def test_a_failing_server_is_not_flooded_the_user_waits_the_think_time():
    fake = FakeLLM(fail_with=503)

    async def go():
        async with httpx.AsyncClient(transport=fake.transport(), base_url="http://fake") as http:

            async def send(messages, max_tokens, adapter):
                return await stream_chat(http, model="m", messages=messages, max_tokens=max_tokens)

            return await run_users(1, spec(0.1), WordPrompts(), send, 0.0, 0.35, start_spread_s=0.0)

    recs = asyncio.run(go())
    assert all(r.status == "503" for r in recs)
    assert 2 <= len(fake.requests) <= 5  # ~one per 0.1 s; without the backoff: thousands
    sends = sorted(r.t_send for r in recs)
    assert all(b - a == pytest.approx(0.1, abs=0.04) for a, b in zip(sends, sends[1:], strict=False))


def test_retry_after_replaces_the_think_time():
    async def send(messages, max_tokens, adapter):
        return RequestRecord(0.0, (), 0, status="503", retry_after_s=0.05), ""

    sent: list[float] = []

    async def timed(messages, max_tokens, adapter):
        sent.append(asyncio.get_running_loop().time())
        return await send(messages, max_tokens, adapter)

    run(timed, spec(30.0), 0.3)  # think 30 s: only Retry-After lets the user come back inside 0.3 s
    gaps = [b - a for a, b in zip(sent, sent[1:], strict=False)]
    assert 3 <= len(sent) <= 8 and all(g == pytest.approx(0.05, abs=0.03) for g in gaps)


def _trace(seed: int, n_sends: int = 60) -> tuple[str, int]:
    """Digest of what one user sends and every wait it makes, on the real mix, with a server that never fails.

    asyncio.wait_for is replaced by a recorder (no real sleeping) so the trace is exact."""
    workload = WorkloadSpec.from_yaml((ROOT / "workloads/specs/assistant-mix.yaml").read_text())
    waits: list[float] = []
    out: list[RequestRecord] = []
    stop = asyncio.Event()
    calls = [0]

    async def fake_wait_for(aw, timeout):
        aw.close()
        if stop.is_set():
            return True
        waits.append(round(timeout, 9))
        raise TimeoutError

    async def send(messages, max_tokens, adapter):
        calls[0] += 1
        if calls[0] >= n_sends:
            stop.set()
        return RequestRecord(0.0, (), 0), "ans"

    orig = users.asyncio.wait_for
    users.asyncio.wait_for = fake_wait_for
    try:
        lora = {"n": 3, "dist": "zipf"}
        asyncio.run(users._user(0, workload, WordPrompts(), send, random.Random(seed), 0.5, stop, out, lora))
    finally:
        users.asyncio.wait_for = orig
    rows = [(r.klass, r.turn, r.out_tok, r.in_tok, r.prompt_sha, r.adapter, r.status) for r in out]
    return hashlib.sha1(repr((rows, waits)).encode()).hexdigest(), len(rows)


@pytest.mark.parametrize(
    ("seed", "digest"),
    [(7, "3096a0901b84616c6b228839ddc4e212b82531be"), (3, "f200674afcea2dd1d7422dfc08a7c774756a8251")],
)
def test_without_failures_the_user_behaves_exactly_as_before_the_backoff(seed, digest):
    # digests recorded on main before the backoff existed (commit e50b3f8): n_failed == 0 runs are unchanged
    assert _trace(seed) == (digest, 60)
