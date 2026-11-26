import asyncio
import importlib.util
import json
from pathlib import Path

import httpx

SCRIPT = Path(__file__).parents[4] / "scripts" / "serve" / "slo_check.py"
spec = importlib.util.spec_from_file_location("slo_check", SCRIPT)
slo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(slo)

S = slo.Sample


def test_percentile_interpolates():
    assert slo.percentile([], 0.5) is None
    assert slo.percentile([1, 2, 3, 4], 0.5) == 2.5
    assert slo.percentile([1, 2, 3, 4, 5], 0.95) == 4.8
    assert slo.percentile([7], 0.95) == 7


def test_attainment_counts_failures_as_misses():
    ss = [
        S(0, 200, ttft=0.3, tpot=0.02),  # all tiers
        S(0, 200, ttft=0.8, tpot=0.04),  # standard, relaxed
        S(0, 200, ttft=1.5, tpot=0.09),  # relaxed
        S(0, 200, ttft=0.2, tpot=None),  # one chunk: TTFT only, all tiers
        S(0, 429),  # miss everywhere
        S(0, 0),  # timeout: miss
    ]
    assert slo.attainment(ss) == {"strict": 2 / 6, "standard": 3 / 6, "relaxed": 4 / 6}
    assert slo.attainment([]) == {"strict": 0.0, "standard": 0.0, "relaxed": 0.0}


def test_workload_is_seeded_and_capped():
    a = slo.Workload(slo.SPEC, 1, 3000, 256)
    b = slo.Workload(slo.SPEC, 1, 3000, 256)
    ds = [a.draw() for _ in range(200)]
    assert ds == [b.draw() for _ in range(200)]
    assert all(1 <= i <= 3000 and 1 <= o <= 256 for i, o in ds)


def sse(n: int) -> bytes:
    evs = [{"choices": [{"delta": {"content": f"w{i}"}}]} for i in range(n)]
    return ("".join(f"data: {json.dumps(e)}\n\n" for e in evs) + "data: [DONE]\n\n").encode()


def args():
    return slo.parse_args(
        ["http://gw", "--think-s", "0.05", "--think-fixed", "--warmup-s", "0.1", "--duration-s", "0.6"]
        + ["--metrics-every-s", "0.1", "--timeout-s", "2"]
    )


async def run(handler, users):
    a = args()
    wl = slo.Workload(Path(a.spec), 0, 50, 8)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
        return await slo.run_level(c, a, users, wl)


def test_closed_loop_with_fake_gateway():
    async def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/metrics":
            return httpx.Response(200, text='pool_in_flight{pool="p"} 3\npool_capacity{pool="p"} 8\n')
        assert json.loads(req.content)["stream"] is True
        assert req.headers["authorization"] == "Bearer sk-dev-sales"
        await asyncio.sleep(0.05)
        return httpx.Response(200, content=sse(4))

    r = asyncio.run(run(handler, 4))
    assert r["n"] > 4 and r["failed"] == 0
    assert r["att"]["relaxed"] == 1.0 and all(r["pass"].values())
    assert 1 <= r["peak"] <= 4
    assert (r["gw_in_flight"], r["gw_capacity"]) == (3, 8)
    # Little: U*R/(R+Z) with R~0.05, Z=0.05 is ~2; the measured mean is the same order
    assert 0.5 * r["little"] <= r["mean_conc"] <= 1.5 * r["little"] + 0.5


def test_failures_are_counted_and_miss():
    async def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/metrics":
            return httpx.Response(200, text="")
        return httpx.Response(429, json={"error": "no"})

    r = asyncio.run(run(handler, 2))
    assert r["n"] > 0 and r["failed"] == r["n"] == r["n429"] and r["n503"] == 0
    assert r["att"]["relaxed"] == 0.0 and not any(r["pass"].values())
    assert r["ttft_p50"] is None


def test_render_has_a_row_per_level():
    row = slo.summarize(slo.Level(3, [S(0, 200, ttft=0.1, tpot=0.01, end=0.5)]), 1.0)
    out = slo.render([row], args())
    assert "| 3 | 1 | 0 |" in out and "PASS" in out
