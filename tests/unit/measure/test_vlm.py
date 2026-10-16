"""VLM sidecar load (note 26): the synthetic image, the request, TTFT / TPOT stats and the SLO verdict."""

import base64
import struct
import zlib

import pytest

from measure.domain.vlm import VLM_SLO, image_tokens, mosaic_png, vlm_messages, vlm_summary
from shared.types import RequestRecord


def _png_size_and_pixels(png: bytes) -> tuple[int, int, bytes]:
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    w, h, depth, colour = struct.unpack(">IIBB", png[16:26])
    assert (png[12:16], depth, colour) == (b"IHDR", 8, 2)  # 8-bit RGB
    idat_len = struct.unpack(">I", png[33:37])[0]
    assert png[37:41] == b"IDAT" and png.endswith(b"IEND\xaeB`\x82")
    return w, h, zlib.decompress(png[41 : 41 + idat_len])


def test_mosaic_png_is_a_valid_seeded_rgb_image_of_the_asked_size():
    png = mosaic_png(1024, seed=7)
    w, h, raw = _png_size_and_pixels(png)
    assert (w, h) == (1024, 1024) and len(raw) == 1024 * (1 + 3 * 1024)  # filter byte + RGB per row
    assert png == mosaic_png(1024, seed=7) and png != mosaic_png(1024, seed=8)  # deterministic, distinct
    assert len(png) < 200_000  # flat tiles compress: the data URL stays small
    with pytest.raises(ValueError):
        mosaic_png(1000, seed=1)


def test_a_1024_px_image_is_about_1000_image_tokens_for_qwen3_vl():
    assert image_tokens(1024, 1024) == 1024  # 32 px per token (patch 16 x merge 2)
    assert image_tokens(64, 96) == 6
    with pytest.raises(ValueError):
        image_tokens(1000, 1000)


def test_the_request_has_one_image_as_a_base64_data_url_then_the_text():
    png = mosaic_png(64, seed=1)
    (msg,) = vlm_messages("describe it", png)
    image, text = msg["content"]
    assert (
        msg["role"] == "user"
        and image["type"] == "image_url"
        and text == {"type": "text", "text": "describe it"}
    )
    head, b64 = image["image_url"]["url"].split(",", 1)
    assert head == "data:image/png;base64" and base64.b64decode(b64) == png
    assert sum(p["type"] == "image_url" for p in msg["content"]) == 1


def _rec(t_send, ttft_s, tpot_s, n=10, status="ok"):
    times = tuple(t_send + ttft_s + i * tpot_s for i in range(n)) if status == "ok" else ()
    return RequestRecord(t_send, times, in_tok=0, status=status)


def test_summary_ttft_tpot_percentiles_and_a_pass():
    recs = [_rec(i, 0.5, 0.02) for i in range(20)]
    s = vlm_summary(recs)
    assert (s["n"], s["n_failed"], s["attainment"], s["verdict"]) == (20, 0, 1.0, "pass")
    assert s["ttft_p95_ms"] == pytest.approx(500) and s["tpot_p50_ms"] == pytest.approx(20)
    assert s["slo"] == {"ttft_s": VLM_SLO.ttft_s, "tpot_s": 0.05, "pass_share": 0.9}


def test_slow_or_failed_requests_count_against_the_share_and_the_window_cuts():
    recs = [_rec(i, 0.5, 0.02) for i in range(8)] + [_rec(8, 3.0, 0.02), _rec(9, 0, 0, status="503")]
    s = vlm_summary(recs)
    assert (s["n"], s["n_failed"], s["attainment"], s["verdict"]) == (10, 1, 0.8, "fail")
    assert vlm_summary(recs, window_start=0, window_end=8)["verdict"] == "pass"  # the 2 misses sent at 8, 9
    assert vlm_summary([_rec(0, 0, 0, status="503")])["verdict"] == "no-data"
    assert vlm_summary([])["attainment"] is None


# ---- VLM pool: workload class `vlm`, the users themselves send images (note 28) ----


class _Words:
    def message(self, kind, n_tok, rng):
        rng.random()  # consumes the rng like PromptBuilder does
        return " ".join([kind] * n_tok)


def test_image_prompts_build_one_image_plus_text_for_class_vlm():
    import random

    from measure.domain.vlm import ImagePrompts

    image, text = ImagePrompts(_Words(), image_px=64).message("vlm", 5, random.Random(1))
    assert image["type"] == "image_url" and text == {"type": "text", "text": "chat chat chat chat chat"}
    png = base64.b64decode(image["image_url"]["url"].removeprefix("data:image/png;base64,"))
    assert _png_size_and_pixels(png)[:2] == (64, 64)


def test_image_prompts_are_deterministic_per_seed_and_new_per_request():
    import random

    from measure.domain.vlm import ImagePrompts

    p = ImagePrompts(_Words(), image_px=64)
    a, b = random.Random(7), random.Random(7)
    first = [p.message("vlm", 3, a)[0]["image_url"]["url"] for _ in range(3)]
    again = [p.message("vlm", 3, b)[0]["image_url"]["url"] for _ in range(3)]
    assert first == again and len(set(first)) == 3


def test_image_prompts_leave_every_text_class_and_its_rng_use_unchanged():
    import random

    from measure.domain.vlm import ImagePrompts

    a, b = random.Random(3), random.Random(3)
    for kind in ("chat", "rag", "code"):
        assert ImagePrompts(_Words()).message(kind, 4, a) == _Words().message(kind, 4, b)
    assert a.random() == b.random()


def test_users_of_an_image_workload_send_one_single_turn_image_request_per_visit():
    import asyncio
    import time

    from measure.domain.users import run_users
    from measure.domain.vlm import ImagePrompts
    from workload.spec.domain.spec import WorkloadSpec

    spec = WorkloadSpec.from_yaml(
        "name: v\nclasses:\n  vlm: {share: 1.0, first_tok: 6, out_tok: 300, turns: 1}\nturns: 1\n"
        "think: {fixed_s: 0.01}\n"
    )
    sent = []

    async def send(messages, max_tokens, adapter):
        sent.append((list(messages), max_tokens))  # the loop appends the answer to the same list
        t = time.perf_counter()
        return RequestRecord(t, (t, t + 0.01), in_tok=0, status="ok"), "a"

    recs = asyncio.run(
        run_users(2, spec, ImagePrompts(_Words(), image_px=64), send, 0.0, 0.1, start_spread_s=0.0)
    )
    assert sent and all(len(m) == 1 and m[0]["role"] == "user" for m, _ in sent)  # no history
    assert all([p["type"] for p in m[0]["content"]] == ["image_url", "text"] for m, _ in sent)
    assert {mt for _, mt in sent} == {300}
    assert {(r.klass, r.turn, r.out_tok, r.in_tok) for r in recs} == {("vlm", 0, 300, 6)}
