"""Vision-language sidecar load (plan param VALIDATE_SIDECAR kind "vlm", note 26): requests and their verdict.

A rarely used VLM shares the LLM's GPU with the embedding sidecar. While a validate level runs, chat requests
arrive open loop (Poisson, measure/domain/embed.py poisson_times), each with ONE synthetic image and a short
text prompt, streamed so TTFT and TPOT are measured as for the LLM (measure/domain/metrics.py). Per level:
n, n_failed, TTFT / TPOT p50 / p95 of the requests SENT in the LLM's measurement window, and the share
meeting the VLM SLO (TTFT <= 2 s and TPOT <= 50 ms) against the owner's bar (>= 0.90).

The image is built in memory (stdlib zlib, no Pillow): a mosaic of 32 x 32-pixel tiles whose colours come
from a seed, so every request carries different pixels (no multimodal cache hit) at the same token count.
"""

from __future__ import annotations

import base64
import random
import struct
import zlib

from measure.domain.embed import _pct
from measure.domain.metrics import attainment, tpot, ttft
from shared.types import SLO, RequestRecord

VLM_SLO = SLO("vlm", ttft_s=2.0, tpot_s=0.050)  # owner's criterion for the rarely used vision model
VLM_PASS_SHARE = 0.90
# Qwen3-VL: patch 16 x spatial merge 2 (HF preprocessor_config.json) → one vision token per 32 x 32 px
PIXELS_PER_TOKEN = 32
TILE = 32


def image_tokens(width: int, height: int, px_per_token: int = PIXELS_PER_TOKEN) -> int:
    """Vision tokens of one width x height image (both multiples of px_per_token: the processor keeps it)."""
    if width % px_per_token or height % px_per_token:
        raise ValueError(f"image {width}x{height} is not a multiple of {px_per_token} px")
    return (width // px_per_token) * (height // px_per_token)


def mosaic_png(size_px: int, seed: int) -> bytes:
    """A size_px x size_px RGB PNG of TILE-pixel tiles in seeded colours (deterministic, ~ms to build)."""
    if size_px % TILE or size_px <= 0:
        raise ValueError(f"size_px must be a positive multiple of {TILE}, got {size_px}")
    rng = random.Random(seed)
    n = size_px // TILE
    rows = []
    for _ in range(n):  # one tile row = TILE identical scanlines (filter byte 0 + RGB pixels)
        line = b"\x00" + b"".join(bytes(rng.randrange(256) for _ in range(3)) * TILE for _ in range(n))
        rows.append(line * TILE)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", size_px, size_px, 8, 2, 0, 0, 0)  # 8-bit RGB, no interlace
    body = zlib.compress(b"".join(rows), 6)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", body) + chunk(b"IEND", b"")


def vlm_messages(text: str, png: bytes) -> list[dict]:
    """One user turn: the image as a base64 data URL in `image_url` content, then the text (OpenAI format)."""
    url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    return [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": text}],
        }
    ]


def vlm_summary(
    records: list[RequestRecord],
    window_start: float | None = None,
    window_end: float | None = None,
    slo: SLO = VLM_SLO,
    pass_share: float = VLM_PASS_SHARE,
) -> dict:
    """levels/sidecar/<stem>.vlm.json of one level. Only requests sent in [window_start, window_end) count
    (None = all). Percentiles over the ok requests; attainment over all of them (failed = missed).
    verdict: "pass" when attainment >= pass_share, "no-data" without an ok request."""
    inside = [
        r
        for r in records
        if (window_start is None or r.t_send >= window_start)
        and (window_end is None or r.t_send < window_end)
    ]
    ok = [r for r in inside if r.status == "ok" and r.token_times]
    ttfts = [ttft(r) * 1000 for r in ok]
    tpots = [t * 1000 for t in (tpot(r) for r in ok) if t is not None]
    att = attainment(inside, slo) if ok else None
    if not ok:
        verdict = "no-data"
    else:
        verdict = "pass" if att >= pass_share else "fail"
    return {
        "n": len(inside),
        "n_failed": len(inside) - len(ok),
        "ttft_p50_ms": _pct(ttfts, 0.50),
        "ttft_p95_ms": _pct(ttfts, 0.95),
        "tpot_p50_ms": _pct(tpots, 0.50),
        "tpot_p95_ms": _pct(tpots, 0.95),
        "attainment": att,
        "slo": {"ttft_s": slo.ttft_s, "tpot_s": slo.tpot_s, "pass_share": pass_share},
        "verdict": verdict,
    }
