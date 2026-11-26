"""Paper-model prediction of concurrent users for one model on one GPU, per SLO tier.

    make predict ARGS="--model qwen3-4b --gpu L4"         (= python -m cli.predict …)
    make predict ARGS="--model qwen3-4b-fp8 --kv-dtype fp8 --in-tok 3000 --out-tok 150"

Prints one row per SLO tier (configs/slo.yaml): max concurrency C and what limits it, predicted
TTFT / TPOT, time a user waits per answer R, and users U (Little's law). Optimistic by design:
datasheet peaks, no queueing, no prefill/decode interference — measurements show the gap (docs/notes/12).
--prefill-eff / --decode-overhead-ms apply the two numbers measured on the L4 (still no queueing).
"""

from __future__ import annotations

import argparse

from predict.adapters import load_gpu, load_model_spec
from predict.domain.capacity import predict_users
from shared.config import load_slos


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="qwen3-4b", help="entry in configs/models.yaml")
    p.add_argument("--gpu", default="L4", help="entry in configs/hardware.yaml")
    p.add_argument("--kv-dtype", default="bf16", choices=["bf16", "fp8"])
    p.add_argument("--in-tok", type=int, default=1000, help="prompt tokens per request")
    p.add_argument("--out-tok", type=int, default=250, help="output tokens per request")
    p.add_argument("--think-s", type=float, default=30.0, help="think time Z between a user's requests")
    p.add_argument("--mem-fraction", type=float, default=0.9, help="GPU memory share for weights + KV")
    p.add_argument("--tp", type=int, default=1, help="tensor-parallel GPUs per engine (e.g. 2 for 30B-A3B)")
    p.add_argument(
        "--prefill-eff", type=float, default=1.0, help="share of peak FLOP/s prefill reaches (measured ~0.17)"
    )
    p.add_argument(
        "--decode-overhead-ms", type=float, default=0.0, help="fixed ms per decode step (measured ~7.8 on L4)"
    )
    a = p.parse_args()

    gpu = load_gpu(a.gpu).calibrated(a.prefill_eff, a.decode_overhead_ms / 1e3)
    model = load_model_spec(a.model, kv_dtype=a.kv_dtype)
    slos, _ = load_slos()
    weights_gb, kv_kib = model.weight_bytes_total / 1e9, model.kv_bytes_per_token / 1024
    gpus = f"{a.tp} × {a.gpu}" if a.tp > 1 else a.gpu
    print(f"{a.model} (KV {a.kv_dtype}) on {gpus}: in {a.in_tok}, out {a.out_tok} tok, think {a.think_s:g}s")
    print(f"weights {weights_gb:.1f} GB · KV {kv_kib:.0f} KiB/token")
    if model.experts:
        gb = [model.weight_bytes_read(b) / 1e9 for b in (1, 16)]
        print(
            f"MoE: {model.experts} experts, {model.experts_per_tok}/token"
            f" · active {model.active_params / 1e9:.2f} B"
            f" · weights read per step at batch 1 / 16: {gb[0]:.1f} / {gb[1]:.1f} GB (all GPUs)"
        )
    print(f"{'tier':10}{'C':>6}  {'limit':6}{'TTFT':>9}{'TPOT':>9}{'R':>8}{'users':>8}")
    for slo in slos:
        u = predict_users(model, gpu, slo, a.in_tok, a.out_tok, a.think_s, a.mem_fraction, a.tp)
        print(
            f"{slo.name:10}{u.concurrency.requests:>6}  {u.concurrency.limited_by:6}"
            f"{u.ttft_s * 1e3:>7.0f}ms{u.tpot_s * 1e3:>7.1f}ms{u.busy_s:>7.1f}s{u.users:>8.0f}"
        )


if __name__ == "__main__":
    main()
