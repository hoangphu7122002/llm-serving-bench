"""Paper-model prediction of concurrent users for one model on one GPU, per SLO tier.

    make predict ARGS="--model qwen3-4b --gpu L4"         (= python -m cli.predict …)
    make predict ARGS="--model qwen3-4b-fp8 --kv-dtype fp8 --in-tok 3000 --out-tok 150"

Prints one row per SLO tier (config/slo.yaml): max concurrency C and what limits it, predicted
TTFT / TPOT, time a user waits per answer R, and users U (Little's law). Optimistic by design:
datasheet peaks, no queueing, no prefill/decode interference — measurements show the gap.
"""

from __future__ import annotations

import argparse

from predict.adapters import load_gpu, load_model_spec
from predict.domain.capacity import predict_users
from shared.config import load_slos


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="qwen3-4b", help="entry in config/models.yaml")
    p.add_argument("--gpu", default="L4", help="entry in config/hardware.yaml")
    p.add_argument("--kv-dtype", default="bf16", choices=["bf16", "fp8"])
    p.add_argument("--in-tok", type=int, default=1000, help="prompt tokens per request")
    p.add_argument("--out-tok", type=int, default=250, help="output tokens per request")
    p.add_argument("--think-s", type=float, default=30.0, help="think time Z between a user's requests")
    p.add_argument("--mem-fraction", type=float, default=0.9, help="GPU memory share for weights + KV")
    a = p.parse_args()

    gpu = load_gpu(a.gpu)
    model = load_model_spec(a.model, kv_dtype=a.kv_dtype)
    slos, _ = load_slos()
    weights_gb, kv_kib = model.weight_bytes_total / 1e9, model.kv_bytes_per_token / 1024
    print(f"{a.model} (KV {a.kv_dtype}) on {a.gpu}: in {a.in_tok}, out {a.out_tok} tok, think {a.think_s:g}s")
    print(f"weights {weights_gb:.1f} GB · KV {kv_kib:.0f} KiB/token")
    print(f"{'tier':10}{'C':>6}  {'limit':6}{'TTFT':>9}{'TPOT':>9}{'R':>8}{'users':>8}")
    for slo in slos:
        u = predict_users(model, gpu, slo, a.in_tok, a.out_tok, a.think_s, a.mem_fraction)
        print(
            f"{slo.name:10}{u.concurrency.requests:>6}  {u.concurrency.limited_by:6}"
            f"{u.ttft_s * 1e3:>7.0f}ms{u.tpot_s * 1e3:>7.1f}ms{u.busy_s:>7.1f}s{u.users:>8.0f}"
        )


if __name__ == "__main__":
    main()
