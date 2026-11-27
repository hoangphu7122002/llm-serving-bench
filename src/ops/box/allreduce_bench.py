"""NCCL all_reduce latency and bus bandwidth between the GPUs of one machine (plan l40s-box-tp2-pcie, 40i).

    torchrun --standalone --nproc-per-node 2 src/ops/box/allreduce_bench.py --out RUN/allreduce/allreduce.csv
    # on the box: "$ENGINE_PYTHON" -m torch.distributed.run ... (the SGLang venv's torch + NCCL = TP=2's)
    # laptop rehearsal: add --cpu (gloo on CPU, eager only, sizes <= 1 MiB)

Why: the slide says SGLang TP=2 on the box (PCIe PHB, no NVLink, no P2P) is slow because of the
all-reduce; this measures what one all-reduce costs at the sizes TP=2 sends. Qwen3-4B, bf16, hidden
2560: one decode step at batch b all-reduces [b, 2560] twice per layer (after attention o_proj and
after the MLP down_proj), 36 layers = 72 per step; a prefill chunk of c tokens all-reduces [c, 2560].
No docker, no nccl-tests image (box disk budget).

Sizes: powers of two 8 KiB ... 64 MiB (label `sweep`) + decode b = 1 ... 256 (`decode_b<b>`) + prefill
chunks 256 (the plan's chunked-prefill-size) and 2048 (`prefill_c<c>`); a size in two sets keeps both
labels (`decode_b2+sweep`). Per size: warm-up calls, then `iterations(bytes)` timed calls between CUDA
events; latency = the slowest rank's mean (as nccl-tests). Modes: `eager` (one launch per call) and
`graph` (the calls captured in one CUDA graph, as SGLang's decode runs; skipped with a log line if
capture fails on this torch / NCCL).

Output (rank 0, one row per mode x size, written as it goes): CSV with COLUMNS: lat_us,
algbw_gbps = bytes / t, busbw_gbps = algbw * 2 (n - 1) / n (nccl-tests), and on decode rows
decode_step_ms = 2 * layers * lat_us (the all-reduce cost of one decode step; divided by the TPOT of
the validate-* arms = the all-reduce share). NCCL_DEBUG=INFO (set by the allreduce step) logs the
transport NCCL picked (SHM / P2P / NET). Pure helpers (message_sizes, bandwidth_gbps, iterations,
decode_step_ms, row, csv_writer): tests in tests/unit/scripts/test_allreduce_bench.py.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path
from typing import TextIO

KIB, MIB = 1024, 1024 * 1024
SWEEP_LO, SWEEP_HI = 8 * KIB, 64 * MIB
DECODE_BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
PREFILL_CHUNKS = (256, 2048)
WARMUP_ITERS = 20
MIN_ITERS, MAX_ITERS = 20, 1000
BYTES_PER_SIZE = 2 * 1024 * MIB  # timed bytes per size: ~2 GiB (a 64 MiB message: 32 calls)
GRAPH_MAX_CALLS = 200  # calls captured in one CUDA graph (graph memory stays small)
COLUMNS = (
    "mode", "label", "bytes", "numel", "world", "iters",
    "lat_us", "algbw_gbps", "busbw_gbps", "decode_step_ms",
)  # fmt: skip


def message_sizes(
    hidden: int = 2560,
    dtype_bytes: int = 2,
    batches: tuple[int, ...] = DECODE_BATCHES,
    chunks: tuple[int, ...] = PREFILL_CHUNKS,
    lo: int = SWEEP_LO,
    hi: int = SWEEP_HI,
) -> list[dict]:
    """[{label, bytes}] ascending, each size once; a size in several sets joins their labels with '+'."""
    labels: dict[int, list[str]] = {}
    for b in batches:
        labels.setdefault(b * hidden * dtype_bytes, []).append(f"decode_b{b}")
    for c in chunks:
        labels.setdefault(c * hidden * dtype_bytes, []).append(f"prefill_c{c}")
    n = lo
    while n <= hi:
        labels.setdefault(n, []).append("sweep")
        n *= 2
    return [{"label": "+".join(labels[n]), "bytes": n} for n in sorted(labels)]


def bandwidth_gbps(nbytes: int, seconds: float, world: int) -> tuple[float, float]:
    """(algbw, busbw) in GB/s (1e9), nccl-tests definitions for all_reduce."""
    alg = nbytes / seconds / 1e9
    return alg, alg * 2 * (world - 1) / world


def iterations(nbytes: int) -> int:
    """Timed calls for one size: ~BYTES_PER_SIZE in total, within [MIN_ITERS, MAX_ITERS]."""
    return max(MIN_ITERS, min(MAX_ITERS, BYTES_PER_SIZE // max(nbytes, 1)))


def decode_step_ms(lat_us: float, layers: int) -> float:
    """All-reduce time of one TP decode step: two all-reduces per layer."""
    return 2 * layers * lat_us / 1000


def row(
    mode: str, size: dict, lat_us: float, world: int, iters: int, layers: int, dtype_bytes: int = 2
) -> dict:
    alg, bus = bandwidth_gbps(size["bytes"], lat_us / 1e6, world)
    step = f"{decode_step_ms(lat_us, layers):.4f}" if "decode" in size["label"] else ""
    return {
        "mode": mode, "label": size["label"], "bytes": size["bytes"], "numel": size["bytes"] // dtype_bytes,
        "world": world, "iters": iters, "lat_us": f"{lat_us:.2f}", "algbw_gbps": f"{alg:.3f}",
        "busbw_gbps": f"{bus:.3f}", "decode_step_ms": step,
    }  # fmt: skip


def csv_writer(f: TextIO) -> csv.DictWriter:
    w = csv.DictWriter(f, fieldnames=COLUMNS)
    w.writeheader()
    return w


# ---- I/O: torch.distributed (imported in main, so the pure helpers above need no torch) ----------
def _time_eager(dist, torch, x, iters: int, cuda: bool) -> float:
    """Mean seconds per all_reduce on this rank (CUDA events; wall clock on the CPU rehearsal)."""
    for _ in range(WARMUP_ITERS):
        dist.all_reduce(x)
    if cuda:
        torch.cuda.synchronize()
    dist.barrier()
    if not cuda:
        t0 = time.perf_counter()
        for _ in range(iters):
            dist.all_reduce(x)
        return (time.perf_counter() - t0) / iters
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        dist.all_reduce(x)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 1000 / iters


def _time_graph(dist, torch, x, iters: int) -> tuple[float, int]:
    """(mean seconds per all_reduce, timed calls) with GRAPH_MAX_CALLS calls captured in one CUDA graph."""
    calls = min(iters, GRAPH_MAX_CALLS)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            dist.all_reduce(x)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(calls):
            dist.all_reduce(x)
    g.replay()
    torch.cuda.synchronize()
    dist.barrier()
    reps = max(1, iters // calls)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        g.replay()
    end.record()
    end.synchronize()
    del g
    return start.elapsed_time(end) / 1000 / (reps * calls), reps * calls


def _slowest(dist, torch, seconds: float, device: str) -> float:
    t = torch.tensor([seconds], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="CSV path (rank 0 writes it)")
    ap.add_argument("--hidden", type=int, default=2560, help="model hidden size (Qwen3-4B: 2560)")
    ap.add_argument("--layers", type=int, default=36, help="decoder layers (Qwen3-4B: 36)")
    ap.add_argument("--modes", default="eager,graph", help="comma list of eager | graph")
    ap.add_argument(
        "--cpu", action="store_true", help="laptop rehearsal: gloo on CPU, eager only, sizes <= 1 MiB"
    )
    a = ap.parse_args()

    import torch
    import torch.distributed as dist

    cuda = not a.cpu
    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = f"cuda:{local}" if cuda else "cpu"
    if cuda:
        torch.cuda.set_device(local)
        try:  # device_id (torch >= 2.3) binds the group to this GPU (no barrier warning)
            dist.init_process_group("nccl", device_id=torch.device(device))
        except TypeError:
            dist.init_process_group("nccl")
    else:
        dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    sizes = message_sizes(hidden=a.hidden, hi=SWEEP_HI if cuda else MIB)
    sizes = [s for s in sizes if cuda or s["bytes"] <= MIB]
    modes = [m.strip() for m in a.modes.split(",") if m.strip() and (cuda or m.strip() == "eager")]
    if rank == 0:
        nccl = ".".join(map(str, torch.cuda.nccl.version())) if cuda else "- (gloo, cpu)"
        print(f"torch {torch.__version__} nccl {nccl} world {world}")
        for i in range(torch.cuda.device_count() if cuda else 0):
            print(f"cuda:{i} {torch.cuda.get_device_name(i)}")
        a.out.parent.mkdir(parents=True, exist_ok=True)
    f = a.out.open("w", newline="") if rank == 0 else None
    w = csv_writer(f) if f else None
    big = torch.zeros(MIB // 2, dtype=torch.bfloat16, device=device)  # global warm-up: NCCL setup, clocks up
    for _ in range(50):
        dist.all_reduce(big)
    if cuda:
        torch.cuda.synchronize()
    del big
    for mode in modes:
        for size in sizes:
            x = torch.zeros(size["bytes"] // 2, dtype=torch.bfloat16, device=device)
            iters = iterations(size["bytes"])
            try:
                if mode == "graph":
                    sec, iters = _time_graph(dist, torch, x, iters)
                else:
                    sec = _time_eager(dist, torch, x, iters, cuda)
            except Exception as e:  # graph capture unsupported here: say so, keep the eager rows
                if rank == 0:
                    print(f"{mode} mode failed at {size['bytes']} B: {type(e).__name__}: {e}; mode skipped")
                break
            r = row(mode, size, _slowest(dist, torch, sec, device) * 1e6, world, iters, a.layers)
            if w:
                w.writerow(r)
                f.flush()
                lat, bus = r["lat_us"], r["busbw_gbps"]
                print(f"{mode:5} {r['label']:22} {r['bytes']:>10} B  {lat:>9} us  busbw {bus} GB/s")
            del x
    if f:
        f.close()
        print(f"wrote {a.out}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
