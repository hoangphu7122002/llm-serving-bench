"""GPU0 <-> GPU1 link probe for plan dynamo-a100 (step topo; runbook docs/ops/plans/dynamo-a100.md). Prints LINK <json>.

    python scripts/vendors/dynamo/link_probe.py [--gib 1] [--nixl]

1. torch: can_device_access_peer both ways, copy bandwidth GPU0 -> GPU1 and back (GB/s, best of 5 copies of --gib GiB).
   NVLink on an A100 SXM board moves well over 100 GB/s per direction; PCIe 4.0 x16 at most ~25 GB/s. The topo step
   uses this number only when `nvidia-smi topo -m` and `nvidia-smi nvlink -s` say nothing (gVisor: note 19 saw
   "Failed to run topology matrix" on Modal L4).
2. --nixl: one NIXL WRITE of a GPU1 buffer into a GPU0 buffer between two agents (UCX backend) in this process: the
   start-up path that died on Modal L4 (`UCX ERROR scandir(/sys/class/net)`, note 19 section 10). NIXL Python API
   names (nixl_agent, nixl_agent_config, register_memory, get_xfer_descs, get_agent_metadata, add_remote_agent,
   initialize_xfer, transfer, check_xfer_state) are from the NIXL examples, UNVERIFIED against nixl 1.4.1: any
   exception is the result ("nixl": {"ok": false, "error": ...}), never a crash of the probe.
Needs torch (the Dynamo venv has it). Never raises: every failure is a field of the JSON line.
"""

# ruff: noqa: E501  (docstring lines)
from __future__ import annotations

import argparse
import json
import time


def copy_gbps(src: int, dst: int, gib: float) -> float:
    import torch

    n = int(gib * (1 << 30))
    a = torch.empty(n, dtype=torch.uint8, device=f"cuda:{src}")
    b = torch.empty(n, dtype=torch.uint8, device=f"cuda:{dst}")
    b.copy_(a)  # warm-up (peer mapping)
    torch.cuda.synchronize(src)
    torch.cuda.synchronize(dst)
    best = float("inf")
    for _ in range(5):
        t0 = time.perf_counter()
        b.copy_(a)
        torch.cuda.synchronize(src)
        torch.cuda.synchronize(dst)
        best = min(best, time.perf_counter() - t0)
    return round(n / best / 1e9, 1)


def nixl_write(gib: float) -> dict:
    import torch
    from nixl._api import nixl_agent, nixl_agent_config

    n = int(gib * (1 << 30))
    dst = torch.zeros(n, dtype=torch.uint8, device="cuda:0")  # the decode side receives
    src = torch.ones(n, dtype=torch.uint8, device="cuda:1")  # the prefill side writes
    cfg = nixl_agent_config(backends=["UCX"])
    target, initiator = nixl_agent("target", cfg), nixl_agent("initiator", cfg)
    target.register_memory([dst])
    initiator.register_memory([src])
    remote = initiator.add_remote_agent(target.get_agent_metadata())
    handle = initiator.initialize_xfer(
        "WRITE", initiator.get_xfer_descs([src]), target.get_xfer_descs([dst]), remote, b"probe"
    )
    t0 = time.perf_counter()
    initiator.transfer(handle)
    while (state := initiator.check_xfer_state(handle)) not in ("DONE", "ERR"):
        if time.perf_counter() - t0 > 60:
            return {"ok": False, "error": "transfer not done after 60 s"}
    secs = time.perf_counter() - t0
    torch.cuda.synchronize(0)
    ok = state == "DONE" and bool(dst[-1].item() == 1)
    return {"ok": ok, "state": state, "gb": round(n / 1e9, 2), "gbps": round(n / secs / 1e9, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gib", type=float, default=1.0)
    ap.add_argument("--nixl", action="store_true", help="also one NIXL (UCX) WRITE GPU1 -> GPU0")
    a = ap.parse_args()
    out: dict = {}
    try:
        import torch

        out["gpus"] = torch.cuda.device_count()
        out["names"] = [torch.cuda.get_device_name(i) for i in range(out["gpus"])]
        if out["gpus"] >= 2:
            out["peer_access"] = {
                "0->1": torch.cuda.can_device_access_peer(0, 1),
                "1->0": torch.cuda.can_device_access_peer(1, 0),
            }
            out["p2p_gbps"] = {"0->1": copy_gbps(0, 1, a.gib), "1->0": copy_gbps(1, 0, a.gib)}
    except Exception as e:  # noqa: BLE001 — the probe reports, never crashes
        out["torch_error"] = f"{type(e).__name__}: {e}"[:400]
    if a.nixl:
        try:
            out["nixl"] = nixl_write(a.gib)
        except Exception as e:  # noqa: BLE001
            out["nixl"] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:400]}
    print("LINK " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
