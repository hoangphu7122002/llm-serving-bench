"""GPU link probe (pd-debug-vllm): peer access, copy GB/s, CUDA IPC. Prints PROBE <json>."""
import json, time

out = {}


def bw(fn, size, reps=5):
    import torch
    fn()
    torch.cuda.synchronize(0); torch.cuda.synchronize(1)
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize(0); torch.cuda.synchronize(1)
    return round(size * reps / (time.perf_counter() - t) / 1e9, 2)


def child(q, r):
    try:
        import torch
        t = q.get(timeout=60)  # a cuda:0 tensor opened through a CUDA IPC handle (NIXL cuda_ipc needs this)
        same = int(t.sum().item()) == 7 * (1 << 20)
        cross = int(t.to("cuda:1").sum().item()) == 7 * (1 << 20)
        r.put({"ok": same and cross, "same_device_read": same, "copy_to_gpu1": cross})
    except Exception as e:
        r.put({"ok": False, "error": f"{type(e).__name__}: {e}"[:500]})


def main():
    import importlib.metadata as m
    import torch
    out["torch"], out["cuda"] = torch.__version__, torch.version.cuda
    out["devices"] = torch.cuda.device_count()
    pkgs = ("nixl", "nixl-cu13", "nixl-cu12", "mooncake-transfer-engine-cuda13", "mooncake-transfer-engine")
    for p in pkgs:
        try:
            out.setdefault("packages", {})[p] = m.version(p)
        except m.PackageNotFoundError:
            pass
    if out["devices"] < 2:
        return
    out["can_access_peer_0_1"] = torch.cuda.can_device_access_peer(0, 1)
    out["can_access_peer_1_0"] = torch.cuda.can_device_access_peer(1, 0)
    size = 256 << 20
    x = torch.ones(size, dtype=torch.uint8, device="cuda:0")
    y = torch.empty(size, dtype=torch.uint8, device="cuda:1")
    h = torch.empty(size, dtype=torch.uint8, pin_memory=True)
    out["gpu0_to_gpu1_GBps"] = bw(lambda: y.copy_(x), size)
    out["gpu0_to_host_GBps"] = bw(lambda: h.copy_(x), size)
    out["host_to_gpu1_GBps"] = bw(lambda: y.copy_(h), size)
    ctx = torch.multiprocessing.get_context("spawn")
    q, r = ctx.Queue(), ctx.Queue()
    p = ctx.Process(target=child, args=(q, r))
    p.start()
    t = torch.full((1 << 20,), 7, dtype=torch.uint8, device="cuda:0")
    q.put(t)
    try:
        out["cuda_ipc"] = r.get(timeout=90)
    except Exception as e:
        out["cuda_ipc"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    p.join(10)
    if p.is_alive():
        p.kill()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"[:800]
    print("PROBE " + json.dumps(out), flush=True)
