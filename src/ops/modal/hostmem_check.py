"""Does this container really give a 64 GB pinned host pool? (pre-flight of plan one-l4-hicache-64, GPU, ~3 min)

    /opt/sglang/bin/python scripts/vendors/modal/hostmem_check.py --pin-gb 64 [--need-free-gb 90]
    modal run scripts/vendors/modal/app.py::probe --engine "" --memory-gb 128 --minutes 8 \\
        --cmd "/opt/sglang/bin/python scripts/vendors/modal/hostmem_check.py --pin-gb 64"

Prints MemTotal / MemAvailable (what the container sees), then allocates --pin-gb GB of PINNED (page-locked) host
memory in 1 GB chunks, the way SGLang's HiCache does for `--hicache-size`, and prints seconds and GB/s. Exit 0 =
visible RAM >= --need-free-gb and the pinned allocation worked; 1 = either failed (do not pay for the run).
Pure helper: parse_meminfo (tests/unit/scripts/test_hicache_hostmem.py). torch is imported only when pinning.
"""

# ruff: noqa: E501  (long comment / doc lines)

from __future__ import annotations

import argparse
import sys
import time


def parse_meminfo(text: str) -> dict[str, float]:
    """/proc/meminfo text -> {"MemTotal": GB, "MemAvailable": GB} (1 GB = 1e9 B; the file is in kB = 1024 B)."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        if key in ("MemTotal", "MemAvailable"):
            out[key] = int(rest.split()[0]) * 1024 / 1e9
    return out


def enough(mem: dict[str, float], need_free_gb: float) -> bool:
    """True when MemAvailable (else MemTotal) is at least need_free_gb."""
    seen = mem.get("MemAvailable", mem.get("MemTotal"))
    return seen is not None and seen >= need_free_gb


def pin(gb: int) -> tuple[bool, float]:
    """Allocate gb x 1 GB of pinned host memory; (ok, seconds). Freed on return."""
    import torch  # sglang venv

    t0 = time.perf_counter()
    chunks = []
    try:
        for _ in range(gb):
            chunks.append(torch.empty(1_000_000_000, dtype=torch.uint8, pin_memory=True))
    except Exception as e:  # CUDA host alloc refused / OOM-killed containers die instead: no exception then
        print(f"pinned allocation FAILED after {len(chunks)} GB: {e!r}")
        return False, time.perf_counter() - t0
    return True, time.perf_counter() - t0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--pin-gb", type=int, default=64, help="GB of pinned memory to allocate (default %(default)s)"
    )
    ap.add_argument(
        "--need-free-gb", type=float, default=90.0, help="MemAvailable needed (default %(default)s)"
    )
    a = ap.parse_args(argv)
    mem = parse_meminfo(open("/proc/meminfo").read())
    print(
        f"visible: MemTotal {mem.get('MemTotal', 0):.1f} GB, MemAvailable {mem.get('MemAvailable', 0):.1f} GB"
    )
    if not enough(mem, a.need_free_gb):
        print(f"NOT ENOUGH: need {a.need_free_gb:g} GB free")
        return 1
    ok, secs = pin(a.pin_gb)
    if not ok:
        return 1
    print(f"pinned {a.pin_gb} GB in {secs:.1f} s ({a.pin_gb / secs:.1f} GB/s): OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
