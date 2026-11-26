"""Build the Lambda packages locally and check their size. Nothing is uploaded or created on AWS.

    python src/ops/serve/aws/build.py [--out build/aws] [--arch x86_64|arm64]

  app.zip          src/serve/ as the package `serve` at the root (the same code the Compose stack runs) + the
                   two run scripts the Web Adapter starts; settings come from a config layer Terraform renders
                   (not from here)
  deps-web.zip     layer for the gateway and the Batch API: fastapi, uvicorn, httpx, pyyaml, multipart,
                   prometheus-client
  deps-scaler.zip  layer for the scaler: the Modal SDK + pyyaml + fastapi, uvicorn (the module imports them)
boto3 is not packaged: the Python runtime has it. Wheels are fetched for the Lambda platform (manylinux,
Python 3.12), not for this machine. A function must stay under 250 MB unzipped, layers included.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]  # the repo: src/ops/serve/aws/build.py
LIMIT_MB = 250
LAYERS = {
    "deps-web": [
        "fastapi>=0.115",
        "uvicorn>=0.30",
        "httpx>=0.27",
        "pyyaml>=6",
        "python-multipart>=0.0.9",
        "prometheus-client>=0.20",
    ],
    "deps-scaler": ["modal==1.6.1", "pyyaml>=6", "fastapi>=0.115", "uvicorn>=0.30"],
}
PLATFORM = {"x86_64": "manylinux2014_x86_64", "arm64": "manylinux2014_aarch64"}
UV_PLATFORM = {"x86_64": "x86_64-manylinux2014", "arm64": "aarch64-manylinux2014"}


def unzipped_mb(zip_path: Path) -> float:
    with zipfile.ZipFile(zip_path) as z:
        return sum(i.file_size for i in z.infolist()) / 1e6


def zip_dir(src: Path, dest: Path, prefix: str = "") -> None:
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(src.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc":
                z.write(f, prefix + str(f.relative_to(src)))


def build_layer(name: str, requirements: list[str], out: Path, arch: str) -> Path:
    target = out / name / "python"  # a layer's Python packages live under python/
    shutil.rmtree(out / name, ignore_errors=True)
    if shutil.which("uv"):  # uv fetches wheels for another platform without a matching interpreter
        cmd = ["uv", "pip", "install", "--quiet", "--target", str(target),
               "--python-platform", UV_PLATFORM[arch], "--python-version", "3.12",
               "--only-binary", ":all:", *requirements]  # fmt: skip
    else:
        cmd = [sys.executable, "-m", "pip", "install", "--quiet", "--target", str(target),
               "--platform", PLATFORM[arch], "--python-version", "3.12", "--implementation", "cp",
               "--only-binary=:all:", *requirements]  # fmt: skip
    subprocess.run(cmd, check=True)
    dest = out / f"{name}.zip"
    zip_dir(out / name, dest)
    return dest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "build" / "aws"))
    ap.add_argument("--arch", choices=PLATFORM, default="x86_64")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    stage = out / "app"
    shutil.rmtree(stage, ignore_errors=True)
    shutil.copytree(
        ROOT / "src" / "serve", stage / "serve", ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    for script in (ROOT / "src" / "ops" / "serve" / "aws" / "lambda").glob("*.sh"):
        shutil.copy2(script, stage / script.name)  # keeps the executable bit
    zip_dir(stage, out / "app.zip")
    sizes = {"app": unzipped_mb(out / "app.zip")}
    for name, reqs in LAYERS.items():
        sizes[name] = unzipped_mb(build_layer(name, reqs, out, a.arch))

    for name, mb in sizes.items():
        print(f"{name:12s} {(out / f'{name}.zip').stat().st_size / 1e6:7.1f} MB zipped {mb:7.1f} MB unzipped")
    worst = {"scaler": sizes["app"] + sizes["deps-scaler"], "web": sizes["app"] + sizes["deps-web"]}
    for fn, mb in worst.items():
        print(f"function {fn:7s} {mb:7.1f} MB unzipped with its layer (limit {LIMIT_MB})")
    return int(any(mb > LIMIT_MB for mb in worst.values()))


if __name__ == "__main__":
    sys.exit(main())
