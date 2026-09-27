"""Fetch a model's config.json from the Hugging Face Hub, cached on disk (no weights downloaded)."""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

CACHE_DIR = Path(os.environ.get("BENCH_CACHE_DIR", Path.home() / ".cache" / "llm-serving-bench")) / "hf"


def fetch_config(hf_id: str) -> dict:
    cached = CACHE_DIR / hf_id.replace("/", "__") / "config.json"
    if not cached.exists():
        req = urllib.request.Request(f"https://huggingface.co/{hf_id}/resolve/main/config.json")
        if token := os.environ.get("HF_TOKEN"):  # only needed for gated models; never logged
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(data)
    return json.loads(cached.read_text())
