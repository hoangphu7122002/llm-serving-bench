"""stage_env.sh on a fake staged SGLang venv: the 0.5.20 pdmux patch (note 09) is applied once,
only to the two stale reads."""

import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).parents[3]
MIXIN = "lib/python3.12/site-packages/sglang/srt/multiplex/multiplexing_mixin.py"
BUGGY = (
    "        initialize_stream_groups(self.gpu_id, self.pdmux_config)\n"
    "                    if flags.item() == self.tp_size:\n"
    "        self.gpu_id_step = self.tp_sizes\n"
)


def stage(tmp_path: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "ARCHIVE": str(tmp_path / "a.tar.zst"), "LOCAL_ROOT": str(tmp_path / "venvs")}
    script = ROOT / "scripts/vendors/lightning/stage_env.sh"
    return subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, check=True)


def test_pdmux_patch_applies_once(tmp_path):
    venv = tmp_path / "venvs" / "sglang"
    (venv / MIXIN).parent.mkdir(parents=True)
    (venv / MIXIN).write_text(BUGGY)
    (venv / "bin").mkdir()
    (venv / "bin/python").write_text("#!/bin/sh\n")
    (venv / "bin/python").chmod(0o755)
    (tmp_path / "a.tar.zst").touch()
    os.utime(tmp_path / "a.tar.zst", (time.time() - 60,) * 2)
    (venv / ".staged").touch()  # newer than the archive → "already staged", no extraction

    first = stage(tmp_path)
    assert "patched SGLang pdmux" in first.stderr
    assert (venv / MIXIN).read_text() == (
        "        initialize_stream_groups(self.ps.gpu_id, self.pdmux_config)\n"
        "                    if flags.item() == self.ps.tp_size:\n"
        "        self.gpu_id_step = self.tp_sizes\n"  # other names untouched
    )
    second = stage(tmp_path)
    assert "patched" not in second.stderr
    assert second.stdout.strip() == str(venv / "bin/python")
