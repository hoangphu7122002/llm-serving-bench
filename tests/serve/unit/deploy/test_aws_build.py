import importlib.util
import zipfile
from pathlib import Path

SCRIPT = Path(__file__).parents[4] / "src" / "ops" / "serve" / "aws" / "build.py"
spec = importlib.util.spec_from_file_location("aws_build", SCRIPT)
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


def test_a_zip_keeps_the_sources_and_drops_bytecode(tmp_path):
    src = tmp_path / "src"
    (src / "pkg" / "__pycache__").mkdir(parents=True)
    (src / "pkg" / "a.py").write_text("x = 1\n")
    (src / "pkg" / "__pycache__" / "a.cpython-312.pyc").write_bytes(b"\0" * 10)
    dest = tmp_path / "out.zip"
    build.zip_dir(src, dest)
    assert zipfile.ZipFile(dest).namelist() == ["pkg/a.py"]
    assert build.unzipped_mb(dest) == len("x = 1\n") / 1e6


def test_the_scaler_layer_carries_the_modal_sdk_and_the_web_layer_does_not():
    assert any(r.startswith("modal==") for r in build.LAYERS["deps-scaler"])
    assert not any(r.startswith("modal") for r in build.LAYERS["deps-web"])  # the gateway never imports it


def test_the_run_scripts_keep_their_executable_bit_in_the_zip(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    script = src / "run.sh"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o755)
    dest = tmp_path / "out.zip"
    build.zip_dir(src, dest)
    mode = zipfile.ZipFile(dest).getinfo("run.sh").external_attr >> 16
    assert mode & 0o111  # the Web Adapter starts the handler as a program
