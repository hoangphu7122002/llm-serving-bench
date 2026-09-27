"""Every run records what was run, on what code, where — and never a secret."""

import csv
import json
import subprocess

import yaml

from bench.adapters.record import append_run_index, write_run_files


def git_repo(tmp_path, dirty: bool):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "a.py").write_text("x = 1\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "c"],
        check=True,
    )
    if dirty:
        (tmp_path / "a.py").write_text("x = 2\n")
    return tmp_path


def test_run_files_capture_command_engine_command_and_resolved_config(tmp_path):
    repo = git_repo(tmp_path / "repo", dirty=False)
    run = tmp_path / "run"
    write_run_files(
        run,
        command=["python", "-m", "bench.run", "e.yaml"],
        engine_cmd=["sglang", "--port", "1"],
        config={"model": "qwen3-0.6b"},
        extra={"gpu": "L4"},
        repo=repo,
        env={},
    )
    assert (run / "command.txt").read_text().strip() == "python -m bench.run e.yaml"
    assert (run / "engine_cmd.txt").read_text().strip() == "sglang --port 1"
    assert yaml.safe_load((run / "config.resolved.yaml").read_text()) == {"model": "qwen3-0.6b"}
    meta = json.loads((run / "metadata.json").read_text())
    assert len(meta["git_commit"]) == 40 and meta["git_dirty"] is False and meta["gpu"] == "L4"
    assert not (run / "git.diff").exists()


def test_uncommitted_code_is_flagged_and_its_diff_saved(tmp_path):
    repo = git_repo(tmp_path / "repo", dirty=True)
    write_run_files(tmp_path / "run", command=["x"], engine_cmd=["y"], config={}, extra={}, repo=repo, env={})
    assert json.loads((tmp_path / "run" / "metadata.json").read_text())["git_dirty"] is True
    assert "+x = 2" in (tmp_path / "run" / "git.diff").read_text()


def test_env_file_never_contains_secrets(tmp_path):
    env = {
        "MODEL_DIR": "/m",
        "CUDA_VISIBLE_DEVICES": "0",
        "HF_TOKEN": "hf_x",
        "LIGHTNING_API_KEY": "k",
        "MY_SECRET": "s",
        "DB_PASSWORD": "p",
        "HOME": "/h",
    }
    write_run_files(
        tmp_path / "run",
        command=["x"],
        engine_cmd=["y"],
        config={},
        extra={},
        repo=git_repo(tmp_path / "repo", dirty=False),
        env=env,
    )
    text = (tmp_path / "run" / "env.txt").read_text()
    assert "MODEL_DIR=/m" in text and "CUDA_VISIBLE_DEVICES=0" in text
    for leaked in ("hf_x", "=k\n", "=s\n", "=p\n", "HF_TOKEN", "API_KEY", "SECRET", "PASSWORD"):
        assert leaked not in text


def test_run_index_appends_one_row_per_run_with_a_single_header(tmp_path):
    index = tmp_path / "runs.csv"
    append_run_index(index, {"run_id": "a", "status": "ok", "users_standard": 40})
    append_run_index(index, {"run_id": "b", "status": "fail", "users_standard": ""})
    rows = list(csv.DictReader(index.open()))
    assert [(r["run_id"], r["status"]) for r in rows] == [("a", "ok"), ("b", "fail")]


def test_changes_under_results_do_not_mark_the_code_dirty(tmp_path):
    repo = git_repo(tmp_path / "repo", dirty=False)
    (repo / "results").mkdir()
    (repo / "results" / "runs.csv").write_text("a\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "r"],
        check=True,
    )
    (repo / "results" / "runs.csv").write_text("a\nb\n")  # the run index grows during a run
    write_run_files(tmp_path / "run", command=["x"], engine_cmd=["y"], config={}, extra={}, repo=repo, env={})
    assert json.loads((tmp_path / "run" / "metadata.json").read_text())["git_dirty"] is False
