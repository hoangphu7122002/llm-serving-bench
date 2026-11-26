"""Run outputs → HF runs repo: path mapping, pointer, index lines (pure parts, no network)."""

import json

import pytest
from script_loader import load_script

hub = load_script("data/data_hub")


def test_run_path_mirrors_results():
    assert hub.run_path("results/runs/20261010-0900") == "runs/20261010-0900"
    assert hub.run_path("runs/20261010-0900") == "runs/20261010-0900"
    assert hub.run_path("./results/runs/x/") == "runs/x"
    assert hub.run_path(hub.RESULTS_DIR / "runs" / "x") == "runs/x"
    assert hub.run_path("/results/runs/x") == "runs/x"  # Modal Volume / container path


@pytest.mark.parametrize("bad", ["results/runs", "runs", "../runs/x"])
def test_run_path_rejects_non_session_paths(bad):
    with pytest.raises(SystemExit):
        hub.run_path(bad)


def test_pointer_names_repo_path_and_commit():
    assert hub.pointer("o/r", "runs/x", "abc") == "hf://datasets/o/r/runs/x @ abc\n"


def test_session_meta_from_own_or_first_run_metadata(tmp_path):
    assert hub.session_meta(tmp_path) == {"date": "", "git_commit": ""}
    run = tmp_path / "probe" / "20261010"
    run.mkdir(parents=True)
    meta = {"started_at": "2026-10-10T09:00:00+0700", "git_commit": "c1"}
    (run / "metadata.json").write_text(json.dumps(meta))
    assert hub.session_meta(tmp_path) == {"date": "2026-10-10", "git_commit": "c1"}
    (tmp_path / "metadata.json").write_text(json.dumps({"started_at": "2026-10-11", "git_commit": "c0"}))
    assert hub.session_meta(tmp_path)["git_commit"] == "c0"


def test_index_has_one_line_per_session_and_replaces_on_repush():
    line = hub.index_line("runs/b", "2026-10-10", "0123456789abcdef")
    assert line.startswith("- [`runs/b`](https://huggingface.co/datasets/")
    assert line.endswith("· 2026-10-10 · 0123456789ab")
    assert hub.index_line("runs/c", "", "").endswith("· — · —")

    first = hub.update_index("", line, "runs/b")
    assert first.startswith("---") and "## Sessions" in first and first.count("- [`") == 1
    second = hub.update_index(first, hub.index_line("runs/a", "2026-10-09", "ff"), "runs/a")
    assert second.count("- [`") == 2 and second.index("runs/a") < second.index("runs/b")
    again = hub.update_index(second, hub.index_line("runs/b", "2026-10-12", "ee"), "runs/b")
    assert again.count("- [`") == 2 and "2026-10-12" in again and "2026-10-10" not in again


class FakeApi:
    def __init__(self, token=None):
        self.calls, self.token = [], token

    def create_repo(self, repo, **kw):
        self.calls.append(("create_repo", repo, kw["private"]))

    def upload_folder(self, **kw):
        self.calls.append(("upload_folder", kw["path_in_repo"], kw["ignore_patterns"]))
        return type("CommitInfo", (), {"oid": "sha123"})()

    def hf_hub_download(self, *a, **kw):
        raise hub.EntryNotFoundError("no README yet")

    def upload_file(self, **kw):
        self.calls.append(("upload_file", kw["path_in_repo"], kw["path_or_fileobj"].decode()))


def test_push_run_uploads_the_folder_indexes_it_and_writes_the_pointer(tmp_path, monkeypatch, capsys):
    session = tmp_path / "runs" / "20261010-0900"
    session.mkdir(parents=True)
    (session / "metadata.json").write_text(json.dumps({"started_at": "2026-10-10T09:00", "git_commit": "c1"}))
    api = FakeApi()
    monkeypatch.setattr(hub, "HfApi", lambda token: api)
    monkeypatch.setattr(hub, "_token", lambda required=True: "hf_secret_token")
    assert hub.push_run(session, "o/runs") == "sha123"
    assert api.calls[0] == ("create_repo", "o/runs", False)
    assert api.calls[1][:2] == ("upload_folder", "runs/20261010-0900") and "HF.txt" in api.calls[1][2]
    assert api.calls[2][1] == "README.md" and "`runs/20261010-0900`" in api.calls[2][2]
    assert (session / "HF.txt").read_text() == "hf://datasets/o/runs/runs/20261010-0900 @ sha123\n"
    assert "hf_secret_token" not in capsys.readouterr().out
