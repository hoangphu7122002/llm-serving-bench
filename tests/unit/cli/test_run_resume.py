"""cli.run on a resume: which levels count as finished, and the resume keys of metadata.json."""

from cli.run import level_done, resume_meta


def test_a_level_is_done_only_when_its_json_and_parquet_exist(tmp_path):
    (tmp_path / "U=800.parquet").write_bytes(b"PAR1")
    (tmp_path / "U=800.json").write_text("{}")
    (tmp_path / "U=1600.parquet").write_bytes(b"PAR1")  # cut mid-level: json not written yet
    (tmp_path / "U=2000.json").write_text("{}")  # data file lost
    assert level_done(tmp_path, "U=800")
    assert not level_done(tmp_path, "U=1600") and not level_done(tmp_path, "U=2000")
    assert not level_done(tmp_path, "U=3200")


def test_resume_meta_only_in_a_resumable_launch():
    assert resume_meta({}) == {}  # flag unset: metadata exactly as before
    assert resume_meta({"BENCH_RESTARTS": "2"}) == {}
    assert resume_meta({"BENCH_RESUME": "1"}) == {"resumed": False, "restarts": 0}
    assert resume_meta({"BENCH_RESUME": "1", "BENCH_RESTARTS": "2"}) == {"resumed": True, "restarts": 2}
