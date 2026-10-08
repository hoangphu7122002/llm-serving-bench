import polars as pl
import yaml

from measure.adapters.closed_loop import derive_experiment, mean_e2e_s, think_times
from measure.domain.search import CapacitySearch


def test_derive_experiment_sets_zero_think_and_leaves_the_original_spec(tmp_path):
    spec = tmp_path / "spec.yaml"
    spec.write_text("name: s\nclasses: {}\nthink: {median_s: 103, p90_s: 1032}\n")
    exp = tmp_path / "e.yaml"
    exp.write_text(yaml.safe_dump({"name": "e", "workload": str(spec), "search": {"start": 4}}))
    out = derive_experiment(exp, tmp_path / "run")
    derived = yaml.safe_load(out.read_text())
    assert yaml.safe_load((tmp_path / "run" / "workload.yaml").read_text())["think"] == {"fixed_s": 0}
    assert derived["workload"] == str(tmp_path / "run" / "workload.yaml")
    assert derived["search"] == {"start_spread_s": 2.0, "start": 4}
    assert "median_s" in spec.read_text()


def test_think_times_reads_the_all_group(tmp_path):
    csv = tmp_path / "t.csv"
    csv.write_text("group,z_median_s,z_mean_s\nall,103.0,351.5\nturn_2,78.0,318.7\n")
    assert think_times(csv) == (351.5, 103.0)


def test_mean_e2e_counts_only_successful_requests(tmp_path):
    p = tmp_path / "U=2.parquet"
    pl.DataFrame(
        {
            "t_send": [0.0, 10.0, 20.0],
            "token_times": [[0.5, 2.0], [10.5, 14.0], []],
            "status": ["ok", "ok", "500"],
        }
    ).write_parquet(p)
    assert mean_e2e_s(p) == 3.0  # (2.0 + 4.0) / 2


def test_c_search_finds_the_largest_passing_c_per_tier():
    def measure(c):  # attainment falls with C; strict breaks earlier than relaxed
        return {"strict": 1.0 if c <= 5 else 0.0, "relaxed": 1.0 if c <= 20 else 0.0}

    s = CapacitySearch(measure, 0.9, start=2, max_users=64, rel_tol=0)
    assert (s.max_users("strict"), s.max_users("relaxed")) == (5, 20)
    assert 2 in s.results and len(s.results) == len(set(s.results))  # levels cached, shared by tiers
