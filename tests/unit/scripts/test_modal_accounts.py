"""Modal accounts in priority order: the next takes over when the month's credit would not cover a run."""

from decimal import Decimal as D

from script_loader import load_script

acc = load_script("vendors/modal/accounts")

ENV = {
    "MODAL_ACCOUNTS": "main,backup",
    "MODAL_TOKEN_ID": "ak-main",  # the main account keeps the standard names
    "MODAL_TOKEN_SECRET": "as-main",
    "MODAL_BACKUP_TOKEN_ID": "ak-backup",
    "MODAL_BACKUP_TOKEN_SECRET": "as-backup",
}


def test_accounts_come_from_env_in_order_and_fall_back_to_the_single_token():
    got = acc.accounts(ENV)
    assert [a.name for a in got] == ["main", "backup"]
    assert got[0].env() == {"MODAL_TOKEN_ID": "ak-main", "MODAL_TOKEN_SECRET": "as-main"}
    assert got[1].env() == {"MODAL_TOKEN_ID": "ak-backup", "MODAL_TOKEN_SECRET": "as-backup"}
    single = acc.accounts({"MODAL_TOKEN_ID": "ak", "MODAL_TOKEN_SECRET": "as"})
    assert [a.name for a in single] == ["default"]
    partial = {**ENV, "MODAL_BACKUP_TOKEN_SECRET": ""}
    assert [a.name for a in acc.accounts(partial)] == ["main"]  # an account without both tokens is skipped


def test_run_cost_is_gpu_price_times_count_times_hours():
    assert acc.run_cost("L4", 2) == D("1.60")
    assert acc.run_cost("L4:2", 1.5) == D("2.40")
    assert acc.run_cost("L40S", 1) == D("1.95")
    assert acc.run_cost(None, 3) == acc.CPU_RUN_USD
    assert acc.run_cost("B300", 1) == D(str(max(acc.GPU_USD_PER_H.values())))  # unknown: the dearest


def test_the_first_account_with_enough_credit_left_runs():
    credit, reserve = D(30), D(1)
    assert (
        acc.pick(["main", "backup"], {"main": D("0.8"), "backup": D(0)}, D("3.2"), credit, reserve) == "main"
    )
    # main has $3 left, the run needs $3.2 (+ $1 reserve) → backup
    assert (
        acc.pick(["main", "backup"], {"main": D(27), "backup": D(0)}, D("3.2"), credit, reserve) == "backup"
    )
    assert acc.pick(["main", "backup"], {"main": D(29), "backup": D(28)}, D("3.2"), credit, reserve) is None
    # spend unknown (billing API down): tried after every account known to fit
    assert acc.pick(["main", "backup"], {"main": None, "backup": D(0)}, D(1), credit, reserve) == "backup"
    assert acc.pick(["main", "backup"], {"main": None, "backup": D(29)}, D(1), credit, reserve) == "main"


def test_out_of_credit_refusals_are_recognised():
    assert acc.is_credit_error("Error: workspace has reached its spending limit for this billing cycle")
    assert acc.is_credit_error("grpclib ... ResourceExhausted")
    assert not acc.is_credit_error("CUDA out of memory")


def test_load_env_reads_dotenv_under_the_process_environment(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("# comment\nMODAL_ACCOUNTS=main\nMODAL_CREDIT_USD='30'\n")
    monkeypatch.setenv("MODAL_CREDIT_USD", "15")
    env = acc.load_env(f)
    assert env["MODAL_ACCOUNTS"] == "main" and env["MODAL_CREDIT_USD"] == "15"  # the environment wins
