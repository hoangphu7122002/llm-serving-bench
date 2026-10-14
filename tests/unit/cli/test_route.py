"""cli.route flags of the pd policy: --roles / --bootstrap-ports → roles and one port per prefill upstream."""

import pytest

from cli.route import parse_args, pd_layout

UPS = [
    "--upstream",
    "http://127.0.0.1:1",
    "--upstream",
    "http://127.0.0.1:2",
    "--upstream",
    "http://127.0.0.1:3",
]


def test_pd_layout_gives_each_prefill_upstream_its_bootstrap_port():
    a = parse_args(
        [*UPS, "--policy", "pd", "--roles", "prefill,decode,prefill", "--bootstrap-ports", "8998,8999"]
    )
    assert pd_layout(a) == (["prefill", "decode", "prefill"], [8998, None, 8999])
    assert pd_layout(parse_args(UPS)) == (None, None)  # other policies


@pytest.mark.parametrize("ports", ["", "8998", "8998,8999,9000"])
def test_pd_layout_needs_exactly_one_port_per_prefill(ports):
    a = parse_args([*UPS, "--policy", "pd", "--roles", "prefill,decode,prefill", "--bootstrap-ports", ports])
    with pytest.raises(SystemExit):
        pd_layout(a)


def test_fake_transfer_flag_is_off_by_default():
    assert parse_args(UPS).fake_transfer is False
    assert parse_args([*UPS, "--policy", "pd", "--fake-transfer"]).fake_transfer is True
