"""vLLM prefill / decode disaggregation, pure side (src/gateway/vllm_pd.py + its hooks in gateway/domain.py):
the replica spec, --kv-transfer-config per role, per-replica env, router flags, request bodies (note 19)."""

import json

import pytest

from gateway import vllm_pd
from gateway.domain import bootstrap_ports, replica_spec, role_engine_args, role_engine_env, router_args

PD = {"n": 2, "policy": "pd", "pd_protocol": "vllm"}


def test_defaults_push_connector_prefill_on_gpu0_and_loopback_addresses():
    s = replica_spec(PD)
    assert (s["roles"], s["gpus"], s["kv_connector"]) == (["prefill", "decode"], [0, 1], "NixlPushConnector")
    assert (s["kv_load_failure_policy"], s["kv_buffer_device"], s["kv_extra"]) == ("fail", None, {})
    assert (s["side_channel_port"], s["bootstrap_port"], s["host_ip"]) == (5600, 8998, "127.0.0.1")


def test_each_role_gets_its_own_kv_transfer_config_as_one_compact_json_flag():
    s = replica_spec({**PD, "kv_extra": {"kv_lease_duration": 120}, "kv_load_failure_policy": "recompute"})
    pre, dec = role_engine_args(s, 0), role_engine_args(s, 1)
    assert set(pre) == {"kv-transfer-config"} and " " not in pre["kv-transfer-config"]
    assert json.loads(pre["kv-transfer-config"]) == {
        "kv_connector": "NixlPushConnector",
        "kv_role": "kv_producer",
        "kv_load_failure_policy": "recompute",
        "kv_connector_extra_config": {"kv_lease_duration": 120},
    }
    assert json.loads(dec["kv-transfer-config"])["kv_role"] == "kv_consumer"


def test_host_buffer_and_role_args_reach_the_flags():
    s = replica_spec(
        {**PD, "kv_buffer_device": "cpu", "role_args": {"prefill": {"max-num-batched-tokens": 2048}}}
    )
    pre = role_engine_args(s, 0)
    assert json.loads(pre["kv-transfer-config"])["kv_buffer_device"] == "cpu"
    assert pre["max-num-batched-tokens"] == 2048 and "max-num-batched-tokens" not in role_engine_args(s, 1)


def test_every_replica_gets_a_unique_side_channel_port_and_explicit_host_ip():
    s = replica_spec({**PD, "side_channel_port": 5700})
    envs = [role_engine_env(s, i) for i in range(2)]
    assert [e["VLLM_NIXL_SIDE_CHANNEL_PORT"] for e in envs] == ["5700", "5701"]
    assert all(e["VLLM_HOST_IP"] == e["VLLM_NIXL_SIDE_CHANNEL_HOST"] == "127.0.0.1" for e in envs)
    assert all("VLLM_MOONCAKE_BOOTSTRAP_PORT" not in e for e in envs)  # NIXL: no bootstrap server


def test_mooncake_defaults_to_tcp_and_gives_each_prefill_its_bootstrap_port():
    s = replica_spec(
        {**PD, "n": 3, "roles": ["prefill", "decode", "prefill"], "kv_connector": "MooncakeConnector"}
    )
    assert s["kv_extra"] == {"mooncake_protocol": "tcp"}  # vLLM's default is rdma; L4 hosts have none
    envs = [role_engine_env(s, i) for i in range(3)]
    assert [e.get("VLLM_MOONCAKE_BOOTSTRAP_PORT") for e in envs] == ["8998", None, "8999"]
    assert bootstrap_ports(s) == [8998, None, 8999]
    assert replica_spec(
        {**PD, "kv_connector": "MooncakeConnector", "kv_extra": {"mooncake_protocol": "rdma"}}
    )["kv_extra"] == {"mooncake_protocol": "rdma"}


def test_router_flags_name_the_vllm_protocol():
    args = router_args(replica_spec(PD))
    assert (
        args[args.index("--pd-protocol") + 1] == "vllm"
        and args[args.index("--roles") + 1] == "prefill,decode"
    )
    moon = router_args(replica_spec({**PD, "kv_connector": "MooncakeConnector"}))
    assert moon[moon.index("--pd-protocol") + 1] == "vllm-mooncake"
    assert moon[moon.index("--bootstrap-ports") + 1] == "8998"


def test_sglang_specs_are_unchanged():
    s = replica_spec({"n": 2, "policy": "pd", "transfer_backend": "mooncake_tcp"})
    assert "pd_protocol" not in s and role_engine_env(s, 0) == {}
    assert "--pd-protocol" not in router_args(s)
    assert role_engine_args(s, 0)["disaggregation-mode"] == "prefill"


@pytest.mark.parametrize(
    "bad, match",
    [
        ({"pd_protocol": "trtllm"}, "pd_protocol"),
        ({"kv_connector": "P2pNcclConnector"}, "kv_connector"),
        ({"kv_load_failure_policy": "retry"}, "kv_load_failure_policy"),
        ({"kv_buffer_device": "disk"}, "kv_buffer_device"),
        ({"transfer_backend": "nixl"}, "SGLang PD keys"),
        ({"side_channel_port": 8998}, "overlap"),
        ({"engine_env": {"VLLM_NIXL_SIDE_CHANNEL_PORT": "1"}}, "per replica"),
        ({"role_args": {"decode": {"kv-transfer-config": "{}"}}}, "kv-transfer-config"),
    ],
)
def test_bad_vllm_specs_fail_on_the_laptop(bad, match):
    with pytest.raises(ValueError, match=match):
        replica_spec({**PD, **bad})


def test_vllm_keys_without_the_vllm_protocol_are_refused():
    with pytest.raises(ValueError, match="need pd_protocol vllm"):
        replica_spec({"n": 2, "policy": "pd", "kv_connector": "NixlPushConnector"})
    with pytest.raises(ValueError, match="only go with policy pd"):
        replica_spec({"n": 2, "policy": "round_robin", "pd_protocol": "vllm"})


# ---- request bodies -----------------------------------------------------------------------------------

BODY = {
    "model": "default",
    "messages": [{"role": "user", "content": "hi"}],
    "max_tokens": 200,
    "stream": True,
    "stream_options": {"include_usage": True},
    "min_tokens": 5,
}


def test_prefill_body_is_the_toy_proxy_request():
    pre = vllm_pd.prefill_body(BODY)
    assert (pre["stream"], pre["max_tokens"]) == (False, 1)
    assert "stream_options" not in pre and "min_tokens" not in pre and pre["messages"] == BODY["messages"]
    assert pre["kv_transfer_params"] == {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    assert vllm_pd.prefill_body({**BODY, "max_completion_tokens": 50})["max_completion_tokens"] == 1
    assert BODY["stream"] is True and "min_tokens" in BODY  # the caller's body is not modified


def test_decode_body_is_the_original_request_plus_the_returned_params():
    kv = {"do_remote_prefill": True, "remote_engine_id": "e1", "remote_block_ids": [[1]]}
    dec = vllm_pd.decode_body(BODY, kv)
    assert dec == {**BODY, "kv_transfer_params": kv}
    assert vllm_pd.decode_body(BODY, None) == BODY  # no params: the decode engine prefills itself


def test_mooncake_params_pair_both_sides_by_transfer_id():
    pre, dec = vllm_pd.mooncake_params("xfer-1", "http://127.0.0.1:8998", "eng-p")
    assert pre == {"do_remote_decode": True, "do_remote_prefill": False, "transfer_id": "xfer-1"}
    assert dec["do_remote_prefill"] and dec["transfer_id"] == "xfer-1"
    assert (dec["remote_bootstrap_addr"], dec["remote_engine_id"]) == ("http://127.0.0.1:8998", "eng-p")
    assert vllm_pd.engine_id_of({"0": {"engine_id": "eng-p", "worker_addr": {}}}) == "eng-p"
    with pytest.raises(ValueError):
        vllm_pd.engine_id_of({})
