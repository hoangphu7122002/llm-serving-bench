"""Multi-replica launcher with vLLM PD roles (measure/adapters/replicas.py, pd_protocol vllm, note 19): role
flags,
per-replica env, router flags, engine-kind check. Fake Engine, no processes."""

import itertools
import json

import pytest

import measure.adapters.replicas as rep
from measure.adapters.engine import EngineError

VLLM = {"kind": "vllm", "health": "/health", "args": {"kv-cache-dtype": "fp8_e4m3"}}
SGLANG = {"kind": "sglang", "health": "/health", "args": {}}
PD = {"n": 2, "policy": "pd", "pd_protocol": "vllm", "engine_env": {"UCX_NET_DEVICES": "all"}}


class FakeEngine:
    ports = itertools.count(31000)

    def __init__(self, preset, python, model_path, port, log_path, overrides=None, env=None):
        self.preset, self.env, self.log_path, self.overrides = (
            preset,
            env or {},
            log_path,
            dict(overrides or {}),
        )
        self.port = port or next(self.ports)
        self.command = [python, "-m", "engine", "--port", str(self.port)]
        if preset.get("command"):
            self.command = [p.format(port=self.port) for p in preset["command"]]

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.port}"


@pytest.fixture(autouse=True)
def fake_engine(monkeypatch):
    monkeypatch.setattr(rep, "Engine", FakeEngine)


def make(tmp_path, spec=PD, preset=VLLM):
    return rep.ReplicaSet(
        preset,
        "/opt/vllm/bin/python",
        "/models/q",
        tmp_path,
        spec,
        overrides={"max-num-batched-tokens": 256},
        router_python="/opt/bench/bin/python",
        gpu_count=lambda: 2,
    )


def test_vllm_roles_get_their_kv_transfer_config_on_top_of_the_shared_flags(tmp_path):
    pre, dec = make(tmp_path).engines
    assert pre.overrides["max-num-batched-tokens"] == dec.overrides["max-num-batched-tokens"] == 256
    assert json.loads(pre.overrides["kv-transfer-config"])["kv_role"] == "kv_producer"
    assert json.loads(dec.overrides["kv-transfer-config"])["kv_role"] == "kv_consumer"
    assert [e.log_path.name for e in (pre, dec)] == [
        "replica0-prefill.server.log",
        "replica1-decode.server.log",
    ]


def test_each_vllm_replica_has_its_gpu_side_channel_port_and_host_ip(tmp_path):
    rs = make(tmp_path)
    envs = [e.env for e in rs.engines]
    assert [e["CUDA_VISIBLE_DEVICES"] for e in envs] == ["0", "1"]
    assert [e["VLLM_NIXL_SIDE_CHANNEL_PORT"] for e in envs] == ["5600", "5601"]
    assert all(e["VLLM_HOST_IP"] == "127.0.0.1" and e["UCX_NET_DEVICES"] == "all" for e in envs)
    assert "VLLM_NIXL_SIDE_CHANNEL_PORT=5601" in rs.command[1] and rs.command[1][:2] == [
        "env",
        "CUDA_VISIBLE_DEVICES=1",
    ]
    cmd = rs.router.command
    assert cmd[cmd.index("--pd-protocol") + 1] == "vllm" and cmd[cmd.index("--policy") + 1] == "pd"


def test_mooncake_prefill_gets_its_bootstrap_port_and_the_router_the_mooncake_flow(tmp_path):
    rs = make(tmp_path, {**PD, "kv_connector": "MooncakeConnector"})
    assert rs.engines[0].env["VLLM_MOONCAKE_BOOTSTRAP_PORT"] == "8998"
    assert "VLLM_MOONCAKE_BOOTSTRAP_PORT" not in rs.engines[1].env
    cfg = json.loads(rs.engines[0].overrides["kv-transfer-config"])
    assert (
        cfg["kv_connector"] == "MooncakeConnector"
        and cfg["kv_connector_extra_config"]["mooncake_protocol"] == "tcp"
    )
    cmd = rs.router.command
    assert (
        cmd[cmd.index("--pd-protocol") + 1] == "vllm-mooncake"
        and cmd[cmd.index("--bootstrap-ports") + 1] == "8998"
    )


def test_the_pd_protocol_must_match_the_engine_kind(tmp_path):
    with pytest.raises(EngineError, match="pd_protocol vllm with a sglang engine"):
        make(tmp_path, PD, SGLANG)
    with pytest.raises(EngineError, match="pd_protocol sglang with a vllm engine"):
        make(tmp_path, {"n": 2, "policy": "pd"}, VLLM)
    fake = {"kind": "custom", "health": "/health", "command": ["fake", "--port", "{port}"]}
    assert len(make(tmp_path, PD, fake).engines) == 2  # the fake engine plays either protocol
