"""Multi-replica launcher (src/measure/adapters/replicas.py) with a fake Engine: GPU pinning, router command,
start / stop order, health wait, cleanup when a start fails. No processes."""

import itertools

import pytest

import measure.adapters.replicas as rep
from measure.adapters.engine import EngineError

SGLANG = {"kind": "sglang", "health": "/health", "args": {"attention-backend": "triton"}}
FAKE = {"kind": "custom", "health": "/health", "command": ["fake", "--port", "{port}"]}


class FakeEngine:
    ports = itertools.count(30000)
    events: list[str] = []
    fail_enter: set[str] = set()
    fail_ready: set[str] = set()

    def __init__(self, preset, python, model_path, port, log_path, overrides=None, env=None):
        self.preset, self.python, self.env, self.log_path = preset, python, env or {}, log_path
        self.port = port or next(self.ports)
        self.name = "router" if preset.get("command", [""])[1:3] == ["-m", "cli.route"] else log_path.stem
        if self.name == "router":
            self.command = [p.format(port=self.port) for p in preset["command"]]
        else:
            self.command = [
                python,
                "-m",
                "engine",
                model_path,
                "--port",
                str(self.port),
                *map(str, overrides or {}),
            ]

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        if self.name in self.fail_enter:
            raise EngineError(f"{self.name} did not start")
        self.events.append(f"start {self.name}")
        return self

    def wait_ready(self, timeout_s=600):
        self.events.append(f"ready {self.name}")
        if self.name in self.fail_ready:
            raise EngineError("engine exited with code 1")

    def __exit__(self, *exc):
        self.events.append(f"stop {self.name}")


@pytest.fixture(autouse=True)
def fake_engine(monkeypatch):
    FakeEngine.events, FakeEngine.fail_enter, FakeEngine.fail_ready = [], set(), set()
    monkeypatch.setattr(rep, "Engine", FakeEngine)


def make(tmp_path, spec=None, preset=SGLANG, gpus=2, gpu_count=None):
    return rep.ReplicaSet(
        preset, "/opt/sglang/bin/python", "/models/q", tmp_path, spec or {"n": 2},
        overrides={"chunked-prefill-size": 256}, router_python="/opt/bench/bin/python",
        gpu_count=gpu_count or (lambda: gpus),
    )  # fmt: skip


def test_each_replica_is_pinned_to_its_own_gpu_and_port(tmp_path):
    rs = make(tmp_path, {"n": 2, "gpus": [1, 0]})
    assert [e.env["CUDA_VISIBLE_DEVICES"] for e in rs.engines] == ["1", "0"]
    assert len({e.port for e in rs.engines} | {rs.router.port}) == 3
    assert [e.log_path.name for e in rs.engines] == ["replica0.server.log", "replica1.server.log"]
    assert all(e.preset is SGLANG and e.python == "/opt/sglang/bin/python" for e in rs.engines)


def test_the_router_gets_every_replica_url_and_the_policy(tmp_path):
    rs = make(tmp_path, {"n": 2, "policy": "length_aware", "long_threshold_tokens": 4000})
    cmd = rs.router.command
    assert cmd[:3] == ["/opt/bench/bin/python", "-m", "cli.route"]
    ups = [cmd[i + 1] for i, x in enumerate(cmd) if x == "--upstream"]
    assert ups == [e.base_url for e in rs.engines]
    assert cmd[cmd.index("--policy") + 1] == "length_aware" and "4000" in cmd
    assert cmd[cmd.index("--log") + 1] == str(tmp_path / "requests.router.jsonl")
    assert rs.router.env["PYTHONPATH"].endswith("src") and rs.base_url == rs.router.base_url


def test_start_all_replicas_then_router_and_stop_router_first(tmp_path):
    with make(tmp_path) as rs:
        rs.wait_ready(60)
    assert FakeEngine.events == [
        "start replica0.server", "start replica1.server", "start router",
        "ready replica0.server", "ready replica1.server", "ready router",
        "stop router", "stop replica1.server", "stop replica0.server",
    ]  # fmt: skip


def test_a_replica_that_fails_to_start_stops_the_ones_already_started(tmp_path):
    FakeEngine.fail_enter = {"replica1.server"}
    with pytest.raises(EngineError):
        with make(tmp_path):
            pass
    assert FakeEngine.events == ["start replica0.server", "stop replica0.server"]


def test_a_replica_that_dies_while_loading_is_named_and_everything_stops(tmp_path):
    FakeEngine.fail_ready = {"replica1.server"}
    with pytest.raises(EngineError, match=r"replica 1 \(GPU 1\)"):
        with make(tmp_path) as rs:
            rs.wait_ready(60)
    assert FakeEngine.events[-3:] == ["stop router", "stop replica1.server", "stop replica0.server"]


def test_a_real_engine_needs_enough_visible_gpus_before_anything_starts(tmp_path):
    with pytest.raises(EngineError, match="only 1 visible"):
        make(tmp_path, gpus=1)

    def no_driver():
        raise RuntimeError("NVML Shared Library Not Found")

    with pytest.raises(EngineError, match="NVML failed"):
        make(tmp_path, gpu_count=no_driver)
    assert FakeEngine.events == []
    make(tmp_path, preset=FAKE, gpus=0)  # the fake engine (dry runs, tests) needs no GPU


def test_command_lists_one_process_per_line_with_its_gpu(tmp_path):
    rs = make(tmp_path)
    cmds = rs.command
    assert [c[:2] for c in cmds[:2]] == [["env", "CUDA_VISIBLE_DEVICES=0"], ["env", "CUDA_VISIBLE_DEVICES=1"]]
    assert cmds[2] == rs.router.command and len(cmds) == 3


def test_a_bad_spec_fails_before_any_process(tmp_path):
    with pytest.raises(ValueError):
        make(tmp_path, {"n": 2, "policy": "fastest"})
