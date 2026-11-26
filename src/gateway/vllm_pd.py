"""vLLM prefill / decode disaggregation (note 19): the replica spec, engine flags / env per role and the
request bodies of vLLM's own PD proxies. PURE (stdlib only); gateway/policies.py delegates here when a pd spec
says `"pd_protocol": "vllm"`, gateway/vllm_pd_proxy.py sends the bodies.

Verified against vLLM v0.30.0 (tag ced6857):
- connectors (kv_connector/factory.py): NixlConnector (= NixlPullConnector, the decode side READs the KV),
  NixlPushConnector (the prefill side WRITEs it), MooncakeConnector (+ others not used here).
- `--kv-transfer-config` JSON (configs/kv_transfer.py): kv_connector, kv_role kv_producer | kv_consumer,
  kv_load_failure_policy fail (default) | recompute, kv_buffer_device cuda | cpu (cpu = NIXL host staging),
  kv_connector_extra_config {kv_lease_duration (NIXL, default 30 s), mooncake_protocol (default "rdma"), …}.
- env (envs.py): VLLM_NIXL_SIDE_CHANNEL_HOST (default localhost) / _PORT (default 5600; one per engine on a
  host), VLLM_MOONCAKE_BOOTSTRAP_PORT (default 8998; prefill side), VLLM_HOST_IP (Mooncake's own address;
  set explicitly, vllm#42023).
- NIXL protocol (tests/v1/kv_connector/nixl_integration/toy_proxy_server.py): 1) the prefill engine gets the
  request with stream false, max_tokens 1 and kv_transfer_params {do_remote_decode: true, …}; its JSON answer
  carries kv_transfer_params (remote_engine_id, remote_block_ids, remote_host / _port, …); 2) the decode
  engine gets the ORIGINAL request + those kv_transfer_params and streams the answer. Same for push and pull.
- Mooncake protocol (examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py): both sides at
  once with one transfer_id; the decode side also needs remote_bootstrap_addr (http://<prefill
  host>:<bootstrap port>) and remote_engine_id (GET <bootstrap>/query → {"0": {"engine_id": …}}).
"""

from __future__ import annotations

import json

NIXL_CONNECTORS = ("NixlPushConnector", "NixlConnector", "NixlPullConnector")
CONNECTORS = (*NIXL_CONNECTORS, "MooncakeConnector")
DEFAULT_CONNECTOR = "NixlPushConnector"  # same-host PCIe without RDMA: push, not pull (vllm#52607)
FAILURE_POLICIES = ("fail", "recompute")
BUFFER_DEVICES = ("cuda", "cpu")
DEFAULT_SIDE_CHANNEL_PORT = 5600  # VLLM_NIXL_SIDE_CHANNEL_PORT default; replica i gets + i
DEFAULT_BOOTSTRAP_PORT = 8998  # VLLM_MOONCAKE_BOOTSTRAP_PORT default; prefill k gets + k
DEFAULT_HOST_IP = "127.0.0.1"  # every engine is in one container: loopback, never a guessed interface
ROLES = ("prefill", "decode")
KV_ROLE = {"prefill": "kv_producer", "decode": "kv_consumer"}
# pd spec keys of the vLLM protocol (SGLang-only transfer_backend / ib_device / fake_transfer are refused)
KEYS = {
    "pd_protocol",
    "roles",
    "kv_connector",
    "kv_extra",
    "kv_load_failure_policy",
    "kv_buffer_device",
    "side_channel_port",
    "host_ip",
    "bootstrap_port",
    "role_args",
    "engine_env",
}
ONLY_VLLM = KEYS - {"pd_protocol", "roles", "bootstrap_port", "role_args", "engine_env"}
OWNED_FLAGS = {"kv-transfer-config"}  # set per role here, never through role_args
NIXL_PREFILL_PARAMS = {  # toy_proxy_server.py send_request_to_service, verbatim
    "do_remote_decode": True,
    "do_remote_prefill": False,
    "remote_engine_id": None,
    "remote_block_ids": None,
    "remote_host": None,
    "remote_port": None,
}
PREFILL_DROPS = ("stream_options", "min_tokens", "min_completion_tokens")  # "not supported for P" (toy proxy)


def pd_spec(spec: dict, n: int) -> dict:
    """The pd keys of a `"pd_protocol": "vllm"` replica spec, checked and filled."""
    bad = set(spec) & {"transfer_backend", "ib_device", "fake_transfer"}
    if bad:
        raise ValueError(f"replicas: {sorted(bad)} are SGLang PD keys, not for pd_protocol vllm")
    roles = list(spec.get("roles", ["prefill"] + ["decode"] * (n - 1)))
    connector = spec.get("kv_connector", DEFAULT_CONNECTOR)
    if connector not in CONNECTORS:
        raise ValueError(f"replicas: kv_connector {connector!r} not in {CONNECTORS}")
    policy = spec.get("kv_load_failure_policy", "fail")
    if policy not in FAILURE_POLICIES:
        raise ValueError(f"replicas: kv_load_failure_policy {policy!r} not in {FAILURE_POLICIES}")
    device = spec.get("kv_buffer_device")
    if device is not None and device not in BUFFER_DEVICES:
        raise ValueError(f"replicas: kv_buffer_device {device!r} not in {BUFFER_DEVICES}")
    extra = dict(spec.get("kv_extra") or {})
    if connector == "MooncakeConnector":
        extra.setdefault("mooncake_protocol", "tcp")  # vLLM's default is rdma; L4 hosts have none
    side, boot = (
        int(spec.get("side_channel_port", DEFAULT_SIDE_CHANNEL_PORT)),
        int(spec.get("bootstrap_port", DEFAULT_BOOTSTRAP_PORT)),
    )
    for name, port in (("side_channel_port", side), ("bootstrap_port", boot)):
        if not 1024 <= port <= 65535 - n:
            raise ValueError(f"replicas: {name} {port} out of range")
    if boot <= side + n - 1 and side <= boot + n - 1:
        raise ValueError(f"replicas: side_channel_port {side}+ and bootstrap_port {boot}+ overlap")
    role_args = spec.get("role_args") or {}
    if not isinstance(role_args, dict) or set(role_args) - set(ROLES):
        raise ValueError(f"replicas: role_args must map {ROLES} to engine flags, got {role_args!r}")
    for role, args in role_args.items():
        if not isinstance(args, dict) or set(args) & OWNED_FLAGS:
            raise ValueError(
                f"replicas: role_args[{role}] must be a dict of flags without {sorted(OWNED_FLAGS)}"
            )
    return {
        "pd_protocol": "vllm",
        "roles": roles,
        "kv_connector": connector,
        "kv_extra": extra,
        "kv_load_failure_policy": policy,
        "kv_buffer_device": device,
        "side_channel_port": side,
        "host_ip": str(spec.get("host_ip", DEFAULT_HOST_IP)),
        "bootstrap_port": boot,
        "role_args": {r: dict(role_args.get(r) or {}) for r in ROLES},
        "engine_env": engine_env(spec.get("engine_env")),
    }


def engine_env(env) -> dict[str, str]:
    """The shared extra environment of every engine (e.g. UCX_TLS), checked."""
    env = env or {}
    if not isinstance(env, dict) or not all(isinstance(k, str) and k.isidentifier() for k in env):
        raise ValueError(f"replicas: engine_env must map variable names to values, got {env!r}")
    owned = {"CUDA_VISIBLE_DEVICES", "VLLM_NIXL_SIDE_CHANNEL_PORT", "VLLM_MOONCAKE_BOOTSTRAP_PORT"}
    if set(env) & owned:
        raise ValueError(f"replicas: {sorted(set(env) & owned)} are set per replica, not in engine_env")
    return {k: str(v) for k, v in env.items()}


def kv_transfer_config(spec: dict, role: str) -> dict:
    """The --kv-transfer-config of one role (kv_producer = prefill, kv_consumer = decode)."""
    cfg: dict = {
        "kv_connector": spec["kv_connector"],
        "kv_role": KV_ROLE[role],
        "kv_load_failure_policy": spec["kv_load_failure_policy"],
    }
    if spec.get("kv_buffer_device"):
        cfg["kv_buffer_device"] = spec["kv_buffer_device"]
    if spec.get("kv_extra"):
        cfg["kv_connector_extra_config"] = dict(spec["kv_extra"])
    return cfg


def role_engine_args(spec: dict, i: int) -> dict:
    """vLLM flags replica i adds to the shared ones: its --kv-transfer-config (compact JSON, one argv item),
    then role_args[role]."""
    role = spec["roles"][i]
    cfg = json.dumps(kv_transfer_config(spec, role), separators=(",", ":"))
    return {"kv-transfer-config": cfg, **spec["role_args"][role]}


def prefill_index(spec: dict, i: int) -> int | None:
    """k when replica i is the k-th prefill replica, else None."""
    if spec["roles"][i] != "prefill":
        return None
    return sum(1 for r in spec["roles"][:i] if r == "prefill")


def role_env(spec: dict, i: int) -> dict[str, str]:
    """Environment of replica i on top of engine_env: its own NIXL side channel (port + i: every engine on a
    host needs its own), the host address both connectors advertise (explicit, never auto-detected), and the
    Mooncake bootstrap port of a prefill replica."""
    host = spec["host_ip"]
    env = {
        "VLLM_HOST_IP": host,
        "VLLM_NIXL_SIDE_CHANNEL_HOST": host,
        "VLLM_NIXL_SIDE_CHANNEL_PORT": str(spec["side_channel_port"] + i),
    }
    k = prefill_index(spec, i)
    if spec["kv_connector"] == "MooncakeConnector" and k is not None:
        env["VLLM_MOONCAKE_BOOTSTRAP_PORT"] = str(spec["bootstrap_port"] + k)
    return env


def router_protocol(spec: dict) -> str:
    """cli.route --pd-protocol of a vLLM pd spec: vllm (NIXL: prefill, then decode) | vllm-mooncake (both)."""
    return "vllm-mooncake" if spec["kv_connector"] == "MooncakeConnector" else "vllm"


# ---- request bodies -------------------------------------------------------------------------------------


def prefill_body(body: dict, kv_params: dict | None = None) -> dict:
    """The request as the prefill engine gets it: one token, not streamed, no stream_options / min_tokens,
    plus kv_transfer_params (NIXL default: NIXL_PREFILL_PARAMS)."""
    out = {k: v for k, v in body.items() if k not in PREFILL_DROPS}
    out["kv_transfer_params"] = dict(kv_params if kv_params is not None else NIXL_PREFILL_PARAMS)
    out["stream"] = False
    out["max_tokens"] = 1
    if "max_completion_tokens" in body:
        out["max_completion_tokens"] = 1
    return out


def decode_body(body: dict, kv_params: dict | None) -> dict:
    """The ORIGINAL request + the prefill answer's kv_transfer_params (none → the decode engine prefills
    itself, as the toy proxy does)."""
    return {**body, "kv_transfer_params": kv_params} if kv_params else dict(body)


def mooncake_params(transfer_id: str, bootstrap_addr: str, engine_id: str) -> tuple[dict, dict]:
    """(prefill, decode) kv_transfer_params of one request, MooncakeConnector."""
    pre = {"do_remote_decode": True, "do_remote_prefill": False, "transfer_id": transfer_id}
    dec = {
        "do_remote_decode": False,
        "do_remote_prefill": True,
        "remote_bootstrap_addr": bootstrap_addr,
        "remote_engine_id": engine_id,
        "transfer_id": transfer_id,
    }
    return pre, dec


def engine_id_of(query: dict) -> str:
    """remote_engine_id from a Mooncake bootstrap server's /query answer (data-parallel rank 0)."""
    entry = query.get("0") or query.get(0)
    if not isinstance(entry, dict) or not entry.get("engine_id"):
        raise ValueError(f"bootstrap /query without dp rank 0 engine_id: {str(query)[:200]}")
    return str(entry["engine_id"])
