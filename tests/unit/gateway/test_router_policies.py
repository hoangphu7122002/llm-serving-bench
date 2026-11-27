"""Replica router policies (src/gateway/policies.py): round robin, least loaded, length aware, prefix hash,
pd."""

import pytest

from gateway.policies import (
    RequestInfo,
    Router,
    bootstrap_ports,
    estimate_tokens,
    prefix_key,
    replica_spec,
    role_engine_args,
    router_args,
    with_bootstrap,
)


def chat(*contents: str) -> dict:
    roles = ["user", "assistant"]
    return {"messages": [{"role": roles[i % 2], "content": c} for i, c in enumerate(contents)]}


def test_round_robin_alternates_and_ignores_load():
    r = Router(2, "round_robin")
    r.started(0)
    r.started(0)  # replica 0 busy: round robin does not care
    assert [r.pick() for _ in range(5)] == [0, 1, 0, 1, 0]


def test_least_loaded_picks_the_replica_with_fewest_in_flight():
    r = Router(3, "least_loaded")
    for i in (0, 0, 1):
        r.started(i)
    assert r.pick() == 2
    r.started(2)
    r.started(2)
    assert r.pick() == 1  # in flight 2 / 1 / 2
    r.finished(0)
    r.finished(0)
    assert r.pick() == 0


def test_least_loaded_ties_rotate_instead_of_always_replica_0():
    r = Router(2, "least_loaded")
    assert [r.pick() for _ in range(4)] == [0, 1, 0, 1]  # nothing in flight: the tie alternates


def test_in_flight_accounting_counts_started_finished_and_served():
    r = Router(2)
    r.started(1)
    r.started(1)
    r.finished(1)
    assert r.stats() == {"policy": "round_robin", "in_flight": [0, 1], "served": [0, 2], "long_sent": 0}
    r.finished(1)
    with pytest.raises(RuntimeError, match="without started"):
        r.finished(1)


def test_estimate_tokens_counts_every_message_of_the_history():
    msgs = chat("a" * 380, "b" * 38, "c" * 3800)["messages"]
    assert estimate_tokens(msgs, 3.8) == 1110
    assert estimate_tokens(msgs, 4.0) == 1054
    parts = [{"role": "user", "content": [{"type": "text", "text": "x" * 40}, {"type": "image_url"}]}]
    assert estimate_tokens(parts, 4.0) == 10  # OpenAI content parts: only the text counts


def test_length_aware_sends_long_prompts_to_the_long_replica_and_short_to_the_other():
    r = Router(2, "length_aware", long_threshold_tokens=3000, chars_per_token=4.0)
    long_body, short_body = chat("x" * 12_000), chat("y" * 11_996)  # 3000 / 2999 tokens
    assert r.info(long_body).prompt_tokens == 3000 and r.pick(r.info(long_body)) == 0
    assert r.pick(r.info(short_body)) == 1
    for _ in range(3):  # load never moves a request across the length line
        r.started(1)
    assert r.pick(r.info(short_body)) == 1
    assert r.pick(RequestInfo()) == 1  # unknown length (not a chat body) counts as short
    assert r.long_sent == 1


def test_length_aware_counts_the_whole_conversation_so_a_grown_chat_moves_to_long():
    r = Router(2, "length_aware", long_threshold_tokens=1000, chars_per_token=4.0)
    turn1 = chat("q" * 2000)  # 500 tokens
    turn3 = chat("q" * 2000, "a" * 1200, "q2" * 500)  # 500 + 300 + 250 = 1050
    assert r.pick(r.info(turn1)) == 1 and r.pick(r.info(turn3)) == 0


def test_length_aware_groups_are_least_loaded_inside():
    r = Router(4, "length_aware", long_threshold_tokens=10, long_replicas=2, chars_per_token=1.0)
    long = r.info(chat("z" * 50))
    r.started(0)
    assert r.pick(long) == 1  # long group = replicas 0, 1
    short = r.info(chat("z"))
    r.started(2)
    assert r.pick(short) == 3  # short group = replicas 2, 3


def test_prefix_hash_keeps_a_conversation_on_one_replica():
    r = Router(2, "prefix_hash")
    first = chat("system-ish first message of user 7")
    later = chat("system-ish first message of user 7", "answer", "follow-up")
    assert r.pick(r.info(first)) == r.pick(r.info(later)) == prefix_key(first["messages"]) % 2
    picks = {r.pick(r.info(chat(f"user {i} opens with this"))) for i in range(40)}
    assert picks == {0, 1}  # different conversations spread over both
    assert r.pick(RequestInfo()) in (0, 1)  # no key: round robin


def test_policies_that_do_not_need_the_body_never_parse_it():
    assert not Router(2, "round_robin").needs_body and not Router(2, "least_loaded").needs_body
    assert Router(2, "round_robin").info(chat("x" * 99_999)) == RequestInfo()
    r = Router(2, "length_aware")
    assert r.needs_body and r.info(None) == RequestInfo() and r.info({"messages": "bad"}).prompt_tokens == 0
    assert r.info({"prompt": "p" * 380}).prompt_tokens == 100  # /v1/completions body


def test_bad_router_settings_are_rejected():
    with pytest.raises(ValueError, match="unknown policy"):
        Router(2, "random")
    with pytest.raises(ValueError, match="long_replicas"):
        Router(2, "length_aware", long_replicas=2)
    with pytest.raises(ValueError):
        Router(2, "length_aware", long_threshold_tokens=0)


def test_replica_spec_fills_defaults_and_checks():
    assert replica_spec({"n": 2}) == {
        "n": 2,
        "gpus": [0, 1],
        "policy": "round_robin",
        "long_threshold_tokens": 3000,
        "long_replicas": 1,
        "chars_per_token": 3.8,
    }
    assert replica_spec({"n": 2, "gpus": [1, 0], "policy": "length_aware"})["gpus"] == [1, 0]
    for bad in ({"n": 1}, {"n": 2, "gpus": [0, 0]}, {"n": 2, "gpus": [0]}, {"n": 2, "policy": "x"},
                {"n": 2, "polcy": "round_robin"},
                {"n": 2, "policy": "length_aware", "long_replicas": 0}):  # fmt: skip
        with pytest.raises(ValueError):
            replica_spec(bad)


def test_router_args_are_the_cli_route_flags():
    args = router_args(replica_spec({"n": 2, "policy": "length_aware", "long_threshold_tokens": 4000}))
    assert args == ["--policy", "length_aware", "--long-threshold-tokens", "4000", "--long-replicas", "1",
                    "--chars-per-token", "3.8"]  # fmt: skip


# ---- policy pd: prefill / decode disaggregation (note 17) ------------------------------------------------

PD = {"n": 2, "policy": "pd", "transfer_backend": "mooncake_tcp"}


def test_pd_picks_one_prefill_and_one_decode_least_loaded_in_each_role():
    r = Router(4, "pd", roles=["prefill", "decode", "prefill", "decode"])
    assert r.group("prefill") == [0, 2] and r.group("decode") == [1, 3]
    r.started(0)
    r.started(3)
    assert r.pick_pd() == (2, 1)  # the idle one of each role
    assert r.pick() in (1, 3)  # a request that is not PD-able goes to a decode replica
    assert r.stats()["roles"] == ["prefill", "decode", "prefill", "decode"]


def test_pd_needs_roles_and_both_roles():
    for roles in (None, ["prefill"], ["prefill", "prefill"], ["decode", "decode"], ["prefill", "x"]):
        with pytest.raises(ValueError):
            Router(2, "pd", roles=roles)
    with pytest.raises(ValueError):
        Router(2, "round_robin", roles=["prefill", "decode"])  # roles only with pd
    with pytest.raises(ValueError):
        Router(2, "round_robin").pick_pd()


def test_with_bootstrap_adds_the_three_fields_sglang_pd_reads_and_keeps_the_body():
    body = {"messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 4}
    out = with_bootstrap(body, "127.0.0.1", 8998, 2**63 - 1)
    assert out == {**body, "bootstrap_host": "127.0.0.1", "bootstrap_port": 8998, "bootstrap_room": 2**63 - 1}
    assert "bootstrap_room" not in body  # the caller's body is not changed
    with pytest.raises(ValueError):
        with_bootstrap(body, "h", 1, 2**63)


def test_pd_spec_defaults_roles_flags_and_router_args():
    s = replica_spec(PD)
    assert s["roles"] == ["prefill", "decode"] and s["bootstrap_port"] == 8998 and s["ib_device"] is None
    assert s["role_args"] == {"prefill": {}, "decode": {}} and s["engine_env"] == {}
    assert role_engine_args(s, 0) == {
        "disaggregation-mode": "prefill",
        "disaggregation-transfer-backend": "mooncake_tcp",
        "disaggregation-bootstrap-port": 8998,
    }
    assert role_engine_args(s, 1) == {
        "disaggregation-mode": "decode",
        "disaggregation-transfer-backend": "mooncake_tcp",
    }
    assert router_args(s)[-4:] == ["--roles", "prefill,decode", "--bootstrap-ports", "8998"]
    assert role_engine_args(replica_spec({"n": 2}), 0) == {}  # other policies add no flag
    assert "--roles" not in router_args(replica_spec({"n": 2}))


def test_pd_later_layouts_get_one_bootstrap_port_per_prefill_and_role_args():
    s = replica_spec({**PD, "n": 4, "roles": ["prefill", "prefill", "decode", "decode"],
                      "bootstrap_port": 9000, "role_args": {"prefill": {"chunked-prefill-size": 2048}},
                      "ib_device": "mlx5_0",
                      "engine_env": {"MC_TCP_ENABLE_CONNECTION_POOL": True}})  # fmt: skip
    assert bootstrap_ports(s) == [9000, 9001, None, None]
    assert role_engine_args(s, 1)["disaggregation-bootstrap-port"] == 9001
    assert role_engine_args(s, 1)[
        "chunked-prefill-size"
    ] == 2048 and "chunked-prefill-size" not in role_engine_args(s, 2)
    assert role_engine_args(s, 2)["disaggregation-ib-device"] == "mlx5_0"
    assert s["engine_env"] == {"MC_TCP_ENABLE_CONNECTION_POOL": "True"}
    assert router_args(s)[-4:] == [
        "--roles",
        "prefill,prefill,decode,decode",
        "--bootstrap-ports",
        "9000,9001",
    ]


def test_bad_pd_specs_fail_on_the_laptop():
    for bad in (
        {"n": 2, "roles": ["prefill", "decode"]},  # pd keys without policy pd
        {**PD, "roles": ["decode", "decode"]},
        {**PD, "transfer_backend": "rdma"},
        {**PD, "bootstrap_port": 80},
        {**PD, "role_args": {"router": {}}},
        {**PD, "role_args": {"prefill": {"disaggregation-mode": "decode"}}},  # the launcher owns these
        {**PD, "engine_env": {"CUDA_VISIBLE_DEVICES": "0"}},
        {**PD, "engine_env": ["MC_FORCE_TCP"]},
    ):
        with pytest.raises(ValueError):
            replica_spec(bad)


def test_pd_fake_backend_on_a_prefill_is_refused_like_sglang_0_5_20():
    # SGLang 0.5.20 asserts "Prefill server does not support 'fake' as the transfer backend" at launch
    # (16b: the fake variant never started); the plan must fail on the laptop instead
    with pytest.raises(ValueError, match="fake_transfer"):
        replica_spec({**PD, "transfer_backend": "fake"})


def test_pd_fake_transfer_keeps_a_real_backend_and_tells_the_router():
    s = replica_spec({**PD, "fake_transfer": True})
    assert s["fake_transfer"] is True and s["transfer_backend"] == "mooncake_tcp"
    assert role_engine_args(s, 0)["disaggregation-transfer-backend"] == "mooncake_tcp"  # the prefill starts
    assert "--fake-transfer" in router_args(s)
    assert replica_spec(PD)["fake_transfer"] is False and "--fake-transfer" not in router_args(
        replica_spec(PD)
    )
    vllm = {"n": 2, "policy": "pd", "pd_protocol": "vllm", "fake_transfer": True}  # SGLang-only key
    for bad in ({**PD, "fake_transfer": "yes"}, vllm):
        with pytest.raises(ValueError):
            replica_spec(bad)


# ---- policy pd: sticky prefill, per-role engine flags ----------------------------------------------------


def _pd(roles, **kw):
    return Router(len(roles), "pd", roles=roles, **kw)


def test_pd_sticky_is_off_by_default_and_least_loaded_as_before():
    r = _pd(["prefill", "prefill", "decode", "decode"])
    assert not r.needs_body and not r.prefill_sticky
    r.started(0)
    assert r.pick_pd(RequestInfo(prefix_key=0))[0] == 1  # key says prefill 0, load says 1


def test_pd_sticky_2p_2d_same_key_same_prefill_decode_least_loaded():
    r = _pd(["prefill", "prefill", "decode", "decode"], prefill_sticky=True)
    assert r.needs_body
    assert r.info(chat("conv A")).prefix_key is not None
    for key in range(8):
        picks = {r.pick_pd(RequestInfo(prefix_key=key))[0] for _ in range(5)}
        assert picks == {key % 2}  # prefill replicas are 0 and 1
    r.started(2)
    assert r.pick_pd(RequestInfo(prefix_key=3))[1] == 3  # decode: least loaded, not sticky
    assert {r.pick_pd(RequestInfo(prefix_key=k))[0] for k in range(40)} == {0, 1}  # both prefills used


def test_pd_sticky_3p_1d_spreads_keys_over_the_three_prefills():
    r = _pd(["prefill", "prefill", "prefill", "decode"], prefill_sticky=True)
    assert [r.pick_pd(RequestInfo(prefix_key=k)) for k in range(6)] == [(k % 3, 3) for k in range(6)]


def test_pd_sticky_falls_back_to_least_loaded_beyond_the_margin():
    r = _pd(["prefill", "prefill", "decode"], prefill_sticky=True, prefill_sticky_margin=2)
    for _ in range(2):
        r.started(0)
    assert r.pick_pd(RequestInfo(prefix_key=0))[0] == 0  # 2 above the least loaded: within the margin
    r.started(0)
    assert r.pick_pd(RequestInfo(prefix_key=0))[0] == 1  # 3 above: overloaded, go to the least loaded
    assert r.stats()["sticky_fallbacks"] == 1


def test_pd_sticky_without_a_key_or_with_one_prefill_is_least_loaded():
    r = _pd(["prefill", "prefill", "decode"], prefill_sticky=True)
    r.started(0)
    assert r.pick_pd(RequestInfo())[0] == 1 and r.pick_pd(None)[0] == 1
    one = _pd(["prefill", "decode", "decode"], prefill_sticky=True)
    assert one.pick_pd(RequestInfo(prefix_key=5))[0] == 0


def test_prefill_sticky_only_with_pd_and_a_sane_margin():
    with pytest.raises(ValueError, match="policy pd"):
        Router(2, "least_loaded", prefill_sticky=True)
    with pytest.raises(ValueError, match="margin"):
        _pd(["prefill", "decode"], prefill_sticky_margin=-1)


def test_replica_spec_sticky_default_off_and_cli_flags_when_on():
    four = {"n": 4, "roles": ["prefill", "prefill", "decode", "decode"]}
    off = replica_spec({**PD, **four})
    assert off["prefill_sticky"] is False and "--prefill-sticky" not in router_args(off)
    on = replica_spec({**PD, **four, "prefill_sticky": True, "prefill_sticky_margin": 3})
    assert router_args(on)[-3:] == ["--prefill-sticky", "--prefill-sticky-margin", "3"]
    for bad in ({"prefill_sticky": "yes"}, {"prefill_sticky_margin": -1}, {"prefill_sticky_margin": 1.5}):
        with pytest.raises(ValueError):
            replica_spec({**PD, **bad})
    with pytest.raises(ValueError, match="only go with policy pd"):
        replica_spec({"n": 2, "prefill_sticky": True})


def test_role_engine_args_override_the_shared_flags_per_role_and_default_to_nothing():
    roles = {"n": 4, "roles": ["prefill", "prefill", "decode", "decode"]}
    s = replica_spec({**PD, **roles, "role_engine_args": {"prefill": {"chunked-prefill-size": 2048}}})
    assert role_engine_args(s, 0)["chunked-prefill-size"] == 2048
    assert role_engine_args(s, 1)["chunked-prefill-size"] == 2048
    assert "chunked-prefill-size" not in role_engine_args(s, 2)  # decode keeps the shared value
    plain = replica_spec({**PD, **roles})
    assert "chunked-prefill-size" not in role_engine_args(plain, 0)
    v = replica_spec(
        {
            "n": 4,
            "policy": "pd",
            "roles": roles["roles"],
            "pd_protocol": "vllm",
            "role_engine_args": {"decode": {"max-num-seqs": 8}},
        }
    )
    assert role_engine_args(v, 2)["max-num-seqs"] == 8 and "max-num-seqs" not in role_engine_args(v, 0)
    for bad in ({"router": {}}, {"prefill": {"disaggregation-mode": "decode"}}, {"prefill": 3}, [1]):
        with pytest.raises(ValueError):
            replica_spec({**PD, **roles, "role_engine_args": bad})


def test_stream_watch_judges_a_forwarded_answer():
    from gateway.policies import StreamWatch

    def run(*pieces):
        w = StreamWatch()
        for p in pieces:
            w.feed(p)
        return w.result()

    done = b"data: [DONE]\n\n"
    ok = b'data: {"choices": [{"delta": {"content": "hi"}}]}\n\n' + done
    assert run(ok) is None and run(ok[:20], ok[20:]) is None  # chunk borders anywhere
    assert "boom" in run(b'data: {"error": {"message": "boom"}}\n\n' + done)
    assert "abort" in run(b'data: {"choices": [{"finish_reason": {"type": "abort"}}]}\n\n' + done)
    assert run(done) == "empty answer"
    assert run(ok.replace(done, b"")) == "stream ended without [DONE]"
    assert run(b'{"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]}') is None
    assert run(b'{"error": {"message": "bad"}}') is not None and run(b"<html>") is not None


# ---- length_aware + within_group prefix_hash (4 x L4 layouts, note 16 §9) ----


def _la(n=4, long_replicas=1, **kw):
    return Router(n, "length_aware", long_threshold_tokens=100, long_replicas=long_replicas,
                  chars_per_token=1.0, within_group="prefix_hash", **kw)  # fmt: skip


def test_within_group_default_is_unchanged_least_loaded():
    r = Router(4, "length_aware", long_threshold_tokens=10, chars_per_token=1.0)
    assert r.within_group == "least_loaded" and "group_fallbacks" not in r.stats()
    r.started(1)
    assert r.pick(r.info(chat("s"))) in (2, 3)  # least loaded, not by key


def test_within_group_1_long_plus_3_short_sticks_short_conversations():
    r = _la()
    for i in range(30):
        first = chat(f"user {i} opens")
        later = chat(f"user {i} opens", "answer", "more")
        a, b = r.pick(r.info(first)), r.pick(r.info(later))
        assert a == b and a in (1, 2, 3)  # short group, same replica every turn
    assert {r.pick(r.info(chat(f"u{i} x"))) for i in range(60)} == {1, 2, 3}  # spread over the 3
    assert r.pick(r.info(chat("z" * 500))) == 0  # the only long replica
    assert r.stats()["group_fallbacks"] == 0


def test_within_group_2_long_plus_2_short_sticks_both_groups():
    r = _la(long_replicas=2)
    longs = {r.pick(r.info(chat("L" * 500 + f"{i}"))) for i in range(40)}
    shorts = {r.pick(r.info(chat(f"s{i}"))) for i in range(40)}
    assert longs == {0, 1} and shorts == {2, 3}
    c = chat("L" * 500 + "7")
    assert len({r.pick(r.info(c)) for _ in range(5)}) == 1


def test_within_group_falls_back_to_least_loaded_beyond_the_margin():
    r = _la(within_group_margin=2)
    c = chat("fixed conversation")
    home = r.pick(r.info(c))
    for _ in range(2):
        r.started(home)
    assert r.pick(r.info(c)) == home  # 2 above the least loaded: within the margin
    r.started(home)
    assert r.pick(r.info(c)) != home and r.stats()["group_fallbacks"] == 1
    assert r.pick(RequestInfo(prompt_tokens=1)) in (1, 2, 3)  # no key: least loaded


def test_within_group_rules_and_spec():
    for bad in (dict(n=2), dict(policy="round_robin"), dict(within_group_margin=-1)):
        kw = {"n": 4, "policy": "length_aware", "within_group": "prefix_hash", **bad}
        with pytest.raises(ValueError):
            Router(kw.pop("n"), kw.pop("policy"), **kw)
    with pytest.raises(ValueError, match="within_group"):
        Router(4, "length_aware", within_group="random")
    s = replica_spec({"n": 4, "policy": "length_aware", "within_group": "prefix_hash"})
    assert s["within_group"] == "prefix_hash" and s["within_group_margin"] == 4
    assert router_args(s)[-4:] == ["--within-group", "prefix_hash", "--within-group-margin", "4"]
    for bad in ({"within_group": "prefix_hash", "n": 2}, {"within_group_margin": 1.5},
                {"within_group": "x"}):  # fmt: skip
        with pytest.raises(ValueError):
            replica_spec({"n": 4, "policy": "length_aware", **bad})


# ---- plan l40s-box-routing (43b): /metrics sampling and SGLang's own cache-aware router ----
def test_metrics_and_router_keys_are_absent_by_default_so_older_specs_stay_identical():
    s = replica_spec({"n": 2, "policy": "round_robin"})
    assert "metrics_every_s" not in s and "router" not in s


def test_metrics_every_s_is_kept_and_checked():
    assert replica_spec({"n": 2, "metrics_every_s": 5})["metrics_every_s"] == 5.0
    for bad in (0, -1, "x", True):
        with pytest.raises(ValueError, match="metrics_every_s"):
            replica_spec({"n": 2, "metrics_every_s": bad})
    # cli.route never sees it: the run samples /metrics itself
    assert "--metrics-every-s" not in router_args(replica_spec({"n": 2, "metrics_every_s": 5}))


def test_router_sglang_is_known_and_excludes_pd_and_triton_only_settings():
    assert replica_spec({"n": 2, "router": "sglang"})["router"] == "sglang"
    assert "router" not in replica_spec({"n": 2, "router": "triton"})  # the default: spec stays as before
    with pytest.raises(ValueError, match="router"):
        replica_spec({"n": 2, "router": "dynamo"})
    for bad in ({"policy": "pd"}, {"policy": "length_aware"}, {"admit": {"max_in_flight_long": 4}}):
        with pytest.raises(ValueError):
            replica_spec({"n": 2, "router": "sglang", **bad})
