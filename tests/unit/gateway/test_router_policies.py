"""Replica router policies (src/gateway/domain.py): round robin, least loaded, length aware, prefix hash."""

import pytest

from gateway.domain import (
    RequestInfo,
    Router,
    estimate_tokens,
    prefix_key,
    replica_spec,
    router_args,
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
