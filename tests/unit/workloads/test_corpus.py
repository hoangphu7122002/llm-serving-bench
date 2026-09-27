"""Pure extraction rules used when building the prompt corpora."""

from workloads.adapters.corpus import is_permissive_code, sharegpt_user_turns


def test_sharegpt_keeps_only_non_empty_user_turns():
    record = {
        "id": "x",
        "conversations": [
            {"from": "human", "value": "How do I sort a list?"},
            {"from": "gpt", "value": "Use sorted()."},
            {"from": "human", "value": "   "},
            {"from": "human", "value": "And in reverse?"},
        ],
    }
    assert sharegpt_user_turns(record) == ["How do I sort a list?", "And in reverse?"]


def test_only_permissively_licensed_code_is_used():
    assert is_permissive_code({"license": "mit", "content": "x = 1\n" * 50})
    assert is_permissive_code({"license": "apache-2.0", "content": "x = 1\n" * 50})
    assert not is_permissive_code({"license": "gpl-3.0", "content": "x = 1\n" * 50})
    assert not is_permissive_code({"license": "mit", "content": "x = 1\n"})  # too short to be useful
