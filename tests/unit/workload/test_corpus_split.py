"""Held-out split of the corpus: load prompts and quality prompts never overlap."""

import pytest

from workload.corpus.domain import is_held_out, split

TEXTS = [f"prompt number {i} about topic {i % 13}" for i in range(5000)]


def test_split_is_a_deterministic_function_of_the_text():
    assert [is_held_out(t) for t in TEXTS] == [is_held_out(t) for t in TEXTS]
    assert split(list(reversed(TEXTS)), "eval") == list(reversed(split(TEXTS, "eval")))  # order-free


def test_about_one_text_in_ten_is_held_out():
    assert 0.08 < len(split(TEXTS, "eval")) / len(TEXTS) < 0.12


def test_parts_are_disjoint_and_cover_everything():
    load, held = split(TEXTS, "load"), split(TEXTS, "eval")
    assert not set(load) & set(held)
    assert sorted(load + held) == sorted(TEXTS)
    assert split(TEXTS, None) == TEXTS


def test_unknown_part_is_rejected():
    with pytest.raises(ValueError):
        split(TEXTS, "train")
