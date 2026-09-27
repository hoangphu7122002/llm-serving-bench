"""GSM8K scoring: pull the final number out of a free-form answer and compare with the gold one."""

import pytest

from quality.domain.gsm8k import extract_answer, gold_answer, is_correct, prompt_for


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("She has 3 + 4 = 7 apples.\n#### 7", "7"),
        ("The total is $1,250.", "1250"),  # last number, commas and $ removed
        ("So x = 18.0 in the end", "18"),  # 18.0 == 18
        ("First 5, then 12, finally -3", "-3"),
        ("#### 42\nChecking: 6 * 7 = 42 and 43 is wrong", "42"),  # an explicit #### wins over the last number
        ("I don't know", None),
    ],
)
def test_extracts_the_final_number(text, answer):
    assert extract_answer(text) == answer


def test_gold_answer_is_after_the_hashes_in_the_dataset():
    assert gold_answer("Natalia sold 48/2 = <<48/2=24>>24 clips...\n#### 72") == "72"


def test_correct_only_when_the_numbers_match():
    assert is_correct("... so the answer is 72.", gold="72")
    assert not is_correct("... so the answer is 71.", gold="72")
    assert not is_correct("no idea", gold="72")


def test_prompt_asks_for_the_answer_after_hashes():
    p = prompt_for("How many legs do 3 cats have?")
    assert "How many legs do 3 cats have?" in p and "####" in p
