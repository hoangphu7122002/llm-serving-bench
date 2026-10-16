"""Workload specs: length distributions, sessions, think time."""

import random
import statistics

import pytest

from workload.spec.domain.spec import Length, ThinkTime, WorkloadSpec


def test_fixed_length_always_returns_its_value():
    rng = random.Random(0)
    assert {Length.fixed(512).sample(rng) for _ in range(20)} == {512}


def test_lognormal_length_matches_its_median_and_p90():
    rng = random.Random(0)
    xs = sorted(Length.lognormal(median=800, p90=3000).sample(rng) for _ in range(20_000))
    assert statistics.median(xs) == pytest.approx(800, rel=0.05)
    assert xs[int(0.9 * len(xs))] == pytest.approx(3000, rel=0.05)


def test_lognormal_length_is_clipped_to_its_bounds():
    rng = random.Random(0)
    xs = [Length.lognormal(median=800, p90=3000, min=100, max=4000).sample(rng) for _ in range(5_000)]
    assert min(xs) >= 100 and max(xs) <= 4000


MIX_YAML = """
name: assistant-mix
classes:
  chat: {share: 0.6, first_tok: {median: 800, p90: 3000}, followup_tok: 120, out_tok: 250}
  rag:  {share: 0.3, first_tok: 4000, out_tok: 150}
  code: {share: 0.1, first_tok: 600, out_tok: {median: 500, p90: 1500, max: 4000}}
turns: {median: 3, p90: 8, max: 20}
think: {read_wpm: 250, type_wpm: 40, pause_s: 5}
"""


def test_spec_is_read_from_yaml_with_ints_as_fixed_and_maps_as_lognormal():
    spec = WorkloadSpec.from_yaml(MIX_YAML)
    assert [(c.name, c.share) for c in spec.classes] == [("chat", 0.6), ("rag", 0.3), ("code", 0.1)]
    chat, rag, code = spec.classes
    assert chat.first_tok == Length.lognormal(median=800, p90=3000)
    assert chat.followup_tok == Length.fixed(120)
    assert rag.followup_tok == rag.first_tok  # follow-up defaults to the first-turn length
    assert code.out_tok == Length.lognormal(median=500, p90=1500, max=4000)
    assert spec.turns == Length.lognormal(median=3, p90=8, max=20)


def test_class_shares_must_add_up_to_one():
    with pytest.raises(ValueError, match="shares"):
        WorkloadSpec.from_yaml(MIX_YAML.replace("share: 0.1", "share: 0.2"))


def test_think_time_is_reading_the_answer_plus_typing_the_next_message_plus_a_pause():
    z = ThinkTime(read_wpm=250, type_wpm=40, pause_s=5, type_cap_s=60)
    # 200 tokens ≈ 150 words: read in 36 s; type 40 tokens ≈ 30 words in 45 s
    assert z.seconds(out_tok=200, next_tok=40) == pytest.approx(36 + 45 + 5)


def test_long_messages_are_pasted_not_typed():
    z = ThinkTime(read_wpm=250, type_wpm=40, pause_s=0, type_cap_s=60)
    assert z.seconds(out_tok=0, next_tok=4000) == pytest.approx(60)


def test_fixed_think_time_overrides_the_reading_and_typing_model():
    assert ThinkTime(fixed_s=30).seconds(out_tok=5000, next_tok=4000) == 30


def test_lognormal_think_time_hits_median_and_p90():
    z = ThinkTime(median_s=103, p90_s=1032)
    rng = random.Random(0)
    xs = sorted(z.seconds(100, 50, rng) for _ in range(20000))
    assert xs[len(xs) // 2] == pytest.approx(103, rel=0.04)
    assert xs[int(len(xs) * 0.9)] == pytest.approx(1032, rel=0.06)


def test_lognormal_think_time_loads_from_yaml_and_needs_an_rng():
    old = "think: {read_wpm: 250, type_wpm: 40, pause_s: 5}"
    spec = WorkloadSpec.from_yaml(MIX_YAML.replace(old, "think: {median_s: 103, p90_s: 1032}"))
    assert (spec.think.median_s, spec.think.p90_s) == (103, 1032)
    with pytest.raises(ValueError, match="rng"):
        spec.think.seconds(1, 1)


def test_lognormal_think_time_needs_both_median_and_p90():
    with pytest.raises(ValueError, match="together"):
        ThinkTime(median_s=103)


def test_vlm_images_spec_is_one_single_turn_image_class_with_the_trace_think_time():
    from pathlib import Path

    root = Path(__file__).parents[3] / "workloads" / "specs"
    vlm = WorkloadSpec.from_yaml((root / "vlm-images.yaml").read_text())
    mix = WorkloadSpec.from_yaml((root / "assistant-mix.yaml").read_text())
    (c,) = vlm.classes
    rng = random.Random(0)
    got = (c.name, c.share, c.first_tok.sample(rng), c.out_tok.sample(rng), c.turns.sample(rng))
    assert got == ("vlm", 1.0, 200, 300, 1) and vlm.turns.sample(rng) == 1
    assert vlm.think == mix.think
    assert [x.name for x in mix.classes] == ["chat", "rag", "code"]  # the text workload is unchanged
