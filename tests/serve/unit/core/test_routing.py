import pytest

from serve.core.errors import UnknownModel
from serve.core.routing.route import ModelRoute
from serve.core.routing.router import Router

ROUTES = {
    "llm": ModelRoute("llm", "short", "long", 3000),
    "emb": ModelRoute("emb", "embed"),
}


def test_short_and_long_prompts_go_to_their_own_pool():
    r = Router(ROUTES)
    assert r.pool_for({"model": "llm", "messages": [{"role": "user", "content": "hi"}]}) == "short"
    big = {"model": "llm", "messages": [{"role": "user", "content": "x" * 12000}]}  # ~3400 tokens
    assert r.pool_for(big) == "long"


def test_model_without_long_pool_never_splits():
    assert Router(ROUTES).pool_for({"model": "emb", "input": "y" * 50000}) == "embed"


def test_unknown_model_raises():
    with pytest.raises(UnknownModel):
        Router(ROUTES).pool_for({"model": "nope"})


def test_prompt_text_reads_text_parts_and_skips_images():
    body = {
        "messages": [{"content": [{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {}}]}]
    }
    assert Router.prompt_text(body) == "a"
