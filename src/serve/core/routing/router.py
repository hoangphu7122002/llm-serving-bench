"""Pick the pool for a request: by model name, then (for LLMs) by prompt length."""

from __future__ import annotations

from collections.abc import Mapping

from serve.core.errors import UnknownModel
from serve.core.routing.route import ModelRoute

DEFAULT_CHARS_PER_TOKEN = 3.5


class Router:
    def __init__(self, routes: Mapping[str, ModelRoute], chars_per_token: float = DEFAULT_CHARS_PER_TOKEN):
        self.routes = routes
        self.chars_per_token = chars_per_token

    def pool_for(self, body: Mapping) -> str:
        """Raises UnknownModel when the model name matches no route."""
        route = self.routes.get(str(body.get("model", "")))
        if route is None:
            raise UnknownModel(body.get("model"))
        tokens = self.estimate_tokens(self.prompt_text(body))
        if route.pool_long and tokens >= route.long_threshold_tokens:
            return route.pool_long
        return route.pool_short

    def estimate_tokens(self, text: str) -> int:
        """A cheap estimate: the router only has to tell 'long' (>= ~3000 tokens) from 'short'."""
        return max(1, round(len(text) / self.chars_per_token))

    @staticmethod
    def prompt_text(body: Mapping) -> str:
        """The text of a chat or embeddings body (images are ignored: their cost is not text)."""
        parts: list[str] = []
        for m in body.get("messages") or []:
            content = m.get("content", "")
            if isinstance(content, str):
                parts.append(content)
            else:
                parts += [
                    p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
                ]
        inp = body.get("input")
        if isinstance(inp, str):
            parts.append(inp)
        elif isinstance(inp, list):
            parts += [x for x in inp if isinstance(x, str)]
        return "\n".join(parts)
