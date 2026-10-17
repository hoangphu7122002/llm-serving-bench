"""What to do when one batch task fails: retry later, dead-letter it, or record it as a permanent error."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Retry:
    delay_s: float


@dataclass(frozen=True)
class DeadLetter:
    reason: str  # kept in the DLQ for a person to inspect and redrive


@dataclass(frozen=True)
class Permanent:
    reason: str  # goes to errors.jsonl, not the DLQ: retrying cannot help


class RetryPolicy:
    def __init__(self, max_attempts: int = 4, base_s: float = 2.0, cap_s: float = 60.0):
        self.max_attempts, self.base_s, self.cap_s = max_attempts, base_s, cap_s

    @staticmethod
    def is_retryable(status: int | None) -> bool:
        """Overload and transport trouble can pass; a 400 can never succeed."""
        return status is None or status in (408, 429) or status >= 500

    def on_failure(
        self, attempt: int, status: int | None, rng: random.Random | None = None
    ) -> Retry | DeadLetter | Permanent:
        """`attempt` = how many times the task has been tried, counting the one that just failed."""
        if not self.is_retryable(status):
            return Permanent(f"status {status}")
        if attempt >= self.max_attempts:
            return DeadLetter(f"{attempt} attempts, last status {status}")
        ceiling = min(self.cap_s, self.base_s * 2 ** (attempt - 1))
        return Retry((rng or random).uniform(0, ceiling))  # full jitter
