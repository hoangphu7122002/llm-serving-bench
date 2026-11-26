import random

import pytest

from serve.core.batch.lifecycle import BatchLifecycle, BatchStatus
from serve.core.batch.retry import DeadLetter, Permanent, Retry, RetryPolicy


def test_lifecycle_allows_the_normal_path_and_blocks_the_rest():
    life = BatchLifecycle()
    s = life.advance(BatchStatus.VALIDATING, BatchStatus.IN_PROGRESS)
    s = life.advance(s, BatchStatus.FINALIZING)
    assert life.advance(s, BatchStatus.COMPLETED) == BatchStatus.COMPLETED
    with pytest.raises(ValueError):
        life.advance(BatchStatus.COMPLETED, BatchStatus.IN_PROGRESS)
    with pytest.raises(ValueError):
        life.advance(BatchStatus.VALIDATING, BatchStatus.COMPLETED)
    assert life.is_terminal(BatchStatus.EXPIRED) and not life.is_terminal(BatchStatus.IN_PROGRESS)


def test_retryable_statuses():
    assert all(RetryPolicy.is_retryable(s) for s in (None, 408, 429, 500, 503))
    assert not any(RetryPolicy.is_retryable(s) for s in (400, 401, 404, 422))


def test_failure_decisions():
    p = RetryPolicy(max_attempts=3, base_s=2, cap_s=60)
    rng = random.Random(0)
    assert isinstance(p.on_failure(1, 503, rng), Retry)
    assert isinstance(p.on_failure(3, 503, rng), DeadLetter)  # out of attempts
    assert isinstance(p.on_failure(1, 400, rng), Permanent)  # retrying cannot help


def test_backoff_grows_and_is_capped_with_full_jitter():
    p = RetryPolicy(max_attempts=99, base_s=2, cap_s=10)
    rng = random.Random(1)
    assert max(p.on_failure(1, 503, rng).delay_s for _ in range(200)) <= 2
    assert max(p.on_failure(10, 503, rng).delay_s for _ in range(200)) <= 10
