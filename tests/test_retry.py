"""Retry policy: exponential backoff with full jitter, Retry-After, per-attempt timeouts."""

import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from evalharness.providers.base import (
    ContentBlockedError,
    PermanentProviderError,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
    TransientProviderError,
)
from evalharness.providers.retry import ProviderCallError, RetryPolicy, call_with_retries

pytestmark = pytest.mark.anyio


class Recorder:
    """Stands in for asyncio.sleep so tests assert delays without waiting."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


def scripted(*outcomes: object) -> tuple[list[int], Callable[[], Awaitable[str]]]:
    calls: list[int] = []
    queue = list(outcomes)

    async def fn() -> str:
        calls.append(1)
        outcome = queue.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        assert isinstance(outcome, str)
        return outcome

    return calls, fn


POLICY = RetryPolicy(max_attempts=3, base_delay_s=1.0, max_delay_s=30.0, attempt_timeout_s=5.0)


async def test_success_on_first_attempt_does_not_sleep() -> None:
    sleep = Recorder()
    _, fn = scripted("ok")

    value, attempts = await call_with_retries(fn, POLICY, sleep=sleep)

    assert (value, attempts) == ("ok", 1)
    assert sleep.delays == []


async def test_retries_transient_errors_with_full_jitter_backoff() -> None:
    sleep = Recorder()
    calls, fn = scripted(TransientProviderError("503"), ProviderTimeoutError("slow"), "ok")

    value, attempts = await call_with_retries(
        fn,
        POLICY,
        sleep=sleep,
        rng=random.Random(7),
    )

    expected_rng = random.Random(7)
    assert (value, attempts, len(calls)) == ("ok", 3, 3)
    assert sleep.delays == [expected_rng.uniform(0, 1.0), expected_rng.uniform(0, 2.0)]


async def test_backoff_ceiling_is_capped_at_max_delay() -> None:
    class Ceiling(random.Random):
        def uniform(self, a: float, b: float) -> float:
            return max(a, b)

    policy = RetryPolicy(max_attempts=5, base_delay_s=10.0, max_delay_s=15.0)

    assert [policy.backoff_s(n, Ceiling()) for n in (1, 2, 3, 4)] == [10.0, 15.0, 15.0, 15.0]


@pytest.mark.parametrize(
    "error",
    [
        PermanentProviderError("401 bad key"),
        ContentBlockedError("SAFETY"),
        ProviderError("unknown"),
    ],
)
async def test_non_retryable_errors_fail_immediately(error: ProviderError) -> None:
    sleep = Recorder()
    calls, fn = scripted(error, "never reached")

    with pytest.raises(ProviderCallError) as exc:
        await call_with_retries(fn, POLICY, sleep=sleep)

    assert exc.value.cause is error
    assert exc.value.attempts == 1
    assert len(calls) == 1
    assert sleep.delays == []


async def test_gives_up_after_max_attempts_with_last_error() -> None:
    last = TransientProviderError("still 503")
    calls, fn = scripted(TransientProviderError("503"), TransientProviderError("503"), last)

    with pytest.raises(ProviderCallError) as exc:
        await call_with_retries(fn, POLICY, sleep=Recorder())

    assert exc.value.cause is last
    assert exc.value.attempts == 3
    assert len(calls) == 3
    assert str(exc.value) == "TransientProviderError after 3 attempt(s): still 503"


async def test_honours_retry_after_when_longer_than_backoff() -> None:
    sleep = Recorder()
    _, fn = scripted(RateLimitError("429", retry_after_s=12.5), "ok")

    _, attempts = await call_with_retries(fn, POLICY, sleep=sleep)

    assert attempts == 2
    assert sleep.delays == [12.5]


async def test_retry_after_beyond_max_delay_fails_fast() -> None:
    sleep = Recorder()
    error = RateLimitError("quota exhausted", retry_after_s=3600.0)
    _, fn = scripted(error, "ok")

    with pytest.raises(ProviderCallError) as exc:
        await call_with_retries(fn, POLICY, sleep=sleep)

    assert exc.value.cause is error
    assert exc.value.attempts == 1
    assert sleep.delays == []


async def test_attempt_timeout_becomes_retryable_provider_timeout() -> None:
    attempts_seen: list[int] = []

    async def hangs() -> str:
        await asyncio.sleep(10)
        return "never"

    policy = RetryPolicy(
        max_attempts=2, base_delay_s=0.01, max_delay_s=0.01, attempt_timeout_s=0.01
    )

    with pytest.raises(ProviderCallError) as exc:
        await call_with_retries(hangs, policy, sleep=Recorder(), on_attempt=attempts_seen.append)

    assert isinstance(exc.value.cause, ProviderTimeoutError)
    assert exc.value.attempts == 2
    assert attempts_seen == [1, 2]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_attempts": 0},
        {"base_delay_s": -1.0},
        {"base_delay_s": 5.0, "max_delay_s": 1.0},
        {"attempt_timeout_s": 0.0},
    ],
)
def test_policy_rejects_invalid_settings(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="RetryPolicy"):
        RetryPolicy(**kwargs)
