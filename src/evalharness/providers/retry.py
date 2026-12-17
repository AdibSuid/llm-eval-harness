"""Retry loop: exponential backoff with full jitter, Retry-After, per-attempt timeout."""

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar

from evalharness.providers.base import ProviderError, ProviderTimeoutError, RateLimitError

T = TypeVar("T")
Sleep = Callable[[float], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 1.0
    max_delay_s: float = 30.0
    attempt_timeout_s: float = 60.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("RetryPolicy.max_attempts must be >= 1")
        if self.base_delay_s < 0 or self.max_delay_s < self.base_delay_s:
            raise ValueError("RetryPolicy needs 0 <= base_delay_s <= max_delay_s")
        if self.attempt_timeout_s <= 0:
            raise ValueError("RetryPolicy.attempt_timeout_s must be > 0")

    def backoff_s(self, failed_attempt: int, rng: random.Random) -> float:
        """Full jitter: uniform(0, min(cap, base * 2^(n-1))). Spreads retries from many
        concurrent workers instead of having them all retry at the same instant."""
        ceiling = min(self.max_delay_s, self.base_delay_s * 2 ** (failed_attempt - 1))
        return rng.uniform(0.0, ceiling)


class ProviderCallError(Exception):
    """The call failed for good: the last provider error plus how many attempts were made."""

    def __init__(self, cause: ProviderError, attempts: int) -> None:
        super().__init__(f"{type(cause).__name__} after {attempts} attempt(s): {cause}")
        self.cause = cause
        self.attempts = attempts


async def call_with_retries(
    fn: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    *,
    sleep: Sleep = asyncio.sleep,
    rng: random.Random | None = None,
    on_attempt: Callable[[int], object] | None = None,
) -> tuple[T, int]:
    """Run ``fn`` until it succeeds or fails for good. Returns (value, attempts).

    Raises:
        ProviderCallError: non-retryable error, attempts exhausted, or a Retry-After longer
            than ``policy.max_delay_s`` (waiting that long would stall the whole run).
    """
    rng = rng if rng is not None else random.Random()
    for attempt in range(1, policy.max_attempts + 1):
        if on_attempt is not None:
            on_attempt(attempt)
        try:
            async with asyncio.timeout(policy.attempt_timeout_s):
                return await fn(), attempt
        except TimeoutError:
            error: ProviderError = ProviderTimeoutError(
                f"attempt exceeded {policy.attempt_timeout_s}s timeout"
            )
        except ProviderError as exc:
            error = exc

        if not error.retryable or attempt == policy.max_attempts:
            raise ProviderCallError(error, attempt)
        delay = policy.backoff_s(attempt, rng)
        if isinstance(error, RateLimitError) and error.retry_after_s is not None:
            if error.retry_after_s > policy.max_delay_s:
                raise ProviderCallError(error, attempt)
            delay = max(delay, error.retry_after_s)
        await sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover
