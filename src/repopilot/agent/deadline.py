"""A single monotonic deadline shared by all stages of one bounded run."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass


class DeadlineExceededError(TimeoutError):
    """Raised when an operation is considered after the run deadline."""


@dataclass(frozen=True, slots=True)
class RunDeadline:
    """Absolute monotonic deadline; cleanup can still overrun while resources are released."""

    expires_at: float
    clock: Callable[[], float] = time.monotonic
    started_at: float = 0.0

    @classmethod
    def after(cls, seconds: float, *, clock: Callable[[], float] = time.monotonic) -> RunDeadline:
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, int | float)
            or not math.isfinite(seconds)
            or seconds <= 0
        ):
            raise ValueError("Deadline duration must be positive and finite.")
        now = _clock_value(clock)
        return cls(now + float(seconds), clock, now)

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self.expires_at - _clock_value(self.clock))

    @property
    def expired(self) -> bool:
        return self.remaining_seconds <= 0

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, _clock_value(self.clock) - self.started_at)

    def bounded_timeout(self, configured_timeout: float) -> float:
        if (
            isinstance(configured_timeout, bool)
            or not isinstance(configured_timeout, int | float)
            or not math.isfinite(configured_timeout)
            or configured_timeout <= 0
        ):
            raise ValueError("Operation timeout must be positive and finite.")
        remaining = self.remaining_seconds
        if remaining <= 0:
            raise DeadlineExceededError("wall_time_deadline_exceeded")
        return min(float(configured_timeout), remaining)


def _clock_value(clock: Callable[[], float]) -> float:
    value = clock()
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError("Monotonic clock must return a finite number.")
    return float(value)
