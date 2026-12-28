"""Polite crawling rate limiter with randomized delays."""

from __future__ import annotations

import random
import time


class RateLimiter:
    """Sleeps for a random interval between ``min_delay`` and ``max_delay`` seconds."""

    def __init__(self, min_delay: float = 1.5, max_delay: float = 3.5) -> None:
        if min_delay < 0:
            raise ValueError(f"min_delay must be >= 0, got {min_delay}")
        if max_delay < min_delay:
            raise ValueError(
                f"max_delay ({max_delay}) must be >= min_delay ({min_delay})"
            )
        self.min_delay = float(min_delay)
        self.max_delay = float(max_delay)

    def wait(self) -> float:
        """Sleep for a randomized duration and return the elapsed sleep target."""
        delay = random.uniform(self.min_delay, self.max_delay)
        if delay > 0:
            time.sleep(delay)
        return delay
