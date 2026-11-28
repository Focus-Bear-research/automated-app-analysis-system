"""Proportions with honest uncertainty, for small-sample comparisons."""

from __future__ import annotations

import math
from dataclasses import dataclass

# z for a 95% two-sided interval.
Z_95 = 1.959963984540054


@dataclass(frozen=True)
class Proportion:
    successes: int
    total: int
    rate: float | None
    low: float | None
    high: float | None


def wilson_interval(successes: int, total: int, z: float = Z_95) -> Proportion:
    """Wilson score interval; unlike the normal approximation it behaves at 0%, 100% and small n."""
    if total == 0:
        return Proportion(successes, total, None, None, None)
    rate = successes / total
    denominator = 1 + z**2 / total
    centre = (rate + z**2 / (2 * total)) / denominator
    half_width = z * math.sqrt(rate * (1 - rate) / total + z**2 / (4 * total**2)) / denominator
    return Proportion(successes, total, rate, max(0.0, centre - half_width), min(1.0, centre + half_width))
