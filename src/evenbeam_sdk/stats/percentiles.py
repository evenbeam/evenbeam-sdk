"""Percentiles with linear interpolation."""

import math
from collections.abc import Sequence

from scipy.stats import binom


class Percentiles:
    @staticmethod
    def of(values: Sequence[float], q: float) -> float:
        """Percentile ``q`` (0..100) with linear interpolation between ranks."""
        if not values:
            raise ValueError("percentile of an empty sequence")
        ordered = sorted(values)
        position = (len(ordered) - 1) * q / 100.0
        lower, upper = math.floor(position), math.ceil(position)
        fraction = position - lower
        return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction

    @classmethod
    def upper_bound(
        cls, values: Sequence[float], q: float, confidence: float = 0.95
    ) -> float | None:
        """One-sided upper confidence bound of percentile ``q`` (0..100).

        The bound is the order statistic whose rank a binomial count reaches
        with at least ``confidence``. It assumes no distribution, and None
        means that the sample is too small for a bound (Conover, W. J.
        (1999). Practical Nonparametric Statistics, 3rd ed., section 3.2).
        """
        n = len(values)
        rank = int(binom.ppf(confidence, n, q / 100.0)) + 1
        return sorted(values)[rank - 1] if rank <= n else None

    @staticmethod
    def needed_n(q: float, confidence: float = 0.95) -> int:
        """The smallest sample that has an upper bound: 59 for p95 at 95%."""
        return math.ceil(math.log(1 - confidence) / math.log(q / 100.0))

    @classmethod
    def summary(cls, values: Sequence[float]) -> dict[str, float]:
        """p50, p95 and p99 of the values."""
        return {f"p{q}": cls.of(values, q) for q in (50, 95, 99)}
