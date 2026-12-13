"""Deterministic pay statistics. No LLM computes a number here.

Pipeline for each relevant posting:
1. Skip it if pay is missing or Adzuna PREDICTED it (an estimate is not disclosed pay).
2. Point value = midpoint of min/max (or whichever one exists).
3. Decide the pay period: the LLM's hint from the text first ("per hour"),
   otherwise magnitude rules per currency, otherwise assume annual.
4. Convert to annual: hourly x 2080 (40h x 52w), daily x 260, monthly x 12.
Then remove extreme outliers (Tukey fences, 3 x IQR, only when n >= 10) and
report P25 / median / P75 in ONE currency and ONE period (annual).
"""

from __future__ import annotations

import statistics
from typing import Optional

from talent_scout.schemas.brief import PostingFacts, SalaryStats
from talent_scout.state import Posting

HOURS_PER_YEAR = 2080
DAYS_PER_YEAR = 260
MONTHS_PER_YEAR = 12

# Below these values a pay figure is almost certainly hourly / monthly, not annual.
# (hourly_max, monthly_max) per currency. Unknown currencies use the USD-like default.
PERIOD_THRESHOLDS: dict[str, tuple[float, float]] = {
    "USD": (200, 20_000), "GBP": (200, 15_000), "EUR": (200, 15_000), "CAD": (250, 20_000),
    "AUD": (250, 20_000), "NZD": (250, 20_000), "SGD": (300, 25_000), "CHF": (250, 25_000),
    "INR": (2_000, 150_000), "BRL": (500, 40_000), "MXN": (1_000, 80_000),
    "PLN": (500, 40_000), "ZAR": (2_000, 150_000),
}
DEFAULT_THRESHOLDS = (200, 20_000)


def point_value(p: Posting) -> Optional[float]:
    values = [v for v in (p.salary_min, p.salary_max) if v is not None and v > 0]
    if not values:
        return None
    return sum(values) / len(values)


def _period_by_magnitude(value: float, currency: str) -> str:
    hourly_max, monthly_max = PERIOD_THRESHOLDS.get(currency, DEFAULT_THRESHOLDS)
    if value < hourly_max:
        return "hour"
    if value < monthly_max:
        return "month"
    return "year"


# A hint is rejected when the number's size makes it impossible:
# an annual-sized figure can't be hourly/daily, an hourly-sized one can't be monthly/annual.
_IMPOSSIBLE = {"year": {"hour", "day"}, "hour": {"month", "year"}}


def infer_period(value: float, currency: str, hint: str = "unknown") -> str:
    """Pay period: the LLM's text hint if plausible, else the magnitude rule.

    The hint comes from untrusted posting text read by an LLM, so it is
    checked: "per hour" on 900,000 INR would otherwise become 1.87 billion a year.
    """
    by_size = _period_by_magnitude(value, currency)
    if hint in {"hour", "day", "month", "year"} and hint not in _IMPOSSIBLE.get(by_size, set()):
        return hint
    return by_size


def to_annual(value: float, period: str) -> float:
    return value * {"hour": HOURS_PER_YEAR, "day": DAYS_PER_YEAR, "month": MONTHS_PER_YEAR}.get(period, 1)


def _quartiles(values: list[float]) -> tuple[float, float, float]:
    if len(values) == 1:
        return values[0], values[0], values[0]
    q1, q2, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return q1, q2, q3


def salary_stats(relevant: list[Posting], facts: dict[str, PostingFacts], currency: str) -> SalaryStats:
    n_relevant = len(relevant)
    predicted = [p for p in relevant if p.salary_is_predicted and point_value(p) is not None]
    conversions = {"hour": 0, "day": 0, "month": 0}
    annual: list[tuple[float, str]] = []  # (annual value, posting id)

    for p in relevant:
        if p.salary_is_predicted:
            continue
        value = point_value(p)
        if value is None:
            continue
        hint = facts[p.id].pay_period_hint if p.id in facts else "unknown"
        period = infer_period(value, currency, hint)
        if period in conversions:
            conversions[period] += 1
        annual.append((to_annual(value, period), p.id))

    outliers = 0
    if len(annual) >= 10:
        q1, _, q3 = _quartiles([v for v, _ in annual])
        iqr = q3 - q1
        low, high = q1 - 3 * iqr, q3 + 3 * iqr
        kept = [(v, i) for v, i in annual if low <= v <= high]
        outliers = len(annual) - len(kept)
        annual = kept

    stats = SalaryStats(
        currency=currency,
        n_disclosed=len(annual),
        n_relevant=n_relevant,
        disclosure_rate=round(len(annual) / n_relevant, 3) if n_relevant else 0.0,
        n_predicted_excluded=len(predicted),
        n_converted_hourly=conversions["hour"],
        n_converted_daily=conversions["day"],
        n_converted_monthly=conversions["month"],
        n_outliers_removed=outliers,
        evidence_ids=[i for _, i in annual][:5],
    )
    if not annual:
        stats.note = "No postings disclosed pay (predicted salaries are excluded)."
        return stats

    values = sorted(v for v, _ in annual)
    p25, median, p75 = _quartiles(values)
    stats.p25, stats.median, stats.p75 = round(p25), round(median), round(p75)
    stats.min, stats.max = round(values[0]), round(values[-1])
    if len(values) == 1:
        stats.note = "Only one posting disclosed pay; the range is a single value."
    return stats
