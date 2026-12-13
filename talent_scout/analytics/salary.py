"""Deterministic pay statistics. No LLM computes a number here.

Pipeline for each relevant posting (every exclusion is counted, never silent):
1. Skip if Adzuna PREDICTED the pay: an estimate is not disclosed pay.
2. Skip if there is no pay at all. Missing pay is missing, never zero.
3. Skip if min > max (invalid range; we don't guess which bound is wrong).
4. Skip if the pay is in another currency than the report: no verified exchange
   rate is available, so incompatible currencies are excluded with a warning.
5. Point value: midpoint (min + max) / 2 when both bounds exist; otherwise the
   single bound given (counted as n_single_bound).
6. Period: the LLM's hint from the text if it is plausible for the number's
   size, else magnitude rules per currency, else annual.
7. Annualise ONCE: hour x 2080 (40 h x 52 weeks), day x 260 (5 days x 52 weeks),
   month x 12, year x 1. A figure that is already annual-sized is never
   annualised again (an "hour" hint on 900,000 is rejected in step 6).
8. Skip annual values outside a plausible band for the currency.
Then remove extreme outliers (Tukey fences at 3 x IQR, only when n >= 10) and
report Q1 / median / Q3 (statistics.quantiles, method="inclusive") in ONE
currency and ONE period (annual).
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

# Plausible ANNUAL pay per currency (low, high). Outside = data error, excluded.
PLAUSIBLE_ANNUAL: dict[str, tuple[float, float]] = {
    "USD": (5_000, 2_000_000), "GBP": (4_000, 1_500_000), "EUR": (4_000, 1_500_000),
    "CAD": (5_000, 2_500_000), "AUD": (5_000, 2_500_000), "NZD": (5_000, 2_500_000),
    "SGD": (6_000, 3_000_000), "CHF": (10_000, 3_000_000), "INR": (50_000, 200_000_000),
    "BRL": (10_000, 10_000_000), "MXN": (30_000, 40_000_000), "PLN": (10_000, 10_000_000),
    "ZAR": (20_000, 40_000_000),
}
DEFAULT_PLAUSIBLE = (1.0, float("inf"))  # unknown currency: no band rather than a made-up one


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
    conversions = {"hour": 0, "day": 0, "month": 0}
    skipped = {"predicted": 0, "invalid": 0, "currency": 0, "implausible": 0, "single": 0}
    low_ok, high_ok = PLAUSIBLE_ANNUAL.get(currency, DEFAULT_PLAUSIBLE)
    annual: list[tuple[float, str]] = []  # (annual value, posting id)

    for p in relevant:
        value = point_value(p)
        if value is None:
            continue                                   # no pay stated: missing, not zero
        if p.salary_is_predicted:
            skipped["predicted"] += 1
            continue
        if p.salary_min and p.salary_max and p.salary_min > p.salary_max:
            skipped["invalid"] += 1
            continue
        if p.salary_currency and p.salary_currency != currency:
            skipped["currency"] += 1
            continue
        if not (p.salary_min and p.salary_max):
            skipped["single"] += 1                     # counted, but still used
        hint = facts[p.id].pay_period_hint if p.id in facts else "unknown"
        period = infer_period(value, currency, hint)
        yearly = to_annual(value, period)
        if not low_ok <= yearly <= high_ok:
            skipped["implausible"] += 1
            continue
        if period in conversions:
            conversions[period] += 1
        annual.append((yearly, p.id))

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
        n_predicted_excluded=skipped["predicted"],
        n_single_bound=skipped["single"],
        n_invalid_range=skipped["invalid"],
        n_currency_excluded=skipped["currency"],
        n_implausible=skipped["implausible"],
        n_converted_hourly=conversions["hour"],
        n_converted_daily=conversions["day"],
        n_converted_monthly=conversions["month"],
        n_outliers_removed=outliers,
        evidence_ids=[i for _, i in annual],
        annual_by_id={i: round(v, 2) for v, i in annual},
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
