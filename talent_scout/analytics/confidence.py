"""Confidence tags, computed from evidence (never chosen by the LLM).

n = the number of postings behind an insight (for pay: postings that disclosed pay).

    High    n >= 30 and the evidence is consistent       -> safe to share
    Medium  10 <= n < 30, or n >= 30 but inconsistent     -> share with a caveat
    Low     n < 10                                        -> directional only

Why 30 and 10: for a share (e.g. "45% ask for SQL") the standard error is at
most sqrt(0.25 / n). At n = 30 that is about 9 percentage points, tight enough
to share. Below 10, a single posting moves a share by 10+ points, so the
number is only directional.

Consistency checks that can lower a tag by one level:
- pay spread is wide (IQR / median > 0.6), or under 20% of postings disclose pay
- the location had to be widened to find postings, or some batches failed
"""

from __future__ import annotations

from typing import Optional

from talent_scout.schemas.brief import Confidence

HIGH_MIN_N = 30
MEDIUM_MIN_N = 10
MAX_PAY_SPREAD = 0.6
MIN_DISCLOSURE = 0.2

_ORDER: list[Confidence] = ["Low", "Medium", "High"]


def _downgrade(level: Confidence) -> Confidence:
    return _ORDER[max(0, _ORDER.index(level) - 1)]


def base_confidence(n: int) -> Confidence:
    if n >= HIGH_MIN_N:
        return "High"
    if n >= MEDIUM_MIN_N:
        return "Medium"
    return "Low"


def score_confidence(n: int, caveats: list[str]) -> tuple[Confidence, str]:
    """Base level from n, lowered one step if any consistency caveat applies."""
    level = base_confidence(n)
    reason = f"{n} postings"
    if caveats and level != "Low":
        level = _downgrade(level)
    if caveats:
        reason += "; " + "; ".join(caveats)
    return level, reason


def pay_caveats(p25: Optional[float], median: Optional[float], p75: Optional[float], disclosure_rate: float) -> list[str]:
    caveats = []
    if median and p25 is not None and p75 is not None and (p75 - p25) / median > MAX_PAY_SPREAD:
        caveats.append("wide pay spread")
    if disclosure_rate < MIN_DISCLOSURE:
        caveats.append(f"only {disclosure_rate:.0%} of postings disclose pay")
    return caveats


def coverage_caveats(location_widened: bool, failed_batches: int) -> list[str]:
    caveats = []
    if location_widened:
        caveats.append("search location was widened")
    if failed_batches:
        caveats.append(f"{failed_batches} analysis batch(es) failed")
    return caveats
