"""Demand and volume metrics: counts, recency and who is hiring."""

from __future__ import annotations

import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Optional

from talent_scout.schemas.brief import DemandStats, EmployerCount, PostingFacts
from talent_scout.state import Posting


def age_days(created: Optional[str], now: datetime) -> Optional[float]:
    if not created:
        return None
    try:
        ts = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except ValueError:
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return max(0.0, (now - ts).total_seconds() / 86400)


def demand_stats(
    *,
    unique: list[Posting],
    analysed: list[Posting],
    relevant: list[Posting],
    facts: dict[str, PostingFacts],
    total_available: Optional[int],
    now: Optional[datetime] = None,
) -> DemandStats:
    now = now or datetime.now(timezone.utc)
    ages = [a for a in (age_days(p.created, now) for p in relevant) if a is not None]
    employers = Counter(p.company.strip() for p in relevant if p.company and p.company.strip())
    n = len(relevant)
    top = employers.most_common(10)
    top5 = sum(c for _, c in employers.most_common(5))

    return DemandStats(
        n_fetched_unique=len(unique),
        n_title_match=sum(p.title_match for p in unique),
        n_analysed=len(analysed),
        n_relevant=n,
        total_available=total_available,
        posted_last_7_days=sum(a <= 7 for a in ages),
        posted_8_to_30_days=sum(7 < a <= 30 for a in ages),
        posted_over_30_days=sum(a > 30 for a in ages),
        median_age_days=round(statistics.median(ages), 1) if ages else None,
        distinct_employers=len(employers),
        top_employers=[EmployerCount(name=k, n_postings=c, share=round(c / n, 3)) for k, c in top],
        top5_employer_share=round(top5 / n, 3) if n else 0.0,
        work_mode_mix=dict(Counter(facts[p.id].work_mode for p in relevant if p.id in facts)),
        seniority_mix=dict(Counter(facts[p.id].seniority for p in relevant if p.id in facts)),
    )
