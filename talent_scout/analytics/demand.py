"""Demand and volume metrics: counts, recency and who is hiring."""

from __future__ import annotations

import re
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


# Legal-form words that don't change WHO the employer is. Only these are dropped:
# "Acme Pvt. Ltd." == "ACME Private Limited", but "Acme Analytics" != "Acme".
LEGAL_SUFFIXES = {
    "ltd", "limited", "pvt", "private", "inc", "incorporated", "llc", "llp", "plc", "corp", "corporation",
    "co", "company", "gmbh", "ag", "sa", "bv", "pty", "the",
}


def employer_key(name: str) -> str:
    """Conservative key for counting employers. Empty if nothing identifying is left."""
    words = re.sub(r"[^a-z0-9&]+", " ", name.lower()).split()
    core = [w for w in words if w not in LEGAL_SUFFIXES]
    return " ".join(core)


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
    # Group by the conservative key; show the spelling used most often; keep every supporting id.
    groups: dict[str, list[Posting]] = {}
    for p in relevant:
        key = employer_key(p.company or "")
        if key:
            groups.setdefault(key, []).append(p)
    n = len(relevant)
    ranked = sorted(groups.values(), key=lambda g: (-len(g), employer_key(g[0].company or "")))
    top = [(Counter(" ".join(p.company.split()) for p in g).most_common(1)[0][0], g) for g in ranked[:10]]
    top5 = sum(len(g) for g in ranked[:5])

    return DemandStats(
        n_fetched_unique=len(unique),
        n_title_match=sum(p.title_match for p in unique),
        n_analysed=len(analysed),
        n_relevant=n,
        total_available=total_available,
        posted_last_7_days=sum(a <= 7 for a in ages),
        posted_8_to_30_days=sum(7 < a <= 30 for a in ages),
        posted_over_30_days=sum(a > 30 for a in ages),
        n_dated=len(ages),
        median_age_days=round(statistics.median(ages), 1) if ages else None,
        distinct_employers=len(groups),
        top_employers=[EmployerCount(name=name, n_postings=len(g), share=round(len(g) / n, 3),
                                     posting_ids=[p.id for p in g]) for name, g in top],
        top5_employer_share=round(top5 / n, 3) if n else 0.0,
        work_mode_mix=dict(Counter(facts[p.id].work_mode for p in relevant if p.id in facts)),
        seniority_mix=dict(Counter(facts[p.id].seniority for p in relevant if p.id in facts)),
    )
