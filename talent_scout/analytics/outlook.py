"""Hiring outlook from observable signals, with the limitation stated.

Job postings measure DEMAND only. We have no data on how many people with the
skills are looking for work (supply), so the outlook is a demand-side proxy.

Signals (points):
  volume       relevant postings: >= 200 -> 2, 50-199 -> 1, < 50 -> 0
  competition  distinct employers: >= 30 -> 2, 10-29 -> 1, < 10 -> 0
  urgency      >= 40% of postings are 7 days old or newer -> 1
  seniority    >= 50% of postings are senior/lead -> 1

Total 0-2 Favourable, 3-4 Competitive, 5-6 Hard to fill.
Zero relevant postings: "Insufficient data" (no evidence is not an easy market).
"""

from __future__ import annotations

from talent_scout.schemas.brief import DemandStats, HiringOutlook

LIMITATION = "Demand-side proxy: job postings show employer demand, not how much talent is available."


def hiring_outlook(d: DemandStats) -> HiringOutlook:
    n = d.n_relevant
    if n == 0:
        # No postings is no evidence: don't let a score of 0 read as "Favourable".
        return HiringOutlook(rating="Insufficient data", score=0,
                             reason="No relevant postings were found, so no outlook can be given.",
                             signals=["0 relevant postings", LIMITATION])
    scored: list[tuple[int, str]] = []

    volume = 2 if n >= 200 else 1 if n >= 50 else 0
    scored.append((volume, f"{n} relevant postings"))

    competition = 2 if d.distinct_employers >= 30 else 1 if d.distinct_employers >= 10 else 0
    scored.append((competition, f"{d.distinct_employers} distinct employers hiring"))

    dated = d.posted_last_7_days + d.posted_8_to_30_days + d.posted_over_30_days
    fresh_share = d.posted_last_7_days / dated if dated else 0.0
    urgency = 1 if fresh_share >= 0.4 else 0
    scored.append((urgency, f"{fresh_share:.0%} posted in the last 7 days"))

    senior = d.seniority_mix.get("senior", 0) + d.seniority_mix.get("lead", 0)
    senior_share = senior / n if n else 0.0
    seniority = 1 if senior_share >= 0.5 else 0
    scored.append((seniority, f"{senior_share:.0%} of roles are senior or lead"))

    score = sum(points for points, _ in scored)
    rating = "Favourable" if score <= 2 else "Competitive" if score <= 4 else "Hard to fill"

    # The reason cites the two strongest signals (ties keep the order above).
    top_two = [text for _, text in sorted(scored, key=lambda s: -s[0])[:2]]
    reason = f"{rating}: {top_two[0]} and {top_two[1]} (score {score}/6)."
    if n < 10:
        reason += " Very few postings, so treat this as directional only."
    return HiringOutlook(
        rating=rating,
        reason=reason,
        signals=[f"{text} (+{points})" for points, text in scored] + [LIMITATION],
        score=score,
    )
