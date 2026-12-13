"""Hiring outlook from observable signals, with the limitation stated.

Job postings measure DEMAND only. We have no data on how many people with the
skills are looking for work (supply), so the outlook is a demand-side proxy.
It never claims verified talent scarcity or a time-to-hire.

Signals (points):
  volume       ESTIMATED relevant listings in the market: >= 200 -> 2, 50-199 -> 1, < 50 -> 0
               = Adzuna's total for the main search x our relevance rate (relevant / unique fetched).
               Not the sample size: we only fetch ~100 postings, so the sample count would measure
               our search budget, not the market. Without an Adzuna total, the sample count is used
               and labelled as such.
  competition  distinct employers: >= 30 -> 2, 10-29 -> 1, < 10 -> 0
  urgency      >= 40% of dated postings are 7 days old or newer -> 1
  seniority    >= 50% of postings are senior/lead -> 1

Total 0-2 Favourable, 3-4 Competitive, 5-6 Hard to fill.

Confidence: the same evidence rules as insights (n = relevant postings, lowered
one level for a widened location or failed batches). Low confidence makes the
rating PROVISIONAL, with a caveat.

No relevant postings: there is no evidence, but the brief must still carry
exactly one rating. Policy: "Competitive" (the neutral middle, claiming neither
an easy nor a hard market), provisional, Low confidence, and a caveat that no
meaningful conclusion can be drawn.
"""

from __future__ import annotations

from talent_scout.analytics.confidence import score_confidence
from talent_scout.schemas.brief import DemandStats, HiringOutlook

LIMITATION = "Demand-side proxy: job postings show employer demand, not how much talent is available."


NO_EVIDENCE_CAVEAT = ("No relevant postings were found, so no meaningful conclusion can be drawn; "
                      "'Competitive' is a provisional, neutral placeholder.")


def estimated_volume(d: DemandStats) -> tuple[int, str]:
    """(relevant listings in the market, human-readable signal). See the module docstring."""
    if d.total_available and d.n_fetched_unique:
        rate = min(1.0, d.n_relevant / d.n_fetched_unique)
        est = round(d.total_available * rate)
        return est, (f"about {est:,} relevant listings estimated in the market "
                     f"({d.total_available:,} listed x {rate:.0%} relevant in our sample)")
    return d.n_relevant, f"{d.n_relevant} relevant postings in our sample (no market total available)"


def hiring_outlook(d: DemandStats, caveats: list[str] | tuple[str, ...] = ()) -> HiringOutlook:
    n = d.n_relevant
    if n == 0:
        return HiringOutlook(rating="Competitive", score=0, confidence="Low", provisional=True,
                             reason="Provisional: no relevant postings, so the demand signals cannot be scored.",
                             caveat=NO_EVIDENCE_CAVEAT, signals=["0 relevant postings", LIMITATION])
    scored: list[tuple[int, str]] = []

    volume_n, volume_text = estimated_volume(d)
    volume = 2 if volume_n >= 200 else 1 if volume_n >= 50 else 0
    scored.append((volume, volume_text))

    competition = 2 if d.distinct_employers >= 30 else 1 if d.distinct_employers >= 10 else 0
    scored.append((competition, f"{d.distinct_employers} distinct employers hiring"))

    dated = d.n_dated or (d.posted_last_7_days + d.posted_8_to_30_days + d.posted_over_30_days)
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
    confidence, why = score_confidence(n, list(caveats))
    provisional = confidence == "Low"
    caveat = (f"Provisional: based on only {n} relevant postings ({why}); treat as directional."
              if provisional else None)
    return HiringOutlook(
        rating=rating,
        reason=reason,
        signals=[f"{text} (+{points})" for points, text in scored] + [LIMITATION],
        score=score,
        confidence=confidence,
        provisional=provisional,
        caveat=caveat,
    )
