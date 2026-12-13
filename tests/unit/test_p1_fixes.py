"""Regression tests for the P1 defects found in the rubric review."""

from __future__ import annotations

from talent_scout.analytics.outlook import hiring_outlook
from talent_scout.schemas.brief import DemandStats


def market(n_relevant: int, fetched: int, total: int | None) -> DemandStats:
    return DemandStats(n_fetched_unique=fetched, n_title_match=n_relevant, n_analysed=n_relevant,
                       n_relevant=n_relevant, total_available=total, distinct_employers=20,
                       posted_8_to_30_days=n_relevant, n_dated=n_relevant)


def volume_points(o) -> int:
    line = o.signals[0]                       # volume is always the first signal
    return int(line.rsplit("(+", 1)[1].rstrip(")"))


# ---------- P1-1: outlook volume must reflect the market, not how much we chose to fetch ----------

def test_volume_does_not_change_when_we_fetch_more_of_the_same_market():
    # Same market (1,000 listings, ~80% on-role); we just fetched 100 vs 250 of them.
    small, big = hiring_outlook(market(80, 100, 1000)), hiring_outlook(market(200, 250, 1000))
    assert volume_points(small) == volume_points(big) == 2


def test_large_market_scores_high_volume_even_with_a_capped_sample():
    o = hiring_outlook(market(80, 100, 1000))         # estimate 800 relevant listings
    assert volume_points(o) == 2 and "estimated" in " ".join(o.signals)


def test_small_market_is_not_inflated():
    assert volume_points(hiring_outlook(market(30, 100, 120))) == 0    # estimate 36


def test_without_adzuna_count_the_sample_is_used_and_labelled():
    o = hiring_outlook(market(80, 100, None))
    assert volume_points(o) == 1 and "in our sample" in " ".join(o.signals)


# ---------- P1-2: the recommended salary band carries the pay evidence's confidence ----------

from talent_scout.nodes.brief import build_recommendations  # noqa: E402
from talent_scout.render import render_markdown  # noqa: E402
from talent_scout.schemas.brief import MarketStats, SalaryStats  # noqa: E402


def stats_with_pay(n_disclosed: int, n_relevant: int = 72) -> MarketStats:
    return MarketStats(
        demand=DemandStats(n_fetched_unique=n_relevant, n_title_match=n_relevant, n_analysed=n_relevant,
                           n_relevant=n_relevant),
        salary=SalaryStats(currency="INR", n_disclosed=n_disclosed, n_relevant=n_relevant,
                           disclosure_rate=n_disclosed / n_relevant, n_predicted_excluded=0,
                           p25=1_275_000, median=1_450_000, p75=1_525_000),
        skills=[], n_with_facts=n_relevant)


def test_band_from_three_postings_is_low_confidence_with_a_caveat():
    band = build_recommendations(stats_with_pay(3), "Data Analyst").salary_band
    assert band is not None and band.confidence == "Low" and band.n_postings == 3
    assert band.caveat and "3 postings" in band.caveat


def test_band_from_many_postings_has_no_caveat():
    band = build_recommendations(stats_with_pay(42, 186), "Software Engineer").salary_band
    assert band.confidence == "High" and band.caveat is None


def test_markdown_shows_the_band_confidence(tmp_path):
    from talent_scout.schemas.brief import HiringOutlook, MarketBrief, RunNotes
    rec = build_recommendations(stats_with_pay(3), "Data Analyst")
    b = MarketBrief(role="Data Analyst", location="Bangalore", summary="One. Two.", insights=[],
                    recommendations=rec,
                    outlook=HiringOutlook(rating="Competitive", reason="x", signals=[], score=3),
                    run_notes=RunNotes(questions_and_answers=[], search_queries=[], postings_fetched_unique=72,
                                       postings_title_match=72, postings_analysed=72, postings_relevant=72,
                                       batches=1, failed_batches=0, broaden_retries=0, assumptions=[],
                                       limitations=[], errors=[], model="m", generated_at="t"))
    md = render_markdown(b)
    band_line = next(line for line in md.splitlines() if "Salary band" in line)
    assert "Low confidence" in band_line and "directional" in band_line
