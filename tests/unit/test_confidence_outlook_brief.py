import pytest
from pydantic import ValidationError

from talent_scout.analytics.confidence import base_confidence, pay_caveats, score_confidence
from talent_scout.analytics.outlook import hiring_outlook
from talent_scout.nodes.brief import numbers_allowed, template_summary
from talent_scout.schemas.brief import (
    DemandStats, HiringOutlook, MarketBrief, MarketStats, Recommendations, RunNotes, SalaryStats, count_sentences,
)


# ---- confidence ----

@pytest.mark.parametrize("n,level", [(0, "Low"), (9, "Low"), (10, "Medium"), (29, "Medium"), (30, "High"), (500, "High")])
def test_confidence_thresholds(n, level):
    assert base_confidence(n) == level


def test_caveat_lowers_one_level():
    assert score_confidence(40, ["wide pay spread"])[0] == "Medium"
    assert score_confidence(15, ["search location was widened"])[0] == "Low"
    assert score_confidence(5, ["x"])[0] == "Low"


def test_pay_caveats():
    assert pay_caveats(50, 100, 120, 0.5) == ["wide pay spread"]          # IQR/median = 0.7
    assert pay_caveats(90, 100, 110, 0.1) == ["only 10% of postings disclose pay"]
    assert pay_caveats(None, None, None, 0.0) == ["only 0% of postings disclose pay"]


# ---- outlook ----

def demand(**kw):
    base = dict(n_fetched_unique=0, n_title_match=0, n_analysed=0, n_relevant=0)
    return DemandStats(**{**base, **kw})


def test_outlook_favourable_for_small_quiet_market():
    o = hiring_outlook(demand(n_relevant=20, distinct_employers=5, posted_over_30_days=20))
    assert o.rating == "Favourable" and o.score == 0


def test_outlook_hard_to_fill_for_hot_senior_market():
    o = hiring_outlook(demand(n_relevant=250, distinct_employers=80, posted_last_7_days=150,
                              posted_8_to_30_days=100, seniority_mix={"senior": 130, "mid": 120}))
    assert o.rating == "Hard to fill" and o.score == 6
    assert any("Demand-side proxy" in s for s in o.signals)


def test_outlook_competitive_middle():
    o = hiring_outlook(demand(n_relevant=120, distinct_employers=40, posted_over_30_days=120))
    assert o.rating == "Competitive" and o.score == 3


# ---- number guard and summary ----

def test_number_guard():
    facts = {"median": 750000, "p25": 600000, "share_pct": 45}
    assert numbers_allowed("Median pay is 750,000 INR, middle 50% from 600,000.", facts)
    assert numbers_allowed("45% ask for SQL in the last 7 days.", facts)
    assert not numbers_allowed("Median pay is 800,000 INR.", facts)
    assert not numbers_allowed("About 12 lakh.", facts)


def stats(n=40, median=750000):
    pay = SalaryStats(currency="INR", n_disclosed=12 if median else 0, n_relevant=n, disclosure_rate=0.3,
                      n_predicted_excluded=3, median=median, p25=600000, p75=900000)
    return MarketStats(demand=demand(n_relevant=n, distinct_employers=12), salary=pay, skills=[])


def test_template_summary_is_two_sentences():
    assert count_sentences(template_summary("Data Analyst", "Bangalore", stats())) == 2
    assert count_sentences(template_summary("Data Analyst", "Bangalore", stats(median=None))) == 2
    assert count_sentences(template_summary("Data Analyst", "Bangalore", stats(n=0))) == 2


def test_brief_rejects_one_sentence_summary():
    with pytest.raises(ValidationError):
        MarketBrief(
            role="r", location="l", summary="Only one sentence.", insights=[],
            recommendations=Recommendations(job_title="t", top_skills=[]),
            outlook=HiringOutlook(rating="Competitive", reason="x", signals=[], score=3),
            run_notes=RunNotes(questions_and_answers=[], search_queries=[], postings_fetched_unique=0,
                               postings_title_match=0, postings_analysed=0, postings_relevant=0, batches=0,
                               failed_batches=0, broaden_retries=0, assumptions=[], limitations=[], errors=[],
                               model="m", generated_at="now"),
        )


def test_count_sentences_ignores_decimals():
    assert count_sentences("Median age is 4.5 days. Pay is 8.5 lakh.") == 2
