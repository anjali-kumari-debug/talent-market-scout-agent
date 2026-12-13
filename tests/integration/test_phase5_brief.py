"""Phase 5 proofs: insights, number-traceability guard, confidence, outlook, recommendations.

MOCKED TESTS where the graph runs (scripted fake LLM + fake jobs API). The
guard, confidence, outlook and recommendation tests are pure functions.
"""

from __future__ import annotations

import uuid

import pytest

from talent_scout.analytics.outlook import hiring_outlook
from talent_scout.graph import build_graph
from talent_scout.nodes import analyse, brief, clarify, search
from talent_scout.nodes.brief import build_insights, build_recommendations, candidate_titles, numbers_allowed
from talent_scout.schemas.brief import (DemandStats, EmployerCount, MarketStats, SalaryStats, SkillStat)
from talent_scout.state import Posting
from tests.fakes import FakeLLM

pytestmark = pytest.mark.mocked


@pytest.fixture
def llm(monkeypatch):
    fake = FakeLLM()
    for module in (clarify, search, analyse, brief):
        monkeypatch.setattr(module, "ask_structured", fake.ask_structured)
    monkeypatch.setattr(search, "get_tool_llm", fake.tool_llm)
    return fake


def run(llm, fake_adzuna):
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    graph.invoke({"raw_request": "Data Analyst, Bangalore"}, config)
    return graph.get_state(config).values


def stats(n=40, employers=(("3M India", 6), ("Acme", 4)), skills=(("AWS S3", 30), ("SQL", 20))):
    return MarketStats(
        demand=DemandStats(n_fetched_unique=n, n_title_match=n, n_analysed=n, n_relevant=n,
                           distinct_employers=len(employers), posted_last_7_days=n // 2, posted_8_to_30_days=n // 2,
                           median_age_days=6.5,
                           top_employers=[EmployerCount(name=e, n_postings=c, share=round(c / n, 3)) for e, c in employers],
                           top5_employer_share=round(sum(c for _, c in employers) / n, 3) if n else 0.0),
        salary=SalaryStats(currency="INR", n_disclosed=12, n_relevant=n, disclosure_rate=round(12 / n, 3) if n else 0.0,
                           p25=600000, median=750000, p75=900000, min=500000, max=1000000,
                           n_predicted_excluded=3, evidence_ids=["1", "2"]),
        skills=[SkillStat(skill=s, n_postings=c, share=round(c / n, 3), evidence_ids=["1"]) for s, c in skills],
        n_with_facts=n,
    )


# ---------- number-traceability guard ----------

FACTS = {"median": 750000, "share_pct": 45, "postings": 40}


@pytest.mark.parametrize("text, ok", [
    ("Median pay is 750,000 INR.", True),
    ("45% of 40 postings ask for SQL.", True),
    ("Pay sits between P25 and P75, the middle 50% of postings, in the last 7 days.", True),  # label phrases
    ("Median pay is 800,000 INR.", False),                       # invented number
    ("25% of postings ask for SQL.", False),                     # was allowed by the old blanket list
    ("30 employers are hiring.", False),                         # was allowed by the old blanket list
    ("Pay is about twelve lakh.", False),                        # number written in words
    ("Dozens of employers are hiring.", False),
    ("Roughly 750k INR.", False),                                # shorthand changes the number
])
def test_guard_accepts_only_traceable_numbers(text, ok):
    assert numbers_allowed(text, FACTS) is ok


def test_guard_ignores_digits_inside_names():
    assert numbers_allowed("AWS S3 appears in 45% of postings; 3M India is hiring.", FACTS, ["AWS S3", "3M India"])
    assert not numbers_allowed("AWS S3 appears in 45% of postings.", FACTS)   # without labels: 3 is unknown


def test_every_computed_insight_passes_its_own_guard():
    """Template sentences are the fallback, so they must always be traceable themselves."""
    insights = build_insights(stats(), [Posting(id=str(i), title="Data Analyst", company="3M India") for i in range(5)])
    assert {i.id for i in insights} >= {"demand_volume", "demand_employers", "pay_range", "skills_top"}
    for ins in insights:
        assert numbers_allowed(ins.statement, ins.facts, ins.labels), (ins.id, ins.statement)


def test_invented_number_falls_back_to_computed_sentence(llm, fake_adzuna):
    llm.narrative_invents_number = True
    state = run(llm, fake_adzuna)
    first = state["brief"].insights[0]
    assert "98765" not in first.statement and not first.statement.startswith("Rewritten")
    assert any("numbers not in its evidence" in n for n in state["notes"])


def test_failed_wording_step_still_produces_a_correct_brief(llm, fake_adzuna, monkeypatch):
    real = llm.ask_structured

    def no_narrative(schema, system, user):
        if schema.__name__ == "BriefNarrative":
            raise RuntimeError("LLM down")
        return real(schema, system, user)
    monkeypatch.setattr(brief, "ask_structured", no_narrative)
    state = run(llm, fake_adzuna)
    b = state["brief"]
    assert b.summary.startswith("We found 50 relevant") and b.insights
    assert any("Wording step failed" in n for n in state["notes"])


# ---------- insights, confidence, outlook ----------

def test_every_insight_has_evidence_and_a_computed_confidence(llm, fake_adzuna):
    b = run(llm, fake_adzuna)["brief"]
    for ins in b.insights:
        assert ins.n_postings > 0 and ins.evidence_posting_ids
        assert ins.confidence in {"High", "Medium", "Low"} and str(ins.n_postings) in ins.confidence_reason


def test_zero_postings_give_insufficient_data_not_favourable():
    o = hiring_outlook(DemandStats(n_fetched_unique=0, n_title_match=0, n_analysed=0, n_relevant=0))
    # Phase 7 spec: exactly one of the 3 ratings; no evidence -> provisional "Competitive", Low, with a caveat.
    assert o.rating == "Competitive" and o.provisional and o.confidence == "Low" and o.caveat


def test_no_insight_is_built_on_zero_postings():
    insights = build_insights(stats(n=0, employers=(), skills=()), [])
    assert all(i.n_postings > 0 for i in insights)


# ---------- recommendations ----------

def test_titles_keep_the_employers_capitalisation():
    posts = [Posting(id=str(i), title=t) for i, t in enumerate(
        ["Data Analyst II", "data analyst ii", "Data Analyst II", "SQL Developer"])]
    assert candidate_titles(posts, "Data Analyst") == ["Data Analyst II", "SQL Developer"]


def test_salary_band_needs_enough_disclosed_pay():
    s = stats()
    assert build_recommendations(s, "Data Analyst").salary_band.low == 600000
    few = s.model_copy(update={"salary": s.salary.model_copy(update={"n_disclosed": 2})})
    rec = build_recommendations(few, "Data Analyst")
    assert rec.salary_band is None and "only 2 posting" in rec.salary_band_note
