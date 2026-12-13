"""Phase 7 proofs: confidence thresholds, outlook policy, evidence integrity, fallback, JSON/MD export.

MOCKED where the graph runs (fake LLM + fake jobs API); the rest are pure functions.
"""

from __future__ import annotations

import json
import uuid

import httpx
import pytest

from talent_scout.analytics.confidence import base_confidence, coverage_caveats, score_confidence
from talent_scout.analytics.outlook import hiring_outlook
from talent_scout.graph import build_graph
from talent_scout.nodes import analyse, brief, clarify, search
from talent_scout.nodes.brief import EvidenceError, check_evidence
from talent_scout.render import render_markdown
from talent_scout.schemas.brief import BriefNarrative, DemandStats, MarketBrief
from tests.fakes import FakeLLM

pytestmark = pytest.mark.mocked


@pytest.fixture
def llm(monkeypatch):
    fake = FakeLLM()
    for module in (clarify, search, analyse, brief):
        monkeypatch.setattr(module, "ask_structured", fake.ask_structured)
    monkeypatch.setattr(search, "get_tool_llm", fake.tool_llm)
    return fake


def run():
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    graph.invoke({"raw_request": "Data Analyst, Bangalore"}, config)
    return graph.get_state(config).values


# ---------- confidence thresholds ----------

@pytest.mark.parametrize("n, level", [(0, "Low"), (9, "Low"), (10, "Medium"), (29, "Medium"), (30, "High")])
def test_confidence_boundaries(n, level):
    assert base_confidence(n) == level


def test_caveats_downgrade_one_level_and_are_explained():
    caveats = coverage_caveats(location_widened=True, failed_batches=1)
    level, reason = score_confidence(40, caveats)
    assert level == "Medium" and "widened" in reason and "40 postings" in reason
    assert score_confidence(5, caveats)[0] == "Low"   # never below Low


# ---------- outlook ----------

def test_zero_postings_outlook_is_provisional_low_with_caveat():
    o = hiring_outlook(DemandStats(n_fetched_unique=0, n_title_match=0, n_analysed=0, n_relevant=0))
    assert o.rating in {"Favourable", "Competitive", "Hard to fill"}
    assert o.rating == "Competitive" and o.provisional and o.confidence == "Low" and o.caveat


def test_outlook_never_claims_scarcity_or_timelines(llm, fake_adzuna):
    o = run()["brief"].outlook
    text = f"{o.reason} {o.caveat or ''}".lower()
    assert not any(w in text for w in ("scarcity is verified", "time to hire", "days to fill", "weeks to fill"))
    assert o.rating in {"Favourable", "Competitive", "Hard to fill"}


# ---------- schema validity, numerical accuracy, evidence integrity ----------

def test_brief_is_schema_valid_and_round_trips(llm, fake_adzuna):
    b = run()["brief"]
    again = MarketBrief.model_validate_json(b.model_dump_json())
    assert again == b
    assert {i.dimension for i in b.insights} >= {"demand", "compensation", "skills"}


def test_insight_counts_match_computed_stats(llm, fake_adzuna):
    v = run()
    s, b = v["stats"], v["brief"]
    by_dim = {i.dimension: i for i in b.insights}
    assert by_dim["demand"].n_postings == s.demand.n_relevant
    assert by_dim["compensation"].n_postings == s.salary.n_disclosed
    assert b.run_notes.postings_relevant == s.demand.n_relevant


def test_evidence_refs_are_real_postings_with_matching_urls(llm, fake_adzuna):
    v = run()
    postings = {p.id: p for p in v["postings"]}
    for ins in v["brief"].insights:
        assert ins.evidence and [e.posting_id for e in ins.evidence] == ins.evidence_posting_ids
        for e in ins.evidence:
            assert e.posting_id in postings and e.url == postings[e.posting_id].redirect_url


def test_fabricated_citation_is_rejected(llm, fake_adzuna):
    b = run()["brief"]
    valid = {e.posting_id for i in b.insights for e in i.evidence}
    b.insights[0].evidence_posting_ids.append("FAKE-999")
    with pytest.raises(EvidenceError, match="FAKE-999"):
        check_evidence(b, valid)


def test_unsupported_number_from_llm_is_replaced(llm, fake_adzuna, monkeypatch):
    real = llm.ask_structured

    def lying(schema, *a, **k):
        out = real(schema, *a, **k)
        if schema is BriefNarrative:
            for st in out.insights:
                st.statement = "Demand is 987654 postings strong."
        return out
    monkeypatch.setattr(brief, "ask_structured", lying)
    b = run()["brief"]
    assert all("987654" not in i.statement for i in b.insights)
    assert b.run_notes.wording in {"llm_partial", "deterministic_fallback"}


# ---------- fallback ----------

def test_llm_failure_gives_labelled_deterministic_fallback(llm, fake_adzuna, monkeypatch):
    real = llm.ask_structured

    def broken(schema, *a, **k):
        if schema is BriefNarrative:
            raise ValueError("validation failed after retries")
        return real(schema, *a, **k)
    monkeypatch.setattr(brief, "ask_structured", broken)
    v = run()
    assert v["brief"].run_notes.wording == "deterministic_fallback"
    assert "Deterministic fallback brief" in v["brief_markdown"]


def test_zero_postings_brief(llm, fake_adzuna):
    fake_adzuna.handler = lambda req: httpx.Response(200, json={"results": [], "count": 0})
    b = run()["brief"]
    assert b.insights == [] and b.recommendations.job_title is None and b.recommendations.salary_band is None
    assert b.outlook.provisional and b.outlook.confidence == "Low"
    assert b.run_notes.wording == "deterministic_fallback"


# ---------- export ----------

def test_json_and_markdown_come_from_the_same_object(llm, fake_adzuna):
    v = run()
    b = v["brief"]
    assert v["brief_markdown"] == render_markdown(b)
    data = json.loads(b.model_dump_json())
    assert data["outlook"]["rating"] in v["brief_markdown"] or "Competitive" in v["brief_markdown"]
    assert any("not calibrated" in lim for lim in b.run_notes.limitations)
