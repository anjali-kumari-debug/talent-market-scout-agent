"""MOCKED TESTS (scripted fake LLM + fake jobs API; real LangGraph). End-to-end graph tests with a fake LLM and a fake jobs API (no keys, no cost).

They cover the graph behaviour the assessment scores:
- clear request goes straight through; ambiguous request pauses and resumes
- vague answers twice: proceed with recorded assumptions
- too few postings: at most 2 broaden retries, then continue and say so
- more than 200 postings: parallel Send batches, merged correctly
- API failures, failed batches and hallucinated numbers never crash or leak
"""

from __future__ import annotations

import uuid

import httpx
import pytest
from langgraph.types import Command

from talent_scout.graph import build_graph
from talent_scout.nodes import analyse, brief, clarify, search
from talent_scout.schemas.brief import MarketBrief, count_sentences
from tests.fakes import FakeLLM



pytestmark = pytest.mark.mocked

@pytest.fixture
def llm(monkeypatch):
    fake = FakeLLM()
    for module in (clarify, search, analyse, brief):
        monkeypatch.setattr(module, "ask_structured", fake.ask_structured)
    monkeypatch.setattr(search, "get_tool_llm", fake.tool_llm)
    return fake


@pytest.fixture
def graph(llm, fake_adzuna):
    return build_graph()


def cfg():
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def test_clear_request_produces_full_brief(graph):
    result = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg())
    assert "__interrupt__" not in result
    b: MarketBrief = result["brief"]
    assert b.run_notes.postings_relevant == 50
    assert 2 <= count_sentences(b.summary) <= 3
    assert b.outlook.rating in {"Favourable", "Competitive", "Hard to fill"}
    assert all(i.n_postings > 0 and i.confidence in {"High", "Medium", "Low"} for i in b.insights)
    # Postgres + PostgreSQL in one posting merge into ONE skill counted once per posting.
    skills = {s.skill: s.n_postings for s in result["stats"].skills}
    assert skills["PostgreSQL"] == 50 and skills["Python"] == 50
    # Pay: every fake posting states 600k-900k INR -> median 750,000.
    assert result["stats"].salary.median == 750000 and result["stats"].salary.currency == "INR"
    assert "# Talent Market Brief" in result["brief_markdown"]


def test_ambiguous_request_pauses_and_resumes(graph):
    config = cfg()
    result = graph.invoke({"raw_request": "Engineer, Texas"}, config)
    assert result["__interrupt__"][0].value["questions"] == ["Which kind of engineer?", "Which city in Texas?"]
    assert graph.get_state(config).next == ("ask_user",)
    assert not result.get("postings")

    result = graph.invoke(Command(resume=["Software engineer", "Austin"]), config)
    assert "__interrupt__" not in result
    assert result["request"].location == "Austin, Texas"
    qa = result["brief"].run_notes.questions_and_answers
    assert [x["answer"] for x in qa] == ["Software engineer", "Austin"]


def test_vague_answers_twice_then_proceeds_with_assumptions(graph, llm):
    llm.always_vague = True
    config = cfg()
    graph.invoke({"raw_request": "Engineer, Texas"}, config)
    graph.invoke(Command(resume=["dunno", "anywhere"]), config)       # round 1 still vague
    result = graph.invoke(Command(resume="whatever"), config)          # round 2 still vague
    assert "__interrupt__" not in result
    assert result["clarify_rounds"] == 2
    assert any("still ambiguous" in a for a in result["brief"].run_notes.assumptions)


def test_too_few_postings_broadens_at_most_twice(graph, fake_adzuna):
    fake_adzuna.results_per_call = 3
    result = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg())
    assert result["broaden_retries"] == 2
    assert len(fake_adzuna.calls) == 3          # initial + 2 broadened fetches
    assert result["brief"].run_notes.postings_relevant == 9
    assert any("limited data" in w for w in result["warnings"])
    assert any("limited data" in w for w in result["brief"].run_notes.warnings)
    # Second broaden widened the location -> confidence can't be High.
    assert all(i.confidence != "High" for i in result["brief"].insights)


def test_more_than_200_postings_are_batched_in_parallel(graph, llm):
    llm.searches_per_turn = 5                   # 5 searches x 50 postings = 250 unique
    result = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg())
    assert result["batches_total"] == 7         # 250 / 40 per batch
    assert len(result["extractions"]) == 250    # all batches merged by the reducer
    assert result["stats"].demand.n_relevant == 250
    assert llm.calls["BatchExtraction"] == 7


def test_failed_batch_is_recorded_and_run_continues(graph, llm):
    llm.searches_per_turn = 2                   # 100 postings -> 3 batches
    llm.fail_batch_with_id = "1000"            # first batch (ids 1000-1039) always fails
    result = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg())
    assert result["failed_batches"] == [0]
    assert result["brief"].run_notes.failed_batches == 1
    stats = result["stats"]
    # The failed batch's 40 postings still count (by title) for demand and pay...
    assert stats.demand.n_relevant == 100
    assert stats.salary.n_relevant == 100
    # ...but only the 60 the LLM read are the base for skill shares.
    assert stats.n_with_facts == 60
    assert {s.skill: s.share for s in stats.skills}["SQL"] == 1.0   # 60 of 60, not 60 of 100
    assert any("40 of 100 relevant postings were not analysed" in w for w in result["brief"].run_notes.warnings)
    assert any("batch 0 failed" in e.lower() for e in result["brief"].run_notes.errors)
    assert result["brief"].insights[0].confidence != "High"   # failed batch lowers confidence


def test_api_outage_still_returns_valid_brief(graph, fake_adzuna):
    fake_adzuna.handler = lambda req: httpx.Response(503)
    result = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg())
    b = result["brief"]
    assert b.run_notes.postings_relevant == 0
    assert "insufficient data" in b.summary
    assert b.recommendations.salary_band is None
    assert any("503" in e for e in b.run_notes.errors)


def test_invented_number_is_rejected_by_guard(graph, llm):
    llm.narrative_invents_number = True
    result = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg())
    statements = " ".join(i.statement for i in result["brief"].insights)
    assert "98765" not in statements
    assert any("numbers not in its evidence" in n for n in result["notes"])
