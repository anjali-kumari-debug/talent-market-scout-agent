"""Phase 4 proofs: token-aware batching, parallel Send fan-out, correct merging, safe statistics.

MOCKED TESTS: the per-batch extraction LLM is a scripted fake (tests/fakes.py)
and the jobs API is a fake transport. LangGraph's Send fan-out, the reducer
merge and every statistic are real code.
"""

from __future__ import annotations

import uuid

import pytest
from langgraph.types import Send

from talent_scout import config
from talent_scout.analytics.salary import infer_period, salary_stats
from talent_scout.graph import build_graph
from talent_scout.nodes import analyse, brief, clarify, search
from talent_scout.nodes.analyse import fan_out_batches, select_for_analysis
from talent_scout.schemas.brief import PostingFacts
from talent_scout.state import HiringRequest, Posting, SearchPlan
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


def run(graph):
    config_ = {"configurable": {"thread_id": str(uuid.uuid4())}}
    graph.invoke({"raw_request": "Data Analyst, Bangalore"}, config_)
    return graph.get_state(config_).values


def facts(pid, relevant=True, hint="unknown", skills=("SQL",)):
    return PostingFacts(posting_id=pid, is_relevant=relevant, relevance_reason="x", skills=list(skills),
                        seniority="mid", work_mode="hybrid", pay_period_hint=hint)


def state_with(postings):
    return {"postings": postings, "raw_request": "Data Analyst, Bangalore",
            "request": HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
            "search_plan": SearchPlan(title_variants=["Data Analyst"], where="Bangalore", country_code="in",
                                      max_days_old=30, target_postings=100, rationale="x")}


# ---------- batching and parallel fan-out ----------

def test_250_postings_fan_out_to_disjoint_batches():
    postings = [Posting(id=str(i), title="Data Analyst", title_match=True) for i in range(250)]
    sends = fan_out_batches(state_with(postings))
    assert all(isinstance(s, Send) and s.node == "analyse_batch" for s in sends)
    sizes = [len(s.arg["postings"]) for s in sends]
    assert len(sends) == 7 and max(sizes) <= 40 and sum(sizes) == 250
    ids = [p.id for s in sends for p in s.arg["postings"]]
    assert len(ids) == len(set(ids)) == 250                     # every posting in exactly one batch
    assert [s.arg["batch_id"] for s in sends] == list(range(7))


def test_zero_postings_skip_analysis_but_still_brief(graph, fake_adzuna):
    fake_adzuna.handler = lambda req: __import__("httpx").Response(200, json={"count": 0, "results": []})
    state = run(graph)
    assert state["batches_total"] == 0 and state.get("extractions", []) == []
    assert state["brief"].run_notes.postings_relevant == 0       # a valid brief, honestly empty


def test_merged_results_equal_one_big_analysis(graph, llm):
    """Counts are computed AFTER merging all batches, never by averaging batch results."""
    llm.searches_per_turn = 5                                     # 250 postings -> 7 parallel batches
    state = run(graph)
    assert state["batches_total"] == 7
    extracted = [f.posting_id for f in state["extractions"]]
    assert len(extracted) == len(set(extracted)) == 250           # merged once each, nothing lost
    skills = {s.skill: s for s in state["stats"].skills}
    assert skills["PostgreSQL"].n_postings == 250 and skills["PostgreSQL"].share == 1.0


def test_cost_cap_keeps_newest_postings_and_warns(monkeypatch):
    monkeypatch.setenv("MAX_ANALYSED", "100")
    config.get_settings.cache_clear()
    postings = [Posting(id=str(i), title="Data Analyst", title_match=True, created=f"2026-11-{1 + i % 28:02d}")
                for i in range(150)]
    chosen, warnings = select_for_analysis(state_with(postings))
    assert len(chosen) == 100
    assert min(p.created for p in chosen) >= max(p.created for p in postings if p not in chosen)
    assert "newest 100 of 150" in warnings[0]


# ---------- statistics safety ----------

@pytest.mark.parametrize("value, currency, hint, expected", [
    (900_000, "INR", "hour", "year"),    # impossible hint ignored: would be 1.87 billion a year
    (95_000, "USD", "day", "year"),      # annual-sized figure can't be daily
    (25, "USD", "year", "hour"),         # hourly-sized figure can't be annual
    (25, "USD", "month", "hour"),
    (40, "USD", "hour", "hour"),         # consistent hints are used
    (5_000, "USD", "month", "month"),
    (500, "USD", "day", "day"),          # plausible day rate kept
    (60_000, "INR", "month", "month"),
])
def test_pay_period_hint_is_used_only_when_plausible(value, currency, hint, expected):
    assert infer_period(value, currency, hint) == expected


def test_one_bad_hint_cannot_wreck_a_small_sample():
    postings = [Posting(id=str(i), title="Data Analyst", salary_min=800_000, salary_max=1_000_000) for i in range(3)]
    f = {"0": facts("0", hint="hour"), "1": facts("1"), "2": facts("2")}   # posting 0 mislabelled "per hour"
    s = salary_stats(postings, f, "INR")
    assert s.median == 900_000 and s.max == 900_000 and s.n_converted_hourly == 0


def test_failed_batch_postings_still_count_for_demand_not_skills(monkeypatch):
    postings = [Posting(id=str(i), title="Data Analyst", title_match=True) for i in range(10)]
    state = state_with(postings) | {"extractions": [facts(str(i), skills=("SQL",)) for i in range(6)],
                                    "failed_batches": [1]}
    out = analyse.compute_stats(state)
    stats = out["stats"]
    assert stats.demand.n_relevant == 10 and stats.n_with_facts == 6
    assert stats.skills[0].share == 1.0                         # 6 of 6 analysed, not 6 of 10
    assert "4 of 10 relevant postings were not analysed" in out["warnings"][0]


def test_llm_marked_irrelevant_postings_are_excluded_even_if_title_matched():
    postings = [Posting(id=str(i), title="Data Analyst", title_match=True) for i in range(4)]
    state = state_with(postings) | {"extractions": [facts("0"), facts("1"), facts("2", relevant=False),
                                                    facts("3", relevant=False)]}
    assert [p.id for p in analyse.relevant_postings(state)] == ["0", "1"]
