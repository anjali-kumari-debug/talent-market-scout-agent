"""Phase 3 proofs: planning, model-chosen tool calls, dedupe, bounded broadening.

MOCKED TESTS: the "model" is a scripted fake (tests/fakes.py) whose tool calls
each test chooses; the jobs API is an in-process fake transport. The graph,
ToolNode, routing and all our code are real.
"""

from __future__ import annotations

import uuid

import httpx
import pytest
from langchain_core.messages import HumanMessage

from talent_scout.graph import build_graph
from talent_scout.nodes import analyse, brief, clarify, search
from talent_scout.nodes.search import _is_wider, plan_search, route_after_tools
from talent_scout.state import HiringRequest, SearchPlan
from tests.conftest import make_result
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
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    graph.invoke({"raw_request": "Data Analyst, Bangalore"}, config)  # clear request, no pause
    return graph.get_state(config).values


def call(what, where="Bangalore", country="in", pages=1, max_days_old=30):
    return {"what": what, "where": where, "country": country, "pages": pages, "max_days_old": max_days_old}


def respond(fake_adzuna, fn):
    """fn(params) -> list of result dicts; Adzuna's 'count' is len(results) unless fn sets it."""
    def handler(request: httpx.Request):
        out = fn(dict(request.url.params))
        results, count = out if isinstance(out, tuple) else (out, len(out))
        return httpx.Response(200, json={"count": count, "results": results})
    fake_adzuna.handler = handler


# ---------- the model chooses the calls; our code executes them ----------

def test_model_chosen_arguments_reach_the_jobs_api(graph, llm, fake_adzuna):
    llm.scripted_searches = [[call("data analyst", pages=2), call("business data analyst")]]
    state = run(graph)
    sent = [(r.url.params["what"], r.url.path.rsplit("/", 1)[-1]) for r in fake_adzuna.calls]
    # page 1 and 2 of the first search (page 1 was full), page 1 of the second: exactly what the model asked for
    assert sent == [("data analyst", "1"), ("data analyst", "2"), ("business data analyst", "1")]
    assert state["broaden_retries"] == 0 and len(state["postings"]) == 150


def test_duplicates_across_searches_are_removed(graph, llm, fake_adzuna):
    llm.scripted_searches = [[call("data analyst"), call("analytics analyst")]]
    respond(fake_adzuna, lambda p: [make_result(i) for i in range(30)])  # both searches return the SAME 30 ads
    state = run(graph)
    assert len(state["postings"]) == 30


def test_plan_is_clamped_to_safe_bounds(monkeypatch):
    wild = SearchPlan(title_variants=["A", "B", "C", "D", "E", "A"], where="Bangalore", country_code="zz",
                      max_days_old=500, target_postings=5, rationale="x")
    monkeypatch.setattr(search, "ask_structured", lambda *_: wild)
    out = plan_search({"raw_request": "Data Analyst, Bangalore",
                       "request": HiringRequest(role="Data Analyst", location="Bangalore", country_code="in")})
    plan = out["search_plan"]
    assert plan.title_variants == ["A", "B", "C", "D"]          # max 4, deduped
    assert plan.country_code == "in"                             # unsupported -> the request's country
    assert (plan.max_days_old, plan.target_postings) == (90, 30)   # target never below the 'enough' threshold


# ---------- decision 2: enough postings, or broaden (max 2) ----------

def test_enough_postings_skip_broadening(graph):
    state = run(graph)
    assert state["broaden_retries"] == 0
    assert not any("Broaden" in str(m.content) for m in state["messages"] if isinstance(m, HumanMessage))


def test_broadening_is_bounded_and_each_attempt_differs(graph, fake_adzuna):
    respond(fake_adzuna, lambda p: [make_result(int(uuid.uuid4().int % 10**9)) for _ in range(3)])
    state = run(graph)
    instructions = [m.content for m in state["messages"] if isinstance(m, HumanMessage)][1:]
    assert state["broaden_retries"] == 2 and len(instructions) == 2
    assert "attempt 1 of 2" in instructions[0] and "attempt 2 of 2" in instructions[1]
    assert any("limited data" in w for w in state["warnings"])


def test_broadened_synonym_results_count_toward_enough(graph, llm, fake_adzuna):
    """Regression: synonym searches from broaden attempt 1 used to be fetched but never counted."""
    llm.scripted_searches = [[call("data analyst")], [call("business intelligence analyst", max_days_old=60)]]
    respond(fake_adzuna, lambda p: (
        [make_result(i) for i in range(10)] if p["what"] == "data analyst"
        else [make_result(100 + i, title="Business Intelligence Analyst") for i in range(20)]))
    state = run(graph)
    assert sum(p.title_match for p in state["postings"]) == 30   # 10 + 20 synonym matches
    assert state["broaden_retries"] == 1                         # enough after ONE broaden, not two


# ---------- guards on what the model chose ----------

def test_search_in_the_wrong_country_is_ignored(graph, llm, fake_adzuna):
    llm.scripted_searches = [[call("data analyst"), call("data analyst", where="London", country="gb")]]
    respond(fake_adzuna, lambda p: [make_result((0 if p["where"] == "Bangalore" else 500) + i) for i in range(30)])
    state = run(graph)
    assert len(state["postings"]) == 30 and all(int(p.id) < 500 for p in state["postings"])
    assert any("country 'gb'" in w for w in state["warnings"])


def test_demand_count_ignores_country_wide_broaden(graph, llm, fake_adzuna):
    llm.scripted_searches = [[call("data analyst")], [call("data analyst")],
                             [call("data analyst", where="", max_days_old=90)]]
    respond(fake_adzuna, lambda p: ([make_result(int(uuid.uuid4().int % 10**9)) for _ in range(3)],
                                    99_999 if not p.get("where") else 3))
    state = run(graph)
    assert state["total_available"] == 3          # the ORIGINAL search's count, not the national one
    assert state["location_widened"] is True       # a fact from the tool args, not a guess
    assert state["stats"].location_widened is True


@pytest.mark.parametrize("searched, planned, wider", [
    ("Bangalore", "Bangalore", False),
    ("Bangalore, Karnataka", "Bangalore", False),   # same place, more detail
    ("", "Bangalore", True),                        # whole country
    ("Mumbai", "Bangalore", True),
])
def test_location_widening_detection(searched, planned, wider):
    assert _is_wider(searched, planned) is wider


def test_tool_round_cap_stops_endless_searching():
    assert route_after_tools({"tool_rounds": 1}) == "fetch_agent"
    assert route_after_tools({"tool_rounds": 2}) == "collect_postings"
