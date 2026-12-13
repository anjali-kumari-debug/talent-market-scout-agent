"""Phase 3 proofs: jobs API client, normalisation, the explicit tool loop and its budgets.

MOCKED TESTS: Adzuna is replaced by an in-process httpx transport and the model
by a scripted fake (tests/fakes.py). The real tool, the real LangGraph loop and
all our code run. The real API is exercised only by tests/live (pytest -m live).
"""

from __future__ import annotations

import time
import uuid

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage

from talent_scout import config
from talent_scout.graph import build_graph
from talent_scout.nodes import analyse, brief, clarify, search
from talent_scout.nodes.search import run_searches
from talent_scout.tools import adzuna
from talent_scout.tools.adzuna import fetch_postings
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


def ok(results, count=None):
    return httpx.Response(200, json={"count": len(results) if count is None else count, "results": results})


def call(what="data analyst", country="in", **kw):
    return {"name": "search_jobs", "id": f"call_{uuid.uuid4().hex[:6]}", "type": "tool_call",
            "args": {"what": what, "where": "Bangalore", "country": country, **kw}}


def loop_state(*calls, **extra):
    return {"messages": [AIMessage("", tool_calls=list(calls))], "search_log": [], "broaden_retries": 0,
            "search_started_at": time.time(), **extra}


# ---------- HTTP client: retries, errors, malformed payloads ----------

def test_retry_after_header_is_honoured(fake_adzuna, monkeypatch):
    waits = []
    monkeypatch.setattr(adzuna, "_sleep", waits.append)
    responses = iter([httpx.Response(429, headers={"Retry-After": "3"}), ok([make_result(1)])])
    fake_adzuna.handler = lambda req: next(responses)
    postings, _, errors = fetch_postings("data analyst", "", "in", 30, pages=1)
    assert waits == [3] and len(postings) == 1 and not errors


def test_server_errors_give_up_after_bounded_attempts(fake_adzuna):
    fake_adzuna.handler = lambda req: httpx.Response(503)
    postings, _, errors = fetch_postings("data analyst", "", "in", 30, pages=1)
    assert postings == [] and "gave up after 3 attempts (HTTP 503)" in errors[0]
    assert len(fake_adzuna.calls) == 3


def test_auth_error_is_named_and_not_retried(fake_adzuna):
    fake_adzuna.handler = lambda req: httpx.Response(401, text="unauthorised")
    _, _, errors = fetch_postings("data analyst", "", "in", 30, pages=1)
    assert "authentication failed" in errors[0] and len(fake_adzuna.calls) == 1


@pytest.mark.parametrize("response, expected", [
    (httpx.Response(200, text="<html>oops</html>"), "body is not JSON"),
    (httpx.Response(200, json=[1, 2]), "expected a JSON object"),
    (httpx.Response(200, json={"count": 5}), "no 'results' list"),
])
def test_malformed_payloads_are_reported_not_crashed(fake_adzuna, response, expected):
    fake_adzuna.handler = lambda req: response
    postings, _, errors = fetch_postings("data analyst", "", "in", 30, pages=1)
    assert postings == [] and expected in errors[0]


def test_malformed_items_are_skipped_and_counted(fake_adzuna):
    good = make_result(1)
    fake_adzuna.handler = lambda req: httpx.Response(200, json={
        "count": "not-a-number", "results": [good, "junk", {"id": "2"}, {"title": "no id"}]})
    postings, total, errors = fetch_postings("data analyst", "", "in", 30, pages=1)
    assert [p.id for p in postings] == ["1"] and total == 0
    assert "skipped 3 malformed result(s)" in errors[0]


def test_exclude_terms_are_sent_as_what_exclude(fake_adzuna):
    fake_adzuna.handler = lambda req: ok([])
    fetch_postings("data analyst", "", "in", 30, pages=1, exclude_terms=["intern", " trainee "])
    assert fake_adzuna.calls[0].url.params["what_exclude"] == "intern trainee"


# ---------- normalisation ----------

def test_fields_are_normalised(fake_adzuna):
    raw = make_result(7) | {
        "id": 7, "title": "  Senior   Data\nAnalyst ", "created": "2026-12-01T10:00:00Z",
        "description": "SQL,\n\n  Python  ", "redirect_url": "javascript:alert(1)",
        "salary_min": -5, "salary_max": "900000", "salary_is_predicted": 0,
        "company": "not-an-object",
    }
    fake_adzuna.handler = lambda req: ok([raw])
    (p,), _, _ = fetch_postings("data analyst", "", "in", 30, pages=1)
    assert p.id == "7" and p.title == "Senior Data Analyst"
    assert p.created == "2026-12-01T10:00:00+00:00"
    assert p.description == "SQL, Python"
    assert p.redirect_url is None                     # only http(s) source URLs are kept
    assert (p.salary_min, p.salary_max, p.salary_currency) == (None, 900000.0, "INR")
    assert p.salary_is_predicted is False and p.company is None and p.country == "in"


# ---------- the explicit tool loop ----------

def test_every_tool_call_gets_exactly_one_tool_message(fake_adzuna):
    calls = [call(), call("analytics analyst"), {"name": "delete_db", "id": "x1", "args": {}, "type": "tool_call"}]
    out = run_searches(loop_state(*calls))
    assert [m.tool_call_id for m in out["messages"]] == [c["id"] for c in calls]
    assert all(isinstance(m, ToolMessage) for m in out["messages"])
    assert "unknown tool" in out["messages"][2].content and out["search_log"][2].status == "refused"


def test_invalid_model_arguments_become_an_error_message(fake_adzuna):
    bad = {"name": "search_jobs", "id": "c1", "type": "tool_call", "args": {"where": "Bangalore"}}  # no what/country
    out = run_searches(loop_state(bad))
    assert out["messages"][0].content.startswith("ERROR: invalid arguments")
    assert out["search_log"][0].status == "error" and fake_adzuna.calls == []


def test_call_budget_refuses_extra_calls(fake_adzuna, monkeypatch):
    monkeypatch.setenv("MAX_SEARCH_CALLS", "2")
    config.get_settings.cache_clear()
    out = run_searches(loop_state(call(), call("b"), call("c")))
    assert [r.status for r in out["search_log"]] == ["ok", "ok", "refused"]
    assert "call budget used" in out["messages"][2].content
    assert len({r.url.params["what"] for r in fake_adzuna.calls}) == 2   # the 3rd never reached the API


def test_record_budget_trims_evidence(fake_adzuna, monkeypatch):
    monkeypatch.setenv("MAX_RECORDS", "70")
    config.get_settings.cache_clear()
    out = run_searches(loop_state(call(), call("b")))
    assert [r.n_results for r in out["search_log"]] == [50, 20]


def test_time_budget_stops_searching(fake_adzuna):
    out = run_searches(loop_state(call(), search_started_at=time.time() - 10_000))
    assert out["search_log"][0].status == "refused" and "time budget" in out["search_log"][0].error
    assert fake_adzuna.calls == []


def test_provenance_is_kept_outside_the_messages(llm, fake_adzuna):
    graph = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    graph.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg)
    state = graph.get_state(cfg).values
    (rec,) = state["search_log"]
    assert (rec.what, rec.country, rec.status, rec.attempt, rec.n_results) == ("data analyst 0", "in", "ok", 0, 50)
    assert rec.postings[0].id == state["postings"][0].id     # evidence ids trace to the search that found them
    assert rec.duration_s >= 0 and rec.tool_call_id.startswith("call_")
    assert state["brief"].run_notes.search_queries[0].endswith("-> ok, 50 postings")


def test_api_failure_never_becomes_synthetic_jobs(llm, fake_adzuna):
    fake_adzuna.handler = lambda req: httpx.Response(503)
    graph = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    graph.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg)
    state = graph.get_state(cfg).values
    assert state["postings"] == [] and all(r.n_results == 0 for r in state["search_log"])
    b = state["brief"]
    assert b.run_notes.postings_relevant == 0 and b.outlook.provisional and b.outlook.confidence == "Low"
    assert any("HTTP 503" in e for e in b.run_notes.errors)       # the real outcome is reported


def test_brief_credits_adzuna(llm, fake_adzuna):
    graph = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    graph.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg)
    b = graph.get_state(cfg).values["brief"]
    assert any("Adzuna API" in x for x in b.run_notes.limitations)
