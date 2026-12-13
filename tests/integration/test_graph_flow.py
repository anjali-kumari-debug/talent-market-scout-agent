"""End-to-end graph tests with a fake LLM and a fake jobs API (no keys, no cost).

They check the graph wiring the assessment cares most about:
- a clear request skips the pause
- an ambiguous request pauses with interrupt() and resumes on the same thread
- too few postings triggers at most 2 broaden retries, then continues
"""

from __future__ import annotations

import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from talent_scout.graph import build_graph
from talent_scout.nodes import clarify, search
from talent_scout.state import ClarityAssessment, HiringRequest, SearchPlan


def fake_ask_structured(schema, system, user):
    answered = "Clarifying answers" in user or "->" in user
    vague = "Engineer, Texas" in user and not answered
    if schema is HiringRequest:
        if vague:
            return HiringRequest(role="Engineer", location="Texas", country_code="us")
        if "Engineer, Texas" in user:
            return HiringRequest(role="Software Engineer", location="Austin, Texas", country_code="us")
        return HiringRequest(role="Data Analyst", location="Bangalore", country_code="in")
    if schema is ClarityAssessment:
        return ClarityAssessment(
            is_clear=not vague,
            reasons=["'Engineer' is ambiguous"] if vague else ["clear"],
            questions=["Which kind of engineer?", "Which city in Texas?"] if vague else [],
            assumptions_if_proceeding=["Assume software engineer"],
        )
    if schema is SearchPlan:
        return SearchPlan(title_variants=["Data Analyst"], where="Bangalore", country_code="in",
                          max_days_old=30, target_postings=100, rationale="test")
    raise AssertionError(schema)


class FakeToolLLM:
    """Emits one search_jobs call after each human message, then says done."""

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        if isinstance(messages[-1], HumanMessage):
            return AIMessage("", tool_calls=[{
                "name": "search_jobs", "id": f"call_{uuid.uuid4().hex[:8]}",
                "args": {"what": "data analyst", "where": "Bangalore", "country": "in", "pages": 1},
            }])
        return AIMessage("Searched the plan's titles.")


@pytest.fixture
def graph(monkeypatch, fake_adzuna):
    monkeypatch.setattr(clarify, "ask_structured", fake_ask_structured)
    monkeypatch.setattr(search, "ask_structured", fake_ask_structured)
    monkeypatch.setattr(search, "get_llm", lambda: FakeToolLLM())
    return build_graph()


def cfg():
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def test_clear_request_skips_pause(graph):
    config = cfg()
    result = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, config)
    assert "__interrupt__" not in result
    assert len(result["postings"]) == 50
    assert result.get("clarify_rounds", 0) == 0


def test_ambiguous_request_pauses_and_resumes(graph):
    config = cfg()
    result = graph.invoke({"raw_request": "Engineer, Texas"}, config)

    # Paused at ask_user with 1-3 questions; nothing fetched yet.
    assert result["__interrupt__"][0].value["questions"] == ["Which kind of engineer?", "Which city in Texas?"]
    assert graph.get_state(config).next == ("ask_user",)
    assert not result.get("postings")

    # Resume on the SAME thread with the answers.
    result = graph.invoke(Command(resume=["Software engineer", "Austin"]), config)
    assert "__interrupt__" not in result
    assert [qa.answer for qa in result["clarifications"]] == ["Software engineer", "Austin"]
    assert result["request"].location == "Austin, Texas"
    assert result["clarify_rounds"] == 1


def test_too_few_postings_broadens_at_most_twice(graph, fake_adzuna):
    fake_adzuna.results_per_call = 3  # every search returns 3 new postings; never reaches 25
    result = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg())
    assert result["broaden_retries"] == 2
    assert len(fake_adzuna.calls) == 3          # 1 initial + 2 broadened fetches
    assert len(result["postings"]) == 9
    assert any("limited data" in n for n in result["notes"])


def test_api_failure_does_not_crash_run(graph, fake_adzuna):
    import httpx
    fake_adzuna.handler = lambda req: httpx.Response(503)
    result = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg())
    assert result["postings"] == []
    assert result["errors"] and "503" in result["errors"][0]
