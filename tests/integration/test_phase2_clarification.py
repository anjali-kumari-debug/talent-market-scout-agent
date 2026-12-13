"""Phase 2 proofs: StateGraph clarification workflow with real interrupt/resume.

MOCKED TESTS: the LLM is a scripted fake (tests/fakes.py) and the jobs API is
an in-process fake transport. The LangGraph machinery is REAL: StateGraph,
conditional edges, interrupt(), InMemorySaver and Command(resume=...). What
these tests do NOT prove is how the real model phrases or judges things; the
live evals cover that.
"""

from __future__ import annotations

import inspect
import uuid

import pytest
from langgraph.types import Command

from talent_scout.graph import build_graph
from talent_scout.nodes import analyse, brief, clarify, search
from talent_scout.nodes.clarify import route_after_clarity, validate_answers
from talent_scout.state import QA, ClarityAssessment
from tests.fakes import FakeLLM

pytestmark = pytest.mark.mocked

QUESTIONS = ["Which kind of engineer?", "Which city in Texas?"]


@pytest.fixture
def llm(monkeypatch):
    fake = FakeLLM()
    for module in (clarify, search, analyse, brief):
        monkeypatch.setattr(module, "ask_structured", fake.ask_structured)
    monkeypatch.setattr(search, "get_tool_llm", fake.tool_llm)
    return fake


@pytest.fixture
def graph(llm, fake_adzuna):
    return build_graph()  # compiled with InMemorySaver


def new_thread():
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def nodes_run(graph, payload, config):
    """Stream one invocation and return the names of nodes that ran (in order)."""
    names = []
    for chunk in graph.stream(payload, config, stream_mode="updates"):
        names.extend(chunk.keys())
    return names


# ---------- 1. clear request skips clarification ----------

def test_1_clear_request_skips_clarification(graph):
    config = new_thread()
    ran = nodes_run(graph, {"raw_request": "Data Analyst, Bangalore"}, config)
    assert "ask_user" not in ran and "__interrupt__" not in ran
    assert ran[:3] == ["intake", "assess_clarity", "plan_search"]  # conditional edge chose "skip"
    state = graph.get_state(config).values
    assert state.get("clarifications", []) == [] and state["brief"] is not None


# ---------- 2. ambiguous request genuinely pauses ----------

def test_2_ambiguous_request_genuinely_pauses(graph):
    config = new_thread()
    ran = nodes_run(graph, {"raw_request": "Engineer, Texas"}, config)
    assert ran == ["intake", "assess_clarity", "__interrupt__"]
    snapshot = graph.get_state(config)
    assert snapshot.next == ("ask_user",)                  # parked, not finished
    assert snapshot.interrupts[0].value["questions"] == QUESTIONS
    assert "brief" not in snapshot.values


# ---------- 3. no jobs API calls while clarification is pending ----------

def test_3_no_jobs_api_calls_while_pending(graph, fake_adzuna, llm):
    config = new_thread()
    graph.invoke({"raw_request": "Engineer, Texas"}, config)
    assert fake_adzuna.calls == []
    assert "SearchPlan" not in llm.calls and not graph.get_state(config).values.get("messages")
    graph.invoke(Command(resume=["Software engineer", "Austin"]), config)
    assert fake_adzuna.calls  # searching starts only after the resume


# ---------- 4. resume preserves the original request and state ----------

def test_4_resume_preserves_request_and_state(graph):
    config = new_thread()
    graph.invoke({"raw_request": "Engineer, Texas"}, config)
    before = graph.get_state(config).values
    graph.invoke(Command(resume=["Software engineer", "Austin"]), config)
    after = graph.get_state(config).values

    assert after["raw_request"] == before["raw_request"] == "Engineer, Texas"  # never overwritten
    assert after["clarify_rounds"] == 1
    assert [(qa.question, qa.answer, qa.status) for qa in after["clarifications"]] == [
        (QUESTIONS[0], "Software engineer", "ok"), (QUESTIONS[1], "Austin", "ok")]
    assert after["request"].role == "Software Engineer"            # re-parsed WITH the answers
    assert after["pending_answers"] == [] and after["follow_up_questions"] == []
    assert after["brief"].run_notes.questions_and_answers[1]["answer"] == "Austin"


# ---------- 5. vague and contradictory responses ----------

def test_5a_vague_answer_triggers_a_follow_up_round(graph):
    config = new_thread()
    graph.invoke({"raw_request": "Engineer, Texas"}, config)
    result = graph.invoke(Command(resume=["Software engineer", "dunno"]), config)

    pause = result["__interrupt__"][0].value
    assert pause["round"] == 2
    assert pause["questions"] == ["Please be more specific: Which city in Texas?"]  # only what's missing
    qa = graph.get_state(config).values["clarifications"]
    assert (qa[0].status, qa[1].status) == ("ok", "vague")

    result = graph.invoke(Command(resume=["Austin"]), config)
    assert "__interrupt__" not in result and result["brief"] is not None


def test_5b_contradictory_answer_is_flagged_by_the_answer_check(graph, llm):
    llm.contradictory_answers = {"Denver"}
    config = new_thread()
    graph.invoke({"raw_request": "Engineer, Texas"}, config)
    result = graph.invoke(Command(resume=["Software engineer", "Denver"]), config)

    pause = result["__interrupt__"][0].value
    assert "Which Texas city?" in pause["questions"][0]
    flagged = graph.get_state(config).values["clarifications"][1]
    assert flagged.status == "contradictory" and "not in Texas" in flagged.issue


def test_5c_unresolved_ambiguity_is_bounded_and_reported(graph, llm):
    llm.always_vague = True
    config = new_thread()
    graph.invoke({"raw_request": "Engineer, Texas"}, config)
    graph.invoke(Command(resume=["dunno", "anywhere"]), config)   # round 1: vague
    result = graph.invoke(Command(resume="whatever"), config)      # round 2: vague -> stop asking

    assert "__interrupt__" not in result                           # no third pause
    notes = result["brief"].run_notes
    assert result["clarify_rounds"] == 2
    assert any("still ambiguous" in a for a in notes.assumptions)
    assert any(w.startswith("Unresolved after 2 round(s)") for w in notes.warnings)
    assert {qa["status"] for qa in notes.questions_and_answers} == {"vague"}


# ---------- 6. threads do not leak ----------

def test_6_two_threads_do_not_leak_state(graph):
    a, b = new_thread(), new_thread()
    graph.invoke({"raw_request": "Engineer, Texas"}, a)
    graph.invoke({"raw_request": "Data Analyst, Bangalore"}, b)      # B finishes without pausing
    graph.invoke(Command(resume=["Software engineer", "Austin"]), a)

    state_a, state_b = graph.get_state(a).values, graph.get_state(b).values
    assert state_a["raw_request"] == "Engineer, Texas" and state_b["raw_request"] == "Data Analyst, Bangalore"
    assert state_b.get("clarifications", []) == []                  # A's answers never reached B
    assert state_b["brief"].run_notes.questions_and_answers == []
    assert state_a["brief"].location != state_b["brief"].location


# ---------- design guarantees ----------

def test_question_generation_lives_outside_the_interrupt_node(llm, monkeypatch):
    """ask_user must make no LLM call: it re-runs from the top on resume."""
    monkeypatch.setattr(clarify, "interrupt", lambda payload: ["Software", "Austin"])
    before = dict(llm.calls)
    clarify.ask_user({"clarity": ClarityAssessment(is_clear=False, reasons=["r"], questions=QUESTIONS,
                                                   assumptions_if_proceeding=[]), "clarify_rounds": 0})
    assert llm.calls == before


def test_interrupt_is_never_inside_a_try_block():
    """A generic `except Exception` around interrupt() would swallow LangGraph's pause signal."""
    source = inspect.getsource(clarify.ask_user)
    assert "interrupt(" in source and "try:" not in source and "except" not in source


def test_routing_is_a_pure_function_of_state():
    clear = ClarityAssessment(is_clear=True, reasons=[], questions=[], assumptions_if_proceeding=[])
    unclear = clear.model_copy(update={"is_clear": False, "questions": ["q"]})
    assert route_after_clarity({"clarity": clear}) == "plan_search"
    assert route_after_clarity({"clarity": unclear, "clarify_rounds": 0}) == "ask_user"
    assert route_after_clarity({"clarity": unclear, "clarify_rounds": 2}) == "plan_search"


def test_answer_check_falls_back_safely_if_the_llm_fails(monkeypatch):
    def boom(*_):
        raise RuntimeError("API down")
    monkeypatch.setattr(clarify, "ask_structured", boom)
    out = validate_answers({"raw_request": "Engineer, Texas",
                            "pending_answers": [QA(question=QUESTIONS[0], answer="Software engineer")]})
    assert out["clarifications"][0].status == "ok" and out["follow_up_questions"] == []
    assert "answers accepted as given" in out["notes"][0]
