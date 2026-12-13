"""Phase 8: the Streamlit dashboard, driven headlessly with AppTest (fake LLM + fake jobs API, real LangGraph)."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from talent_scout.nodes import analyse, brief, clarify, search
from talent_scout.runner import Runner, RunBusyError
from talent_scout.state import Preferences
from tests.fakes import FakeLLM

pytestmark = pytest.mark.mocked
APP = str(Path(__file__).resolve().parents[2] / "app.py")


@pytest.fixture
def fake_llm(monkeypatch, fake_adzuna):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    fake = FakeLLM()
    for module in (clarify, search, analyse, brief):
        monkeypatch.setattr(module, "ask_structured", fake.ask_structured)
    monkeypatch.setattr(search, "get_tool_llm", fake.tool_llm)
    return fake


def app():
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception
    return at


def submit(at, text):
    at.text_input[0].input(text)
    next(b for b in at.button if b.label == "Analyse market").click().run()
    assert not at.exception


def texts(at):
    return " ".join(str(e.value) for kind in ("markdown", "caption", "header", "subheader", "warning", "info")
                    for e in getattr(at, kind))


def test_clear_request_flow_shows_full_dashboard(fake_llm, fake_adzuna):
    at = app()
    submit(at, "Data Analyst, Bangalore")
    assert at.session_state.phase == "done"
    labels = [m.label for m in at.metric]
    assert labels[:2] == ["Relevant postings", "Distinct employers"]
    result = at.session_state.result
    assert at.metric[0].value == str(result.state["stats"].demand.n_relevant)   # number comes from stats
    t = texts(at)
    for section in ("Hiring outlook", "Top skills", "Compensation", "Top hiring employers", "Insights and evidence"):
        assert section in t
    assert any(e.label.startswith(("Demand", "Compensation", "Skills")) for e in at.expander)
    assert "](https://" in t                       # clickable evidence links
    assert len(at.get("download_button")) == 2


def test_ambiguous_request_pauses_and_resumes_same_thread(fake_llm):
    at = app()
    submit(at, "Engineer, Texas")
    thread = at.session_state.thread_id
    assert at.session_state.phase == "needs_input"
    assert [t.label for t in at.text_input] == ["Which kind of engineer?", "Which city in Texas?"]
    at.text_input[0].input("Software")
    at.text_input[1].input("Austin")
    next(b for b in at.button if b.label == "Continue").click().run()
    assert not at.exception and at.session_state.phase == "done"
    assert at.session_state.thread_id == thread
    qas = at.session_state.result.brief.run_notes.questions_and_answers
    assert qas[0]["answer"] == "Software"


def test_rerun_does_not_repeat_tool_calls(fake_llm, fake_adzuna):
    at = app()
    submit(at, "Data Analyst, Bangalore")
    n_requests = len(fake_adzuna.calls)
    at.run()                                         # plain rerun (e.g. any widget click)
    at.run()
    assert len(fake_adzuna.calls) == n_requests and at.session_state.phase == "done"


def test_start_is_idempotent_per_thread(fake_llm, fake_adzuna):
    runner = Runner()
    first = runner.start("Data Analyst, Bangalore", thread_id="t-1")
    n = len(fake_adzuna.calls)
    again = runner.start("Data Analyst, Bangalore", thread_id="t-1")   # double submit
    assert len(fake_adzuna.calls) == n and again.status == first.status == "done"


def test_busy_thread_is_refused(fake_llm):
    runner = Runner()
    runner._busy.add("t-2")
    with pytest.raises(RunBusyError):
        runner.start("Data Analyst, Bangalore", thread_id="t-2")


def test_sessions_are_isolated(fake_llm):
    a, b = app(), app()
    assert a.session_state.thread_id != b.session_state.thread_id
    submit(a, "Engineer, Texas")
    assert a.session_state.phase == "needs_input" and b.session_state.phase == "idle"


def test_preferences_override_intake(fake_llm):
    runner = Runner()
    r = runner.start("Data Analyst, Bangalore", preferences=Preferences(seniority="senior", work_mode="remote"))
    req = r.state["request"]
    assert req.seniority == "senior" and req.work_mode == "remote"


def test_new_analysis_creates_new_thread(fake_llm):
    at = app()
    submit(at, "Data Analyst, Bangalore")
    old = at.session_state.thread_id
    next(b for b in at.button if b.label == "New analysis").click().run()
    assert at.session_state.phase == "idle" and at.session_state.thread_id != old


def test_empty_result_state(fake_llm, fake_adzuna):
    fake_adzuna.handler = lambda req: httpx.Response(200, json={"results": [], "count": 0})
    at = app()
    submit(at, "Data Analyst, Bangalore")
    assert at.session_state.phase == "done"
    assert "No relevant postings were found" in texts(at) and not at.metric


def test_error_state_is_shown_and_redacted(fake_llm, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-SECRET123")

    def boom(*a, **k):
        raise RuntimeError("upstream failed key=sk-ant-SECRET123")
    # intake now RECOVERS from LLM failures (tested in test_recommended_features.py), so the
    # unrecoverable failure is injected one level down, in the runner the UI calls.
    monkeypatch.setattr(Runner, "_drive", boom)
    at = app()
    submit(at, "Data Analyst, Bangalore")
    assert at.session_state.phase == "error"
    msg = at.error[0].value
    assert "upstream failed" in msg and "SECRET123" not in msg


def test_ui_plan_approval_with_edit(fake_llm, fake_adzuna):
    at = app()
    at.text_input[0].input("Data Analyst, Bangalore")
    at.checkbox[0].check()
    next(b for b in at.button if b.label == "Analyse market").click().run()
    assert at.session_state.result.kind == "plan_approval" and fake_adzuna.calls == []
    titles = next(t for t in at.text_input if t.label.startswith("Job titles"))
    titles.input("BI Analyst, Data Analyst")
    next(b for b in at.button if b.label == "Approve with my edits").click().run()
    assert not at.exception and at.session_state.phase == "done"
    assert at.session_state.result.state["search_plan"].title_variants == ["BI Analyst", "Data Analyst"]
