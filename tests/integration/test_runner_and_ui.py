"""MOCKED TESTS (scripted fake LLM + fake jobs API; real LangGraph). Runner (shared by CLI and UI) and the Streamlit app, driven headlessly."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from talent_scout.nodes import analyse, brief, clarify, search
from talent_scout.runner import Runner, save_run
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


def test_runner_pause_resume_and_save(fake_llm, tmp_path):
    runner = Runner()
    seen = []
    result = runner.start("Engineer, Texas", on_progress=lambda node, notes: seen.append(node))
    assert result.status == "needs_input" and len(result.questions) == 2
    assert seen == ["intake", "assess_clarity"]

    result = runner.resume(result.thread_id, ["Software", "Austin"])
    assert result.status == "done" and result.brief is not None

    out = save_run(result, tmp_path / "run", "Engineer, Texas")
    data = json.loads((out / "brief.json").read_text())
    assert data["run_notes"]["questions_and_answers"][0]["answer"] == "Software"
    assert (out / "brief.md").read_text().startswith("# Talent Market Brief")
    assert "Which kind of engineer?" in (out / "questions.md").read_text()


def test_streamlit_app_pause_and_resume(fake_llm):
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception
    at.text_input[0].input("Engineer, Texas")
    at.button[0].click().run()                      # submit the request form
    assert at.session_state.phase == "needs_input"
    assert [t.label for t in at.text_input] == ["Which kind of engineer?", "Which city in Texas?"]

    at.text_input[0].input("Software")
    at.text_input[1].input("Austin")
    at.button[0].click().run()                      # submit answers -> resume same thread
    assert not at.exception
    assert at.session_state.phase == "done"
    assert any("Talent Market Brief" in m.value for m in at.markdown)


def test_streamlit_app_reports_missing_keys(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert at.error and "ANTHROPIC_API_KEY" in at.error[0].value


def test_agent_survives_page_script_being_stopped_mid_run(fake_llm, fake_adzuna, monkeypatch):
    # Regression (seen locally and on Render): Streamlit stops the page script on any rerun
    # (Enter plus a click, a click during the run, a refresh, a dropped connection). The agent
    # used to run inside that script, so it was silently killed and left "Run stopped before it
    # finished". It now runs in a background thread that the page re-attaches to.
    import time as _time
    real = fake_llm.ask_structured

    def slow(schema, system, user):
        if schema.__name__ == "BatchExtraction":
            _time.sleep(1.0)                       # a slow analysis step, like a real LLM call
        return real(schema, system, user)

    monkeypatch.setattr(analyse, "ask_structured", slow)
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    at.text_input[0].input("Data Analyst, Bangalore")
    with pytest.raises(RuntimeError):              # the page script is cut off while the agent works
        at.button[0].click().run(timeout=0.3)
    searches_before = len(fake_adzuna.calls)
    at.run()                                       # the next page run re-attaches and waits
    assert not at.exception
    assert at.session_state.phase == "done"
    assert len(fake_adzuna.calls) == searches_before   # finished the same run; no repeated searches
