"""MOCKED TESTS (scripted fake LLM + fake jobs API; real LangGraph). Human-in-the-loop: real interrupt() pauses and Command(resume=...) resumes.

Covers what makes a pause "proper", beyond the happy path in test_graph_flow:
- the pause is saved by the checkpointer and nothing downstream runs while paused
- resuming re-runs ask_user from the top WITHOUT regenerating the questions
- the pause payload says which round it is
- resuming an unknown, finished or already-resumed run is refused, not silently restarted
- separate threads pause and resume independently
- any answer shape (list, string, dict, too few, too many, empty, huge) is handled
- the UI starts round 2 with empty answer boxes
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from talent_scout.nodes import analyse, brief, clarify, search
from talent_scout.nodes.clarify import MAX_ANSWER_CHARS, NO_ANSWER, _normalise_answers
from talent_scout.runner import NotPausedError, Runner
from talent_scout.state import ClarityAssessment
from tests.fakes import FakeLLM


pytestmark = pytest.mark.mocked

APP = str(Path(__file__).resolve().parents[2] / "app.py")
QUESTIONS = ["Which kind of engineer?", "Which city in Texas?"]


@pytest.fixture
def llm(monkeypatch, fake_adzuna):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    fake = FakeLLM()
    for module in (clarify, search, analyse, brief):
        monkeypatch.setattr(module, "ask_structured", fake.ask_structured)
    monkeypatch.setattr(search, "get_tool_llm", fake.tool_llm)
    return fake


@pytest.fixture
def runner(llm):
    return Runner()


# ---------- the pause itself ----------

def test_pause_is_checkpointed_and_nothing_downstream_runs(runner, llm, fake_adzuna):
    result = runner.start("Engineer, Texas")
    assert result.status == "needs_input"
    assert (result.questions, result.round, result.max_rounds) == (QUESTIONS, 1, 2)
    snapshot = runner.graph.get_state({"configurable": {"thread_id": result.thread_id}})
    assert snapshot.next == ("ask_user",)          # saved, waiting at the pause
    assert fake_adzuna.calls == []                  # no job search while paused
    assert "SearchPlan" not in llm.calls             # no planning while paused


def test_resume_does_not_regenerate_the_questions(runner, llm):
    result = runner.start("Engineer, Texas")
    assert llm.calls[ClarityAssessment.__name__] == 1
    done = runner.resume(result.thread_id, ["Software engineer", "Austin"])
    # ask_user re-ran on resume but made no LLM call; the one extra assessment
    # is the NEW check of the request after the answers were added.
    assert llm.calls[ClarityAssessment.__name__] == 2
    qa = done.brief.run_notes.questions_and_answers
    assert [x["question"] for x in qa] == QUESTIONS  # answered exactly what was shown
    assert done.state["clarify_rounds"] == 1


def test_second_round_payload_says_round_2(runner, llm):
    llm.always_vague = True
    first = runner.start("Engineer, Texas")
    second = runner.resume(first.thread_id, ["dunno", "anywhere"])
    assert second.status == "needs_input" and second.round == 2
    assert second.thread_id == first.thread_id       # same run, same thread


# ---------- resume safety ----------

def test_pending_reads_the_open_question_from_the_checkpointer(runner):
    result = runner.start("Engineer, Texas")
    assert runner.pending(result.thread_id)["questions"] == QUESTIONS
    runner.resume(result.thread_id, ["Software", "Austin"])
    assert runner.pending(result.thread_id) is None


def test_resume_unknown_thread_is_refused(runner, fake_adzuna):
    with pytest.raises(NotPausedError):
        runner.resume("no-such-thread", ["Software"])
    assert fake_adzuna.calls == []  # did not silently start an empty run


def test_resume_twice_is_refused(runner):
    result = runner.start("Engineer, Texas")
    runner.resume(result.thread_id, ["Software", "Austin"])
    with pytest.raises(NotPausedError):
        runner.resume(result.thread_id, ["Software", "Austin"])


def test_resume_a_clear_run_is_refused(runner):
    result = runner.start("Data Analyst, Bangalore")  # never paused
    assert result.status == "done"
    with pytest.raises(NotPausedError):
        runner.resume(result.thread_id, ["anything"])


def test_threads_pause_and_resume_independently(runner):
    a = runner.start("Engineer, Texas")
    b = runner.start("Engineer, Texas")
    assert a.thread_id != b.thread_id
    done_b = runner.resume(b.thread_id, ["Software", "Austin"])
    assert done_b.status == "done"
    assert runner.pending(a.thread_id)["questions"] == QUESTIONS  # A still waiting
    assert runner.resume(a.thread_id, ["Software", "Austin"]).status == "done"


# ---------- answer shapes ----------

@pytest.mark.parametrize("resume_value, expected", [
    (["Software", "Austin"], ["Software", "Austin"]),
    (["Software"], ["Software", NO_ANSWER]),                         # too few
    (["Software", "  ", None], ["Software", NO_ANSWER]),              # blank / None
    (["Software", "Austin", "remote ok"], ["Software", "Austin (also: remote ok)"]),  # too many
    ({"answers": ["Software", "Austin"]}, ["Software", "Austin"]),   # dict form
    (["  Software \n engineer  ", "Austin"], ["Software engineer", "Austin"]),  # whitespace tidied
])
def test_answer_shapes_map_to_one_answer_per_question(resume_value, expected):
    qas = _normalise_answers(resume_value, QUESTIONS)
    assert [qa.question for qa in qas] == QUESTIONS
    assert [qa.answer for qa in qas] == expected


def test_single_string_answers_all_questions_at_once():
    (qa,) = _normalise_answers("software engineer in Austin", QUESTIONS)
    assert qa.question == " / ".join(QUESTIONS) and qa.answer == "software engineer in Austin"


def test_huge_answer_is_capped():
    (qa, _) = _normalise_answers(["x" * 10_000, "Austin"], QUESTIONS)
    assert len(qa.answer) == MAX_ANSWER_CHARS


# ---------- UI ----------

def test_ui_round_two_starts_with_empty_boxes(llm):
    llm.always_vague = True
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    at.text_input[0].input("Engineer, Texas")
    at.button[0].click().run()
    at.text_input[0].input("dunno")
    at.text_input[1].input("anywhere")
    at.button[0].click().run()                      # round 1 answered, still vague
    assert not at.exception
    assert at.session_state.phase == "needs_input" and at.session_state.result.round == 2
    assert [t.value for t in at.text_input] == ["", ""]  # not pre-filled with round 1 answers


def test_ui_stale_run_shows_message_instead_of_crashing(llm, monkeypatch):
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    at.text_input[0].input("Engineer, Texas")
    at.button[0].click().run()
    # Simulate a server restart: the in-memory checkpoint for this thread is gone.
    # Phase 8: the UI keeps the thread id in session_state and re-reads it from the checkpointer.
    at.session_state.thread_id = "lost-thread"
    at.session_state.result.thread_id = "lost-thread"
    at.text_input[0].input("Software")
    at.button[0].click().run()
    assert not at.exception
    assert at.session_state.phase == "idle"
    assert at.error and "no longer waiting" in at.error[0].value
