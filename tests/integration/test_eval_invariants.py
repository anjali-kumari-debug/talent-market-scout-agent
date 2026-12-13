"""The live eval's invariants, applied to offline runs (so the eval harness itself is tested)."""

import pytest

from evals.invariants import check_brief
from evals.run_evals import run_case
from talent_scout.nodes import analyse, brief, clarify, search
from talent_scout.runner import Runner
from tests.fakes import FakeLLM


@pytest.fixture
def runner(monkeypatch, fake_adzuna):
    fake = FakeLLM()
    for module in (clarify, search, analyse, brief):
        monkeypatch.setattr(module, "ask_structured", fake.ask_structured)
    monkeypatch.setattr(search, "get_tool_llm", fake.tool_llm)
    return Runner()


def test_offline_brief_passes_all_invariants(runner):
    result = runner.start("Data Analyst, Bangalore")
    checks = check_brief(result.brief, result.state["stats"], "in")
    failed = [c for c in checks if not c[1]]
    assert not failed, failed
    assert len(checks) >= 8


@pytest.mark.parametrize("case", [
    {"name": "clear", "request": "Data Analyst, Bangalore", "should_pause": False},
    {"name": "ambiguous", "request": "Engineer, Texas", "should_pause": True, "answers": ["Software", "Austin"]},
])
def test_eval_case_runner(runner, case):
    checks = run_case(runner, case)
    assert all(ok for _, ok, _ in checks), [c for c in checks if not c[1]]
