"""Regression: a market where NO posting states pay must still produce a brief.

Found on the Render deployment: the run stopped with
"EvidenceError: Insight 'pay_disclosure' has no evidence postings", because the 0%-disclosure
insight cited only postings that state pay, and there were none.
"""

from __future__ import annotations

import httpx
import pytest

from talent_scout.nodes import analyse, brief, clarify, search
from talent_scout.runner import Runner
from tests.conftest import make_result
from tests.fakes import FakeLLM

pytestmark = pytest.mark.mocked


def _no_pay(i: int, predicted: str = "0") -> dict:
    r = make_result(i, predicted=predicted)
    r.pop("salary_min", None)
    r.pop("salary_max", None)
    return r


@pytest.mark.parametrize("predicted", ["0", "1"], ids=["no_salary_fields", "only_site_estimates"])
def test_brief_is_produced_when_no_posting_states_pay(monkeypatch, fake_adzuna, predicted):
    fake = FakeLLM()
    fake.searches_per_turn = 2
    for module in (clarify, search, analyse, brief):
        monkeypatch.setattr(module, "ask_structured", fake.ask_structured)
    monkeypatch.setattr(search, "get_tool_llm", fake.tool_llm)

    def handler(request: httpx.Request) -> httpx.Response:
        base = len(fake_adzuna.calls) * 1000
        rows = [_no_pay(base + i, predicted) if predicted == "0" else make_result(base + i, predicted="1")
                for i in range(50)]
        return httpx.Response(200, json={"count": 50, "results": rows})

    fake_adzuna.handler = handler
    result = Runner().start("Data Analyst, Bangalore")

    assert result.status == "done", result
    b = result.brief
    assert b.recommendations.salary_band is None              # no stated pay -> no invented band
    by_id = {i.id: i for i in b.insights}
    assert "pay_range" not in by_id                           # no pay statistics without stated pay
    disclosure = by_id["pay_disclosure"]
    assert disclosure.facts["postings_with_pay"] == 0 and disclosure.facts["disclosure_pct"] == 0
    relevant_ids = {p.id for p in result.state["postings"]}
    assert disclosure.evidence_posting_ids and set(disclosure.evidence_posting_ids) <= relevant_ids


def test_runner_logs_step_timings_without_request_text(monkeypatch, fake_adzuna, capsys):
    # Hosting logs must show how long each step took, to diagnose slow deployments,
    # and must not contain the user's request.
    fake = FakeLLM()
    fake.searches_per_turn = 2
    for module in (clarify, search, analyse, brief):
        monkeypatch.setattr(module, "ask_structured", fake.ask_structured)
    monkeypatch.setattr(search, "get_tool_llm", fake.tool_llm)
    Runner().start("Data Analyst, Bangalore")
    out = capsys.readouterr().out
    assert "] started" in out and "write_brief finished after" in out
    assert "Bangalore" not in out
