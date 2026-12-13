"""Recommended/stretch features: malformed-output recovery, bounded parallel batches,
optional plan approval, deployment readiness. MOCKED (fake LLM + fake jobs API, real LangGraph)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from langchain_core.runnables import RunnableLambda

from talent_scout import config, llm as llm_mod
from talent_scout.nodes import analyse, brief, clarify, search
from talent_scout.runner import Runner
from talent_scout.schemas.brief import BatchExtraction
from talent_scout.state import ClarityAssessment, HiringRequest, SearchPlan
from tests.fakes import FakeLLM

pytestmark = pytest.mark.mocked
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def fake(monkeypatch, fake_adzuna):
    f = FakeLLM()
    for module in (clarify, search, analyse, brief):
        monkeypatch.setattr(module, "ask_structured", f.ask_structured)
    monkeypatch.setattr(search, "get_tool_llm", f.tool_llm)
    return f


def failing_for(fake, monkeypatch, *schemas):
    """Make the fake LLM fail (as after all retries) for the given schemas only."""
    def ask(schema, system, user):
        if schema in schemas:
            raise ValueError("structured output failed validation after retries")
        return fake.ask_structured(schema, system, user)
    for module in (clarify, search, analyse, brief):
        monkeypatch.setattr(module, "ask_structured", ask)


# ---------- 1. malformed-output recovery ----------

def test_ask_structured_retries_malformed_output_then_succeeds(monkeypatch):
    attempts = []

    def flaky(_):
        attempts.append(1)
        if len(attempts) == 1:
            raise ValueError("malformed JSON")
        return HiringRequest(role="Data Analyst")
    monkeypatch.setattr(llm_mod, "get_llm", lambda: object())
    monkeypatch.setattr(llm_mod, "get_fallback_llm", lambda: None)
    monkeypatch.setattr(llm_mod, "_structured", lambda model, schema: RunnableLambda(flaky))
    assert llm_mod.ask_structured(HiringRequest, "s", "u").role == "Data Analyst"
    assert len(attempts) == 2                       # one retry, then success


def test_ask_structured_uses_fallback_model_after_retries(monkeypatch):
    main, backup = object(), object()

    def structured(model, schema):
        if model is main:
            return RunnableLambda(lambda _: (_ for _ in ()).throw(ValueError("malformed")))
        return RunnableLambda(lambda _: HiringRequest(role="from fallback"))
    monkeypatch.setattr(llm_mod, "get_llm", lambda: main)
    monkeypatch.setattr(llm_mod, "get_fallback_llm", lambda: backup)
    monkeypatch.setattr(llm_mod, "_structured", structured)
    assert llm_mod.ask_structured(HiringRequest, "s", "u").role == "from fallback"


def test_plan_failure_uses_labelled_fallback_plan_and_still_finishes(fake, monkeypatch):
    failing_for(fake, monkeypatch, SearchPlan)
    r = Runner().start("Data Analyst, Bangalore")
    assert r.status == "done" and r.brief is not None
    plan = r.state["search_plan"]
    assert plan.title_variants == ["Data Analyst"] and plan.country_code == "in"
    assert "fallback" in plan.rationale.lower()
    assert any("plan_search" in e for e in r.brief.run_notes.errors)


def test_clarity_failure_falls_back_to_hard_rules(fake, monkeypatch):
    failing_for(fake, monkeypatch, ClarityAssessment)
    r = Runner().start("Data Analyst, Bangalore")      # role + supported location: hard rules pass
    assert r.status == "done"
    assert any("assess_clarity" in e for e in r.brief.run_notes.errors)


def test_intake_failure_asks_the_user_instead_of_crashing(fake, monkeypatch):
    failing_for(fake, monkeypatch, HiringRequest)
    r = Runner().start("Data Analyst, Bangalore")
    assert r.status == "needs_input" and r.kind == "clarification"
    assert "Which role are you hiring for?" in r.questions


def test_fetch_model_failure_is_explicit_not_fabricated(fake, monkeypatch):
    class Broken:
        def invoke(self, _):
            raise RuntimeError("API down")
    monkeypatch.setattr(search, "get_tool_llm", lambda tools: Broken())
    r = Runner().start("Data Analyst, Bangalore")
    assert r.status == "done" and r.state.get("postings", []) == []
    assert any("fetch_agent" in e for e in r.brief.run_notes.errors)
    assert r.brief.outlook.provisional


# ---------- 2. parallel batches with bounded concurrency ----------

def test_batches_run_in_parallel_but_never_above_the_limit(fake, monkeypatch):
    monkeypatch.setenv("LLM_MAX_CONCURRENCY", "2")
    config.get_settings.cache_clear()
    fake.searches_per_turn = 5                      # 250 postings -> 7 batches
    lock, live, peak = threading.Lock(), [0], [0]

    def slow(schema, system, user):
        if schema is BatchExtraction:
            with lock:
                live[0] += 1
                peak[0] = max(peak[0], live[0])
            time.sleep(0.05)
            try:
                return fake.ask_structured(schema, system, user)
            finally:
                with lock:
                    live[0] -= 1
        return fake.ask_structured(schema, system, user)
    monkeypatch.setattr(analyse, "ask_structured", slow)
    r = Runner().start("Data Analyst, Bangalore")
    config.get_settings.cache_clear()
    assert r.state["batches_total"] == 7 and len(r.state["extractions"]) == 250
    assert peak[0] == 2                             # parallel (>1) and bounded (<=2)


# ---------- 3. optional plan approval ----------

def test_clear_request_does_not_pause_when_approval_is_off(fake):
    r = Runner().start("Data Analyst, Bangalore")
    assert r.status == "done"


def test_plan_approval_pauses_before_any_search(fake, fake_adzuna):
    r = Runner().start("Data Analyst, Bangalore", approve_plan=True)
    assert r.status == "needs_input" and r.kind == "plan_approval"
    assert r.plan["title_variants"] == ["Data Analyst"]
    assert fake_adzuna.calls == []                  # nothing fetched before approval


def test_approve_runs_the_original_plan(fake):
    runner = Runner()
    r = runner.start("Data Analyst, Bangalore", approve_plan=True)
    r = runner.resume(r.thread_id, {"action": "approve"})
    assert r.status == "done" and r.state["search_plan"].title_variants == ["Data Analyst"]
    assert "Search plan approved by the user." in r.state["notes"]


def test_edited_plan_is_validated_clamped_and_used(fake):
    runner = Runner()
    r = runner.start("Data Analyst, Bangalore", approve_plan=True)
    r = runner.resume(r.thread_id, {"action": "edit", "plan": {
        "title_variants": ["BI Analyst", "Data Analyst"], "max_days_old": 500, "country_code": "us"}})
    plan = r.state["search_plan"]
    assert plan.title_variants == ["BI Analyst", "Data Analyst"]
    assert plan.max_days_old == 90                  # clamped like an LLM plan
    assert plan.country_code == "in"                # not an editable field: ignored
    assert r.status == "done"


def test_invalid_plan_edit_keeps_original_and_warns(fake):
    runner = Runner()
    r = runner.start("Data Analyst, Bangalore", approve_plan=True)
    r = runner.resume(r.thread_id, {"action": "edit", "plan": {"max_days_old": "lots"}})
    assert r.state["search_plan"].max_days_old == 30
    assert any("Plan edit rejected" in w for w in r.brief.run_notes.warnings)


def test_env_setting_enables_approval(fake, monkeypatch):
    monkeypatch.setenv("PLAN_APPROVAL", "true")
    config.get_settings.cache_clear()
    try:
        assert Runner().start("Data Analyst, Bangalore").kind == "plan_approval"
        assert Runner().start("Data Analyst, Bangalore", approve_plan=False).status == "done"
    finally:
        config.get_settings.cache_clear()


def test_ambiguous_request_then_plan_approval_both_pause(fake):
    runner = Runner()
    r = runner.start("Engineer, Texas", approve_plan=True)
    assert r.kind == "clarification"
    r = runner.resume(r.thread_id, ["Software", "Austin"])
    assert r.kind == "plan_approval"
    r = runner.resume(r.thread_id, {"action": "approve"})
    assert r.status == "done"


# ---------- 4. deployment readiness ----------

def test_deployment_files_hold_no_secrets_and_secrets_are_ignored():
    example = (ROOT / ".streamlit" / "secrets.toml.example").read_text()
    assert all(line.split("=", 1)[1].strip() == '""' for line in example.splitlines()
               if "=" in line and not line.lstrip().startswith("#"))
    assert ".streamlit/secrets.toml" in (ROOT / ".gitignore").read_text()
    cfg = (ROOT / ".streamlit" / "config.toml").read_text()
    assert "showErrorDetails = false" in cfg and "gatherUsageStats = false" in cfg
