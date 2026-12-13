"""Phase 1 foundation: configuration, typed state and schema validation.

All offline: no API keys, no network.
"""

import operator
from typing import get_type_hints

import pytest
from pydantic import ValidationError

from talent_scout import config, llm
from talent_scout.graph import build_graph, make_checkpointer
from talent_scout.schemas.brief import PostingFacts
from talent_scout.state import QA, AgentState, ClarityAssessment, HiringRequest, Posting, SearchPlan


@pytest.fixture
def env(monkeypatch):
    """Set env vars, then rebuild the cached settings so they take effect."""
    def _set(**values):
        for k, v in values.items():
            monkeypatch.setenv(k, v) if v is not None else monkeypatch.delenv(k, raising=False)
        config.get_settings.cache_clear()
        return config.get_settings()
    yield _set
    config.get_settings.cache_clear()


# ---------- configuration ----------

def test_settings_defaults(env):
    s = env(LLM_MODEL=None, MIN_POSTINGS=None, MAX_BROADEN_RETRIES=None)
    assert s.llm_model == "anthropic:claude-opus-5-5"
    assert s.min_postings == 30 and s.target_postings == 100
    assert s.max_broaden_retries == 2 and s.max_clarify_rounds == 2


def test_settings_read_from_environment(env):
    s = env(LLM_MODEL="openai:some-model", MIN_POSTINGS="40", MAX_BROADEN_RETRIES="1")
    assert (s.llm_model, s.min_postings, s.max_broaden_retries) == ("openai:some-model", 40, 1)


def test_settings_are_immutable(env):
    s = env()
    with pytest.raises(Exception):
        s.min_postings = 1  # frozen dataclass


@pytest.mark.parametrize("model_id, provider", [
    ("anthropic:claude-opus-5-5", "anthropic"),
    ("openai:gpt-x", "openai"),
    ("claude-opus-5-5", "anthropic"),  # bare name defaults to Anthropic
])
def test_provider_is_parsed_from_model_id(model_id, provider):
    assert llm.provider_of(model_id) == provider


def test_missing_keys_are_reported_for_the_configured_provider(env):
    env(LLM_MODEL="openai:some-model", OPENAI_API_KEY=None, ADZUNA_APP_ID=None, ADZUNA_APP_KEY=None)
    problems = llm.check_environment()
    assert any("OPENAI_API_KEY" in p for p in problems)
    assert any("ADZUNA" in p for p in problems)


class _FakeModel:
    def __init__(self, profile):
        self.profile = profile


def test_capability_check_rejects_model_without_tool_calling():
    # Dependency injection: pass a fake model instead of building a real one.
    with pytest.raises(llm.CapabilityError):
        llm.check_capabilities(_FakeModel({"tool_calling": False, "structured_output": True}))


def test_capability_check_passes_and_warns_without_profile():
    assert llm.check_capabilities(_FakeModel({"tool_calling": True, "structured_output": True})) == []
    assert llm.check_capabilities(_FakeModel(None))  # unverifiable -> warning, not crash


def test_countries_and_currencies_line_up():
    assert set(config.SUPPORTED_COUNTRIES) <= set(config.COUNTRY_CURRENCY)
    assert config.COUNTRY_CURRENCY["in"] == "INR" and config.COUNTRY_CURRENCY["us"] == "USD"


# ---------- typed state ----------

def test_list_fields_that_merge_use_reducers():
    hints = get_type_hints(AgentState, include_extras=True)
    for field in ("clarifications", "extractions", "failed_batches", "assumptions", "notes", "warnings", "errors"):
        assert hints[field].__metadata__[0] is operator.add, field
    # Fields that must be REPLACED, not appended, have no reducer.
    for field in ("postings", "stats", "brief", "clarify_rounds", "broaden_retries"):
        assert not hasattr(hints[field], "__metadata__"), field


def test_checkpointer_round_trips_our_models():
    """Paused runs are saved and loaded; our Pydantic models must survive that."""
    serde = make_checkpointer().serde
    value = {"request": HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
             "clarifications": [QA(question="Which city?", answer="Bangalore")],
             "postings": [Posting(id="1", title="Data Analyst")]}
    restored = serde.loads_typed(serde.dumps_typed(value))
    assert restored == value


def test_graph_compiles_with_injected_checkpointer():
    graph = build_graph(checkpointer=make_checkpointer())
    assert {"intake", "assess_clarity", "ask_user", "write_brief"} <= set(graph.get_graph().nodes)


# ---------- schema validation ----------

def test_hiring_request_allows_missing_fields_but_rejects_bad_enums():
    assert HiringRequest().role is None  # vague request is valid; clarify step handles it
    with pytest.raises(ValidationError):
        HiringRequest(seniority="wizard")


def test_clarity_and_plan_require_their_fields():
    with pytest.raises(ValidationError):
        ClarityAssessment(is_clear=True)
    with pytest.raises(ValidationError):
        SearchPlan(title_variants=["Data Analyst"])


def test_posting_defaults_are_safe():
    p = Posting(id="1", title="Data Analyst")
    assert p.salary_is_predicted is False and p.title_match is False and p.description == ""


def test_posting_facts_reject_unknown_labels():
    with pytest.raises(ValidationError):
        PostingFacts(posting_id="1", is_relevant=True, relevance_reason="x", skills=[],
                     seniority="unknown", work_mode="on the moon", pay_period_hint="unknown")


# ---------- warnings field ----------

def test_partial_batch_is_reported_as_a_warning(monkeypatch):
    from talent_scout.nodes import analyse
    from talent_scout.schemas.brief import BatchExtraction
    facts = PostingFacts(posting_id="1", is_relevant=True, relevance_reason="x", skills=[],
                         seniority="unknown", work_mode="unknown", pay_period_hint="unknown")
    monkeypatch.setattr(analyse, "ask_structured", lambda *_: BatchExtraction(items=[facts]))
    out = analyse.analyse_batch({"batch_id": 3, "role_context": "Data Analyst",
                                 "postings": [Posting(id="1", title="Data Analyst"), Posting(id="2", title="Data Analyst")]})
    assert out["warnings"] == ["Batch 3: the model returned facts for 1 of 2 postings."]
    assert "notes" not in out


def test_markdown_shows_warnings_section():
    from talent_scout.render import render_markdown
    from talent_scout.schemas.brief import HiringOutlook, MarketBrief, Recommendations, RunNotes
    brief = MarketBrief(
        role="Data Analyst", location="Bangalore", summary="The market is small. Data is limited.", insights=[],
        recommendations=Recommendations(job_title="Data Analyst", top_skills=[]),
        outlook=HiringOutlook(rating="Competitive", reason="x", signals=[], score=3),
        run_notes=RunNotes(questions_and_answers=[], search_queries=[], postings_fetched_unique=8,
                           postings_title_match=8, postings_analysed=8, postings_relevant=8, batches=1,
                           failed_batches=0, broaden_retries=2, assumptions=[], limitations=[], errors=[],
                           warnings=["Only 8 relevant postings; findings are based on limited data."],
                           model="m", generated_at="now"),
    )
    md = render_markdown(brief)
    assert "**Warnings**" in md and "limited data" in md


def test_missing_key_message_names_only_the_missing_adzuna_value(monkeypatch):
    """Regression: with the ID set and the key empty, the message must not claim the ID is missing."""
    from talent_scout import config
    from talent_scout.llm import check_environment
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("ADZUNA_APP_ID", "abc12345")
    monkeypatch.setenv("ADZUNA_APP_KEY", "")
    config.get_settings.cache_clear()
    problems = " ".join(check_environment())
    assert "ADZUNA_APP_KEY" in problems and "ADZUNA_APP_ID" not in problems
    monkeypatch.setenv("ADZUNA_APP_ID", "")
    config.get_settings.cache_clear()
    problems = " ".join(check_environment())
    assert "ADZUNA_APP_ID" in problems and "ADZUNA_APP_KEY" in problems
    config.get_settings.cache_clear()
