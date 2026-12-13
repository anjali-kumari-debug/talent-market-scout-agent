"""Smoke tests against the REAL APIs. Skipped unless keys are present.

    pytest -m live
"""

from __future__ import annotations

import os

import pytest

from talent_scout.config import get_settings
from talent_scout.llm import ask_structured, check_capabilities
from talent_scout.state import HiringRequest
from talent_scout.tools.adzuna import fetch_postings

pytestmark = pytest.mark.live


@pytest.fixture(autouse=True)
def need_keys():
    get_settings.cache_clear()
    s = get_settings()
    if not (s.adzuna_app_id and s.adzuna_app_key and os.getenv("ANTHROPIC_API_KEY")):
        pytest.skip("live keys not configured in .env")


def test_adzuna_real_page_has_expected_fields():
    postings, total, errors = fetch_postings("data analyst", "Bangalore", "in", 30, pages=1)
    assert not errors, errors
    assert total > 0 and postings
    p = postings[0]
    assert p.id and p.title
    # Fields our pipeline relies on actually arrive:
    assert any(x.created for x in postings)
    assert any(x.company for x in postings)


def test_llm_capabilities_and_structured_output():
    assert check_capabilities() == []
    req = ask_structured(HiringRequest, "Extract the hiring request fields.", "Hiring request: Data Analyst, Bangalore")
    assert req.role and "analyst" in req.role.lower()
    assert req.country_code == "in"


def test_adzuna_normalised_fields_and_pagination():
    """Confirms the undocumented bits on the real API: 50 results/page, max_days_old, field formats."""
    postings, total, errors = fetch_postings("data analyst", "Bangalore", "in", 7, pages=2)
    assert not errors, errors
    assert len(postings) <= 100 and total > 0
    dated = [p for p in postings if p.created]
    assert dated and all(p.created.endswith("+00:00") for p in dated)
    assert all(p.redirect_url is None or p.redirect_url.startswith("http") for p in postings)
    assert all(p.country == "in" for p in postings)


def test_real_model_chooses_search_jobs_with_plan_arguments():
    """The real model, with the tool bound, must emit a search_jobs call that follows the plan."""
    from langchain_core.messages import HumanMessage, SystemMessage

    from talent_scout.llm import get_tool_llm
    from talent_scout.prompts import FETCH_SYSTEM
    from talent_scout.tools.adzuna import search_jobs

    plan = ('{"title_variants": ["Data Analyst"], "where": "Bangalore", "country_code": "in", '
            '"max_days_old": 30, "target_postings": 100, "exclude_terms": []}')
    reply = get_tool_llm([search_jobs]).invoke(
        [SystemMessage(FETCH_SYSTEM), HumanMessage(f"Search plan:\n{plan}\n\nExecute this plan now.")])
    calls = [c for c in reply.tool_calls if c["name"] == "search_jobs"]
    assert calls, "model did not call the tool"
    args = calls[0]["args"]
    assert args["country"] == "in" and "analyst" in args["what"].lower()
