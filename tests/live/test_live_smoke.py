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
