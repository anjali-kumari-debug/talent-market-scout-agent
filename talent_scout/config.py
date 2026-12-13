"""All tunable settings in one place, read from environment variables (.env).

Keeping thresholds here (not buried in nodes) means every "magic number" the
interviewers ask about has one home and one justification.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

# Countries the Adzuna API serves (the country code is part of the URL).
# A location outside this list cannot be searched, so the agent asks about it.
SUPPORTED_COUNTRIES: dict[str, str] = {
    "at": "Austria", "au": "Australia", "be": "Belgium", "br": "Brazil",
    "ca": "Canada", "ch": "Switzerland", "de": "Germany", "es": "Spain",
    "fr": "France", "gb": "United Kingdom", "in": "India", "it": "Italy",
    "mx": "Mexico", "nl": "Netherlands", "nz": "New Zealand", "pl": "Poland",
    "sg": "Singapore", "us": "United States", "za": "South Africa",
}


@dataclass(frozen=True)
class Settings:
    llm_model: str
    llm_effort: str
    adzuna_app_id: str
    adzuna_app_key: str
    # "Enough postings?" threshold. 25 is roughly the smallest sample where a
    # median and an interquartile range stop swinging wildly when one posting
    # is added or removed.
    min_postings: int
    # Spec (Step 3): broaden and fetch again at most twice.
    max_broaden_retries: int
    # How many times we may pause to ask the user. Round 2 exists for the
    # "vague answer to a clarifying question" edge case; after that we proceed
    # with stated assumptions instead of looping forever.
    max_clarify_rounds: int
    # Cap on model -> tool -> model cycles per fetch attempt (cost guard).
    max_tool_rounds: int
    results_per_page: int
    max_pages_per_call: int
    http_timeout_s: float


@lru_cache
def get_settings() -> Settings:
    return Settings(
        llm_model=os.getenv("LLM_MODEL", "claude-opus-5-5"),
        llm_effort=os.getenv("LLM_EFFORT", "low"),
        adzuna_app_id=os.getenv("ADZUNA_APP_ID", ""),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY", ""),
        min_postings=int(os.getenv("MIN_POSTINGS", "25")),
        max_broaden_retries=int(os.getenv("MAX_BROADEN_RETRIES", "2")),
        max_clarify_rounds=int(os.getenv("MAX_CLARIFY_ROUNDS", "2")),
        max_tool_rounds=int(os.getenv("MAX_TOOL_ROUNDS", "2")),
        results_per_page=50,
        max_pages_per_call=4,
        http_timeout_s=float(os.getenv("HTTP_TIMEOUT_S", "15")),
    )
