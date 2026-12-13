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


# Currency used by each country's postings (we report in this; no FX conversion).
COUNTRY_CURRENCY: dict[str, str] = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD", "ch": "CHF",
    "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP", "in": "INR", "it": "EUR",
    "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD", "us": "USD",
    "za": "ZAR",
}


@dataclass(frozen=True)
class Settings:
    llm_model: str          # "provider:model", e.g. "anthropic:claude-opus-5-5"
    llm_effort: str         # Anthropic only: low | medium | high
    llm_fallback_model: str  # optional second model used if the first fails
    adzuna_app_id: str
    adzuna_app_key: str
    # "Enough postings?" threshold. 25 is roughly the smallest sample where a
    # median and an interquartile range stop swinging wildly when one posting
    # is added or removed.
    min_postings: int
    # Sample size the search plan aims for (design choice, not an assessment number).
    target_postings: int
    # Spec (Step 3): broaden and fetch again at most twice.
    max_broaden_retries: int
    # How many times we may pause to ask the user. Round 2 exists for the
    # "vague answer to a clarifying question" edge case; after that we proceed
    # with stated assumptions instead of looping forever.
    max_clarify_rounds: int
    plan_approval: bool          # pause for plan approval before fetching (default off)
    # Cap on model -> tool -> model cycles per fetch attempt (cost guard).
    max_tool_rounds: int
    # Hard per-run search budgets, enforced by the tool loop whatever the model asks for.
    max_search_calls: int
    max_records: int
    search_time_budget_s: float
    results_per_page: int
    max_pages_per_call: int
    http_timeout_s: float
    # Analysis batching. Small batches keep per-posting extraction accurate and
    # let batches run in parallel; the cap bounds LLM cost on huge markets.
    max_analysed: int
    batch_max_postings: int
    batch_token_budget: int
    # Max nodes LangGraph runs at once (parallel analysis batches): respects provider rate limits.
    llm_max_concurrency: int


@lru_cache
def get_settings() -> Settings:
    return Settings(
        llm_model=os.getenv("LLM_MODEL", "anthropic:claude-opus-5-5"),
        llm_effort=os.getenv("LLM_EFFORT", "low"),
        llm_fallback_model=os.getenv("LLM_FALLBACK_MODEL", ""),
        adzuna_app_id=os.getenv("ADZUNA_APP_ID", ""),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY", ""),
        # 30 matches the "High confidence" threshold, so "enough" means "enough for a confident brief".
        min_postings=int(os.getenv("MIN_POSTINGS", "30")),
        target_postings=int(os.getenv("TARGET_POSTINGS", "100")),
        max_broaden_retries=int(os.getenv("MAX_BROADEN_RETRIES", "2")),
        max_clarify_rounds=int(os.getenv("MAX_CLARIFY_ROUNDS", "2")),
        plan_approval=os.getenv("PLAN_APPROVAL", "false").strip().lower() in {"1", "true", "yes"},
        max_tool_rounds=int(os.getenv("MAX_TOOL_ROUNDS", "2")),
        max_search_calls=int(os.getenv("MAX_SEARCH_CALLS", "12")),
        max_records=int(os.getenv("MAX_RECORDS", "1500")),
        search_time_budget_s=float(os.getenv("SEARCH_TIME_BUDGET_S", "120")),
        results_per_page=50,
        max_pages_per_call=4,
        http_timeout_s=float(os.getenv("HTTP_TIMEOUT_S", "15")),
        max_analysed=int(os.getenv("MAX_ANALYSED", "400")),
        batch_max_postings=int(os.getenv("BATCH_MAX_POSTINGS", "40")),
        batch_token_budget=int(os.getenv("BATCH_TOKEN_BUDGET", "12000")),
        llm_max_concurrency=int(os.getenv("LLM_MAX_CONCURRENCY", "4")),
    )


# Environment variables whose values must never appear in errors, notes or logs.
SECRET_ENV_VARS = ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY")


def redact_secrets(text: str) -> str:
    """Replace any configured secret value found in `text` with '***'.

    Read from the environment at call time (not cached) so it always matches
    what is actually set. Values shorter than 4 characters are skipped: they
    are not real keys and would cause false replacements.
    """
    for name in SECRET_ENV_VARS:
        value = os.getenv(name, "")
        if len(value) >= 4:
            text = text.replace(value, "***")
    return text
