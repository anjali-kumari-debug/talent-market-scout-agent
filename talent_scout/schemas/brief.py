"""Schemas for analysis and the final market brief.

Who fills what:
- LLM:  PostingFacts / BatchExtraction (per-posting reading), BriefNarrative (wording).
- Code: every *Stats model, Insight numbers, confidence, outlook, run notes.
So every number in MarketBrief comes from code, computed from real postings.
"""

from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

Confidence = Literal["High", "Medium", "Low"]
OutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]


# ---------- LLM extraction (one batch of postings at a time) ----------

class PostingFacts(BaseModel):
    """What the LLM reads out of ONE posting. No numbers are computed here."""

    posting_id: str = Field(description="The id exactly as given in the input.")
    is_relevant: bool = Field(description="True if this posting is genuinely for the target role.")
    relevance_reason: str = Field(description="A few words on why it is or is not relevant.")
    skills: list[str] = Field(
        description="Concrete skills/tools/certifications the posting asks for, canonical names "
                    "(e.g. 'PostgreSQL' not 'Postgres', 'JavaScript' not 'JS'). Empty if none stated."
    )
    seniority: Literal["intern", "junior", "mid", "senior", "lead", "unknown"]
    seniority_basis: Literal["stated", "inferred", "unknown"] = Field(
        "unknown", description="stated: the title/text names the level. inferred: you judged it from duties or "
                               "years of experience. unknown: no basis.")
    work_mode: Literal["remote", "hybrid", "onsite", "unknown"]
    work_mode_basis: Literal["stated", "inferred", "unknown"] = Field(
        "unknown", description="stated only if the text says remote/hybrid/on-site; otherwise inferred or unknown.")
    pay_period_hint: Literal["hour", "day", "month", "year", "unknown"] = Field(
        description="Pay period if the text states one (e.g. 'per hour', 'p.a.'), else unknown."
    )
    evidence: list[str] = Field(
        default_factory=list,
        description="Up to 3 short phrases copied VERBATIM from this posting that support the skills, "
                    "work mode or pay period. Never paraphrase.",
    )


class BatchExtraction(BaseModel):
    items: list[PostingFacts]


class ExtractionAudit(BaseModel):
    """What code rejected from the LLM's extraction (all batches; merged with operator.add counts)."""

    invented_ids: int = 0          # items for posting ids not in the batch
    duplicate_items: int = 0       # second item for the same posting
    unsupported_skills: int = 0    # skills not found in the posting text
    unsupported_evidence: int = 0  # "quotes" that are not in the posting text
    inferred_work_mode_cleared: int = 0
    unsupported_pay_period_cleared: int = 0
    re_asked: int = 0              # postings sent again because the first answer skipped them
    still_missing: int = 0         # postings with no facts after the re-ask


# ---------- Deterministic statistics ----------

class SalaryStats(BaseModel):
    currency: str
    period: Literal["annual"] = "annual"
    n_disclosed: int                 # USABLE sample: employer-stated pay that passed every check
    n_relevant: int                  # denominator of disclosure_rate
    disclosure_rate: float           # n_disclosed / n_relevant
    n_predicted_excluded: int        # Adzuna-estimated salaries we ignored
    n_single_bound: int = 0          # only min or only max given: that value used as the point
    n_invalid_range: int = 0         # min > max: excluded (we don't guess which bound is wrong)
    n_currency_excluded: int = 0     # pay in another currency: excluded (no verified exchange rate)
    n_implausible: int = 0           # annualised value outside the plausible band for the currency
    quantile_method: str = "linear interpolation (statistics.quantiles, method='inclusive')"
    n_converted_hourly: int = 0
    n_converted_daily: int = 0
    n_converted_monthly: int = 0
    n_outliers_removed: int = 0
    p25: Optional[float] = None
    median: Optional[float] = None
    p75: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    evidence_ids: list[str] = []
    annual_by_id: dict[str, float] = {}  # posting id -> annual value used (lets a reviewer recompute quartiles)
    note: Optional[str] = None


class EmployerCount(BaseModel):
    name: str                        # the spelling employers used most often
    n_postings: int
    share: float                     # n_postings / n_relevant
    posting_ids: list[str] = []


class DemandStats(BaseModel):
    n_fetched_unique: int            # unique postings after dedupe
    n_title_match: int               # stage-1 relevant
    n_analysed: int                  # sent to the LLM
    n_relevant: int                  # stage-2 relevant: the base for every stat
    total_available: Optional[int] = None  # Adzuna's own count for the main query
    posted_last_7_days: int = 0
    posted_8_to_30_days: int = 0
    posted_over_30_days: int = 0
    n_dated: int = 0                 # denominator for recency shares (postings with a valid date)
    median_age_days: Optional[float] = None
    distinct_employers: int = 0
    top_employers: list[EmployerCount] = []
    top5_employer_share: float = 0.0
    work_mode_mix: dict[str, int] = {}
    seniority_mix: dict[str, int] = {}


class SkillStat(BaseModel):
    skill: str
    n_postings: int
    share: float                     # n_postings / denominator
    denominator: int = 0             # relevant postings the LLM read (skills can only come from those)
    evidence_ids: list[str] = []     # EVERY supporting posting id


class MarketStats(BaseModel):
    demand: DemandStats
    salary: SalaryStats
    skills: list[SkillStat]
    location_widened: bool = False   # a search used a wider location than planned
    n_with_facts: int = 0            # relevant postings the LLM analysed (skills denominator)
    failed_batches: int = 0


# ---------- The brief ----------

class EvidenceRef(BaseModel):
    """One source posting behind an insight: its id and the URL of the original ad."""

    posting_id: str
    url: Optional[str] = None


class Insight(BaseModel):
    id: str
    dimension: Literal["demand", "compensation", "skills"]
    statement: str
    n_postings: int = Field(description="Number of postings behind this insight.")
    confidence: Confidence
    confidence_reason: str
    evidence_posting_ids: list[str] = []
    evidence: list[EvidenceRef] = []  # same ids as evidence_posting_ids, with source URLs
    facts: dict[str, float | int | str] = Field(
        default_factory=dict, description="The exact numbers the statement may use."
    )
    labels: list[str] = Field(
        default_factory=list,
        description="Names in this insight (employers, skills) whose digits are not statistics, e.g. 'AWS S3'.",
    )


class SalaryBand(BaseModel):
    low: float
    high: float
    currency: str
    period: Literal["annual"] = "annual"
    basis: str
    n_postings: int = 0                  # postings with stated pay behind the band
    confidence: Confidence = "Low"       # same rule as the pay insight
    caveat: Optional[str] = None         # set when the band is only directional


class Recommendations(BaseModel):
    job_title: Optional[str]                 # None when there is no evidence to recommend from
    note: Optional[str] = None
    salary_band: Optional[SalaryBand] = None
    salary_band_note: Optional[str] = None
    top_skills: list[str]


class HiringOutlook(BaseModel):
    rating: OutlookRating                # always exactly one of the three
    reason: str                          # one line
    signals: list[str]
    score: int
    confidence: Confidence = "Low"
    provisional: bool = False            # True when the evidence is too thin for a real conclusion
    caveat: Optional[str] = None


class RunNotes(BaseModel):
    questions_and_answers: list[dict[str, str]]
    search_queries: list[str]
    postings_fetched_unique: int
    postings_title_match: int
    postings_analysed: int
    postings_relevant: int
    batches: int
    failed_batches: int
    broaden_retries: int
    search_funnel: dict[str, int] = {}       # raw -> duplicates -> unique -> relevant counts (SearchCounts)
    llm_irrelevant: int = 0                  # analysed postings the LLM judged off-target (stage 2)
    extraction_audit: dict[str, int] = {}
    # Who wrote the sentences. Numbers always come from code either way.
    wording: Literal["llm", "llm_partial", "deterministic_fallback"] = "deterministic_fallback"    # LLM output rejected by code (invented ids, unsupported skills...)
    assumptions: list[str]
    limitations: list[str]
    warnings: list[str] = []  # run-specific issues that weaken findings (limited data, partial batches)
    errors: list[str]
    model: str
    generated_at: str


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    outlook: HiringOutlook
    run_notes: RunNotes

    @field_validator("summary")
    @classmethod
    def two_to_three_sentences(cls, v: str) -> str:
        n = count_sentences(v)
        if not 2 <= n <= 3:
            raise ValueError(f"summary must be 2-3 sentences, got {n}")
        return v


def count_sentences(text: str) -> int:
    # Split on . ! ? followed by space/end, ignoring decimals like "8.5".
    return len([s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text.strip()) if s])


# ---------- LLM wording for the brief ----------

class InsightWording(BaseModel):
    insight_id: str
    statement: str = Field(description="One sentence. Use only numbers from this insight's facts.")


class BriefNarrative(BaseModel):
    summary: str = Field(description="2-3 sentences on this role's market in this location.")
    insights: list[InsightWording]
    recommended_title: str = Field(description="One of the candidate titles provided.")
