"""Graph state and the Pydantic models stored in it.

Two kinds of models live here:
- Models the LLM fills in (HiringRequest, ClarityAssessment, SearchPlan). Their
  schemas are kept simple (no min/max constraints) because the API's structured
  output feature does not accept every JSON-schema constraint. Limits such as
  "1-3 questions" are enforced in code afterwards, where we control the outcome.
- Models our own code fills in (Posting, QA).
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from talent_scout.schemas.brief import ExtractionAudit, MarketBrief, MarketStats, PostingFacts


# ---------- Filled in by the LLM ----------

class HiringRequest(BaseModel):
    """The hiring request, normalised from the user's free text (and answers)."""

    role: Optional[str] = Field(None, description="Job role as the user means it, e.g. 'Software Engineer'. None if not given.")
    location: Optional[str] = Field(None, description="City, region or country to search, e.g. 'Bangalore'. None if not given.")
    country_code: Optional[str] = Field(None, description="ISO 3166-1 alpha-2 code of the location's country, lowercase, e.g. 'in', 'us', 'gb'.")
    seniority: Optional[Literal["intern", "junior", "mid", "senior", "lead", "any"]] = None
    work_mode: Optional[Literal["remote", "hybrid", "onsite", "any"]] = None
    currency: Optional[str] = Field(None, description="ISO 4217 code if the user asked for one, e.g. 'USD'.")
    location_is_strict: bool = Field(
        False, description="True only if the user insisted on this exact place ('only in Pune', 'must be Austin'). "
                           "Then the search may never widen to other places.",
    )


class ClarityAssessment(BaseModel):
    """The LLM's verdict on whether we can search without asking the user."""

    is_clear: bool = Field(description="True only if role and location are specific enough to search.")
    reasons: list[str] = Field(description="Why the request is or is not clear.")
    questions: list[str] = Field(description="1-3 targeted questions to ask if not clear; empty if clear.")
    assumptions_if_proceeding: list[str] = Field(
        description="Defaults we would assume if we had to proceed without further answers."
    )


class SearchPlan(BaseModel):
    """What to search for. Drafted by the LLM, bounded by code."""

    title_variants: list[str] = Field(description="1-4 job titles employers use for this role, most common first.")
    where: str = Field(description="Location text for the jobs API; empty string means the whole country.")
    country_code: str = Field(description="ISO 3166-1 alpha-2, lowercase.")
    max_days_old: int = Field(description="Only postings from the last N days (7-90).")
    target_postings: int = Field(description="How many unique postings we aim to collect (50-300).")
    exclude_terms: list[str] = Field(
        default_factory=list,
        description="0-3 words whose postings are off-target for this request (e.g. 'intern' for a senior role). "
                    "Empty if none.",
    )
    rationale: str = Field(description="One sentence on why this plan fits the request.")


class AnswerVerdict(BaseModel):
    """The LLM's check of ONE clarifying answer."""

    question_index: int = Field(description="The [n] index of the answer being judged, exactly as given.")
    status: Literal["clear", "vague", "contradictory"] = Field(
        description="clear: specific enough to search on. vague: does not pick a concrete option. "
                    "contradictory: conflicts with the original request or with another answer."
    )
    reason: str = Field(description="A few words explaining the status.")
    follow_up: str = Field(description="If not clear: one short question that resolves it. Empty if clear.")


class AnswerReview(BaseModel):
    """The LLM's check of a whole round of answers."""

    verdicts: list[AnswerVerdict]


# ---------- Filled in by our code ----------

class QA(BaseModel):
    """One clarifying question and the user's answer (kept for the brief's run notes)."""

    question: str
    answer: str
    # Set by validate_answers. "ok" until checked (and for older saved runs).
    status: Literal["ok", "vague", "contradictory", "unanswered"] = "ok"
    issue: str = ""


class Posting(BaseModel):
    """One job posting, normalised from the Adzuna response."""

    id: str
    title: str
    company: Optional[str] = None
    location: Optional[str] = None
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    # Adzuna estimates pay for postings that don't state it. Predicted pay is
    # NOT disclosed pay, so we track it to exclude it from pay statistics.
    salary_is_predicted: bool = False
    created: Optional[str] = None
    description: str = ""
    contract_time: Optional[str] = None
    category: Optional[str] = None
    redirect_url: Optional[str] = None
    source_query: str = ""  # which search produced it (traceability)
    country: str = ""       # search country code
    salary_currency: Optional[str] = None  # currency of salary_min/max (the country's currency)
    title_match: bool = False  # stage-1 relevance (set by collect_postings)


class SearchRecord(BaseModel):
    """Provenance + evidence for ONE executed (or refused) tool call.

    Kept in state separately from the chat messages: the messages are the
    model's conversation, this is the audit trail the brief is built from.
    """

    tool_call_id: str
    attempt: int                     # 0 = original search, 1-2 = broaden attempts
    what: str = ""
    where: str = ""
    country: str = ""
    max_days_old: int = 0
    pages: int = 0
    exclude_terms: list[str] = []
    status: Literal["ok", "partial", "error", "refused"]
    n_results: int = 0
    total_available: int = 0
    duration_s: float = 0.0
    error: str = ""
    postings: list[Posting] = []     # the source evidence returned by this call


class SearchCounts(BaseModel):
    """Where postings went between the raw API results and the relevant sample (all attempts)."""

    raw_fetched: int = 0             # postings returned by every executed search
    wrong_country_excluded: int = 0  # from searches outside the planned country
    outside_location_excluded: int = 0  # from wider searches when the user's location is strict
    duplicates_removed: int = 0
    unique: int = 0
    title_mismatch: int = 0          # stage 1: title doesn't fit the role
    seniority_mismatch: int = 0      # stage 1: title contradicts the requested seniority
    title_relevant: int = 0          # stage 1 survivors: these drive "enough or broaden"


# ---------- The graph state ----------

class Preferences(BaseModel):
    """Optional structured choices from the UI form. They override what intake read from the free text."""

    currency: Optional[str] = Field(None, pattern=r"^[A-Z]{3}$")
    seniority: Optional[Literal["intern", "junior", "mid", "senior", "lead"]] = None
    work_mode: Optional[Literal["remote", "hybrid", "onsite"]] = None


class AgentState(TypedDict, total=False):
    """Everything the graph knows. Each node reads some fields and returns updates.

    Fields with `Annotated[..., reducer]` are *merged* across updates instead of
    overwritten: `operator.add` appends lists, `add_messages` appends chat
    messages (and replaces a message with the same id).
    """

    # Step 1: intake
    raw_request: str                      # exactly what the user typed
    request: HiringRequest                # structured version of it
    preferences: Preferences              # optional form choices (UI); applied by intake

    # Step 2: clarification (human-in-the-loop)
    clarity: ClarityAssessment            # latest verdict from assess_clarity
    clarifications: Annotated[list[QA], operator.add]  # every CHECKED Q&A, for run notes
    clarify_rounds: int                   # how many times we paused to ask
    approve_plan: bool                    # per-run override of PLAN_APPROVAL (UI checkbox / CLI flag)
    pending_answers: list[QA]             # this round's raw answers, waiting for validate_answers
    follow_up_questions: list[str]        # re-asks for vague/contradictory answers (latest round only)

    # Step 3: plan and gather
    search_plan: SearchPlan
    messages: Annotated[list[AnyMessage], add_messages]  # fetch agent's tool-calling conversation
    tool_rounds: int                      # model->tool cycles in the current fetch attempt
    search_log: Annotated[list[SearchRecord], operator.add]  # every tool call: args, outcome, evidence
    search_started_at: float              # wall-clock start of searching (time budget)
    postings: list[Posting]               # unique postings collected so far (title_match flag set)
    total_available: int                  # Adzuna's own count for the original (pre-broaden) searches
    location_widened: bool                # a search used a different location than the plan (fact, from tool args)
    search_counts: SearchCounts           # raw -> unique -> relevant funnel (recomputed each attempt)
    broaden_retries: int                  # times we broadened (spec: max 2)

    # Step 4: analysis (parallel batches via Send)
    batches_total: int                    # how many batches were sent to the LLM
    extractions: Annotated[list[PostingFacts], operator.add]  # merged from all parallel batches
    failed_batches: Annotated[list[int], operator.add]        # batch ids that failed after retries
    extraction_audit: Annotated[list[ExtractionAudit], operator.add]  # what code rejected, one per batch
    stats: MarketStats                    # every number in the brief, computed by code

    # Step 5: output
    brief: MarketBrief
    brief_markdown: str

    # Bookkeeping that ends up in the brief's run notes
    assumptions: Annotated[list[str], operator.add]
    notes: Annotated[list[str], operator.add]     # progress log: what happened, step by step
    warnings: Annotated[list[str], operator.add]  # things that weaken the findings (shown in the brief)
    errors: Annotated[list[str], operator.add]


class BatchInput(TypedDict):
    """What each parallel analyse_batch call receives through Send (not the full state)."""

    batch_id: int
    postings: list[Posting]
    role_context: str
