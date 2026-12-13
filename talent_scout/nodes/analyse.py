"""Step 4: analyse postings in parallel batches, then compute stats in code.

Flow:
  prepare_batches --(fan_out_batches: one Send per batch)--> analyse_batch (x N, in parallel)
                  \\--(no postings)--> compute_stats
  analyse_batch (all) --> compute_stats

Why Send: each batch is an independent LLM call, so they can run at the same
time. Each call writes its results to `extractions`, whose reducer
(operator.add) concatenates them. compute_stats then runs ONCE on the merged
list, so medians and counts are computed over all postings together, never by
averaging per-batch results (the median of medians is not the median).
"""

from __future__ import annotations

from typing import Any

from langgraph.types import Send

from talent_scout.analytics.batching import make_batches, posting_line
from talent_scout.analytics.demand import demand_stats
from talent_scout.analytics.salary import salary_stats
from talent_scout.analytics.skills import aggregate_skills
from talent_scout.config import COUNTRY_CURRENCY, get_settings, redact_secrets
from talent_scout.llm import ask_structured
from talent_scout.prompts import EXTRACT_SYSTEM
from talent_scout.schemas.brief import BatchExtraction, MarketStats, PostingFacts
from talent_scout.state import AgentState, BatchInput, Posting


# ---------- choosing what to analyse ----------

def select_for_analysis(state: AgentState) -> tuple[list[Posting], list[str]]:
    """Title-matched postings, newest first, capped to bound cost.

    If NO title matched but we have postings (an unusual role name can defeat
    the title rule), analyse them all and let the LLM judge relevance.
    """
    s = get_settings()
    unique = state.get("postings") or []
    warnings: list[str] = []
    chosen = [p for p in unique if p.title_match]
    if not chosen and unique:
        chosen = list(unique)
        warnings.append("No posting titles matched the plan exactly; the LLM judged relevance for all postings.")
    chosen.sort(key=lambda p: p.created or "", reverse=True)
    if len(chosen) > s.max_analysed:
        warnings.append(f"Analysed the newest {s.max_analysed} of {len(chosen)} relevant-looking postings (cost cap).")
        chosen = chosen[: s.max_analysed]
    return chosen, warnings


def _batches(state: AgentState) -> list[list[Posting]]:
    s = get_settings()
    chosen, _ = select_for_analysis(state)
    return make_batches(chosen, s.batch_max_postings, s.batch_token_budget)


def _role_context(state: AgentState) -> str:
    req = state["request"]
    parts = [req.role or state["raw_request"]]
    if req.seniority and req.seniority != "any":
        parts.append(f"seniority: {req.seniority}")
    parts.append(f"location: {req.location or 'unspecified'}")
    return ", ".join(parts)


def prepare_batches(state: AgentState) -> dict[str, Any]:
    chosen, warnings = select_for_analysis(state)
    batches = _batches(state)
    notes = [f"Analysing {len(chosen)} postings in {len(batches)} batch(es)."]
    return {"batches_total": len(batches), "notes": notes, "warnings": warnings}


def fan_out_batches(state: AgentState) -> list[Send] | str:
    """Conditional edge: one Send per batch, or straight to stats if there is nothing to analyse."""
    batches = _batches(state)
    if not batches:
        return "compute_stats"
    context = _role_context(state)
    return [
        Send("analyse_batch", BatchInput(batch_id=i, postings=batch, role_context=context))
        for i, batch in enumerate(batches)
    ]


# ---------- one batch (runs in parallel) ----------

def analyse_batch(inp: BatchInput) -> dict[str, Any]:
    """Extract per-posting facts for one batch. Never raises: a failed batch is recorded and skipped."""
    batch = inp["postings"]
    ids = {p.id for p in batch}
    text = "\n\n".join(posting_line(p) for p in batch)
    try:
        result = ask_structured(
            BatchExtraction,
            EXTRACT_SYSTEM,
            f"Target role: {inp['role_context']}\n\nPostings ({len(batch)}):\n<postings>\n{text}\n</postings>",
        )
    except Exception as exc:  # LLM/API/validation failure after all retries
        return {
            "failed_batches": [inp["batch_id"]],
            "errors": [redact_secrets(f"Analysis batch {inp['batch_id']} failed: {exc.__class__.__name__}: {str(exc)[:160]}")],
        }

    # Keep only items for postings that are really in this batch, once each.
    kept: list[PostingFacts] = []
    seen: set[str] = set()
    for item in result.items:
        if item.posting_id in ids and item.posting_id not in seen:
            kept.append(item)
            seen.add(item.posting_id)
    warnings = []
    if len(kept) < len(batch):
        warnings.append(f"Batch {inp['batch_id']}: the model returned facts for {len(kept)} of {len(batch)} postings.")
    return {"extractions": kept, "warnings": warnings}


# ---------- deterministic statistics ----------

def relevant_postings(state: AgentState) -> list[Posting]:
    """Postings that count as relevant for the brief.

    - With LLM facts: relevant if the LLM said so (stage 2).
    - Without facts (its batch failed, or the model skipped it): fall back to
      the stage-1 title rule, so a failed batch doesn't make postings vanish
      from demand and pay counts. They have no skills/work-mode facts, so the
      skill shares use only postings that have facts (see compute_stats).
    """
    analysed, _ = select_for_analysis(state)
    facts = {f.posting_id: f for f in state.get("extractions") or []}
    return [p for p in analysed if (facts[p.id].is_relevant if p.id in facts else p.title_match)]


def compute_stats(state: AgentState) -> dict[str, Any]:
    unique = state.get("postings") or []
    analysed, _ = select_for_analysis(state)
    facts = {f.posting_id: f for f in state.get("extractions") or []}
    relevant = relevant_postings(state)
    assumptions: list[str] = []
    warnings: list[str] = []
    if not facts and analysed:
        assumptions.append("LLM analysis was unavailable; relevance is based on job titles only and skills are missing.")
    no_facts = [p for p in relevant if p.id not in facts]
    if facts and no_facts:
        warnings.append(f"{len(no_facts)} of {len(relevant)} relevant postings were not analysed by the LLM "
                        f"(failed or incomplete batch); they count by job title only and are excluded from skill shares.")
    with_facts = len(relevant) - len(no_facts)

    plan = state["search_plan"]
    currency = COUNTRY_CURRENCY.get(plan.country_code, "USD")
    requested = (state["request"].currency or "").upper()
    if requested and requested != currency:
        assumptions.append(f"Pay is reported in {currency} (the postings' currency); conversion to {requested} was not applied.")

    s = get_settings()
    stats = MarketStats(
        demand=demand_stats(
            unique=unique, analysed=analysed, relevant=relevant, facts=facts,
            total_available=state.get("total_available") or None,
        ),
        salary=salary_stats(relevant, facts, currency),
        # Share denominator = relevant postings the LLM actually read, so a
        # failed batch doesn't make skills look rarer than they are.
        skills=aggregate_skills(list(facts.values()), with_facts),
        n_with_facts=with_facts,
        # The second broaden attempt widens the location (see prompts.BROADEN_INSTRUCTIONS).
        location_widened=bool(state.get("location_widened")),
        failed_batches=len(state.get("failed_batches") or []),
    )
    if stats.salary.n_converted_hourly or stats.salary.n_converted_monthly or stats.salary.n_converted_daily:
        assumptions.append(
            f"Converted to annual pay: {stats.salary.n_converted_hourly} hourly (x2080 h), "
            f"{stats.salary.n_converted_daily} daily (x260), {stats.salary.n_converted_monthly} monthly (x12) postings."
        )
    return {"stats": stats, "assumptions": assumptions, "warnings": warnings}
