"""Step 3: plan the search, fetch postings with tool calling, dedupe, broaden.

Flow:
  plan_search -> fetch_agent --(tool calls)--> tools -> fetch_agent ... -> collect_postings
                     ^                                                        |
                     |                                          (enough? decision 2)
                  broaden <------------------- too few, retries left ---------+
                                                                              +--> next step

The model decides HOW to search (which titles, how many pages, parallel calls).
The graph decides WHEN to stop (tool-round cap, enough postings, retry limit).
"""

from __future__ import annotations

import re
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from talent_scout.config import SUPPORTED_COUNTRIES, get_settings
from talent_scout.llm import ask_structured, get_llm
from talent_scout.prompts import BROADEN_INSTRUCTIONS, FETCH_SYSTEM, PLAN_SYSTEM
from talent_scout.state import AgentState, Posting, SearchPlan
from talent_scout.tools.adzuna import search_jobs

TOOLS = [search_jobs]


# ---------- plan ----------

def plan_search(state: AgentState) -> dict[str, Any]:
    """Draft the search plan with the LLM, then clamp it to safe bounds in code."""
    req = state["request"]
    qas = "\n".join(f"- {qa.question} -> {qa.answer}" for qa in state.get("clarifications") or [])
    assumptions = "\n".join(f"- {a}" for a in state.get("assumptions") or [])
    plan = ask_structured(
        SearchPlan,
        PLAN_SYSTEM,
        f"Original request: {state['raw_request']}\n"
        f"Parsed request: {req.model_dump_json()}\n"
        f"Clarifications:\n{qas or '- none'}\nAssumptions:\n{assumptions or '- none'}",
    )

    titles = list(dict.fromkeys(t.strip() for t in plan.title_variants if t.strip()))[:4]
    country = plan.country_code.lower().strip()
    if country not in SUPPORTED_COUNTRIES and req.country_code in SUPPORTED_COUNTRIES:
        country = req.country_code
    plan = plan.model_copy(update={
        "title_variants": titles or [req.role or state["raw_request"]],
        "country_code": country,
        "max_days_old": max(7, min(plan.max_days_old, 90)),
        "target_postings": max(50, min(plan.target_postings, 300)),
    })
    kickoff = HumanMessage(f"Search plan:\n{plan.model_dump_json(indent=2)}\n\nExecute this plan now.")
    return {
        "search_plan": plan,
        "messages": [kickoff],
        "tool_rounds": 0,
        "broaden_retries": 0,
        "notes": [f"Search plan: titles={plan.title_variants}, where='{plan.where}', "
                  f"country={plan.country_code}, last {plan.max_days_old} days, target {plan.target_postings}."],
    }


# ---------- fetch (model-driven tool calling) ----------

def fetch_agent(state: AgentState) -> dict[str, Any]:
    """The model reads the plan (and any broaden instruction) and emits tool calls."""
    llm = get_llm().bind_tools(TOOLS)
    response = llm.invoke([SystemMessage(FETCH_SYSTEM), *state["messages"]])
    update: dict[str, Any] = {"messages": [response]}
    if response.tool_calls:
        update["tool_rounds"] = state.get("tool_rounds", 0) + 1
    return update


def route_after_fetch_agent(state: AgentState) -> Literal["tools", "collect_postings"]:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "collect_postings"


def route_after_tools(state: AgentState) -> Literal["fetch_agent", "collect_postings"]:
    """Let the model look at the results and search more, up to a round cap."""
    if state.get("tool_rounds", 0) >= get_settings().max_tool_rounds:
        return "collect_postings"
    return "fetch_agent"


# ---------- collect + dedupe ----------

def _norm(text: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def dedupe_postings(postings: list[Posting]) -> list[Posting]:
    """Remove duplicates in two passes:
    1. Same Adzuna id (the same ad returned by two of our searches).
    2. Same normalised title + company + location (the same job re-posted on
       several job boards under different ids). Skipped when company is unknown,
       to avoid merging genuinely different jobs.
    """
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    unique: list[Posting] = []
    for p in postings:
        if p.id and p.id in seen_ids:
            continue
        key = (_norm(p.title), _norm(p.company), _norm(p.location))
        if p.company and key in seen_keys:
            continue
        seen_ids.add(p.id)
        if p.company:
            seen_keys.add(key)
        unique.append(p)
    return unique


def collect_postings(state: AgentState) -> dict[str, Any]:
    """Read every tool result so far, rebuild the unique posting list.

    Recomputing from all ToolMessages (instead of appending) makes this node
    idempotent: running it twice gives the same answer.
    """
    raw: list[Posting] = []
    tool_errors: list[str] = []
    for m in state["messages"]:
        if isinstance(m, ToolMessage):
            if isinstance(m.artifact, list):
                raw.extend(Posting(**d) for d in m.artifact)
            if str(m.content).startswith("ERROR"):
                tool_errors.append(str(m.content))

    postings = dedupe_postings(raw)
    already = set(state.get("errors") or [])
    s = get_settings()
    retries = state.get("broaden_retries", 0)
    notes = [f"Fetch attempt {retries + 1}: {len(raw)} postings fetched, {len(postings)} unique after dedupe."]
    if len(postings) < s.min_postings and retries >= s.max_broaden_retries:
        notes.append(
            f"Only {len(postings)} unique postings after {retries} broadened searches "
            f"(target minimum {s.min_postings}); findings are based on limited data."
        )
    return {
        "postings": postings,
        "errors": [e for e in dict.fromkeys(tool_errors) if e not in already],
        "notes": notes,
    }


def route_enough_postings(state: AgentState) -> Literal["enough", "broaden"]:
    """Conditional edge for decision 2: enough postings, or broaden and fetch again?"""
    s = get_settings()
    if len(state.get("postings") or []) >= s.min_postings:
        return "enough"
    if state.get("broaden_retries", 0) >= s.max_broaden_retries:
        return "enough"  # retries used up: continue with what we have (noted in collect_postings)
    return "broaden"


# ---------- broaden ----------

def broaden(state: AgentState) -> dict[str, Any]:
    """Tell the fetch model how to widen the search. Each attempt has a fixed strategy
    (1: more title synonyms + older postings, 2: wider location), so retries differ."""
    attempt = state.get("broaden_retries", 0) + 1
    template = BROADEN_INSTRUCTIONS.get(attempt, BROADEN_INSTRUCTIONS[max(BROADEN_INSTRUCTIONS)])
    instruction = template.format(
        found=len(state.get("postings") or []), needed=get_settings().min_postings
    )
    return {
        "broaden_retries": attempt,
        "tool_rounds": 0,
        "messages": [HumanMessage(instruction)],
        "notes": [f"Broadened search (attempt {attempt}): {instruction}"],
    }
