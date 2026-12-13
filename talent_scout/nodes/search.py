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
import time
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from talent_scout.analytics.relevance import title_matches
from talent_scout.config import SUPPORTED_COUNTRIES, get_settings
from talent_scout.llm import ask_structured, get_tool_llm
from talent_scout.prompts import BROADEN_INSTRUCTIONS, FETCH_SYSTEM, PLAN_SYSTEM
from talent_scout.state import AgentState, Posting, SearchPlan, SearchRecord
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
    excludes = list(dict.fromkeys(t.strip().lower() for t in plan.exclude_terms if t.strip()))[:3]
    country = plan.country_code.lower().strip()
    if country not in SUPPORTED_COUNTRIES and req.country_code in SUPPORTED_COUNTRIES:
        country = req.country_code
    plan = plan.model_copy(update={
        "title_variants": titles or [req.role or state["raw_request"]],
        "country_code": country,
        "max_days_old": max(7, min(plan.max_days_old, 90)),
        "target_postings": max(50, min(plan.target_postings, 300)),
        "exclude_terms": excludes,
    })
    kickoff = HumanMessage(f"Search plan:\n{plan.model_dump_json(indent=2)}\n\nExecute this plan now.")
    return {
        "search_plan": plan,
        "messages": [kickoff],
        "tool_rounds": 0,
        "broaden_retries": 0,
        "search_started_at": time.time(),
        "notes": [f"Search plan: titles={plan.title_variants}, where='{plan.where}', "
                  f"country={plan.country_code}, last {plan.max_days_old} days, target {plan.target_postings}."],
    }


# ---------- fetch (model-driven tool calling) ----------

def fetch_agent(state: AgentState) -> dict[str, Any]:
    """The model reads the plan (and any broaden instruction) and emits tool calls."""
    llm = get_tool_llm(TOOLS)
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


def _budget_problem(state: AgentState, calls_done: int, records: int) -> str:
    s = get_settings()
    if calls_done >= s.max_search_calls:
        return f"call budget used ({s.max_search_calls} searches per run)"
    if records >= s.max_records:
        return f"record budget used ({s.max_records} postings per run)"
    started = state.get("search_started_at")
    if started and time.time() - started >= s.search_time_budget_s:
        return f"time budget used ({s.search_time_budget_s:.0f}s of searching)"
    return ""


def run_searches(state: AgentState) -> dict[str, Any]:
    """The explicit tool loop step: execute the model's tool calls.

    For EVERY tool call in the model's last message this returns exactly one
    ToolMessage (the API requires the pairing), so refused calls get an error
    ToolMessage too. Budgets are enforced here, whatever the model asked for.
    Each call is also written to `search_log` (args, outcome, evidence) so the
    brief never has to dig through the chat messages.
    """
    last = state["messages"][-1]
    log: list[SearchRecord] = state.get("search_log") or []
    calls_done = sum(r.status != "refused" for r in log)
    records = sum(r.n_results for r in log)
    attempt = state.get("broaden_retries", 0)
    messages: list[ToolMessage] = []
    new_records: list[SearchRecord] = []
    tools = {t.name: t for t in TOOLS}

    for call in getattr(last, "tool_calls", []) or []:
        args = call.get("args") or {}
        base = dict(tool_call_id=call["id"], attempt=attempt, what=str(args.get("what", "")),
                    where=str(args.get("where", "")), country=str(args.get("country", "")).lower().strip(),
                    max_days_old=int(args.get("max_days_old", 30) or 30), pages=int(args.get("pages", 1) or 1),
                    exclude_terms=[str(t) for t in args.get("exclude_terms") or []])

        problem = _budget_problem(state, calls_done, records)
        if call["name"] not in tools:
            problem = f"unknown tool '{call['name']}'"
        if problem:
            messages.append(ToolMessage(f"ERROR: not executed, {problem}. Stop searching and summarise.",
                                        tool_call_id=call["id"], name=call["name"], status="error"))
            new_records.append(SearchRecord(**base, status="refused", error=problem))
            continue

        started = time.monotonic()
        try:
            msg = tools[call["name"]].invoke({"type": "tool_call", **call})
        except Exception as exc:  # bad arguments from the model (validation), never an interrupt here
            msg = ToolMessage(f"ERROR: invalid arguments ({exc.__class__.__name__}).",
                              tool_call_id=call["id"], name=call["name"], status="error")
        duration = round(time.monotonic() - started, 2)
        artifact = msg.artifact if isinstance(getattr(msg, "artifact", None), dict) else {}
        found = [Posting(**d) for d in artifact.get("postings", [])][: max(0, get_settings().max_records - records)]
        content = str(msg.content)
        status = "ok" if not content.startswith("ERROR") else ("partial" if found else "error")
        new_records.append(SearchRecord(**base, status=status, n_results=len(found),
                                        total_available=int(artifact.get("total_available") or 0),
                                        duration_s=duration, error=content if status != "ok" else "",
                                        postings=found))
        messages.append(msg)
        calls_done += 1
        records += len(found)

    return {"messages": messages, "search_log": new_records}


def route_after_tools(state: AgentState) -> Literal["fetch_agent", "collect_postings"]:
    """Let the model look at the results and search more, up to a round cap or a spent budget."""
    if state.get("tool_rounds", 0) >= get_settings().max_tool_rounds:
        return "collect_postings"
    log = state.get("search_log") or []
    if _budget_problem(state, sum(r.status != "refused" for r in log), sum(r.n_results for r in log)):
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


def _is_wider(searched: str, planned: str) -> bool:
    """Did a search cover a different/wider area than the plan?

    "Bangalore, Karnataka" vs plan "Bangalore" is the same place (one contains
    the other). An empty `where` means the whole country.
    """
    a, b = _norm(searched), _norm(planned)
    if a == b:
        return False
    if not a:
        return True  # whole country instead of a place
    return not (a in b or b in a)


def collect_postings(state: AgentState) -> dict[str, Any]:
    """Rebuild the unique posting list from the search log (provenance + evidence).

    Recomputing from ALL records (instead of appending) makes this node
    idempotent: running it twice gives the same answer.
    """
    plan = state["search_plan"]
    raw: list[Posting] = []
    tool_errors: list[str] = []
    warnings: list[str] = []
    total_available = 0
    searched_titles: list[str] = []
    location_widened = False

    for rec in state.get("search_log") or []:
        if rec.status == "refused":
            warnings.append(f"A search was not run: {rec.error}.")
            continue
        if rec.error:
            tool_errors.append(rec.error)
        if rec.country != plan.country_code:
            # The model searched the wrong country: never mix those postings in.
            warnings.append(f"Ignored results of a search in country '{rec.country}' "
                            f"(the plan is for '{plan.country_code}').")
            continue
        raw.extend(rec.postings)
        if rec.attempt == 0:
            # Adzuna's own count, from the ORIGINAL searches only, so a
            # country-wide broaden can't inflate "listings for the main search".
            total_available = max(total_available, rec.total_available)
        if rec.what:
            searched_titles.append(rec.what)
        if _is_wider(rec.where, plan.where):
            location_widened = True

    postings = dedupe_postings(raw)
    # Stage-1 relevance: flag postings whose title fits a title we planned OR
    # actually searched (broaden attempt 1 adds synonyms; without them here the
    # synonym results could never count toward "enough"). The LLM still judges
    # real relevance during analysis (stage 2).
    variants = list(plan.title_variants) + searched_titles
    if state["request"].role:
        variants.append(state["request"].role)
    postings = [p.model_copy(update={"title_match": title_matches(p.title, variants)}) for p in postings]
    n_match = sum(p.title_match for p in postings)
    already = set(state.get("errors") or [])
    s = get_settings()
    retries = state.get("broaden_retries", 0)
    notes = [f"Fetch attempt {retries + 1}: {len(raw)} postings fetched, {len(postings)} unique after dedupe, "
             f"{n_match} with a matching title."]
    if n_match < s.min_postings and retries >= s.max_broaden_retries:
        warnings.append(
            f"Only {n_match} relevant postings after {retries} broadened searches "
            f"(target minimum {s.min_postings}); findings are based on limited data."
        )
    return {
        "postings": postings,
        "total_available": total_available,
        "location_widened": location_widened,
        "errors": [e for e in dict.fromkeys(tool_errors) if e not in already],
        "notes": notes,
        "warnings": list(dict.fromkeys(warnings)),
    }


def route_enough_postings(state: AgentState) -> Literal["enough", "broaden"]:
    """Conditional edge for decision 2: enough RELEVANT postings, or broaden and fetch again?"""
    s = get_settings()
    relevant = sum(p.title_match for p in state.get("postings") or [])
    if relevant >= s.min_postings:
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
        found=sum(p.title_match for p in state.get("postings") or []), needed=get_settings().min_postings
    )
    return {
        "broaden_retries": attempt,
        "tool_rounds": 0,
        "messages": [HumanMessage(instruction)],
        "notes": [f"Broadened search (attempt {attempt}): {instruction}"],
    }
