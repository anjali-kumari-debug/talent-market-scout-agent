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
from urllib.parse import parse_qsl, urlencode, urlsplit

from langgraph.types import interrupt
from pydantic import ValidationError
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from talent_scout.analytics.relevance import seniority_conflict, title_matches
from talent_scout.config import SUPPORTED_COUNTRIES, get_settings, redact_secrets
from talent_scout.llm import ask_structured, get_tool_llm
from talent_scout.prompts import BROADEN_INSTRUCTIONS, FETCH_SYSTEM, PLAN_SYSTEM
from talent_scout.state import AgentState, Posting, SearchCounts, SearchPlan, SearchRecord
from talent_scout.tools.adzuna import search_jobs

TOOLS = [search_jobs]


# ---------- plan ----------

def plan_search(state: AgentState) -> dict[str, Any]:
    """Draft the search plan with the LLM, then clamp it to safe bounds in code."""
    req = state["request"]
    qas = "\n".join(f"- {qa.question} -> {qa.answer}" for qa in state.get("clarifications") or [])
    assumptions = "\n".join(f"- {a}" for a in state.get("assumptions") or [])
    errors: list[str] = []
    try:
        plan = ask_structured(
            SearchPlan,
            PLAN_SYSTEM,
            f"Original request: {state['raw_request']}\n"
            f"Parsed request: {req.model_dump_json()}\n"
            f"Clarifications:\n{qas or '- none'}\nAssumptions:\n{assumptions or '- none'}",
        )
    except Exception as exc:  # malformed output after retries
        # Recovery: a deterministic plan built only from the parsed request.
        plan = SearchPlan(title_variants=[req.role or state["raw_request"]], where=req.location or "",
                          country_code=req.country_code or "", max_days_old=30,
                          target_postings=get_settings().target_postings,
                          rationale="Deterministic fallback plan: the LLM plan failed validation.")
        errors.append(redact_secrets(f"plan_search: LLM plan failed ({type(exc).__name__}); used a fallback plan."))
    plan = clamp_plan(plan, req, state["raw_request"])
    update: dict[str, Any] = {
        "search_plan": plan,
        "tool_rounds": 0,
        "broaden_retries": 0,
        "notes": [f"Search plan: titles={plan.title_variants}, where='{plan.where}', "
                  f"country={plan.country_code}, last {plan.max_days_old} days, target {plan.target_postings}."],
    }
    if errors:
        update["errors"] = errors
    if not plan_approval_enabled(state):
        update.update(_kickoff(plan))      # straight to fetching
    return update


def clamp_plan(plan: SearchPlan, req, raw_request: str) -> SearchPlan:
    """Bound any plan (LLM-drafted or user-edited) to safe values."""
    titles = list(dict.fromkeys(t.strip() for t in plan.title_variants if t.strip()))[:4]
    excludes = list(dict.fromkeys(t.strip().lower() for t in plan.exclude_terms if t.strip()))[:3]
    country = plan.country_code.lower().strip()
    if country not in SUPPORTED_COUNTRIES and req.country_code in SUPPORTED_COUNTRIES:
        country = req.country_code
    return plan.model_copy(update={
        "title_variants": titles or [req.role or raw_request],
        "country_code": country,
        "max_days_old": max(7, min(plan.max_days_old, 90)),
        "target_postings": max(get_settings().min_postings, min(plan.target_postings or get_settings().target_postings, 300)),
        "exclude_terms": excludes,
    })


def _kickoff(plan: SearchPlan) -> dict[str, Any]:
    """The message that starts the model-driven fetch loop (and the search clock)."""
    return {"messages": [HumanMessage(f"Search plan:\n{plan.model_dump_json(indent=2)}\n\nExecute this plan now.")],
            "search_started_at": time.time()}


# ---------- optional plan approval (human-in-the-loop #2) ----------

EDITABLE_PLAN_FIELDS = ("title_variants", "where", "max_days_old", "target_postings", "exclude_terms")


def plan_approval_enabled(state: AgentState) -> bool:
    """Off by default: a clear request still runs without any pause."""
    flag = state.get("approve_plan")
    return get_settings().plan_approval if flag is None else bool(flag)


def route_after_plan(state: AgentState) -> Literal["review_plan", "fetch_agent"]:
    return "review_plan" if plan_approval_enabled(state) else "fetch_agent"


def review_plan(state: AgentState) -> dict[str, Any]:
    """Pause so the user can approve or edit the plan before any job search runs.

    Only interrupt() is here (the node re-runs from the top on resume).
    Resume with {"action": "approve"} or {"action": "edit", "plan": {...some fields...}}.
    Edits are validated by SearchPlan and clamped exactly like an LLM plan; an
    invalid edit keeps the original plan and says so.
    """
    plan = state["search_plan"]
    decision = interrupt({"type": "plan_approval", "plan": plan.model_dump(),
                          "editable": list(EDITABLE_PLAN_FIELDS)})
    decision = decision if isinstance(decision, dict) else {"action": "approve"}
    notes, warnings = ["Search plan approved by the user."], []
    if decision.get("action") == "edit":
        edits = {k: v for k, v in (decision.get("plan") or {}).items() if k in EDITABLE_PLAN_FIELDS}
        try:
            edited = SearchPlan.model_validate({**plan.model_dump(), **edits})
            plan = clamp_plan(edited, state["request"], state["raw_request"])
            notes = [f"Search plan edited and approved by the user: changed {sorted(edits)}."]
        except ValidationError as exc:
            warnings = [f"Plan edit rejected ({exc.error_count()} invalid field(s)); used the original plan."]
    return {"search_plan": plan, "notes": notes, "warnings": warnings, **_kickoff(plan)}


# ---------- fetch (model-driven tool calling) ----------

def fetch_agent(state: AgentState) -> dict[str, Any]:
    """The model reads the plan (and any broaden instruction) and emits tool calls."""
    llm = get_tool_llm(TOOLS)
    try:
        response = llm.invoke([SystemMessage(FETCH_SYSTEM), *state["messages"]])
    except Exception as exc:  # API failure / malformed tool call after retries
        # Recovery: stop fetching with an explicit error; never invent tool calls for the model.
        msg = redact_secrets(f"fetch_agent: model call failed ({type(exc).__name__}); stopped searching.")
        return {"messages": [AIMessage(content=msg)], "errors": [msg]}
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


TRACKING_PARAMS = re.compile(r"^(utm_.*|fbclid|gclid|ref|source|src)$", re.IGNORECASE)


def normalise_url(url: str | None) -> str:
    """Comparable form of a source URL: lower-case host, no trailing slash, no tracking params."""
    if not url:
        return ""
    parts = urlsplit(url.strip())
    if not parts.netloc:
        return ""
    query = sorted((k, v) for k, v in parse_qsl(parts.query) if not TRACKING_PARAMS.match(k))
    return f"{parts.netloc.lower()}{parts.path.rstrip('/')}" + (f"?{urlencode(query)}" if query else "")


def fingerprint(p: Posting) -> tuple[str, ...] | None:
    """Conservative fallback key for the same ad under different ids.

    Title + employer + location alone is NOT enough: one employer often has two
    real openings with the same title in the same city. So the start of the
    description must match too, and postings without an employer or a
    description are never merged by fingerprint.
    """
    desc = _norm(p.description)[:160]
    if not (p.company and desc):
        return None
    return (_norm(p.title), _norm(p.company), _norm(p.location), desc)


def dedupe_postings(postings: list[Posting]) -> list[Posting]:
    """Remove duplicates, keeping the first copy, by (in order):
    1. Same source posting id (the same ad returned by two of our searches).
    2. Same normalised source URL (tracking parameters ignored).
    3. Same conservative fingerprint (see `fingerprint`).
    """
    seen: set = set()
    unique: list[Posting] = []
    for p in postings:
        keys = {("id", p.id)} if p.id else set()
        if url := normalise_url(p.redirect_url):
            keys.add(("url", url))
        if fp := fingerprint(p):
            keys.add(("fp", fp))
        if keys & seen:
            continue
        seen |= keys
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

    req = state["request"]
    counts = SearchCounts()
    for rec in state.get("search_log") or []:
        counts.raw_fetched += len(rec.postings)
        if rec.status == "refused":
            warnings.append(f"A search was not run: {rec.error}.")
            continue
        if rec.error:
            tool_errors.append(rec.error)
        if rec.country != plan.country_code:
            # The model searched the wrong country: never mix those postings in.
            warnings.append(f"Ignored results of a search in country '{rec.country}' "
                            f"(the plan is for '{plan.country_code}').")
            counts.wrong_country_excluded += len(rec.postings)
            continue
        if req.location_is_strict and _is_wider(rec.where, plan.where):
            # The user insisted on this place: a wider search must not leak in.
            warnings.append(f"Ignored results of a search in '{rec.where or 'the whole country'}': "
                            f"the request is limited to {plan.where}.")
            counts.outside_location_excluded += len(rec.postings)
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
    counts.duplicates_removed = len(raw) - len(postings)
    counts.unique = len(postings)
    # Stage-1 relevance: flag postings whose title fits a title we planned OR
    # actually searched (broaden attempt 1 adds synonyms; without them here the
    # synonym results could never count toward "enough"). The LLM still judges
    # real relevance during analysis (stage 2).
    variants = list(plan.title_variants) + searched_titles
    if req.role:
        variants.append(req.role)
    flagged = []
    for p in postings:
        fits_title = title_matches(p.title, variants)
        wrong_level = fits_title and seniority_conflict(p.title, req.seniority)
        counts.title_mismatch += not fits_title
        counts.seniority_mismatch += wrong_level
        flagged.append(p.model_copy(update={"title_match": fits_title and not wrong_level}))
    postings = flagged
    n_match = sum(p.title_match for p in postings)
    already = set(state.get("errors") or [])
    s = get_settings()
    retries = state.get("broaden_retries", 0)
    counts.title_relevant = n_match
    notes = [f"Fetch attempt {retries + 1}: {counts.raw_fetched} fetched, {counts.duplicates_removed} duplicates, "
             f"{counts.unique} unique, {counts.title_mismatch} off-role titles, "
             f"{counts.seniority_mismatch} wrong seniority, {n_match} relevant by title."]
    if n_match < s.min_postings and retries >= s.max_broaden_retries:
        warnings.append(
            f"Only {n_match} relevant postings after {retries} broadened searches "
            f"(target minimum {s.min_postings}); findings are based on limited data."
        )
    return {
        "postings": postings,
        "total_available": total_available,
        "location_widened": location_widened,
        "search_counts": counts,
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
    """Tell the fetch model how to widen the search. Each attempt has a fixed strategy so retries differ:
    1: title synonyms and looser keyword exclusions (same place, same dates)
    2: longer date range, plus a wider area ONLY if the user did not insist on the place.
    Country, role family and stated seniority are never relaxed."""
    attempt = state.get("broaden_retries", 0) + 1
    key = attempt
    if attempt >= 2 and state["request"].location_is_strict:
        key = "2_strict"  # the user fixed the place: widen time, never geography
    template = BROADEN_INSTRUCTIONS.get(key, BROADEN_INSTRUCTIONS[2])
    instruction = template.format(
        found=sum(p.title_match for p in state.get("postings") or []), needed=get_settings().min_postings
    )
    return {
        "broaden_retries": attempt,
        "tool_rounds": 0,
        "messages": [HumanMessage(instruction)],
        "notes": [f"Broadened search (attempt {attempt}): {instruction}"],
    }
