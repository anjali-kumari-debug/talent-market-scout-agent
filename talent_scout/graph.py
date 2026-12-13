"""The LangGraph StateGraph: nodes, edges and the two routing decisions.

Read this file top to bottom to see the whole agent.
"""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel
from langgraph.graph import END, START, StateGraph

from talent_scout.nodes.analyse import analyse_batch, compute_stats, fan_out_batches, prepare_batches
from talent_scout.nodes.brief import write_brief
from talent_scout.nodes.clarify import ask_user, assess_clarity, intake, route_after_clarity, validate_answers
from talent_scout.nodes.search import (
    broaden,
    collect_postings,
    run_searches,
    fetch_agent,
    plan_search,
    review_plan,
    route_after_plan,
    route_after_fetch_agent,
    route_after_tools,
    route_enough_postings,
)
from talent_scout.schemas import brief as brief_schemas
from talent_scout import state as state_models
from talent_scout.state import AgentState, BatchInput


def _checkpoint_types() -> list[tuple[str, str]]:
    """Our Pydantic models that live in state. The checkpointer may only rebuild
    types on this allowlist when it loads a saved (e.g. paused) run."""
    types = []
    for module in (state_models, brief_schemas):
        for name, obj in vars(module).items():
            if isinstance(obj, type) and issubclass(obj, BaseModel) and obj.__module__ == module.__name__:
                types.append((module.__name__, name))
    return types


def make_checkpointer() -> InMemorySaver:
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=_checkpoint_types()))


def build_graph(checkpointer=None):
    g = StateGraph(AgentState)

    # Steps 1-2: intake and clarification
    g.add_node("intake", intake)
    g.add_node("assess_clarity", assess_clarity)
    g.add_node("ask_user", ask_user)          # the human-in-the-loop pause
    g.add_node("validate_answers", validate_answers)  # vague / contradictory answer check

    # Step 3: plan and gather
    g.add_node("plan_search", plan_search)
    g.add_node("review_plan", review_plan)    # optional plan-approval pause
    g.add_node("fetch_agent", fetch_agent)    # LLM with the jobs tool bound
    g.add_node("tools", run_searches)         # explicit tool loop: runs the LLM's calls within budgets
    g.add_node("collect_postings", collect_postings)
    g.add_node("broaden", broaden)

    # Step 4: analysis (parallel batches) and Step 5: the brief
    g.add_node("prepare_batches", prepare_batches)
    g.add_node("analyse_batch", analyse_batch, input_schema=BatchInput)  # receives one Send payload
    g.add_node("compute_stats", compute_stats)                           # deterministic numbers
    g.add_node("write_brief", write_brief)

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_clarity")

    # Decision 1: request clear? -> skip the pause, or ask the user.
    g.add_conditional_edges("assess_clarity", route_after_clarity, ["ask_user", "plan_search"])
    g.add_edge("ask_user", "validate_answers")
    g.add_edge("validate_answers", "intake")  # re-parse the request with the checked answers

    # Optional pause #2 (off by default): approve or edit the plan before any search runs.
    g.add_conditional_edges("plan_search", route_after_plan, ["review_plan", "fetch_agent"])
    g.add_edge("review_plan", "fetch_agent")
    g.add_conditional_edges("fetch_agent", route_after_fetch_agent, ["tools", "collect_postings"])
    g.add_conditional_edges("tools", route_after_tools, ["fetch_agent", "collect_postings"])

    # Decision 2: enough postings? -> continue, or broaden and fetch again (max 2).
    g.add_conditional_edges("collect_postings", route_enough_postings, {"enough": "prepare_batches", "broaden": "broaden"})
    g.add_edge("broaden", "fetch_agent")

    # Map-reduce: one Send per batch (run in parallel), or skip if nothing to analyse.
    g.add_conditional_edges("prepare_batches", fan_out_batches, ["analyse_batch", "compute_stats"])
    g.add_edge("analyse_batch", "compute_stats")  # waits for ALL batches, then runs once
    g.add_edge("compute_stats", "write_brief")
    g.add_edge("write_brief", END)

    # The checkpointer saves state after every node, keyed by thread_id.
    # That is what lets a run paused by interrupt() resume on the same thread.
    return g.compile(checkpointer=checkpointer or make_checkpointer())
