"""The LangGraph StateGraph: nodes, edges and the two routing decisions.

Read this file top to bottom to see the whole agent.
"""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from talent_scout.nodes.clarify import ask_user, assess_clarity, intake, route_after_clarity
from talent_scout.nodes.search import (
    TOOLS,
    broaden,
    collect_postings,
    fetch_agent,
    plan_search,
    route_after_fetch_agent,
    route_after_tools,
    route_enough_postings,
)
from talent_scout.state import AgentState


def build_graph(checkpointer=None):
    g = StateGraph(AgentState)

    # Steps 1-2: intake and clarification
    g.add_node("intake", intake)
    g.add_node("assess_clarity", assess_clarity)
    g.add_node("ask_user", ask_user)          # the human-in-the-loop pause

    # Step 3: plan and gather
    g.add_node("plan_search", plan_search)
    g.add_node("fetch_agent", fetch_agent)    # LLM with the jobs tool bound
    g.add_node("tools", ToolNode(TOOLS))      # executes the LLM's tool calls
    g.add_node("collect_postings", collect_postings)
    g.add_node("broaden", broaden)

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_clarity")

    # Decision 1: request clear? -> skip the pause, or ask the user.
    g.add_conditional_edges("assess_clarity", route_after_clarity, ["ask_user", "plan_search"])
    g.add_edge("ask_user", "intake")          # re-parse the request with the answers

    g.add_edge("plan_search", "fetch_agent")
    g.add_conditional_edges("fetch_agent", route_after_fetch_agent, ["tools", "collect_postings"])
    g.add_conditional_edges("tools", route_after_tools, ["fetch_agent", "collect_postings"])

    # Decision 2: enough postings? -> continue, or broaden and fetch again (max 2).
    # Day 1: "enough" ends the run. Day 2 will route it to the analysis step.
    g.add_conditional_edges("collect_postings", route_enough_postings, {"enough": END, "broaden": "broaden"})
    g.add_edge("broaden", "fetch_agent")

    # The checkpointer saves state after every node, keyed by thread_id.
    # That is what lets a run paused by interrupt() resume on the same thread.
    return g.compile(checkpointer=checkpointer or InMemorySaver())
