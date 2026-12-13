"""Command-line runner.

    python -m talent_scout "Data Analyst, Bangalore"
    python -m talent_scout "Engineer, Texas"          # will pause and ask
    python -m talent_scout --show-graph               # print the graph (Mermaid)

How pause/resume works here:
1. graph.stream(...) runs nodes until ask_user calls interrupt().
2. The stream yields an "__interrupt__" event carrying the questions.
3. We read answers from the terminal and call graph.stream(Command(resume=answers))
   with the SAME thread_id. The checkpointer restores the saved state and the
   graph continues from ask_user.
"""

from __future__ import annotations

import argparse
import sys
import uuid
from collections import Counter

from langgraph.types import Command

from talent_scout.graph import build_graph


def _run_until_pause(graph, payload, config) -> list | None:
    """Stream node updates; return interrupt payloads if the graph paused."""
    for chunk in graph.stream(payload, config, stream_mode="updates"):
        for node, update in chunk.items():
            if node == "__interrupt__":
                return [i.value for i in update]
            print(f"  ✓ {node}")
            for note in (update or {}).get("notes", []) if isinstance(update, dict) else []:
                print(f"      {note}")
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("request", nargs="?", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--show-graph", action="store_true", help="Print the graph as Mermaid and exit")
    args = parser.parse_args()

    graph = build_graph()
    if args.show_graph:
        print(graph.get_graph().draw_mermaid())
        return 0
    if not args.request:
        parser.error("a hiring request is required")

    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    print(f"Request: {args.request}")
    interrupts = _run_until_pause(graph, {"raw_request": args.request}, config)

    while interrupts:
        payload = interrupts[0]
        print("\nThe agent needs a bit more detail:")
        answers = []
        for i, q in enumerate(payload["questions"], 1):
            answers.append(input(f"  {i}. {q}\n     > "))
        interrupts = _run_until_pause(graph, Command(resume=answers), config)

    state = graph.get_state(config).values
    postings = state.get("postings") or []
    print(f"\nRequest understood as: {state['request'].model_dump(exclude_none=True)}")
    print(f"Unique postings: {len(postings)}  |  broaden retries: {state.get('broaden_retries', 0)}")
    for employer, n in Counter(p.company for p in postings if p.company).most_common(5):
        print(f"  {n:>3}  {employer}")
    for e in state.get("errors") or []:
        print(f"  ! {e}")
    for a in state.get("assumptions") or []:
        print(f"  assumption: {a}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
