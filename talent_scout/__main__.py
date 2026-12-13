"""Command-line runner.

    python -m talent_scout "Data Analyst, Bangalore"
    python -m talent_scout "Engineer, Texas"                         # pauses and asks
    python -m talent_scout "Engineer, Texas" --answers "Software" "Austin"   # scripted answers
    python -m talent_scout "Data Analyst, Bangalore" --save samples/clear_request
    python -m talent_scout --show-graph                              # print the graph (Mermaid)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import sys

from talent_scout.graph import build_graph
from talent_scout.llm import CapabilityError, check_capabilities, check_environment
from talent_scout.runner import Runner, save_run


def _progress(node: str, notes: list[str]) -> None:
    print(f"  ✓ {node}")
    for note in notes:
        print(f"      {note}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("request", nargs="?", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--answers", nargs="+", help="Answers to use if the agent asks questions (non-interactive)")
    parser.add_argument("--save", metavar="DIR", help="Write brief.json, brief.md and questions.md to DIR")
    parser.add_argument("--approve-plan", action="store_true", help="Pause to approve or edit the search plan")
    parser.add_argument("--show-graph", action="store_true", help="Print the graph as Mermaid and exit")
    args = parser.parse_args()

    if args.show_graph:
        print(build_graph().get_graph().draw_mermaid())
        return 0
    if not args.request:
        parser.error("a hiring request is required")

    problems = check_environment()
    if problems:
        print("Cannot run yet:\n  - " + "\n  - ".join(problems) + "\nCopy .env.example to .env and fill it in.")
        return 2
    try:
        for warning in check_capabilities():
            print(f"Warning: {warning}")
    except CapabilityError as exc:
        print(f"Error: {exc}")
        return 2

    runner = Runner()
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"Request: {args.request}")
    result = runner.start(args.request, on_progress=_progress, approve_plan=args.approve_plan or None)
    print(f"Thread id: {result.thread_id}")
    scripted = list(args.answers or [])
    while result.status == "needs_input":
        if result.kind == "plan_approval":
            p = result.plan
            print(f"\n[PAUSED] review the search plan: titles={p['title_variants']}, where='{p['where']}', "
                  f"last {p['max_days_old']} days, target {p['target_postings']}, exclude={p['exclude_terms']}")
            raw = input("Press Enter to approve, or type new comma-separated titles: ").strip()
            decision = ({"action": "edit", "plan": {"title_variants": [t.strip() for t in raw.split(",") if t.strip()]}}
                        if raw else {"action": "approve"})
            result = runner.resume(result.thread_id, decision, on_progress=_progress)
            continue
        print(f"\n[PAUSED] thread {result.thread_id} is saved and waiting at ask_user.")
        if result.reasons:
            print("Why: " + "; ".join(result.reasons))
        print(f"The agent needs a bit more detail (round {result.round} of {result.max_rounds}):")
        answers = []
        for i, q in enumerate(result.questions, 1):
            if scripted:
                answers.append(scripted.pop(0))
                print(f"  {i}. {q}\n     > {answers[-1]}")
            else:
                answers.append(input(f"  {i}. {q}\n     > "))
        print(f"[RESUMING] Command(resume=answers) on thread {result.thread_id}")
        result = runner.resume(result.thread_id, answers, on_progress=_progress)

    print("\n" + (result.markdown or "(no brief produced)"))
    if args.save:
        print(f"Saved to {save_run(result, args.save, args.request, started_at)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
