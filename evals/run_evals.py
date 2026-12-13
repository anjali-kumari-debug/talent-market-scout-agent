"""Run the agent on every case in cases.yaml against the REAL APIs and score it.

    python -m evals.run_evals                 # all cases
    python -m evals.run_evals --only clear_data_analyst_bangalore large_market

Costs a little: each case makes several LLM calls and a few Adzuna calls.
Writes evals/results.md (a table you can quote in the write-up's failure modes).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import yaml

from evals.invariants import check_brief
from talent_scout.llm import check_environment
from talent_scout.runner import Runner

HERE = Path(__file__).parent


def run_case(runner: Runner, case: dict) -> list[tuple[str, bool, str]]:
    checks: list[tuple[str, bool, str]] = []
    started = time.time()
    result = runner.start(case["request"])
    paused = result.status == "needs_input"
    checks.append(("pause behaviour", paused == case["should_pause"], f"paused={paused}"))
    if paused:
        checks.append(("1-3 questions", 1 <= len(result.questions) <= 3, f"{len(result.questions)} questions"))
    rounds = 0
    while result.status == "needs_input" and rounds < 3:
        answers = case.get("answers") or ["no preference"]
        result = runner.resume(result.thread_id, answers[: len(result.questions)] or answers)
        rounds += 1
    checks.append(("run finished", result.status == "done", f"{time.time() - started:.0f}s"))
    if result.status != "done" or result.brief is None:
        return checks

    state = result.state
    checks += check_brief(result.brief, state["stats"], state["search_plan"].country_code)
    expect = case.get("expect") or {}
    if expect.get("broadened"):
        checks.append(("broadened search", state.get("broaden_retries", 0) >= 1, f"{state.get('broaden_retries', 0)} retries"))
    if "min_batches" in expect:
        checks.append(("batched analysis", state.get("batches_total", 0) >= expect["min_batches"],
                       f"{state.get('batches_total', 0)} batches"))
    if expect.get("assumption_recorded"):
        checks.append(("assumption recorded", bool(result.brief.run_notes.assumptions), ""))
    return checks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", help="case names to run")
    args = parser.parse_args()
    problems = check_environment()
    if problems:
        print("Cannot run evals:", *problems, sep="\n  - ")
        return 2

    cases = yaml.safe_load((HERE / "cases.yaml").read_text())
    if args.only:
        cases = [c for c in cases if c["name"] in args.only]
    runner = Runner()
    rows, total_failed = [], 0
    for case in cases:
        print(f"→ {case['name']}: {case['request']}")
        try:
            checks = run_case(runner, case)
        except Exception as exc:  # a crash is itself a failed case
            checks = [("no crash", False, f"{exc.__class__.__name__}: {exc}")]
        failed = [c for c in checks if not c[1]]
        total_failed += bool(failed)
        for name, ok, detail in checks:
            print(f"   {'✓' if ok else '✗'} {name} {detail}")
        rows.append((case["name"], len(checks) - len(failed), len(checks),
                     "; ".join(f"{n} ({d})" for n, _, d in failed) or "-"))

    lines = ["# Evaluation results", "", "| Case | Passed | Failures |", "|---|---|---|"]
    lines += [f"| {name} | {ok}/{n} | {fails} |" for name, ok, n, fails in rows]
    (HERE / "results.md").write_text("\n".join(lines) + "\n")
    print(f"\n{len(cases) - total_failed}/{len(cases)} cases fully passed. Table: evals/results.md")
    return 0 if total_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
