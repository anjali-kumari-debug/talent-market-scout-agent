"""Re-derive a saved brief's numbers from its posting snapshot, independently of the agent's code.

    python -m evals.verify_sample samples/clear_data_analyst_bangalore

Uses only the standard library and the three files written by save_run:
brief.json (what was claimed), stats.json (the computed statistics) and
postings.json (the evidence). Exit code 1 if any number cannot be re-derived.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

PERIOD_FACTORS = (1, 12, 260, 2080)   # annual, monthly, daily, hourly -> annual


def verify(folder: str | Path) -> tuple[list[str], int]:
    folder = Path(folder)
    brief = json.loads((folder / "brief.json").read_text())
    stats = json.loads((folder / "stats.json").read_text())
    rows = {r["id"]: r for r in json.loads((folder / "postings.json").read_text())}
    problems: list[str] = []
    checked = 0

    def check(name: str, claimed, derived) -> None:
        nonlocal checked
        checked += 1
        if claimed != derived:
            problems.append(f"{name}: brief/stats say {claimed}, postings give {derived}")

    relevant = [r for r in rows.values() if r["relevant"]]
    d, s = stats["demand"], stats["salary"]
    check("run_notes.postings_relevant", brief["run_notes"]["postings_relevant"], len(relevant))
    check("stats.demand.n_relevant", d["n_relevant"], len(relevant))
    check("run_notes.postings_analysed", brief["run_notes"]["postings_analysed"], len(rows))

    # Employers: each top employer's postings exist, are relevant, and match its count.
    for e in d["top_employers"]:
        ids = e["posting_ids"]
        check(f"employer '{e['name']}' count", e["n_postings"], len(ids))
        check(f"employer '{e['name']}' postings are relevant", True, all(rows.get(i, {}).get("relevant") for i in ids))
        check(f"employer '{e['name']}' share", e["share"], round(len(ids) / len(relevant), 3) if relevant else 0.0)

    # Pay: every value used belongs to a relevant, employer-stated posting and equals its stated
    # midpoint (or single bound) times a standard period factor; quartiles recomputed from those values.
    used = s["annual_by_id"]
    check("salary.n_disclosed", s["n_disclosed"], len(used))
    for pid, value in used.items():
        r = rows.get(pid)
        ok = bool(r) and r["relevant"] and not r["salary_is_predicted"]
        if ok:
            bounds = [b for b in (r["salary_min"], r["salary_max"]) if b]
            point = sum(bounds) / len(bounds) if bounds else None
            ok = point is not None and any(abs(point * f - value) < 0.5 for f in PERIOD_FACTORS)
        check(f"pay value for posting {pid} traces to its stated salary", True, ok)
    values = sorted(used.values())
    if values:
        # The agent reports pay statistics in whole currency units (round(), salary.py), so the
        # checker recomputes them independently and compares at that same precision.
        check("salary.median", s["median"], round(statistics.median(values)))
        if len(values) >= 2:
            q = statistics.quantiles(values, n=4, method="inclusive")
            check("salary.p25", s["p25"], round(q[0]))
            check("salary.p75", s["p75"], round(q[2]))
    check("salary.n_predicted_excluded", s["n_predicted_excluded"],
          sum(1 for r in relevant if r["salary_is_predicted"] and (r["salary_min"] or r["salary_max"])))
    band = brief["recommendations"].get("salary_band")
    if band:
        check("recommended band low = P25", band["low"], s["p25"])
        check("recommended band high = P75", band["high"], s["p75"])

    # Skills: counted once per posting over postings that have facts; case variants are one skill
    # ("Distributed systems" = "Distributed Systems"), as the assessment asks for merged variants.
    with_facts = [r for r in relevant if r["has_facts"]]
    counts = Counter(skill for r in with_facts for skill in {x.lower() for x in r["skills"]})
    for sk in stats["skills"]:
        check(f"skill '{sk['skill']}' postings", sk["n_postings"], counts.get(sk["skill"].lower(), 0))
        check(f"skill '{sk['skill']}' denominator", sk["denominator"], len(with_facts))

    # Every cited posting exists, is relevant and carries its own URL.
    for ins in brief["insights"]:
        for ev in ins["evidence"]:
            r = rows.get(ev["posting_id"])
            check(f"insight '{ins['id']}' cites posting {ev['posting_id']}", True,
                  bool(r) and r["relevant"] and r["url"] == ev["url"])
    return problems, checked


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    problems, checked = verify(sys.argv[1])
    print(f"{checked} checks, {len(problems)} problems")
    for p in problems:
        print("  - " + p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
