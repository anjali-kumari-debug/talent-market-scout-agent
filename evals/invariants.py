"""Checks every finished brief must pass, whatever the role or location.

Used by the live evaluation (evals/run_evals.py) and by an offline test, so the
same rules guard both fake and real runs. Each check returns (name, passed, detail).
"""

from __future__ import annotations

from talent_scout.config import COUNTRY_CURRENCY
from talent_scout.nodes.brief import numbers_allowed
from talent_scout.schemas.brief import MarketBrief, MarketStats, count_sentences

Check = tuple[str, bool, str]


def check_brief(brief: MarketBrief, stats: MarketStats, country_code: str) -> list[Check]:
    checks: list[Check] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    n_sent = count_sentences(brief.summary)
    add("summary has 2-3 sentences", 2 <= n_sent <= 3, f"{n_sent} sentences")
    add("exactly one valid outlook", brief.outlook.rating in {"Favourable", "Competitive", "Hard to fill", "Insufficient data"},
        brief.outlook.rating)
    add("every insight has n > 0 and a tag",
        all(i.n_postings > 0 and i.confidence in {"High", "Medium", "Low"} for i in brief.insights)
        or stats.demand.n_relevant == 0)

    bad = [i.id for i in brief.insights if not numbers_allowed(i.statement, i.facts, i.labels)]
    add("insight numbers trace to their facts", not bad, ", ".join(bad))

    # Numbers in the brief equal the independently computed statistics.
    pay = next((i for i in brief.insights if i.id == "pay_range"), None)
    if pay:
        add("pay median matches stats", pay.facts.get("median") == stats.salary.median,
            f"{pay.facts.get('median')} vs {stats.salary.median}")
    vol = next((i for i in brief.insights if i.id == "demand_volume"), None)
    if vol:
        add("volume matches stats", vol.n_postings == stats.demand.n_relevant)
    band = brief.recommendations.salary_band
    if band:
        add("salary band = P25-P75", (band.low, band.high) == (stats.salary.p25, stats.salary.p75))
        add("currency matches country", band.currency == COUNTRY_CURRENCY.get(country_code), band.currency)

    add("run notes count relevant postings", brief.run_notes.postings_relevant == stats.demand.n_relevant)
    return checks
