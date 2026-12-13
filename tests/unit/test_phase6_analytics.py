"""Phase 6: exact-value tests on small, hand-calculated datasets. No LLM, no mocks needed.

Every expected number below is worked out in the comment next to it.
"""

from __future__ import annotations

import pytest

from datetime import datetime, timezone

from talent_scout.analytics.demand import demand_stats, employer_key
from talent_scout.analytics.salary import salary_stats
from talent_scout.analytics.skills import aggregate_skills
from talent_scout.nodes.search import collect_postings
from talent_scout.schemas.brief import PostingFacts
from talent_scout.state import HiringRequest, Posting, SearchPlan, SearchRecord

NOW = datetime(2026, 12, 13, tzinfo=timezone.utc)


def post(i, lo=None, hi=None, predicted=False, currency="USD", company=None, created=None):
    return Posting(id=str(i), title="Data Analyst", salary_min=lo, salary_max=hi, salary_is_predicted=predicted,
                   salary_currency=currency if (lo or hi) else None, company=company, created=created)


def facts(i, skills=(), hint="unknown"):
    return PostingFacts(posting_id=str(i), is_relevant=True, relevance_reason="", skills=list(skills),
                        seniority="mid", work_mode="unknown", pay_period_hint=hint)


# ---------- compensation ----------

def test_mixed_salary_dataset_exact_values():
    postings = [
        post(1, 50_000, 70_000),            # midpoint (50,000 + 70,000) / 2 = 60,000
        post(2, 80_000, 80_000),            # 80,000
        post(3, 90_000, None),              # single bound -> 90,000 (counted as single-bound)
        post(4, 40, 40),                    # 40 < 200 -> hourly: 40 x 2,080 = 83,200
        post(5, 1_000_000, 1_000_000, predicted=True),  # provider estimate -> excluded
        post(6),                            # no pay -> missing, NOT zero
        post(7, 100_000, 90_000),           # min > max -> invalid, excluded
        post(8, 60_000, 60_000, currency="GBP"),        # other currency, no FX -> excluded
        post(9, 6_000, 6_000),              # 200 <= 6,000 < 20,000 -> monthly: 6,000 x 12 = 72,000
    ]
    s = salary_stats(postings, {}, "USD")
    # usable, sorted: 60,000  72,000  80,000  83,200  90,000   (n = 5)
    assert s.n_disclosed == 5 and s.n_relevant == 9
    assert s.disclosure_rate == 0.556                         # 5 / 9 = 0.5556 -> 0.556
    assert s.median == 80_000                                 # middle of 5
    # inclusive quantiles: position (n-1) x 0.25 = 1 -> 72,000 ; (n-1) x 0.75 = 3 -> 83,200
    assert (s.p25, s.p75) == (72_000, 83_200)
    assert (s.min, s.max) == (60_000, 90_000)
    assert (s.n_predicted_excluded, s.n_invalid_range, s.n_currency_excluded) == (1, 1, 1)
    assert (s.n_single_bound, s.n_converted_hourly, s.n_converted_monthly) == (1, 1, 1)
    assert sorted(s.evidence_ids) == ["1", "2", "3", "4", "9"]   # every usable posting, traceable


def test_hourly_versus_annual_and_no_double_annualisation():
    postings = [post(1, 30, 30), post(2, 62_400, 62_400), post(3, 62_400, 62_400)]
    f = {"3": facts(3, hint="hour")}      # LLM says "per hour" on an annual-sized figure
    s = salary_stats(postings, f, "USD")
    # 30/h x 2,080 = 62,400 ; 62,400 is already annual ; the "hour" hint on 62,400 is rejected
    # (62,400 x 2,080 = 129.8M would be a double annualisation)
    assert s.median == 62_400 and s.max == 62_400 and s.n_converted_hourly == 1


def test_all_missing_salaries():
    s = salary_stats([post(1), post(2), post(3)], {}, "USD")
    assert (s.n_disclosed, s.disclosure_rate, s.median, s.p25, s.p75) == (0, 0.0, None, None, None)
    assert "No postings disclosed pay" in s.note


def test_predicted_salaries_never_mix_with_disclosed():
    s = salary_stats([post(1, 50_000, 50_000), post(2, 99_000, 99_000, predicted=True)], {}, "USD")
    assert s.median == 50_000 and s.n_disclosed == 1 and s.n_predicted_excluded == 1
    assert s.disclosure_rate == 0.5                           # 1 disclosed / 2 relevant


def test_implausible_values_are_excluded():
    s = salary_stats([post(1, 3_000_000, 3_000_000), post(2, 70_000, 70_000)], {}, "USD")
    assert s.n_implausible == 1 and s.median == 70_000        # 3M USD/yr is above the 2M band


# ---------- skills ----------

def test_skill_variants_merge_but_distinct_technologies_stay_apart():
    f = [
        facts(1, ["Postgres", "PostgreSQL", "SQL", "sql"]),    # PostgreSQL once, SQL once
        facts(2, ["Java", "JavaScript", "JS"]),                # Java 1, JavaScript once (JS = JavaScript)
        facts(3, ["postgresql", "Java"]),
        facts(4, []),
    ]
    skills = {s.skill: s for s in aggregate_skills(f, n_relevant=4)}
    assert skills["PostgreSQL"].n_postings == 2 and skills["PostgreSQL"].share == 0.5    # 2 / 4
    assert skills["Java"].n_postings == 2 and skills["JavaScript"].n_postings == 1      # never merged
    assert skills["SQL"].n_postings == 1 and skills["SQL"].share == 0.25                # 1 / 4
    assert skills["PostgreSQL"].denominator == 4
    assert skills["PostgreSQL"].evidence_ids == ["1", "3"] and skills["Java"].evidence_ids == ["2", "3"]


# ---------- demand ----------

def test_employer_names_normalised_conservatively():
    assert employer_key("Acme Pvt. Ltd.") == employer_key("ACME Private Limited") == "acme"
    assert employer_key("Acme Analytics") != employer_key("Acme")   # a different company stays different
    assert employer_key("Ltd") == ""                                  # nothing identifying left: not counted


def test_demand_counts_recency_and_top_employers():
    relevant = [
        post(1, company="Acme Pvt. Ltd.", created="2026-12-10T00:00:00Z"),   # 3 days old
        post(2, company="ACME Private Limited", created="2026-12-01T00:00:00Z"),  # 12 days
        post(3, company="Acme", created="2026-10-01T00:00:00Z"),             # 73 days
        post(4, company="Beta Corp", created=None),                         # undated
        post(5, company=None, created="2026-12-12T00:00:00Z"),              # 1 day, no employer
    ]
    d = demand_stats(unique=relevant, analysed=relevant, relevant=relevant, facts={}, total_available=None, now=NOW)
    assert d.n_relevant == 5 and d.n_dated == 4                  # recency denominator = dated postings
    assert (d.posted_last_7_days, d.posted_8_to_30_days, d.posted_over_30_days) == (2, 1, 1)
    assert d.median_age_days == 7.5                              # ages 1, 3, 12, 73 -> (3 + 12) / 2
    assert d.distinct_employers == 2                             # acme (3 spellings), beta
    top = d.top_employers[0]
    assert (top.n_postings, top.share, top.posting_ids) == (3, 0.6, ["1", "2", "3"])  # 3 / 5
    assert d.top5_employer_share == 0.8                          # (3 + 1) / 5; the no-employer posting isn't in it


def test_overlapping_provider_totals_are_not_summed():
    """Two title variants report 500 and 300 matches; they overlap, so the total is NOT 800."""
    plan = SearchPlan(title_variants=["Data Analyst", "Analytics Analyst"], where="Bangalore", country_code="in",
                      max_days_old=30, target_postings=100, rationale="x")

    def rec(what, total, ids, attempt=0):
        return SearchRecord(tool_call_id=what + str(attempt), attempt=attempt, what=what, where="Bangalore",
                            country="in", status="ok", n_results=len(ids), total_available=total,
                            postings=[Posting(id=i, title="Data Analyst") for i in ids])

    state = {"search_plan": plan, "messages": [], "broaden_retries": 1,
             "request": HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
             "search_log": [rec("data analyst", 500, ["1", "2", "3"]), rec("analytics analyst", 300, ["2", "3", "4"]),
                            rec("data analyst", 9_000, ["5"], attempt=1)]}  # broadened search: not "the main search"
    out = collect_postings(state)
    assert out["total_available"] == 500                    # largest ORIGINAL query, not 500 + 300 or 9,000
    assert out["search_counts"].raw_fetched == 7 and out["search_counts"].unique == 5   # sample != provider total


@pytest.mark.parametrize("text, has_period", [
    ("Company 6 hiring in Paris to expand", False),   # 'pa' inside words is NOT a pay period
    ("Salary 12 LPA", True), ("INR 9,00,000 p.a.", True), ("9 lakh pa", True),
    ("$40 per hour", True), ("paid monthly", True), ("CTC 10L", True),
])
def test_pay_period_words_need_whole_words(text, has_period):
    from talent_scout.analytics.verify import PAY_PERIOD_WORDS
    assert bool(PAY_PERIOD_WORDS.search(text)) is has_period
