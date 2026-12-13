from talent_scout.analytics.salary import infer_period, salary_stats, to_annual
from talent_scout.schemas.brief import PostingFacts
from talent_scout.state import Posting


def post(i, lo=None, hi=None, predicted=False):
    return Posting(id=str(i), title="Data Analyst", salary_min=lo, salary_max=hi, salary_is_predicted=predicted)


def facts(i, hint="unknown"):
    return PostingFacts(posting_id=str(i), is_relevant=True, relevance_reason="", skills=[],
                        seniority="mid", work_mode="unknown", pay_period_hint=hint)


def test_predicted_salaries_are_excluded_and_counted():
    ps = [post(1, 100_000, 120_000), post(2, 90_000, 90_000, predicted=True), post(3)]
    s = salary_stats(ps, {}, "USD")
    assert s.n_disclosed == 1 and s.n_predicted_excluded == 1 and s.n_relevant == 3
    assert s.median == 110_000
    assert s.disclosure_rate == round(1 / 3, 3)


def test_period_rules_and_hint_override():
    assert infer_period(30, "USD") == "hour"
    assert infer_period(6_000, "USD") == "month"
    assert infer_period(85_000, "USD") == "year"
    assert infer_period(60_000, "INR") == "month"          # INR monthly
    assert infer_period(900_000, "INR") == "year"
    assert infer_period(85_000, "USD", hint="month") == "month"  # text says monthly
    assert to_annual(30, "hour") == 62_400 and to_annual(5_000, "month") == 60_000


def test_hourly_postings_are_converted_to_annual():
    ps = [post(1, 30, 30), post(2, 62_400, 62_400)]
    s = salary_stats(ps, {}, "USD")
    assert s.n_converted_hourly == 1
    assert s.median == 62_400 and s.p25 == 62_400


def test_quartiles_from_midpoints():
    ps = [post(i, v, v) for i, v in enumerate([50_000, 60_000, 70_000, 80_000, 90_000])]
    s = salary_stats(ps, {}, "USD")
    assert (s.p25, s.median, s.p75) == (60_000, 70_000, 80_000)
    assert (s.min, s.max) == (50_000, 90_000)


def test_extreme_outlier_removed_when_enough_data():
    # 1,000,000 USD is plausible on its own but far outside 3 x IQR of the rest: Tukey removes it.
    values = [60_000, 62_000, 64_000, 65_000, 66_000, 68_000, 70_000, 72_000, 74_000, 75_000, 1_000_000]
    ps = [post(i, v, v) for i, v in enumerate(values)]
    s = salary_stats(ps, {}, "USD")
    assert s.n_outliers_removed == 1 and s.n_implausible == 0 and s.max == 75_000
    # 9,000,000 USD a year is outside the plausible band: excluded earlier, as a data error.
    s = salary_stats(ps[:-1] + [post(99, 9_000_000, 9_000_000)], {}, "USD")
    assert s.n_implausible == 1 and s.n_outliers_removed == 0 and s.max == 75_000


def test_no_disclosed_pay_gives_none_with_note():
    s = salary_stats([post(1), post(2, 50_000, 50_000, predicted=True)], {}, "GBP")
    assert s.median is None and s.n_disclosed == 0 and "No postings disclosed pay" in s.note


def test_llm_hint_is_used():
    s = salary_stats([post(1, 4_000, 4_000)], {"1": facts(1, "month")}, "GBP")
    assert s.n_converted_monthly == 1 and s.median == 48_000
