"""Phase 5 proofs: token-aware batching, verified extraction, posting-level merging, bounded parallelism.

MOCKED TESTS: the extraction LLM is replaced by scripted functions; LangGraph's
Send fan-out, the reducers, the verifier and all statistics are real code.
"""

from __future__ import annotations

import re

import pytest
from pydantic import ValidationError

from talent_scout import config
from talent_scout.nodes import analyse
from talent_scout.nodes.analyse import analyse_batch, compute_stats, fan_out_batches
from talent_scout.runner import Runner
from talent_scout.schemas.brief import BatchExtraction, ExtractionAudit, PostingFacts
from talent_scout.state import HiringRequest, Posting, SearchPlan

pytestmark = pytest.mark.mocked


def post(i, desc="SQL and Python. Hybrid role.", **kw):
    return Posting(id=str(i), title="Data Analyst", company=f"C{i}", description=desc, title_match=True, **kw)


def facts(pid, **kw):
    base = dict(posting_id=str(pid), is_relevant=True, relevance_reason="x", skills=["SQL"], seniority="mid",
                work_mode="unknown", pay_period_hint="unknown")
    return PostingFacts(**(base | kw))


def state_with(postings, **extra):
    return {"postings": postings, "raw_request": "Data Analyst, Bangalore",
            "request": HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
            "search_plan": SearchPlan(title_variants=["Data Analyst"], where="Bangalore", country_code="in",
                                      max_days_old=30, target_postings=100, rationale="x"), **extra}


def batch(postings, batch_id=0):
    return {"batch_id": batch_id, "postings": postings, "role_context": "Data Analyst"}


def ids_in(user: str) -> list[str]:
    return re.findall(r"^\[(\S+)\]", user, flags=re.M)


# ---------- dataset sizes ----------

@pytest.mark.parametrize("n, expected_batches, analysed", [
    (0, 0, 0), (1, 1, 1), (200, 5, 200), (201, 6, 201), (500, 10, 400),   # 500: cost cap analyses the newest 400
])
def test_dataset_sizes_split_into_bounded_batches(n, expected_batches, analysed):
    sends = fan_out_batches(state_with([post(i) for i in range(n)]))
    if n == 0:
        assert sends == "compute_stats"                       # nothing to analyse: skip straight to stats
        return
    sizes = [len(s.arg["postings"]) for s in sends]
    assert len(sends) == expected_batches and sum(sizes) == analysed and max(sizes) <= 40
    ids = [p.id for s in sends for p in s.arg["postings"]]
    assert len(set(ids)) == len(ids)                          # no posting in two batches


def test_above_200_is_always_split_even_if_configured_huge(monkeypatch):
    monkeypatch.setenv("BATCH_MAX_POSTINGS", "10000")
    monkeypatch.setenv("BATCH_TOKEN_BUDGET", "10000000")
    config.get_settings.cache_clear()
    sends = fan_out_batches(state_with([post(i) for i in range(201)]))
    assert [len(s.arg["postings"]) for s in sends] == [200, 1]


def test_token_budget_splits_long_postings_before_the_count_limit(monkeypatch):
    monkeypatch.setenv("BATCH_TOKEN_BUDGET", "1000")
    config.get_settings.cache_clear()
    sends = fan_out_batches(state_with([post(i, desc="x" * 1200) for i in range(10)]))
    sizes = [len(s.arg["postings"]) for s in sends]
    assert sizes == [3, 3, 3, 1]                              # ~300 tokens each: the budget closes batches at 3


# ---------- verified extraction ----------

def test_hallucinated_ids_and_duplicates_are_rejected(monkeypatch):
    monkeypatch.setattr(analyse, "ask_structured", lambda *_: BatchExtraction(
        items=[facts(1), facts(1), facts(999), facts("2; DROP"), facts(2)]))
    out = analyse_batch(batch([post(1), post(2)]))
    assert [f.posting_id for f in out["extractions"]] == ["1", "2"]
    a = out["extraction_audit"][0]
    assert (a.invented_ids, a.duplicate_items, a.still_missing) == (2, 1, 0)


def test_unsupported_skills_evidence_and_inferences_are_removed(monkeypatch):
    monkeypatch.setattr(analyse, "ask_structured", lambda *_: BatchExtraction(items=[facts(
        1, skills=["SQL", "Postgres", "Kubernetes"], evidence=["SQL and Python", "10 years of Rust"],
        work_mode="remote", work_mode_basis="inferred", pay_period_hint="hour")]))
    out = analyse_batch(batch([post(1, desc="SQL and Python, plus PostgreSQL. Salary negotiable.")]))
    (f,) = out["extractions"]
    assert f.skills == ["SQL", "Postgres"]                    # Postgres is backed by "PostgreSQL" (alias-aware)
    assert f.evidence == ["SQL and Python"]                   # invented quote dropped
    assert (f.work_mode, f.pay_period_hint) == ("unknown", "unknown")
    a = out["extraction_audit"][0]
    assert (a.unsupported_skills, a.unsupported_evidence, a.inferred_work_mode_cleared,
            a.unsupported_pay_period_cleared) == (1, 1, 1, 1)


def test_stated_facts_are_kept():
    from talent_scout.analytics.verify import verify_facts
    audit = ExtractionAudit()
    f = verify_facts(facts(1, work_mode="hybrid", work_mode_basis="stated", pay_period_hint="year"),
                     post(1, desc="Hybrid role. 9 LPA. SQL."), audit)
    assert (f.work_mode, f.pay_period_hint) == ("hybrid", "year") and audit == ExtractionAudit()


# ---------- incomplete, malformed, failed ----------

def test_incomplete_batch_is_re_asked_once(monkeypatch):
    calls = []

    def answer_half(schema, system, user):
        got = ids_in(user)
        calls.append(got)
        return BatchExtraction(items=[facts(i) for i in got[: max(1, len(got) // 2)]])
    monkeypatch.setattr(analyse, "ask_structured", answer_half)
    out = analyse_batch(batch([post(i) for i in range(4)]))
    assert calls == [["0", "1", "2", "3"], ["2", "3"]]          # second call: only the skipped postings
    a = out["extraction_audit"][0]
    assert (a.re_asked, a.still_missing) == (2, 1) and len(out["extractions"]) == 3
    assert "facts for 3 of 4" in out["warnings"][0]


def test_malformed_output_after_retries_fails_the_batch_gracefully(monkeypatch):
    def malformed(*_):
        BatchExtraction.model_validate({"items": [{"posting_id": "1"}]})  # raises ValidationError
    monkeypatch.setattr(analyse, "ask_structured", malformed)
    out = analyse_batch(batch([post(1)], batch_id=3))
    assert out["failed_batches"] == [3] and "ValidationError" in out["errors"][0]
    assert "extractions" not in out


def test_schema_retries_are_bounded_inside_ask_structured():
    """The structured-output runnable retries validation failures a fixed number of times."""
    import inspect

    from talent_scout import llm
    assert ".with_retry(stop_after_attempt=2)" in inspect.getsource(llm.ask_structured)


def test_failed_batch_recovery_keeps_postings_in_counts(monkeypatch):
    postings = [post(i) for i in range(80)]                    # 2 batches of 40

    def fail_first(schema, system, user):
        got = ids_in(user)
        if "0" in got:
            raise ValidationError.from_exception_data("BatchExtraction", [])
        return BatchExtraction(items=[facts(i) for i in got])
    monkeypatch.setattr(analyse, "ask_structured", fail_first)
    results = [analyse_batch(s.arg) for s in fan_out_batches(state_with(postings))]
    merged = state_with(postings, extractions=[f for r in results for f in r.get("extractions", [])],
                        failed_batches=[b for r in results for b in r.get("failed_batches", [])])
    out = compute_stats(merged)
    assert merged["failed_batches"] == [0]
    assert out["stats"].demand.n_relevant == 80 and out["stats"].n_with_facts == 40
    assert "40 of 80 relevant postings were not analysed" in out["warnings"][0]


# ---------- merging at posting level ----------

def test_global_median_comes_from_postings_not_batch_medians():
    # Batch A pays 400k, 500k, 600k (median 500k); batch B pays 10M, 20M (median 15M).
    # Average of batch medians = 7.75M. True median of all 5 postings = 600k.
    pay = {"0": 400_000, "1": 500_000, "2": 600_000, "3": 10_000_000, "4": 20_000_000}
    postings = [post(i, salary_min=v, salary_max=v) for i, v in enumerate(pay.values())]
    merged = state_with(postings, extractions=[facts(i) for i in range(5)])
    salary = compute_stats(merged)["stats"].salary
    assert salary.median == 600_000 != (500_000 + 15_000_000) / 2


def test_skill_shares_are_computed_from_all_postings():
    postings = [post(i) for i in range(10)]
    batch_a = [facts(i, skills=["SQL"]) for i in range(8)]          # 8/8 = 100% in batch A
    batch_b = [facts(i, skills=["Python"]) for i in range(8, 10)]   # 0/2 SQL in batch B
    stats = compute_stats(state_with(postings, extractions=batch_a + batch_b))["stats"]
    assert {s.skill: s.share for s in stats.skills}["SQL"] == 0.8  # 8 of 10, not avg(100%, 0%) = 50%


# ---------- bounded parallelism ----------

def test_runner_limits_concurrency(monkeypatch):
    monkeypatch.setenv("LLM_MAX_CONCURRENCY", "3")
    config.get_settings.cache_clear()
    seen = {}

    class Spy:
        def stream(self, payload, cfg, stream_mode):
            seen.update(cfg)
            return iter([])

        def get_state(self, cfg):
            return type("S", (), {"values": {}, "interrupts": ()})()
    Runner(graph=Spy()).start("Data Analyst, Bangalore")
    assert seen["max_concurrency"] == 3
