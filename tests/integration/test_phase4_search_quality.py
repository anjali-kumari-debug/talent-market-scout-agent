"""Phase 4 proofs: deduplication, relevance filtering, bounded broadening, honest empty results.

MOCKED TESTS: the model is a scripted fake (tests/fakes.py) and the jobs API a
fake transport. The graph, the conditional edge and every filter are real code.
"""

from __future__ import annotations

import uuid

import httpx
import pytest

from talent_scout.graph import build_graph
from talent_scout.nodes import analyse, brief, clarify, search
from talent_scout.nodes.search import broaden, collect_postings, dedupe_postings, normalise_url
from talent_scout.state import HiringRequest, Posting, SearchPlan, SearchRecord
from tests.conftest import make_result
from tests.fakes import FakeLLM

pytestmark = pytest.mark.mocked


@pytest.fixture
def llm(monkeypatch):
    fake = FakeLLM()
    for module in (clarify, search, analyse, brief):
        monkeypatch.setattr(module, "ask_structured", fake.ask_structured)
    monkeypatch.setattr(search, "get_tool_llm", fake.tool_llm)
    return fake


def run(llm, fake_adzuna):
    graph = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    graph.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg)
    return graph.get_state(cfg).values


def respond(fake_adzuna, make):
    fake_adzuna.handler = lambda req: httpx.Response(200, json=(lambda r: {"count": len(r), "results": r})(
        make(dict(req.url.params))))


def unique_results(n, **kw):
    return [make_result(uuid.uuid4().int % 10**9, **kw) for _ in range(n)]


def collect_state(records, seniority=None, strict=False):
    return {"search_plan": SearchPlan(title_variants=["Data Analyst"], where="Bangalore", country_code="in",
                                      max_days_old=30, target_postings=100, rationale="x"),
            "request": HiringRequest(role="Data Analyst", location="Bangalore", country_code="in",
                                     seniority=seniority, location_is_strict=strict),
            "search_log": records, "broaden_retries": 0, "messages": []}


def record(postings, where="Bangalore", country="in", attempt=0):
    return SearchRecord(tool_call_id=uuid.uuid4().hex, attempt=attempt, what="data analyst", where=where,
                        country=country, status="ok", n_results=len(postings), postings=postings)


def post(i, title="Data Analyst", company="Acme", desc="", url=None):
    return Posting(id=str(i), title=title, company=company, location="Bangalore", description=desc, redirect_url=url)


# ---------- duplicates ----------

def test_duplicates_by_id_url_and_fingerprint():
    ad = "Build SQL dashboards for the analytics team."
    postings = [
        post(1, url="https://www.adzuna.in/land/ad/1?utm_source=x"),
        post(1),                                                            # same id
        post(2, url="https://WWW.adzuna.in/land/ad/1/?utm_medium=y"),      # same URL, tracking ignored
        post(3, desc=ad), post(4, desc=ad.upper()),                         # same ad text, new id
        post(5, desc="Finance reporting."),                                 # same title/employer, other opening
    ]
    assert [p.id for p in dedupe_postings(postings)] == ["1", "3", "5"]


def test_url_normalisation_keeps_meaningful_query_params():
    assert normalise_url("https://x.com/jobs?jk=1&utm_source=a") == normalise_url("https://X.com/jobs/?jk=1")
    assert normalise_url("https://x.com/jobs?jk=1") != normalise_url("https://x.com/jobs?jk=2")


def test_duplicates_across_attempts_are_counted_once(llm, fake_adzuna):
    respond(fake_adzuna, lambda p: [make_result(i) for i in range(10)])   # every search: the SAME 10 ads
    state = run(llm, fake_adzuna)
    c = state["search_counts"]
    assert c.unique == 10 and c.raw_fetched == 30 and c.duplicates_removed == 20   # 3 attempts x 10
    assert len(state["postings"]) == 10


# ---------- irrelevant results ----------

def test_off_role_and_wrong_seniority_titles_are_filtered_and_counted():
    postings = [post(1, "Senior Data Analyst"), post(2, "Data Entry Clerk"),
                post(3, "Data Analyst Intern"), post(4, "Lead Data Analyst")]
    out = collect_postings(collect_state([record(postings)], seniority="senior"))
    assert {p.id for p in out["postings"] if p.title_match} == {"1", "4"}
    c = out["search_counts"]
    assert (c.title_mismatch, c.seniority_mismatch, c.title_relevant) == (1, 1, 2)


def test_llm_judged_irrelevant_postings_are_reported(llm, fake_adzuna, monkeypatch):
    real = llm.ask_structured

    def half_irrelevant(schema, system, user):
        out = real(schema, system, user)
        if schema.__name__ == "BatchExtraction":
            out.items = [i.model_copy(update={"is_relevant": n % 2 == 0}) for n, i in enumerate(out.items)]
        return out
    monkeypatch.setattr(analyse, "ask_structured", half_irrelevant)
    b = run(llm, fake_adzuna)["brief"]
    assert b.run_notes.llm_irrelevant == 25 and b.run_notes.postings_relevant == 25


def test_wrong_country_is_never_mixed_in():
    out = collect_postings(collect_state([record([post(1)]), record([post(2)], where="London", country="gb")]))
    assert [p.id for p in out["postings"]] == ["1"] and out["search_counts"].wrong_country_excluded == 1


def test_strict_location_never_widens():
    widened = record([post(9)], where="", attempt=2)
    out = collect_postings(collect_state([record([post(1)]), widened], strict=True))
    assert [p.id for p in out["postings"]] == ["1"]
    assert out["search_counts"].outside_location_excluded == 1
    instruction = broaden(collect_state([], strict=True) | {"broaden_retries": 1, "postings": []})["messages"][0].content
    assert "keep exactly the same where" in instruction and "whole country" not in instruction


# ---------- sufficient / insufficient / exhausted ----------

def test_sufficient_results_go_straight_to_analysis(llm, fake_adzuna):
    state = run(llm, fake_adzuna)                       # 50 relevant >= threshold 30
    assert state["broaden_retries"] == 0 and state["search_counts"].title_relevant == 50


def test_insufficient_results_broaden_with_different_strategies(llm, fake_adzuna):
    respond(fake_adzuna, lambda p: unique_results(5))
    state = run(llm, fake_adzuna)
    steps = [m.content for m in state["messages"] if type(m).__name__ == "HumanMessage"][1:]
    assert "attempt 1 of 2" in steps[0] and "synonyms" in steps[0] and "same country, location and date" in steps[0]
    assert "attempt 2 of 2" in steps[1] and "90 days" in steps[1]


def test_retry_exhaustion_continues_with_limitations(llm, fake_adzuna):
    respond(fake_adzuna, lambda p: unique_results(5))
    state = run(llm, fake_adzuna)
    b = state["brief"]
    assert state["broaden_retries"] == 2                                  # never a third retry
    assert state["search_counts"].title_relevant == 15                    # accumulated: 3 attempts x 5
    assert any("limited data" in w for w in b.run_notes.warnings)
    assert any("Fewer than 30 relevant postings" in x for x in b.run_notes.limitations)
    assert b.recommendations.job_title is not None                        # some evidence: still recommends


def test_transport_retries_do_not_count_as_broadening(llm, fake_adzuna):
    fake_adzuna.handler = lambda req: httpx.Response(503)
    state = run(llm, fake_adzuna)
    assert state["broaden_retries"] == 2                       # search strategy retries: bounded at 2
    assert len(fake_adzuna.calls) == 9                         # 3 searches x 3 HTTP attempts each


# ---------- empty responses ----------

def test_empty_responses_give_an_honest_insufficient_evidence_brief(llm, fake_adzuna):
    respond(fake_adzuna, lambda p: [])
    b = run(llm, fake_adzuna)["brief"]
    assert b.run_notes.postings_relevant == 0 and b.insights == []
    assert b.outlook.provisional and b.outlook.confidence == "Low" and b.outlook.caveat
    assert b.recommendations.job_title is None and b.recommendations.top_skills == []
    assert b.recommendations.salary_band is None
    assert "insufficient data" in b.summary.lower()
