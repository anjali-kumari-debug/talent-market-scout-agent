"""P1-3 regression: a saved sample must let a reviewer re-derive the brief's numbers from postings."""

from __future__ import annotations

import json

import pytest

from talent_scout.nodes import analyse, brief, clarify, search
from talent_scout.runner import Runner, save_run
from tests.fakes import FakeLLM

pytestmark = pytest.mark.mocked


@pytest.fixture
def saved(monkeypatch, fake_adzuna, tmp_path):
    fake = FakeLLM()
    fake.searches_per_turn = 2
    for module in (clarify, search, analyse, brief):
        monkeypatch.setattr(module, "ask_structured", fake.ask_structured)
    monkeypatch.setattr(search, "get_tool_llm", fake.tool_llm)
    result = Runner().start("Data Analyst, Bangalore")
    return save_run(result, tmp_path / "sample", "Data Analyst, Bangalore")


def test_sample_folder_contains_postings_snapshot_and_full_stats(saved):
    postings = json.loads((saved / "postings.json").read_text())
    stats = json.loads((saved / "stats.json").read_text())
    assert len(postings) == 100 and {"id", "url", "relevant", "salary_min", "skills"} <= set(postings[0])
    assert len(stats["salary"]["annual_by_id"]) == stats["salary"]["n_disclosed"]


def test_independent_checker_rederives_every_number(saved):
    from evals.verify_sample import verify
    problems, checked = verify(saved)
    assert problems == [] and checked >= 10


def test_checker_catches_a_tampered_number(saved):
    from evals.verify_sample import verify
    b = json.loads((saved / "brief.json").read_text())
    b["run_notes"]["postings_relevant"] += 1
    (saved / "brief.json").write_text(json.dumps(b))
    problems, _ = verify(saved)
    assert any("postings_relevant" in p for p in problems)


def test_checker_merges_case_variants_of_a_skill(saved):
    # Found on the live Austin sample: the agent merges case variants, so the checker must too.
    from evals.verify_sample import verify
    rows = json.loads((saved / "postings.json").read_text())
    stats = json.loads((saved / "stats.json").read_text())
    relevant = [r for r in rows if r["relevant"] and r["has_facts"]][:2]
    relevant[0]["skills"].append("Distributed systems")
    relevant[1]["skills"].append("Distributed Systems")
    stats["skills"].append({"skill": "Distributed systems", "n_postings": 2, "share": 0.02,
                            "denominator": stats["skills"][0]["denominator"], "evidence_ids": []})
    (saved / "postings.json").write_text(json.dumps(rows))
    (saved / "stats.json").write_text(json.dumps(stats))
    problems, _ = verify(saved)
    assert problems == []


def test_run_metadata_records_source_attempts_counts_and_time(saved):
    meta = json.loads((saved / "run_metadata.json").read_text())
    assert meta["request"] == "Data Analyst, Bangalore" and meta["thread_id"]
    assert meta["started_at"] and meta["finished_at"] and meta["model"]
    assert meta["source"]["provider"] == "Adzuna" and "attribution" in meta["source"]
    assert len(meta["search_attempts"]) >= 1 and "postings" not in meta["search_attempts"][0]
    assert meta["counts"]["relevant"] == 100 and "assumptions" in meta and "warnings" in meta


def test_saved_artifacts_never_contain_configured_secrets(monkeypatch, fake_adzuna, tmp_path):
    monkeypatch.setenv("ADZUNA_APP_KEY", "SECRETKEYabcdefgh")
    fake = FakeLLM()
    fake.searches_per_turn = 2
    for module in (clarify, search, analyse, brief):
        monkeypatch.setattr(module, "ask_structured", fake.ask_structured)
    monkeypatch.setattr(search, "get_tool_llm", fake.tool_llm)
    fake.narrative_summary = "Leaked SECRETKEYabcdefgh here. Second sentence."
    out = save_run(Runner().start("Data Analyst, Bangalore"), tmp_path / "s", "Data Analyst, Bangalore")
    for f in out.iterdir():
        assert "SECRETKEYabcdefgh" not in f.read_text(), f.name
