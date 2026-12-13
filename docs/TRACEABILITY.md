# Requirement traceability matrix

Requirements are paraphrased from the assessment; the confidential document is not reproduced.
Status: ✅ done and tested offline · 🟡 partly done or untested live · ⏳ not done.
Last reviewed: 2026-12-13. No live API run has happened yet, so nothing is marked as verified against real data.

| # | Requirement (paraphrased) | Implementation | Evidence (tests / artefacts) | Status |
|---|---|---|---|---|
| R1 | Build the agent as a LangGraph state graph using LangChain | `talent_scout/graph.py`, `talent_scout/state.py` | `tests/integration/test_graph_flow.py` | ✅ |
| R2 | Ask clarifying questions for vague requests, pause, and resume with the user's answers | `nodes/clarify.py` (`ask_user` uses `interrupt`), `runner.py` (`Command(resume=)`), `InMemorySaver` in `graph.py` | `tests/integration/test_phase2_clarification.py` (mocked), HITL and graph-flow tests; Streamlit AppTest | ✅ |
| R3 | Use conditional edges for the routing decisions (clarify or proceed; enough data or broaden) | `route_after_clarity`, `route_enough_postings`, `route_after_fetch_agent`, `route_after_tools`, `fan_out_batches` | `tests/unit/test_dedupe_and_routing.py`, graph-flow tests | ✅ |
| R4 | Expose the jobs API as a tool that the model chooses to call (explicit tool loop, budgets, provenance log) | `tools/adzuna.py` (`@tool search_jobs`), `nodes/search.py` (`bind_tools`, `ToolNode`) | `tests/unit/test_adzuna_tool.py`; `tests/integration/test_phase3_search.py` (mocked: model-chosen args reach the API, wrong-country results ignored); `test_phase3_jobs_api.py` (mocked: retries, Retry-After, malformed payloads, normalisation, budgets, one ToolMessage per call, provenance, no synthetic fallback); 2 live tests | 🟡 live tests skipped: no API keys yet |
| R5 | Retry or broaden the search a bounded number of times when results are too few | `broaden`, `MAX_BROADEN_RETRIES=2` | graph test "few postings, 2 retries, limited-data note"; phase-3 tests: attempts differ, synonym results count, demand count not inflated; `test_phase4_search_quality.py` (mocked: dedupe by id/URL/fingerprint, seniority & strict-location filters, exhaustion, empty results) | ✅ |
| R6 | Handle large result sets (200+) by analysing in batches and merging | `analytics/batching.py`, `nodes/analyse.py` (`Send` fan-out, `operator.add` merge) | graph test with 250 postings; `tests/integration/test_phase4_analysis.py` (mocked: disjoint Send batches, merge = one big analysis, cost cap, failed-batch fallback, pay-hint sanity); `test_phase5_batch_analysis.py` (mocked: 0/1/200/201/500 postings, verified facts, invented ids, re-ask, malformed output, posting-level merge, concurrency cap) | ✅ |
| R7 | Produce a structured brief (Pydantic) covering demand, pay, skills and outlook | `schemas/brief.py` (`MarketBrief`), `nodes/brief.py`, `render.py` | `tests/unit/test_confidence_outlook_brief.py` | ✅ |
| R8 | Every insight states its evidence size and a confidence level (exact-value analytics: `tests/unit/test_phase6_analytics.py`) | `Insight.n_postings`, `analytics/confidence.py` | confidence boundary tests (9/10/29/30) | ✅ |
| R9 | Recommend title, pay band and top skills; give a hiring outlook | `build_recommendations`, `analytics/outlook.py` | brief and outlook unit tests | ✅ |
| R10 | Short summary (2–3 sentences) | `MarketBrief` validator, `count_sentences` | unit test | ✅ |
| R11 | Fail gracefully: API errors, empty results, bad LLM output | `adzuna._get_page` retries, `failed_batches`, `errors` state, template fallbacks | graph tests: Adzuna 503, failed batch, zero postings | ✅ |
| R12 | Run notes: questions asked, assumptions, queries, limitations | `RunNotes` in `schemas/brief.py` | brief unit tests | ✅ |
| R13 | Treat job descriptions as untrusted input | `EXTRACT_SYSTEM`/`FETCH_SYSTEM` data-not-instructions rule; postings wrapped in `<postings>` with tags neutralised (`batching._neutralise`); forged/duplicate ids dropped in `analyse_batch`; numbers computed in Python | `tests/unit/test_security.py` (5 tests); real-model resistance untested live | 🟡 |
| R14 | Keep secrets out of code, logs and the repo | `.env` (gitignored); `config.redact_secrets` applied to Adzuna and batch error messages | `tests/unit/test_security.py` (4 tests); repo scan found no keys | ✅ |
| R15 | Public GitHub repo with README and `.env.example` | `README.md`, `.env.example` | Pushed to `origin/main` | ✅ |
| R16 | Two sample runs: one clear request and one ambiguous request | `scripts/run_live.sh` → `samples/` | — | ⏳ needs API keys |
| R17 | One-page write-up, including failure modes | `docs/WRITEUP.md` | Failure-modes section is a placeholder | 🟡 |
| R18 | 2–3 minute demo | `docs/DEMO_SCRIPT.md` | — | ⏳ |
| R19 | Evaluation of agent behaviour | `evals/cases.yaml`, `evals/run_evals.py`, `evals/invariants.py` | `tests/integration/test_eval_invariants.py` (offline); live run pending | 🟡 |
| S1 | Recommended: malformed-output recovery | `ask_structured` retry + fallback; per-node recovery in intake, assess_clarity, plan_search, fetch_agent | `tests/integration/test_recommended_features.py` (6 tests) | ✅ |
| S2 | Recommended: parallel batches with `Send`, bounded | `fan_out_batches`; `max_concurrency` from `LLM_MAX_CONCURRENCY` | peak-concurrency test | ✅ |
| S3 | Stretch: optional plan approval interrupt | `review_plan` + `route_after_plan`; UI form; `--approve-plan` | 7 runner tests + 1 UI test | ✅ |
| S4 | Deployment readiness | `.streamlit/config.toml`, `secrets.toml.example`, `.python-version`, README steps | config test; real deploy not done | 🟡 |
| S5 | Stretch: long-term preferences (Store) | Not implemented: no authenticated user identity to scope memory to | — | ⏸ deferred |

## Open gaps (next phase candidates, awaiting approval)
1. **R13:** the code-side guards are done. Whether the real model resists injection can only be checked live (an optional eval case).
2. **R4, R16, R17, R19:** need API keys. Run `bash scripts/run_live.sh`, then fill in the write-up from real results.
