# Requirement traceability matrix

Requirements are paraphrased from the assessment; the confidential document is not reproduced.
Status: ✅ done and tested · 🟡 done, but a live or final artefact is still missing · ⏳ not done · ⏸ deferred.
Last reviewed: 2026-12-13, against commit state with **295 offline tests passing** and **4/4 live smoke tests
passing** (run earlier the same day).

| # | Requirement (paraphrased) | Implementation | Evidence (tests / artefacts) | Status |
|---|---|---|---|---|
| R1 | Build the agent as a LangGraph state graph using LangChain | `talent_scout/graph.py` (`StateGraph(AgentState)`), typed state in `talent_scout/state.py`, LangChain `init_chat_model` in `llm.py` | `tests/integration/test_graph_flow.py` | ✅ |
| R2 | Ask clarifying questions for vague requests, pause, and resume with the user's answers | `nodes/clarify.py` (`ask_user` calls `interrupt()`; `validate_answers` handles vague or contradictory answers), `runner.py` (`Command(resume=...)` on the same `thread_id`), `InMemorySaver` in `graph.py` | `test_phase2_clarification.py`, `test_human_in_the_loop.py`, `test_runner_and_ui.py`, Streamlit AppTest in `test_phase8_ui.py`; live: "Engineer, Texas" paused with 2 questions and resumed (2026-12-13) | ✅ |
| R3 | Use conditional edges for the routing decisions | `route_after_clarity`, `route_after_plan`, `route_after_fetch_agent`, `route_after_tools`, `route_enough_postings`, `fan_out_batches` | `tests/unit/test_dedupe_and_routing.py`, graph-flow tests | ✅ |
| R4 | Expose the jobs API as a tool that the model chooses to call | `tools/adzuna.py` (`@tool search_jobs`, `content_and_artifact`), `nodes/search.py` (`fetch_agent` uses `bind_tools`; the `tools` node `run_searches` is an explicit tool loop with call and page budgets and a provenance log) | `tests/unit/test_adzuna_tool.py`, `test_phase3_search.py`, `test_phase3_jobs_api.py`; live smoke test: the real model chose `search_jobs` with the plan's arguments | ✅ |
| R5 | Retry or broaden the search a bounded number of times when results are too few | `broaden`, `MAX_BROADEN_RETRIES = 2`, attempt-specific strategies | graph test "few postings → 2 retries → limited-data note", `test_phase4_search_quality.py`, harness scenario "sparse data" | ✅ |
| R6 | Handle large result sets (200+) by analysing in batches and merging | `analytics/batching.py`, `nodes/analyse.py` (`Send` fan-out, `operator.add` merge, bounded concurrency) | `test_phase4_analysis.py`, `test_phase5_batch_analysis.py` (0/1/200/201/500 postings), harness scenario "250 postings in 7 batches" checked against an independent oracle | ✅ |
| R7 | Produce a structured brief (Pydantic) covering demand, pay, skills and outlook | `schemas/brief.py` (`MarketBrief`), `nodes/brief.py`, `render.py` | `test_confidence_outlook_brief.py`, `test_phase5_brief.py`, `test_phase7_brief.py` | ✅ |
| R8 | Every insight states its evidence size and a confidence level | `Insight.n_postings`, evidence posting IDs and URLs, `analytics/confidence.py`; salary band carries its own confidence and caveat | confidence boundary tests (9/10/29/30), `test_phase6_analytics.py`, `test_p1_fixes.py` | ✅ |
| R9 | Recommend title, pay band and top skills; give a hiring outlook | `build_recommendations`, `analytics/outlook.py` (market-volume estimate, employers, recency, seniority) | brief and outlook unit tests, `test_p1_fixes.py` | ✅ |
| R10 | Short summary (2–3 sentences) | `MarketBrief` validator, `count_sentences` | unit test | ✅ |
| R11 | Fail gracefully: API errors, empty results, bad LLM output | Adzuna retries with backoff and `Retry-After`, `failed_batches` and `errors` in state, per-node recovery, deterministic template fallback, number guard | graph tests (Adzuna 503, failed batch, zero postings), harness scenarios (503, 429, malformed batch, invented number, failed plan) | ✅ |
| R12 | Run notes: questions asked, assumptions, queries, limitations | `RunNotes` in `schemas/brief.py`; `run_metadata.json` written by `runner.save_run` | brief unit tests, `test_p1_sample_traceability.py` | ✅ |
| R13 | Treat job descriptions as untrusted input | Data-not-instructions rules in prompts; postings wrapped and tags neutralised (`batching._neutralise`); forged or duplicate IDs dropped; all numbers computed in Python | `tests/unit/test_security.py`, `tests/integration/test_prompt_injection.py`, harness scenario "prompt injection" (mocked). Resistance of the real model is not measured live | 🟡 |
| R14 | Keep secrets out of code, logs, artefacts and the repo | `.env` (gitignored); `config.redact_secrets` on errors and on every saved file; Adzuna `utm_*`/App ID stripped from posting URLs | `test_security.py`, URL-strip test in `test_adzuna_tool.py`, secret-scrub test in `test_p1_sample_traceability.py` | ✅ |
| R15 | Public GitHub repo with README and `.env.example` | `README.md` (18 sections), `.env.example` | pushed to `origin/main` | ✅ |
| R16 | Two sample runs: one clear request and one ambiguous request | `scripts/run_live.sh`, `python -m talent_scout ... --save samples/...` | `samples/clear_request/` and `samples/ambiguous_request/`, regenerated live on 2026-12-13 with cleaned links (Sonnet); `evals.verify_sample` 101/101 and 139/139; secret scan clean | ✅ |
| R17 | One-page write-up, including failure modes | `docs/WRITEUP.md` (773 words; observed failure modes) | — | ✅ |
| R18 | 2–3 minute demo | `docs/DEMO_SCRIPT.md` | Recording not made yet (best done after R16) | ⏳ |
| R19 | Evaluation of agent behaviour | `evals/harness.py` (tests by area + 12 mocked scenarios + independent oracle), `evals/heldout.yaml`, `evals/verify_sample.py` | Offline: 12/12 scenarios, report in `evals/reports/`. Live harness started but stopped when LLM credit ran out: no live results reported | 🟡 |
| S1 | Recommended: malformed-output recovery | `ask_structured` (json_schema, retry, optional fallback model); per-node recovery | `test_recommended_features.py` | ✅ |
| S2 | Recommended: parallel batches with `Send`, bounded | `fan_out_batches`; `max_concurrency` from `LLM_MAX_CONCURRENCY` | peak-concurrency test | ✅ |
| S3 | Optional plan-approval interrupt | `review_plan` + `route_after_plan`; UI form; `--approve-plan` | runner tests, UI test, harness scenario "plan edit" | ✅ |
| S4 | Web UI | `app.py` (Streamlit): pause/resume forms, live progress, tabs, charts, downloads | `test_phase8_ui.py`, `test_runner_and_ui.py` (AppTest) | ✅ |
| S5 | Deployment | `render.yaml` (Render Blueprint), `.streamlit/config.toml`, `secrets.toml.example`, `.python-version`, README §17 | `tests/unit/test_render_config.py`; live at https://talent-market-scout-t8fy.onrender.com (health check ok, 2026-12-13) | ✅ |
| S6 | Long-term preferences (Store) | Not implemented: there is no authenticated user identity to scope memory to | — | ⏸ |

## Open items
1. **R16:** done (both samples regenerated and verified).
2. **R18:** record the demo using `docs/DEMO_SCRIPT.md`, ideally after R16.
3. **R19 / R13:** optional live harness run (dev + held-out cases), which would also measure real-model injection resistance. Blocked on LLM credit.
