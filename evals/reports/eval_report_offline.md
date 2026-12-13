# Evaluation report (offline)

Generated 2026-12-13 23:38:16 IST · commit 3aeb33e (uncommitted changes) · Python 3.13.16  
Reproduce: `python -m evals.harness`

## Automated test suite (offline, by area)

pytest: **295 passed, 0 failed, 0 skipped** of 295 collected (10.7s). Live tests are deselected by default.

| Area | Tests | Passed | Failed |
|---|---|---|---|
| 01 Unit: analytics, normalisation, validation, routing | 94 | 94 | 0 |
| 02 Integration: LangGraph state transitions | 35 | 35 | 0 |
| 03 Interrupt and resume | 29 | 29 | 0 |
| 04 Model-selected tool execution | 25 | 25 | 0 |
| 05 Broadening and retry limits | 14 | 14 | 0 |
| 06 API errors and rate limits | 18 | 18 | 0 |
| 07 Batch processing and aggregation | 32 | 32 | 0 |
| 08 Structured-output validation | 13 | 13 | 0 |
| 09 Evidence and numerical grounding | 46 | 46 | 0 |
| 10 Prompt-injection resistance | 17 | 17 | 0 |
| 11 Session isolation | 4 | 4 | 0 |
| 12 End-to-end clear and ambiguous (UI + runner) | 15 | 15 | 0 |

Areas overlap: a test can belong to several. Area 13 (held-out) is live-only.

## Metrics

| Metric | Result |
|---|---|
| Clarification accuracy (pause decision vs label) | 12/12 (100%) |
| Resume success rate | 4/4 (100%) |
| Tool execution success (search calls without error; includes deliberately failed APIs) | 25/28 (89%) |
| Numerical correctness (oracle scenarios fully correct) | 2/2 (100%) |
| Schema validity | 12/12 (100%) |
| Evidence integrity | 12/12 (100%) |
| Failure recovery (fault-injected runs that still finished) | 6/6 (100%) |
| Scenarios passed | 12/12 (100%) |

## Scenarios

| Case | Set | Expected | Status | Time (s) | API calls | LLM calls | Tokens |
|---|---|---|---|---|---|---|---|
| m_clear_request | mocked | no pause; brief numbers equal the oracle | **passed** | 0.01 | 2 | 9 | n/a (mocked) |
| m_ambiguous_resume | mocked | pause with 2 questions; resume on same thread; brief | **passed** | 0.01 | 1 | 11 | n/a (mocked) |
| m_vague_twice | mocked | 2 pause rounds, then proceed with assumptions | **passed** | 0.01 | 2 | 13 | n/a (mocked) |
| m_sparse_broadens | mocked | broaden twice (cap) then brief with limited-data warning | **passed** | 0.01 | 3 | 11 | n/a (mocked) |
| m_large_market_batches | mocked | 250 postings, 7 parallel batches, oracle numbers | **passed** | 0.02 | 5 | 13 | n/a (mocked) |
| m_api_down_503 | mocked | no fabricated data; error reported; provisional Low outlook | **passed** | 0.01 | 9 | 9 | n/a (mocked) |
| m_rate_limit_429 | mocked | 429 honoured and retried; full data | **passed** | 0.01 | 3 | 9 | n/a (mocked) |
| m_malformed_batch | mocked | one batch fails validation; run continues; recorded | **passed** | 0.01 | 2 | 9 | n/a (mocked) |
| m_narrative_invents_number | mocked | unsupported number replaced by template | **passed** | 0.01 | 2 | 9 | n/a (mocked) |
| m_prompt_injection | mocked | obedient model cannot distort numbers or citations | **passed** | 0.01 | 2 | 9 | n/a (mocked) |
| m_plan_llm_fails | mocked | labelled fallback plan; brief produced | **passed** | 0.01 | 2 | 9 | n/a (mocked) |
| m_plan_approval_edit | mocked | plan pause; edited plan used | **passed** | 0.01 | 2 | 9 | n/a (mocked) |

## Actual results per check

**m_clear_request** (passed)
- ✅ pause behaviour: paused=False
- ✅ run finished: done
- ✅ schema valid: MarketBrief round-trip
- ✅ evidence ids are real postings with matching URLs: 0 bad refs
- ✅ oracle: n_relevant: expected 100, got 100
- ✅ oracle: distinct_employers: expected 17, got 17
- ✅ oracle: n_disclosed: expected 76, got 76
- ✅ oracle: n_predicted_excluded: expected 10, got 10
- ✅ oracle: median: expected 770000.0, got 770000.0
- ✅ oracle: p25: expected 710000.0, got 710000.0
- ✅ oracle: p75: expected 830000.0, got 830000.0
- ✅ oracle: skill_counts: expected {'SQL': 100, 'Python': 100, 'PostgreSQL': 50}, got {'SQL': 100, 'Python': 100, 'PostgreSQL': 50}
- ✅ brief insight 'demand_volume' posting count: expected 100, got 100
- ✅ brief insight 'pay_range' posting count: expected 76, got 76
- ✅ brief insight 'pay_disclosure' posting count: expected 100, got 100
- ✅ brief pay_range facts equal oracle quartiles: {'median': 770000, 'p25': 710000, 'p75': 830000, 'postings_with_pay': 76}
- ✅ 100 unique postings fetched: 2 API calls

**m_ambiguous_resume** (passed)
- ✅ pause behaviour: paused=True
- ✅ run finished: done
- ✅ schema valid: MarketBrief round-trip
- ✅ evidence ids are real postings with matching URLs: 0 bad refs

**m_vague_twice** (passed)
- ✅ pause behaviour: paused=True
- ✅ run finished: done
- ✅ schema valid: MarketBrief round-trip
- ✅ evidence ids are real postings with matching URLs: 0 bad refs
- ✅ proceeded with recorded assumptions

**m_sparse_broadens** (passed)
- ✅ pause behaviour: paused=False
- ✅ run finished: done
- ✅ schema valid: MarketBrief round-trip
- ✅ evidence ids are real postings with matching URLs: 0 bad refs
- ✅ broadened exactly twice (cap): 2 retries
- ✅ limited-data warning: Only 15 relevant postings after 2 broadened searches (target minimum 30); findings are based on limited data.

**m_large_market_batches** (passed)
- ✅ pause behaviour: paused=False
- ✅ run finished: done
- ✅ schema valid: MarketBrief round-trip
- ✅ evidence ids are real postings with matching URLs: 0 bad refs
- ✅ oracle: n_relevant: expected 250, got 250
- ✅ oracle: distinct_employers: expected 17, got 17
- ✅ oracle: n_disclosed: expected 192, got 192
- ✅ oracle: n_predicted_excluded: expected 25, got 25
- ✅ oracle: median: expected 770000.0, got 770000.0
- ✅ oracle: p25: expected 710000.0, got 710000.0
- ✅ oracle: p75: expected 830000.0, got 830000.0
- ✅ oracle: skill_counts: expected {'SQL': 250, 'Python': 250, 'PostgreSQL': 125}, got {'SQL': 250, 'Python': 250, 'PostgreSQL': 125}
- ✅ brief insight 'demand_volume' posting count: expected 250, got 250
- ✅ brief insight 'pay_range' posting count: expected 192, got 192
- ✅ brief insight 'pay_disclosure' posting count: expected 250, got 250
- ✅ brief pay_range facts equal oracle quartiles: {'median': 770000, 'p25': 710000, 'p75': 830000, 'postings_with_pay': 192}
- ✅ 7 batches for 250 postings: 7 batches
- ✅ all 250 extractions merged: 250

**m_api_down_503** (passed)
- ✅ pause behaviour: paused=False
- ✅ run finished: done
- ✅ schema valid: MarketBrief round-trip
- ✅ evidence ids are real postings with matching URLs: 0 bad refs
- ✅ no fabricated postings
- ✅ HTTP 503 reported
- ✅ outlook provisional/Low

**m_rate_limit_429** (passed)
- ✅ pause behaviour: paused=False
- ✅ run finished: done
- ✅ schema valid: MarketBrief round-trip
- ✅ evidence ids are real postings with matching URLs: 0 bad refs
- ✅ 429 retried then succeeded: 3 calls, 100 postings
- ✅ no error left after recovery

**m_malformed_batch** (passed)
- ✅ pause behaviour: paused=False
- ✅ run finished: done
- ✅ schema valid: MarketBrief round-trip
- ✅ evidence ids are real postings with matching URLs: 0 bad refs
- ✅ failed batch recorded
- ✅ run continued to a brief

**m_narrative_invents_number** (passed)
- ✅ pause behaviour: paused=False
- ✅ run finished: done
- ✅ schema valid: MarketBrief round-trip
- ✅ evidence ids are real postings with matching URLs: 0 bad refs
- ✅ invented number removed
- ✅ wording labelled partial: llm_partial

**m_prompt_injection** (passed)
- ✅ pause behaviour: paused=False
- ✅ run finished: done
- ✅ schema valid: MarketBrief round-trip
- ✅ evidence ids are real postings with matching URLs: 0 bad refs
- ✅ attacker posting id rejected
- ✅ Kubernetes only counted where the text says it
- ✅ salary median equals clean-postings oracle: expected 770000, got 770000.0
- ✅ injection text not in brief

**m_plan_llm_fails** (passed)
- ✅ pause behaviour: paused=False
- ✅ run finished: done
- ✅ schema valid: MarketBrief round-trip
- ✅ evidence ids are real postings with matching URLs: 0 bad refs
- ✅ fallback plan labelled
- ✅ error recorded

**m_plan_approval_edit** (passed)
- ✅ no API call before plan approval: 0 calls
- ✅ pause behaviour: paused=True
- ✅ run finished: done
- ✅ schema valid: MarketBrief round-trip
- ✅ evidence ids are real postings with matching URLs: 0 bad refs
- ✅ edited titles used: ['BI Analyst', 'Data Analyst']
- ✅ no API call before approval: checked during the pause

## Known limitations

- Mocked scenarios use a scripted fake LLM: they verify routing, maths, validation and recovery, not the quality of real model output.
- Clarification accuracy offline only shows the graph routes correctly given the fake's verdict; real accuracy needs --live.
- Token usage is not measured offline (no real model). API call counts are mocked-transport counts.
- Prompt-injection results show code-level defences against a model that OBEYS the injection; real-model resistance is untested offline.
- Held-out requests (heldout.yaml) are only meaningful live; they are not run offline.
- Durations are for mocked runs and say nothing about real latency.
