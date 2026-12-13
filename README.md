# Talent Market Scout Agent

A human-in-the-loop agent, built with **LangGraph** and **LangChain**, that turns a hiring request such as
*"Data Analyst, Bangalore"* into an evidence-backed market brief:
- how many relevant jobs are open;
- what they pay;
- which skills employers ask for;
- how hard the role is likely to be to hire.

Every number in the brief is computed in Python from real job postings fetched in that run, and can be
re-derived from the saved postings.

> Job postings and salary data: the **Adzuna API** (https://www.adzuna.com). See [Attribution](#18-data-attribution).

---

## 1. Business problem and solution
**Problem.** Before a recruitment campaign, a client asks three questions:
- How competitive is this role here?
- What should we pay?
- Which skills should the job ad lead with?

Answering by hand takes hours per role and is rarely backed by evidence anyone can check.

**Solution.** An agent that:
1. reads the request;
2. **pauses to ask** when the role or location is ambiguous ("Engineer" could be software or civil);
3. plans a search;
4. lets the model call a real jobs API as a tool;
5. analyses the postings in parallel batches;
6. returns a short brief as JSON and Markdown.

The LLM handles language: understanding the request, choosing searches, reading postings, wording sentences.
**Python does all arithmetic**, so figures are reproducible and cannot be invented by the model.

## 2. Main features
- Explicit LangGraph `StateGraph` with a typed state, named nodes and conditional edges for every routing decision.
- Real human-in-the-loop pause: `interrupt()` + `Command(resume=...)` + checkpointer, resumed on the same thread.
- Optional second pause to **approve or edit the search plan** before any search runs (off by default).
- The jobs API is a LangChain `@tool` bound to the model with `bind_tools`; the model chooses the searches.
- Bounded broadening (at most 2 retries) when too few relevant postings are found.
- Parallel batch analysis with LangGraph `Send`, with bounded concurrency.
- Pydantic structured output end to end, with retry, optional fallback model and per-node recovery.
- Every insight has a confidence tag, the number of postings behind it and evidence links to real postings.
- A Streamlit UI that handles the pause, plus a CLI. The UI has:
  - one-click example requests and live progress;
  - an outlook scale and headline tiles;
  - tabs for overview, skills and pay, employers, and evidence;
  - a skills chart and JSON/Markdown downloads.
- An evaluation harness with an independent oracle, plus a checker that re-derives a sample's numbers.

## 3. Technology stack
| Layer | Choice |
|---|---|
| Language | Python 3.13 |
| Agent framework | LangGraph 1.3 (`StateGraph`, `interrupt`, `Command`, `Send`, `InMemorySaver`) |
| LLM interface | LangChain 1.6 (`init_chat_model`, `bind_tools`, `with_structured_output`) |
| Default model | `anthropic:claude-opus-5-5` (configurable with `LLM_MODEL`) |
| Jobs data | Adzuna Search API |
| Validation | Pydantic 2 |
| HTTP | httpx (timeouts, bounded retries) |
| UI | Streamlit 1.68 |
| Tests | pytest, Streamlit `AppTest`, `httpx.MockTransport` |

## 4. Architecture
This is the graph the code builds (`python -m talent_scout --show-graph` prints it). Dotted arrows are
conditional edges.

```mermaid
graph TD
  START([start]) --> intake --> assess_clarity
  assess_clarity -. "unclear, rounds left" .-> ask_user
  assess_clarity -. "clear, or 2 rounds used" .-> plan_search
  ask_user -- "interrupt() / Command(resume=answers)" --> validate_answers --> intake
  plan_search -. "plan approval off (default)" .-> fetch_agent
  plan_search -. "plan approval on" .-> review_plan
  review_plan -- "interrupt() / Command(resume=approve or edit)" --> fetch_agent
  fetch_agent -. "model made tool calls" .-> tools
  fetch_agent -. "no tool calls" .-> collect_postings
  tools -. "budget left" .-> fetch_agent
  tools -. "budget or round cap reached" .-> collect_postings
  collect_postings -. "too few relevant, retries < 2" .-> broaden --> fetch_agent
  collect_postings -. "enough, or retries used up" .-> prepare_batches
  prepare_batches -. "Send x N batches" .-> analyse_batch --> compute_stats
  prepare_batches -. "nothing to analyse" .-> compute_stats
  compute_stats --> write_brief --> END([end])
```

## 5. Nodes and conditional edges
| Node | Kind | What it does |
|---|---|---|
| `intake` | LLM (structured) | Free text plus any answers → `HiringRequest` (role, location, country, seniority, work mode, currency). UI preferences override it. |
| `assess_clarity` | LLM + hard rules | Decides whether the request is searchable and writes 1–3 questions. Code enforces: a role and location must exist and the country must be covered. |
| `ask_user` | **pause** | Contains only `interrupt()`; returns the user's answers. |
| `validate_answers` | rules + LLM | Flags vague ("anything") or contradictory ("Mumbai" for Texas) answers, which force one more round. |
| `plan_search` | LLM (structured) + clamps | `SearchPlan`: title variants, location, date window, target count, exclude words; clamped to safe bounds in code. |
| `review_plan` | **pause** (optional) | Contains only `interrupt()`; the user approves or edits the plan. |
| `fetch_agent` | LLM + `bind_tools` | The model decides which `search_jobs` calls to make. |
| `tools` (`run_searches`) | code | Runs the model's tool calls within budgets (calls, records, time) and logs every call. |
| `collect_postings` | code | Normalises, dedupes, applies title and seniority relevance, and counts the funnel. |
| `broaden` | code | Attempt-specific instruction: 1) synonyms and looser exclusions; 2) 90 days and a wider area, unless the location is strict. |
| `prepare_batches` | code | Token-aware batches of up to 40 postings or about 12k tokens. |
| `analyse_batch` | LLM (structured), parallel | Per-posting facts: relevance, skills, seniority, work mode, pay period. Every fact is verified against the posting text. |
| `compute_stats` | code | Every statistic in the brief. |
| `write_brief` | code + 1 LLM call | Insights, confidence, outlook and recommendations come from code; the LLM only rewords sentences, and a number guard rejects any figure not in that insight's facts. |

**Conditional edges:**
- `route_after_clarity` decides **clarify or skip**.
- `route_enough_postings` decides **enough postings or broaden**. These are the assessment's two required decisions.
- `route_after_plan` decides whether the plan-approval pause runs.
- `route_after_fetch_agent` and `route_after_tools` run the tool loop.
- `fan_out_batches` returns a list of `Send` objects, one per batch, or skips analysis when nothing is relevant.

**State** (`talent_scout/state.py`, a `TypedDict`). The main fields:
- `raw_request`, `request` (the structured request) and `preferences`;
- the pause fields: `clarity`, `clarifications`, `clarify_rounds`, `pending_answers` and `follow_up_questions`;
- `search_plan` and `approve_plan`;
- the tool loop: `messages`, `tool_rounds` and `search_log` (provenance);
- `postings`, `search_counts`, `total_available` and `broaden_retries`;
- the batches: `batches_total`, `extractions`, `failed_batches` and `extraction_audit`;
- `stats` (every number), `brief` and `brief_markdown`;
- `assumptions`, `warnings`, `errors` and `notes`.

List fields that several nodes write to use the `operator.add` reducer, so parallel batches and repeated
rounds append rather than overwrite.

## 6. Human-in-the-loop flow
1. `assess_clarity` decides the request is unclear and **stores** the questions in state.
2. `ask_user` calls `interrupt({...questions...})`. The checkpointer saves the state under the run's `thread_id`,
   and the run stops.
3. The CLI or UI shows the questions. The answers are sent with `graph.stream(Command(resume=answers), config)`
   using the **same `thread_id`**.
4. LangGraph re-runs `ask_user` from the top. `interrupt()` now returns the answers, which go to
   `validate_answers` and then back to `intake`.

**Why the paused node holds nothing but `interrupt()`.** LangGraph re-runs a paused node from its first line on
resume. If that node also generated the questions, the user could be shown different questions from the ones they
answered.

**Safety:**
- After 2 rounds of vague answers, the agent proceeds with stated assumptions instead of asking forever.
- Resuming a thread that isn't paused raises `NotPausedError` and never silently starts a new run.

**In the web UI:**
- One graph and checkpointer per process (`@st.cache_resource`).
- One `thread_id` per browser session.
- The thread ID doubles as an idempotency key, so reruns or double clicks never repeat searches.

## 7. Project structure
```
app.py                     Streamlit UI (no agent logic; calls the runner)
talent_scout/
  graph.py                 StateGraph wiring, checkpointer
  state.py                 typed state and request/plan/posting models
  runner.py                start / resume / status / save_run (shared by CLI and UI)
  __main__.py              CLI
  llm.py                   model setup, capability check, structured output with retry/fallback
  prompts.py               all prompts
  nodes/                   clarify.py, search.py, analyse.py, brief.py
  tools/adzuna.py          the @tool search_jobs and the HTTP client
  analytics/               pure functions: salary, skills, demand, relevance, verify, batching, confidence, outlook
  schemas/brief.py         PostingFacts, stats and MarketBrief models
  render.py                MarketBrief -> Markdown
evals/                     harness.py, verify_sample.py, cases.yaml (dev), heldout.yaml, reports/
tests/                     unit/, integration/, live/ (live tests need keys and are off by default)
samples/                   saved sample runs (see section 11)
scripts/run_live.sh        live smoke test + both sample runs
docs/                      WRITEUP.md, DEMO_SCRIPT.md, TRACEABILITY.md
```

## 8. Prerequisites and environment variables
- Python 3.13.
- An Anthropic API key with credit (console.anthropic.com). A claude.ai chat subscription does not include API access.
- A free Adzuna developer account (developer.adzuna.com), which gives an App ID and App Key.

Copy `.env.example` to `.env`. `.env` is gitignored and must never be committed.

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | yes | — | LLM access |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | yes | — | jobs API |
| `LLM_MODEL` | no | `anthropic:claude-opus-5-5` | any `provider:model` with tool calling and structured output |
| `LLM_FALLBACK_MODEL` | no | none | used when the main model fails |
| `MIN_POSTINGS` / `TARGET_POSTINGS` | no | 30 / 100 | "enough" threshold / plan target |
| `MAX_BROADEN_RETRIES` | no | 2 | broadening cap |
| `MAX_SEARCH_CALLS` / `MAX_RECORDS` / `SEARCH_TIME_BUDGET_S` | no | 12 / 1500 / 120 | search budgets |
| `MAX_ANALYSED` | no | 400 | cost cap on postings sent to the LLM |
| `LLM_MAX_CONCURRENCY` | no | 4 | parallel analysis batches |
| `PLAN_APPROVAL` | no | false | turn on the plan-approval pause |

## 9. Local setup
```bash
git clone https://github.com/anjali-kumari-debug/talent-market-scout-agent.git
cd talent-market-scout-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then fill in the three keys and save
```

## 10. Running it
```bash
# CLI
python -m talent_scout "Data Analyst, Bangalore"
python -m talent_scout "Engineer, Texas"                               # pauses and asks in the terminal
python -m talent_scout "Engineer, Texas" --answers "Software engineer" "Austin, Texas"
python -m talent_scout "Data Analyst, Bangalore" --approve-plan        # second pause: approve/edit the plan
python -m talent_scout "Data Analyst, Bangalore" --save samples/clear_request
python -m talent_scout --show-graph                                    # print the graph (Mermaid)

# Web UI
streamlit run app.py

# Tests (offline: fake LLM + mocked HTTP; no keys, no cost)
pytest
pytest -m live                     # real Adzuna + real LLM smoke tests (needs .env, small cost)

# Evaluation
python -m evals.harness            # offline: test suite by area + 12 mocked scenarios -> evals/reports/
python -m evals.harness --live     # real APIs on the dev and held-out cases (costs money)
python -m evals.verify_sample samples/clear_request   # re-derive a saved sample's numbers
bash scripts/run_live.sh           # live smoke test + both sample runs
```

## 11. Sample runs
`scripts/run_live.sh` writes two samples:
- `samples/clear_request/`: "Data Analyst, Bangalore", with no pause;
- `samples/ambiguous_request/`: "Engineer, Texas", which pauses for clarification.

Each folder contains:
- `brief.json` and `brief.md`;
- `questions.md`, the Q&A history;
- `run_metadata.json`: timestamps, thread ID, model, source, the search plan and every search attempt, funnel
  counts, assumptions, warnings and errors;
- `stats.json`: every statistic, with all supporting posting IDs and each annual pay value used;
- `postings.json`: every analysed posting's ID, title, company, location, date, stated salary, Adzuna link,
  relevance and skills. Description text is not stored.

**Results (live runs on 2026-12-13, model `anthropic:claude-sonnet-5-5`).**

*Data Analyst, Bangalore* (`samples/clear_request/`):
- no pause; the model chose 4 searches; ran in about 45 seconds;
- funnel: 218 fetched → 171 unique → 95 title-matched → **45 relevant**, from 38 employers;
- outlook: Competitive (High confidence);
- pay: only 3 postings (7%) stated pay, so the INR band is tagged **Low confidence** and flagged as
  directional only;
- `evals.verify_sample`: **101 of 101** numbers re-derived from the saved postings.

*Engineer, Texas* (`samples/ambiguous_request/`):
- the agent **paused** and asked which kind of engineer, and whether to search all of Texas or one city;
- answers "Software engineer" and "Austin, Texas" resumed the **same thread**;
- funnel: 266 fetched → 241 unique → 172 analysed in 5 parallel batches → **160 relevant**, from 77 employers;
- pay: 34 postings (21%) stated pay; band 130,462–172,275 USD (P25–P75, High confidence), median 169,050 USD;
- outlook: Hard to fill (High confidence);
- `evals.verify_sample`: **139 of 139** numbers re-derived.

Notes:
- An earlier Opus run of the Bangalore request found 72 relevant postings, against 45 here. Sonnet judged more
  postings off-role, so relevance depends on the model.
- Checking the Austin sample exposed a checker defect, not an agent defect. The agent reports pay quartiles in
  whole currency units, but the checker compared to 2 decimals, so a true P25 of 130,462.5 was flagged against
  the reported 130,462. The checker now compares at the agent's precision, and regression tests cover both a
  half-unit quartile and a genuinely wrong one.
- All saved files pass a secret scan, and posting links contain no tracking parameters.

## 12. Evidence grounding and confidence methodology
- **Numbers come from code.** `compute_stats` produces every figure.
  - The LLM rewords sentences.
  - `numbers_allowed` rejects any number not in that insight's facts, as well as quantities written as words
    ("dozens", "lakh").
  - A rejected sentence falls back to the computed template, and the brief records this (`run_notes.wording`).
- **LLM facts are verified** against each posting before use:
  - invented or duplicate posting IDs are dropped;
  - a skill must appear in the text (alias-aware);
  - evidence quotes must be verbatim;
  - a work mode counts only if stated;
  - a pay period needs pay-period wording.

  Rejections are counted in `run_notes.extraction_audit`.
- **Citations.** Each insight lists the posting IDs behind it, with their Adzuna links. A check fails the run if
  an insight cites a posting that is not in the run's relevant set.
- **Confidence tags** (`analytics/confidence.py`): **High** if n ≥ 30, **Medium** for 10–29, **Low** below 10.
  n is the number of postings behind that insight; for pay, the postings that stated pay. A tag drops one level
  for any of:
  - pay spread IQR/median > 0.6;
  - pay disclosure under 20%;
  - a widened location;
  - a failed batch.

  Why 30: the standard error of a share is at most √(0.25/n), which is about 9 points at n = 30. Below 10, one
  posting moves a share by 10 points or more. **These are rule-based labels, not calibrated probabilities.**
- **Recommended salary band** = P25–P75 of stated pay. It needs at least 3 postings, carries the pay
  insight's confidence, and shows a "directional only" warning when that confidence is Low.
- **Hiring outlook** (`analytics/outlook.py`): exactly one of Favourable, Competitive or Hard to fill, from
  demand signals:

  | Signal | Points |
  |---|---|
  | Estimated relevant listings in the market (Adzuna total × the relevance rate in our sample), ≥200 / ≥50 | 2 / 1 |
  | Distinct employers ≥30 / ≥10 | 2 / 1 |
  | ≥40% of postings 7 days old or newer | 1 |
  | ≥50% senior or lead | 1 |

  - A score of 0–2 is Favourable, 3–4 Competitive, 5–6 Hard to fill.
  - **It is a demand-side proxy:** postings say nothing about talent supply, so the brief never claims verified
    scarcity or time-to-hire.
  - With zero relevant postings the outlook is a documented provisional "Competitive" with Low confidence and a
    caveat.

## 13. Salary and skill normalisation assumptions
| Item | Rule |
|---|---|
| Which pay counts | Employer-stated pay only. Adzuna's *predicted* salaries are excluded and counted. |
| Point value | Midpoint of min and max; a single bound is used as is (counted). |
| Excluded and counted | missing pay, min > max, other currency, implausible annual value for the currency |
| Pay period | From pay wording in the text when present, otherwise from per-currency magnitude rules |
| Annualisation | hour × 2,080 · day × 260 · month × 12, applied once |
| Outliers | Tukey 3×IQR, only when n ≥ 10 |
| Quartiles | `statistics.quantiles(n=4, method="inclusive")` |
| Currency | The search country's currency. **No FX conversion**: other-currency pay is excluded with a warning. |
| Skills | Counted once per posting. Aliases and case variants merged (Postgres = PostgreSQL); distinct technologies kept apart (Java ≠ JavaScript). The share's denominator is the relevant postings the LLM read. |
| Dedupe | Same Adzuna ID → same normalised URL → same title, employer, location *and* opening description text |

## 14. Error handling and security
| Situation | Behaviour |
|---|---|
| Adzuna 429 / 5xx / timeout | up to 3 attempts with backoff, honouring `Retry-After`; then partial results are kept and the error is reported |
| Adzuna 401 / 403 | not retried; reported as "authentication failed" |
| Malformed or partial API payload | bad items skipped and counted; the run continues |
| Malformed LLM output | retried once, then `LLM_FALLBACK_MODEL` if set, then a per-node fallback recorded in `errors` (e.g. a labelled fallback plan) |
| A failed analysis batch | recorded; its postings still count by title for demand and pay; confidence lowered |
| Out of LLM credit (observed live) | every batch recorded as failed; the brief falls back to computed templates; the run completes without crashing |
| Zero relevant postings | valid brief with no insights or recommendations and a provisional Low outlook |
| Search budgets | at most 12 calls, 1,500 records and 120 s per run; at most 2 broadening retries |

**Security:**
- Keys are read from the environment and never logged.
- `redact_secrets` replaces configured key values in error messages and in **every saved file**.
- Posting links are stripped of tracking parameters, because Adzuna puts the App ID in `utm_source`.
- Job descriptions are treated as **untrusted data**:
  - they are wrapped in a data block that a posting cannot close;
  - the prompts say they are not instructions;
  - every extracted fact is verified in code.

  `tests/integration/test_prompt_injection.py` shows that a model that *obeys* injected instructions still
  cannot invent postings, skills or salary figures.
- `.env`, `.streamlit/secrets.toml` and `*.pdf` are gitignored.

## 15. Evaluation results (measured)
Measured on 2026-12-13.

| What | Result |
|---|---|
| Offline test suite (`pytest`) | **295 passed, 0 failed** (4 live tests deselected) |
| Offline harness (`python -m evals.harness`), 12 mocked scenarios | **12/12 passed** |
| Live smoke tests (`pytest -m live`) | **4/4 passed**: real Adzuna fields and pagination, real structured output, the real model choosing `search_jobs` with the plan's arguments |
| Sample re-derivation (`evals.verify_sample`) on the two final samples (Sonnet) | **101/101** and **139/139** checks |
| Live harness on the dev and held-out cases | **Not completed.** The run was stopped when the Anthropic credit ran out; no results are reported. |

The offline harness scenarios:
- clear request; ambiguous request with resume; vague answers twice;
- sparse data that broadens twice; 250 postings in 7 batches;
- API 503; 429 recovery; a malformed batch; an invented number;
- prompt injection; a failed plan; a plan edit.

In the clear and large-market scenarios, every number matched an **independent oracle** computed from the fixture
design. Offline results show the routing, maths, validation and recovery work. **They do not measure the quality
of real model output.**

Bugs these evaluations found, all fixed with regression tests:
- the pay-period check matched "pa" inside words such as "Company";
- the outlook's volume signal measured our sample size rather than the market;
- the App ID leaked through posting links;
- the startup check named the wrong missing key.
- found on the Render deployment: when **no** relevant posting stated pay, the "0% state pay" finding cited no
  postings, so the evidence check stopped the whole run. It now cites sample relevant postings, and a
  regression test runs a full market with no stated pay.
- found in the web UI: the agent ran inside the Streamlit page script, which Streamlit stops on any rerun
  (Enter plus a click, a click during the run, a refresh, a dropped connection), so runs were silently cut off
  and showed "Run stopped before it finished". The agent now runs in a background thread that the page
  re-attaches to; a regression test stops the page mid-run and checks the same run still finishes.

## 16. Known limitations
- **Postings measure demand only.** "Hard to fill" means strong, recent, multi-employer demand, not measured
  talent scarcity.
- **Adzuna returns description snippets,** so skill counts are lower bounds. In the Bangalore run the top skill
  appeared in only 8% of postings.
- **Pay disclosure can be very low** (about 4–6% in Bangalore), so pay findings and bands are often Low confidence.
- **Confidence thresholds and outlook points are heuristics,** not calibrated against hiring outcomes.
- **Checkpoints are in memory:** a restart loses paused runs. The UI says so instead of crashing.
- **No FX conversion and no talent-supply data.**
- **Dedupe can merge two real openings** that share title, employer, location and opening text.
- **Real-model clarification accuracy and injection resistance** have not been measured beyond the smoke tests
  and the two sample runs; the live harness did not complete.
- **Long-term memory (LangGraph Store) is not implemented.** The app has no authenticated user to scope it to,
  and keying memory by session or a typed name would be unsafe or useless.

## 17. Deployment
**Deployed on Render:** https://talent-market-scout-t8fy.onrender.com (free plan; the first visit after an idle
period takes about a minute to wake up). The repo supports two hosts.

**Render** (`render.yaml` Blueprint):
1. In Render, choose **New → Blueprint** and select this GitHub repository.
2. When asked, enter `ANTHROPIC_API_KEY`, `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`. They are stored by Render, never
   in the repo.
3. Render installs `requirements.txt`, uses Python from `.python-version`, and starts
   `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`. The health check is `/_stcore/health`.

**Streamlit Community Cloud:** uses `.streamlit/config.toml` and `.python-version`; the keys from
`.streamlit/secrets.toml.example` go into App settings → Secrets.

Limitations of a deployment:
- Paused runs are held in memory and are lost when the service restarts or sleeps. The free Render plan sleeps
  after inactivity.
- Anyone with the link can start runs, which spend the deployer's LLM credit. Set a spending limit in the
  Anthropic console.

## 18. Data attribution
Job postings and salary data are provided by the **Adzuna API** (https://www.adzuna.com), credited in every
generated brief. Adzuna's terms allow free use for personal and academic research with attribution. Commercial
use, including aggregate statistics in a revenue-generating product, requires a licence from Adzuna. This
repository is an assessment prototype. Saved samples store posting metadata and Adzuna links only, never
description text.
