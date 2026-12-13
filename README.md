# Talent Market Scout Agent

A human-in-the-loop **LangGraph** agent that turns a hiring request such as *"Data Analyst, Bangalore"* into a
short, evidence-backed **talent market brief**. The brief says how many jobs are open, what they pay, which skills
employers want, and how hard the role will be to hire. It is built from live job postings (Adzuna).

**Design rule: the LLM reads and writes words; Python computes every number.** Every figure in the brief is
calculated in code from real postings and carries the count (and sample posting ids) behind it.

## What it does

1. **Intake:** parses the request into a typed `HiringRequest` (role, location, country, seniority, work mode, currency).
2. **Clarify (human-in-the-loop):** if the request is ambiguous ("Engineer", "Texas"), the graph **pauses** with
   `interrupt()`, shows 1–3 targeted questions, and resumes on the same thread with `Command(resume=answers)`.
3. **Plan and gather:** the LLM drafts a search plan, then **chooses its own tool calls** to the Adzuna `@tool`.
   Postings are normalised and deduplicated. If too few are relevant, the search is broadened, **at most twice**.
4. **Analyse:** postings are split into token-aware batches that run **in parallel** (`Send`). The LLM extracts
   per-posting facts (relevance, skills, seniority, work mode, pay period). Code then computes demand, pay and
   skill statistics over all postings together.
5. **Brief:** a Pydantic `MarketBrief` (JSON) plus Markdown, with a summary, insights (each with a confidence tag and
   posting count), recommendations, the hiring outlook and run notes.

## Graph

```mermaid
graph TD
  START([start]) --> intake --> assess_clarity
  assess_clarity -. "unclear & rounds left" .-> ask_user
  ask_user -- "Command(resume=answers)" --> validate_answers
  validate_answers --> intake
  assess_clarity -. "clear, or rounds used up" .-> plan_search
  plan_search -. "approval off (default)" .-> fetch_agent
  plan_search -. "approval on" .-> review_plan
  review_plan -- "Command(resume=approve or edit)" --> fetch_agent
  fetch_agent -. "tool calls" .-> tools
  tools -. "round cap not hit" .-> fetch_agent
  tools -. "round cap hit" .-> collect_postings
  fetch_agent -. "done" .-> collect_postings
  collect_postings -. "too few relevant & retries < 2" .-> broaden --> fetch_agent
  collect_postings -. "enough, or retries used up" .-> prepare_batches
  prepare_batches -. "Send × N batches" .-> analyse_batch --> compute_stats
  prepare_batches -. "nothing to analyse" .-> compute_stats
  compute_stats --> write_brief --> END([end])
```

The two required decisions are conditional edges: `route_after_clarity` (clarify or skip) and
`route_enough_postings` (enough postings, or broaden and fetch again). Print the live graph with
`python -m talent_scout --show-graph`.

## Setup

Requires Python 3.10+.

```bash
git clone <this repo> && cd Talent-Scout-ai
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # add ANTHROPIC_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY
```

- **Adzuna** keys are free: <https://developer.adzuna.com>.
- **LLM provider** is configurable with `LLM_MODEL="provider:model"` (default `anthropic:claude-opus-5-5`). Any
  LangChain chat model works if it supports tool calling and structured output. The app checks the model's
  capability profile at startup and refuses models that lack either. For other providers, install their package
  (e.g. `langchain-openai`) and set that provider's key.

## Run

```bash
python -m talent_scout "Data Analyst, Bangalore"                     # clear: goes straight through
python -m talent_scout "Engineer, Texas"                             # ambiguous: pauses and asks you
python -m talent_scout "Engineer, Texas" --answers "Software" "Austin" --save samples/ambiguous_engineer_texas
streamlit run app.py                                                 # web UI (handles the pause)
```

## Tests and evaluation

**Evaluation harness:** `python -m evals.harness` (offline, no keys) or `python -m evals.harness --live`
(real APIs, costs money). It writes `evals/reports/eval_report_<mode>.md` and `.json`:
- the pytest suite grouped into 12 areas;
- 12 deterministic mocked scenarios, whose numbers are checked against an independent oracle computed
  from the fixture design;
- metrics: clarification accuracy, resume success, tool success, numerical correctness, schema validity,
  evidence integrity, failure recovery;
- API calls, LLM calls, duration, and token usage (live only).

`evals/heldout.yaml` holds requests that were frozen before any run and never used to tune prompts.
Offline results prove the plumbing, not real-model quality.


```bash
pytest               # 53 offline tests: fake LLM + fake HTTP, no keys, no cost (~1 s)
pytest -m live       # smoke tests against the real Adzuna API and LLM (needs .env)
python -m evals.run_evals   # 10 live agent cases scored against invariants -> evals/results.md
```

- **Unit tests:** salary normalisation, skills, relevance, batching, confidence, outlook, number guard, Adzuna tool.
- **Integration tests:** run the whole graph, covering:
  - pause and resume, and vague answers;
  - the broaden limit;
  - more than 200 postings, batched with `Send`;
  - a failed batch, an API outage, and an invented number;
  - the Streamlit UI driven headlessly.
- **Evals** (`evals/cases.yaml`): clear and ambiguous requests, a missing location, a niche role in a small
  location, a very large market, an unsupported country, and vague answers. Each finished brief must pass
  `evals/invariants.py`:
  - a 2–3 sentence summary and exactly one outlook;
  - every insight has n > 0 and a confidence tag;
  - statement numbers trace to their facts, and the brief's numbers equal the recomputed statistics;
  - the currency matches the country.

## Design decisions

### State (`talent_scout/state.py`)
| Field | Written by | Read by | Why it exists |
|---|---|---|---|
| `raw_request`, `request` | caller, `intake` | most nodes | the request as typed and as structured fields |
| `clarity`, `clarifications`, `clarify_rounds`, `pending_answers`, `follow_up_questions` | `assess_clarity`, `ask_user`, `validate_answers` | routing, `intake`, brief | the pause: questions, raw answers, checked answers (appended, with vague/contradictory status), follow-ups, round cap |
| `search_plan` | `plan_search` | fetch, relevance, brief | titles, location, date window, target count |
| `messages`, `tool_rounds` | fetch nodes, `ToolNode` | `fetch_agent`, routing | the model ↔ tool conversation and its cost cap |
| `postings`, `total_available`, `broaden_retries` | `collect_postings`, `broaden` | routing, analysis | unique postings, Adzuna's count, retry counter |
| `batches_total`, `extractions`, `failed_batches` | `prepare_batches`, `analyse_batch` | `compute_stats` | parallel batch results, merged by `operator.add` |
| `stats` | `compute_stats` | `write_brief` | **every number in the brief** |
| `brief`, `brief_markdown` | `write_brief` | CLI / UI | the output |
| `assumptions`, `notes`, `warnings`, `errors` | many | brief run notes (`notes` = progress log only) | appended lists, never overwritten |

### Human-in-the-loop
- `ask_user` contains **only** `interrupt()`. On resume LangGraph re-runs the paused node from the top, so the
  questions are generated in the previous node (`assess_clarity`) and stored in state. Otherwise a re-run could
  ask different questions from the ones the user answered.
- The `InMemorySaver` checkpointer stores state per `thread_id`. The CLI and UI resume with the same thread id.
  Our Pydantic types are registered with the checkpoint serializer.
- If answers are still vague after two rounds, the agent proceeds with stated defaults and records them as
  assumptions, instead of asking forever.

### Relevance and dedupe
- **Dedupe:** by Adzuna id, then by normalised title + company + location, because the same job is posted on
  several boards.
- **Stage 1 relevance (code, drives the "enough?" decision):** the title must contain the plan title's head noun
  (*analyst*, *engineer*) and more than half its words, so "Data Entry Clerk" and "Financial Analyst" don't count
  as "Data Analyst".
- **Stage 2 relevance (LLM):** a per-posting judgement during analysis. Statistics use only stage-2-relevant
  postings.

### Pay statistics (`analytics/salary.py`)
- **Only employer-stated pay.** Adzuna *predicts* salaries for postings that don't state one (`salary_is_predicted`).
  Those are excluded, and the brief reports how many were excluded.
- **Point value:** the midpoint of the posted min and max.
- **Period:** taken from the posting text if stated ("per hour"), otherwise from magnitude rules per currency.
- **Annualised:** hourly × 2080, daily × 260, monthly × 12.
- **Outliers:** Tukey 3×IQR, applied when n ≥ 10.
- **Reported:** P25 / median / P75, in the search country's currency, annual.

### Confidence thresholds (`analytics/confidence.py`)
| Tag | Rule (n = postings behind the insight) |
|---|---|
| High | n ≥ 30 and consistent evidence |
| Medium | 10 ≤ n < 30, or n ≥ 30 with a caveat |
| Low | n < 10 |

Caveats that drop a tag one level:
- pay spread is wide (IQR/median > 0.6);
- under 20% of postings disclose pay;
- the location had to be widened;
- an analysis batch failed.

**Why 30 and 10:** the standard error of a share is at most √(0.25/n). At n = 30 that is about 9 percentage
points. Below 10, a single posting moves a share by 10 points or more.

### Hiring outlook (`analytics/outlook.py`)
Scored from observable demand signals:

| Signal | Points |
|---|---|
| Relevant postings: ≥200 / ≥50 | 2 / 1 |
| Distinct employers: ≥30 / ≥10 | 2 / 1 |
| ≥40% of postings are 7 days old or newer | 1 |
| ≥50% of roles are senior or lead | 1 |

A score of 0–2 is **Favourable**, 3–4 **Competitive**, 5–6 **Hard to fill**. With zero relevant postings the
rating is a documented **provisional "Competitive"** with **Low** confidence and a caveat that no meaningful
conclusion can be drawn (the neutral middle value; no evidence is not the same as an easy market). With 1–9
postings, or a widened location / failed batches, the outlook confidence drops and a caveat is shown.
Confidence tags are rule-based heuristics, **not calibrated probabilities**. The brief never claims verified
talent scarcity or time-to-hire. Job postings measure demand only:
there is no talent-supply data, so every brief states that the outlook is a demand-side proxy.

### Number-traceability guard
The LLM rewrites insight sentences for readability. Every number in a rewritten sentence must match a number in
that insight's computed facts. If it doesn't, the plain computed sentence is kept and the run notes say so.
- Label phrases ("P25", "middle 50%", "last 7 days", "top 5") and names with digits ("AWS S3", "3M") are
  removed before checking; they are not statistics.
- Quantities written as words ("twelve", "dozens", "lakh") are rejected, because they can't be checked.
- No bare number is allowed by default (an earlier version allowed 25/30/50/75, which let "25% ask for SQL" through).

### Error handling
| Failure | Behaviour |
|---|---|
| Adzuna 429, 5xx or timeout | retried with backoff, then partial results are kept and the error is noted |
| Adzuna 401 or 400 | fails fast and the error is reported |
| Unsupported country | the agent asks the user for a supported location |
| Malformed LLM output | retried, then the optional fallback model is used |
| A failed analysis batch | skipped, with confidence lowered |
| Zero postings | a valid "insufficient data" brief, never a crash |

### Deterministic analytics: formulas and denominators
| Metric | Formula | Denominator / notes |
|---|---|---|
| Relevant postings | count after dedupe + relevance | the fetched sample, not Adzuna's total |
| Provider total | max `count` over the ORIGINAL title searches | never summed (title variants overlap); broadened searches ignored |
| Recency shares | postings ≤7 d, 8–30 d, >30 d | `n_dated` (postings with a valid date) |
| Employer share | postings of that employer / relevant | names grouped by dropping only legal forms (Ltd, Pvt, Inc…) |
| Pay point | (min + max) / 2; single bound used as is | predicted, missing, min > max, other-currency, implausible: excluded and counted |
| Annualisation | hour × 2,080 · day × 260 · month × 12 | period from a plausible text hint, else size rules; applied once |
| Q1 / median / Q3 | `statistics.quantiles(n=4, method="inclusive")` | `n_disclosed` usable salaries, after Tukey 3×IQR when n ≥ 10 |
| Disclosure rate | n_disclosed / n_relevant | |
| Skill share | postings mentioning the skill / postings the LLM read | each skill once per posting; aliases merged (Postgres → PostgreSQL), distinct tech kept (Java ≠ JavaScript) |

No currency conversion is done: no verified exchange-rate source is used, so pay in another currency is excluded
with a warning rather than converted with a guessed rate.

### Batched extraction: verified, merged per posting
- Batches close at ~12k estimated tokens or 40 postings (never more than 200), and run in parallel with `Send`,
  at most `LLM_MAX_CONCURRENCY=4` at a time.
- Every LLM fact is checked against its posting before use: invented or duplicate posting ids are rejected,
  skills must appear in the text (alias-aware), evidence quotes must be verbatim, a work mode counts only if
  stated, a pay period needs pay-period wording. Postings the model skipped are re-asked once.
- What was rejected is counted in the brief's run notes (`extraction_audit`).
- Metrics are computed once from all postings after merging; batch-level medians or shares are never averaged.

### Search quality: dedupe, relevance, broadening
- **Dedupe** (first copy wins): same source id → same normalised URL (tracking parameters ignored) → same
  title + employer + location **and** the same opening description text. Without an employer or description
  two postings are never merged, so two real openings at one employer are kept.
- **Relevance, stage 1 (code):** the title must fit a planned or searched title, and must not contradict a
  requested seniority ("Intern" for a senior request). **Stage 2 (LLM):** judges every analysed posting.
- **Thresholds (design choices, configurable):** `MIN_POSTINGS=30` relevant postings is "enough" (it matches the
  High-confidence threshold); the plan aims for `TARGET_POSTINGS=100`.
- **Broadening, at most 2 retries:** 1) title synonyms and looser keyword exclusions, same place and dates;
  2) 90-day window, plus a wider area only if the user did not insist on the place. Country, role family and
  seniority are never relaxed. HTTP retries (3 per page) are separate and never count as broadening.
- **Funnel in every brief:** fetched → duplicates → off-role → wrong seniority → judged irrelevant by the LLM.
- **Zero postings:** provisional Low-confidence "Competitive" outlook with a caveat, no insights and no recommendations.

### Web UI and execution state
The Streamlit app (`app.py`) holds no agent logic: it calls `talent_scout/runner.py`, which drives the graph.
- One compiled graph and `InMemorySaver` are cached per server process (`@st.cache_resource`).
- Each browser session gets its own `thread_id` in `st.session_state`. Sessions never share runs.
- The `thread_id` is created before a run starts and is used as an idempotency key. A thread that already
  has checkpoints is never started again, and a per-thread lock refuses concurrent runs. Reruns or double
  clicks therefore never repeat job searches.
- After every rerun the screen is rebuilt from the checkpointer (`Runner.status`). A run that stopped between
  nodes can be continued from its last checkpoint (`graph.stream(None, ...)`), without re-running finished nodes.
- Clarification answers are sent with `Command(resume=answers)` on the same thread.
- Optional currency, seniority and work-mode choices are typed `Preferences` in graph state; `intake` applies them.

### Recommended and stretch features
- **Malformed-output recovery.** `ask_structured` retries once (`.with_retry`), then uses `LLM_FALLBACK_MODEL`
  if set. If a node still fails, it recovers in a documented way and records the error in the brief:
  - `intake` asks the user for role and location;
  - `assess_clarity` uses the hard rules only;
  - `plan_search` builds a labelled plan from the parsed request;
  - `fetch_agent` stops searching (it never invents tool calls);
  - an analysis batch is marked failed;
  - the brief wording falls back to templates.
- **Parallel batches.** `Send` fans out one `analyse_batch` per batch. `LLM_MAX_CONCURRENCY` (LangGraph
  `max_concurrency`) bounds how many run at once. A test checks that the peak is exactly the limit.
- **Optional plan approval.** Off by default, so a clear request runs without a pause. Turn it on per run
  (UI checkbox, `--approve-plan`) or globally (`PLAN_APPROVAL=true`). `review_plan` holds only `interrupt()`.
  Resume with `{"action": "approve"}` or `{"action": "edit", "plan": {...}}`. Only titles, location, date window,
  target and exclude words can be edited. Edits are validated by `SearchPlan` and clamped like an LLM plan. An
  invalid edit keeps the original plan and adds a warning.
- **Long-term preferences (LangGraph Store): not implemented, on purpose.** Memory must be scoped to the right
  user, but the app has no authenticated user identity. Keying memory by browser session would forget it on
  reload; keying it by a typed name would let anyone read or overwrite another person's saved values. It needs
  real sign-in first (e.g. Streamlit's OIDC `st.login`), then an `InMemoryStore`/Postgres store keyed by
  `("preferences", user_id)`, written only after the user approves.

### Deployment (Streamlit Community Cloud)
1. Push the repo (keys are never committed: `.env` and `.streamlit/secrets.toml` are gitignored).
2. Create the app with `app.py` as the entry point and Python 3.13 (`.python-version`).
3. Paste the keys from `.streamlit/secrets.toml.example` into **App settings → Secrets**.
4. `.streamlit/config.toml` runs the app headless, turns off usage stats and hides tracebacks from users.

Limitation: checkpoints are in memory, so paused runs are lost when the app restarts or sleeps. The UI then
shows a message, and the user starts again.

## Known limitations
- **Data licence and attribution.** Adzuna's terms allow personal and academic research free of charge and
  require crediting Adzuna as the source of salary and vacancy data; every brief does so. Commercial analysis
  (including aggregate counts and average salaries in a revenue-generating product) needs a written licence
  from Adzuna. This project is an assessment prototype, not a licensed product.
- **Adzuna details not in its public docs** (`max_days_old`, the 50-results-per-page cap, the `count` field,
  rate limits) were taken from the API's observed behaviour; `pytest -m live` re-checks them.
- Job postings show **demand only**, so the outlook is a proxy.
- Adzuna returns **description snippets**, so skill counts are lower bounds.
- **No currency conversion:** pay is reported in the search country's currency, and a different requested
  currency is noted as an assumption.
- **The period heuristic can misclassify** unusual pay (e.g. very low annual stipends). Conversions are counted
  in the run notes.
- **Dedupe can merge genuine openings:** several real openings with the same title at the same company and city
  count once. This is the conservative choice for demand counts.
- **Checkpoints are in memory:** a paused run is lost if the process restarts.
- **Adzuna country coverage only:** about 19 countries are supported.

## Project layout
```
app.py                   Streamlit UI
talent_scout/
  graph.py               the StateGraph: nodes, edges, routing, checkpointer
  state.py               typed state + request/plan/posting models
  nodes/                 clarify.py · search.py · analyse.py · brief.py
  analytics/             pure functions: relevance, batching, salary, demand, skills, confidence, outlook
  schemas/brief.py       analysis + MarketBrief Pydantic schemas
  tools/adzuna.py        the @tool (retries, timeouts, content/artifact)
  llm.py · prompts.py    provider-configurable model, structured output, all prompts
  runner.py · render.py  start/resume shared by CLI and UI; Markdown rendering
evals/                   live evaluation cases + invariants
samples/                 two sample runs (clear and ambiguous)
tests/                   unit/ · integration/ · live/
```
