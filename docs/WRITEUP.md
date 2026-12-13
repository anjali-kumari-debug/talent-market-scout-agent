# Talent Market Scout Agent: Write-up

## Architecture
**Graph:** one LangGraph `StateGraph` with 15 nodes in four stages:
1. **clarify:** `intake → assess_clarity ⇄ ask_user → validate_answers`;
2. **search:** `plan_search → (review_plan) → fetch_agent ⇄ tools → collect_postings ⇄ broaden`;
3. **analyse:** `prepare_batches → analyse_batch ×N` via `Send` `→ compute_stats`;
4. **write:** `write_brief`.

Every routing decision is a conditional edge. The two required decisions are *clarify or skip* and *enough
postings or broaden (at most twice)*.

**State:** a `TypedDict`. List fields that parallel batches or repeated rounds write to (Q&A, extractions,
warnings, errors) use `operator.add` reducers, so they append instead of overwriting each other.

**The central decision: the LLM does language, Python does numbers.**
- **The LLM** parses the request, judges ambiguity, drafts the plan, chooses the `search_jobs` tool calls, extracts
  per-posting facts and rewords sentences.
- **Code** computes every count, quartile, share, confidence tag and the outlook. It also checks each LLM fact
  against the posting text, and rejects any reworded sentence whose numbers are not in that insight's facts.

**Trade-off:** the briefs read more like reports than analyst prose. In return:
- every figure can be re-derived from the saved postings (`evals/verify_sample.py`);
- a misbehaving or prompt-injected model cannot invent a salary.

**The search tool loop is a custom node, not the prebuilt `ToolNode`.** The custom node enforces call, record
and time budgets and logs every call for provenance. The cost is more code to own.

## Human-in-the-loop
- `assess_clarity` combines an LLM judgement with hard rules: a missing role, a missing location, or a country
  Adzuna doesn't cover. It **stores** 1–3 questions in state.
- `ask_user` contains only `interrupt()`. On resume LangGraph re-runs the paused node from the top, so generating
  questions there could change them after the user had answered.
- The `InMemorySaver` checkpointer keeps the state per `thread_id`. The CLI and UI resume with
  `Command(resume=answers)` on the same thread.
- `validate_answers` flags vague or contradictory answers for one more round. After two rounds the agent
  proceeds with stated assumptions.
- A second, optional pause (`review_plan`) lets the user approve or edit the plan before any search runs. It is
  off by default, so clear requests run without stopping.

**Observed live:** for "Engineer, Texas" the model asked which engineering family, and whether to search the
whole state or a metro. "Data Analyst, Bangalore" ran straight through.

**Trade-off:** in-memory checkpoints are simple but are lost on restart. The UI then says the run is gone instead
of crashing.

## Failure modes (observed, honest)
- **Thin pay evidence.**
  - Bangalore: only 3 of 45 relevant postings in the final sample stated pay (7%), and Adzuna's predicted salaries are excluded.
  - The pay insight and band are therefore Low confidence and directional. The original band had no warning;
    now it carries one.
- **Skill counts are low.**
  - Adzuna returns description snippets, so the top Bangalore skill (SQL) appeared in only 8% of postings.
  - The counts are lower bounds, not real frequencies.
- **The outlook is a demand proxy.**
  - "Hard to fill" for Austin reflects volume, many employers, freshness and seniority, not measured talent
    scarcity.
  - Its volume signal originally used our own sample size, which is capped by the search budget. It now uses
    Adzuna's market total × our relevance rate, an estimate that assumes our sample's relevance rate holds for
    the whole market.
- **Bugs found by evaluation:**
  - the pay-period check matched "pa" inside words such as "Company", so an injected "per hour" was accepted for
    clean postings;
  - Adzuna's links carried our App ID, which reached saved samples.

  Both are fixed, with regression tests.
- **Running out of LLM credit** turned every batch into a failure. The run still finished, with labelled
  template wording and recorded errors. The result was not a usable brief.
- **Not measured:** real-model clarification accuracy and injection resistance across many requests. The live
  evaluation (11 dev and 8 held-out cases) did not complete. The 295 offline tests and 12 mocked scenarios prove
  the plumbing and arithmetic, not the model's judgement.

## What's next
1. **Finish the live evaluation**, and add per-case results to the write-up. Calibrate the outlook and confidence
   thresholds against outcomes such as time-to-fill data, instead of heuristics.
2. **Fuller descriptions** (a second licensed source, or the posting pages where terms allow) to make skill counts
   meaningful.
3. **A durable checkpointer** (SQLite or Postgres) so paused runs survive restarts and deployments.
4. **Sign-in, then a LangGraph Store** for per-user preferences such as currency. Deferred because memory without
   a verified user identity can't be scoped safely.
5. **FX conversion** from a dated, cited exchange-rate source, so pay stated in another currency can be included.
