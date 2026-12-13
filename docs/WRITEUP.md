# Talent Market Scout Agent: Write-up

## Architecture
The agent is a single LangGraph `StateGraph` of 12 named nodes:

| Stage | Nodes |
|---|---|
| Intake and clarification | `intake → assess_clarity → ask_user → validate_answers → intake` |
| Search | `plan_search → fetch_agent ⇄ tools → collect_postings ⇄ broaden` |
| Analysis | `prepare_batches → analyse_batch ×N → compute_stats` |
| Output | `write_brief` |

All routing is in conditional edges. The two required decisions are *clarify or skip* and *enough postings or
broaden (max 2)*. Two more edges bound the tool loop, and one fans out the batches with `Send`.

State is a `TypedDict`. List fields that several nodes add to (Q&A, notes, warnings, errors, per-batch extractions) use
`operator.add` reducers, so parallel batches merge safely.

The central decision: **the LLM handles language and Python computes numbers.**
- The LLM parses the request, judges ambiguity, plans the search, chooses tool calls, extracts per-posting facts
  and words the brief.
- Code computes every statistic, confidence tag and the outlook.

That makes every number traceable to posting ids. It also avoids LLM arithmetic errors and the
"median of batch medians" mistake. A guard rejects any LLM sentence containing a number that isn't in its
evidence.

## Human-in-the-loop
- `assess_clarity` combines an LLM judgement with hard rules: missing role, missing location, or a country
  Adzuna doesn't cover.
- If the request is unclear, `ask_user` calls `interrupt()` with 1–3 questions. The `InMemorySaver` checkpointer
  saves state under the run's `thread_id`.
- The CLI or UI resumes with `Command(resume=answers)` on the same thread. `interrupt()` returns the answers,
  which are appended to `clarifications`, and `intake` re-parses the request.
- `ask_user` contains nothing but `interrupt()`, because LangGraph re-runs the paused node from the top on
  resume. Generating questions there could change them after the user had already answered.
- Vague answers get one more round. After that the agent proceeds with stated defaults and lists them as
  assumptions in the brief.

## Failure modes (honest)
> Fill in from `evals/results.md` and the sample runs once live keys are set. Do not invent failures. The items
> below are known *by design*; add the ones you observe.

- **Outlook is a demand-side proxy.** With no talent-supply data, "Hard to fill" means "lots of recent, senior,
  multi-employer demand", not measured scarcity.
- **Skill counts are lower bounds.** Adzuna returns description snippets, so skills mentioned later in a full
  posting are missed.
- **Pay period heuristics** can misread unusual figures (very low annual stipends, day rates written without
  units). Conversions are counted in the run notes so a reviewer can spot them.
- **Title-based stage-1 relevance** can under-count roles whose ads use unusual titles. The broaden loop then
  fires unnecessarily, which costs time but doesn't change correctness.
- **Dedupe** merges genuinely separate openings that share title, company and city.
- *(Observed in live evals: …)*

## What's next
- **Plan-approval pause.** A second `interrupt()` before fetching, so the user can edit the search plan.
- **Long-term memory.** A LangGraph `Store` for preferences such as currency, plus FX conversion.
- **Durable checkpoints.** A SQLite or Postgres checkpointer, so paused runs survive restarts.
- **More job sources.** Fetch full descriptions or add a second jobs API to improve skill coverage.
- **Tracking over time.** Run briefs on a schedule and compare them, to show whether demand is rising or falling.
