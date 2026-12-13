# Demo script (2–3 minutes)

Before recording: start the UI with `.venv/bin/streamlit run app.py`. Have the editor open on `talent_scout/graph.py`.

## 0:00–0:20: What it is
"Talent Market Scout turns a hiring request into a market brief built from real job postings. The brief covers demand, pay, skills and hiring outlook. It's a LangGraph agent. The LLM handles language, and Python computes every number, so every figure traces back to postings."

## 0:20–0:50: Graph tour (show `graph.py`, or run `python -m talent_scout --show-graph`)
- Clarify loop: `assess_clarity` routes to `ask_user`, which pauses with `interrupt()`, and the run resumes with `Command(resume=...)`.
- Fetch: the model chooses `search_jobs` tool calls. A bounded broaden loop runs at most 2 retries when there are too few postings.
- Analysis: postings are split into batches and analysed in parallel with `Send`. `compute_stats` (pure Python) feeds `write_brief`.

## 0:50–1:30: Ambiguous request (UI)
- Type **"Engineer, Texas"**. The agent pauses and asks which kind of engineer and where in Texas.
- Answer "Software engineer" and "Austin". It resumes on the same thread through the checkpointer.
- Point at the live progress: fetching, broadening if needed, batches.

## 1:30–2:20: The brief
- Summary, then insights, each with **n postings, confidence and the reason, and evidence posting IDs**.
- Salary band = P25–P75 of disclosed (not predicted) salaries.
- Outlook rating plus signals, with the stated limitation: demand-side proxy, no supply data.
- Run notes: the questions and answers, queries run and assumptions. Download the JSON.

## 2:20–2:50: Reliability
- "Numbers come from code; a guard rejects any LLM sentence containing a number that isn't in its evidence."
- "53 offline tests with a fake LLM and a mocked Adzuna, plus 10 live eval cases checked against invariants."
- One honest limitation: Adzuna descriptions are snippets, so skill counts are lower bounds.
