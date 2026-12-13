# Demo script (2–3 minutes)

**Before recording:**
- Start the UI with `.venv/bin/streamlit run app.py` and open http://localhost:8501.
- Have the editor open on `talent_scout/graph.py`.
- Check the LLM account has credit: one demo run costs a small amount.
- Don't show `.env` or anything with keys on screen.

## 0:00–0:20: What it is
"Talent Market Scout turns a hiring request into a market brief built from real job postings. The brief covers
demand, pay, skills and hiring outlook. It's a LangGraph agent. The LLM handles language, and Python computes
every number, so every figure traces back to postings."

## 0:20–0:50: Graph tour (show `graph.py`, or run `python -m talent_scout --show-graph`)
- **Clarify loop:** `assess_clarity` routes to `ask_user`, which pauses with `interrupt()`. The run resumes
  with `Command(resume=...)` on the same thread.
- **Fetch:** the model has `search_jobs` bound with `bind_tools` and chooses the searches. The `tools` node runs
  them within budgets. A bounded broaden loop runs at most 2 retries when there are too few postings.
- **Analysis:** postings are batched and analysed in parallel with `Send`. Then `compute_stats` (pure Python)
  feeds `write_brief`.

## 0:50–1:30: Ambiguous request (UI)
- Point at the three step cards (Ask, Search, Brief), then click the **"Engineer, Texas"** example chip and
  press **Analyse market**.
- The agent pauses and asks which kind of engineer, and whether to search all of Texas or one city.
- Answer "Software engineer" and "Austin, Texas", then press **Continue**. It resumes on the same thread through
  the checkpointer.
- Point at the live progress panel: searches, collected postings, batches.

## 1:30–2:20: The brief
- **Header:** the role and location, the summary, and the outlook scale (Favourable / Competitive / Hard to fill)
  with its confidence and reason.
- **Headline tiles:** relevant postings, distinct employers, median pay and pay disclosure.
- **Overview tab:**
  - recommended title;
  - salary band, which is P25–P75 of employer-stated pay only, with its own confidence;
  - outlook signals.
- **Skills & pay tab:** skill shares chart and pay quartiles.
- **Insights and evidence tab:** open one insight to show **n postings, confidence and reason, and links to the
  real postings**.
- **Downloads:** JSON and Markdown, plus the run notes with the questions and answers, queries run and assumptions.

## 2:20–2:50: Reliability
- "Numbers come from code. A guard rejects any LLM sentence that contains a number not in its evidence, and
  falls back to a template."
- "295 offline tests with a fake LLM and mocked Adzuna, plus an evaluation harness with 12 failure scenarios,
  checked against an independent oracle. A checker re-derives every number in a saved sample from its
  postings."
- One honest limitation: Adzuna descriptions are snippets, so skill counts are lower bounds. The outlook is a
  demand-side proxy with no talent-supply data.
