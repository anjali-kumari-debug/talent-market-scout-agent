"""Talent Market Scout: Streamlit dashboard over the LangGraph agent.

    streamlit run app.py

The UI holds NO agent logic. It only calls talent_scout.runner.Runner, which
drives the compiled LangGraph graph, and then displays the MarketBrief it returns.

How execution state survives Streamlit reruns (the script re-runs on every click):
- get_runner() is @st.cache_resource: ONE compiled graph + InMemorySaver
  checkpointer per server process. Checkpoints live there, not in the page.
- st.session_state is private to one browser session. It holds only this
  session's thread_id and which screen to show. Different users get different
  thread_ids, so they can never read or resume each other's runs.
- The thread_id is created BEFORE the run starts and doubles as an
  idempotency key: Runner.start() refuses to start a thread that already has
  checkpoints, and Runner holds a per-thread busy lock. A double click or a
  rerun therefore never repeats the job searches (tool calls).
- After any rerun, the screen is rebuilt from the checkpointer with
  Runner.status(thread_id): needs_input / interrupted / done.
- Answers are sent with Runner.resume(thread_id, answers), which calls
  graph.stream(Command(resume=answers)) on that same thread.
"""

from __future__ import annotations

import json
import os
import uuid

import streamlit as st

# On Streamlit Community Cloud, keys live in st.secrets; copy them into the
# environment before settings are read. Locally, .env is used instead.
try:
    for key, value in st.secrets.items():
        if isinstance(value, str):
            os.environ.setdefault(key, value)
except Exception:  # no secrets.toml locally: fine
    pass

from talent_scout.config import redact_secrets  # noqa: E402
from talent_scout.llm import CapabilityError, check_capabilities, check_environment  # noqa: E402
from talent_scout.runner import NotPausedError, RunBusyError, Runner, RunResult  # noqa: E402
from talent_scout.schemas.brief import MarketBrief  # noqa: E402
from talent_scout.state import Preferences  # noqa: E402

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")

# Human-readable names for the graph's real nodes (shown as they finish).
NODE_LABELS = {
    "intake": "Read the hiring request",
    "assess_clarity": "Checked whether the request is clear",
    "ask_user": "Recorded your answers",
    "validate_answers": "Checked your answers",
    "plan_search": "Planned the job search",
    "fetch_agent": "Model chose the next job searches",
    "run_searches": "Ran job searches",
    "collect_postings": "Removed duplicates and off-role postings",
    "broaden": "Too few postings: broadening the search",
    "prepare_batches": "Split postings into analysis batches",
    "analyse_batch": "Analysed a batch of postings",
    "compute_stats": "Computed statistics in Python",
    "write_brief": "Wrote the market brief",
}
CONFIDENCE_ICON = {"High": "🟢 High", "Medium": "🟡 Medium", "Low": "🔴 Low"}
ANY = "No preference"


@st.cache_resource
def get_runner() -> Runner:
    return Runner()  # one graph + checkpointer for the whole server process


def new_session_run() -> None:
    """Fresh thread for this browser session (also used by 'New analysis')."""
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.phase = "idle"          # idle | needs_input | interrupted | done | error
    st.session_state.result = None
    st.session_state.error = None


def lost_run() -> None:
    """The checkpoint is gone (server restart) or already resumed: start over with a message."""
    new_session_run()
    st.session_state.flash = "This run is no longer waiting for answers. Please start the request again."


def store(result: RunResult) -> None:
    if result.status == "lost":
        lost_run()
        return
    st.session_state.result = result
    st.session_state.phase = result.status


def execute(runner: Runner, action) -> None:
    """Run one graph step with live status from real graph events; record errors as state."""
    thread_id = st.session_state.thread_id
    with st.status("Running the agent…", expanded=True) as status:
        counts = st.empty()

        def on_progress(node: str, notes: list[str]) -> None:
            st.write(f"✓ {NODE_LABELS.get(node, node)}" + (f": {notes[-1]}" if notes else ""))
            v = runner.status(thread_id).state            # read back from the checkpointer
            log, c = v.get("search_log") or [], v.get("search_counts")
            if log:
                line = f"Job searches run: **{len(log)}** · broadening attempts: **{v.get('broaden_retries', 0)}**"
                if c is not None:
                    line += f" · unique postings: **{c.unique}** · matching the role: **{c.title_relevant}**"
                counts.markdown(line)

        try:
            result = action(on_progress)
        except RunBusyError:
            status.update(label="This run is already in progress", state="error")
            return
        except NotPausedError:
            lost_run()
            status.update(label="Could not resume", state="error")
            return
        except Exception as exc:  # noqa: BLE001 - shown to the user, never swallowed
            st.session_state.error = redact_secrets(f"{type(exc).__name__}: {exc}")
            st.session_state.phase = "error"
            status.update(label="The run failed", state="error")
            return
        labels = {"needs_input": "Paused: the agent has questions", "done": "Brief ready",
                  "interrupted": "Run stopped before finishing"}
        status.update(label=labels[result.status], state="complete", expanded=False)
    store(result)


# ---------------------------------------------------------------- screens

def request_form(runner: Runner) -> None:
    if msg := st.session_state.pop("flash", None):  # shown once, survives the rerun
        st.error(msg)
    with st.form("request"):
        text = st.text_input("Hiring request", placeholder="e.g. Data Analyst, Bangalore",
                             help="Describe the role and location in your own words.")
        c1, c2, c3 = st.columns(3)
        currency = c1.selectbox("Currency (optional)", [ANY, "INR", "USD", "GBP", "EUR", "AUD", "CAD", "SGD"])
        seniority = c2.selectbox("Seniority (optional)", [ANY, "intern", "junior", "mid", "senior", "lead"])
        mode = c3.selectbox("Work mode (optional)", [ANY, "remote", "hybrid", "onsite"])
        approve = st.checkbox("Let me review the search plan before searching",
                              help="Optional. Off: a clear request runs straight through.")
        submitted = st.form_submit_button("Analyse market", type="primary")
    if submitted:
        if not text.strip():
            st.warning("Please enter a hiring request.")
            return
        prefs = Preferences(currency=None if currency == ANY else currency,
                            seniority=None if seniority == ANY else seniority,
                            work_mode=None if mode == ANY else mode)
        st.session_state.request_text = text.strip()
        execute(runner, lambda cb: runner.start(text.strip(), on_progress=cb,
                                                thread_id=st.session_state.thread_id, preferences=prefs,
                                                approve_plan=approve))
        st.rerun()


def clarification_form(runner: Runner, result: RunResult) -> None:
    st.info(f"**{st.session_state.get('request_text', '')}** needs more detail before searching "
            f"(question round {result.round} of {result.max_rounds}).")
    if result.reasons:
        st.caption("Why: " + "; ".join(result.reasons))
    with st.form("answers"):
        # Keys include the round so round 2 starts with empty boxes.
        answers = [st.text_input(q, key=f"r{result.round}q{i}") for i, q in enumerate(result.questions)]
        submitted = st.form_submit_button("Continue", type="primary")
    if submitted:
        execute(runner, lambda cb: runner.resume(result.thread_id, answers, on_progress=cb))
        st.rerun()


def plan_form(runner: Runner, result: RunResult) -> None:
    p = result.plan
    st.info("Review the search plan. Nothing has been searched yet.")
    st.caption(f"Country: {p['country_code']} · Why: {p.get('rationale', '')}")
    with st.form("plan"):
        titles = st.text_input("Job titles (comma-separated, up to 4)", ", ".join(p["title_variants"]))
        where = st.text_input("Location (empty = whole country)", p["where"])
        c1, c2 = st.columns(2)
        days = c1.number_input("Posted within (days)", 7, 90, int(p["max_days_old"]))
        target = c2.number_input("Target postings", 30, 300, int(p["target_postings"]))
        excludes = st.text_input("Exclude words (comma-separated, up to 3)", ", ".join(p["exclude_terms"]))
        b1, b2 = st.columns(2)
        approve = b1.form_submit_button("Approve plan", type="primary")
        edit = b2.form_submit_button("Approve with my edits")
    if approve or edit:
        split = lambda s: [x.strip() for x in s.split(",") if x.strip()]  # noqa: E731
        decision = {"action": "approve"} if approve else {"action": "edit", "plan": {
            "title_variants": split(titles), "where": where.strip(), "max_days_old": int(days),
            "target_postings": int(target), "exclude_terms": split(excludes)}}
        execute(runner, lambda cb: runner.resume(result.thread_id, decision, on_progress=cb))
        st.rerun()


def interrupted_view(runner: Runner) -> None:
    st.warning("The run stopped before it finished (for example, the page was refreshed). "
               "Continuing restarts from the last saved step, so finished searches are not repeated.")
    if st.button("Continue run", type="primary"):
        execute(runner, lambda cb: runner.continue_run(st.session_state.thread_id, on_progress=cb))
        st.rerun()


def money(v: float | None, cur: str) -> str:
    return "n/a" if v is None else f"{cur} {v:,.0f}"


def brief_view(result: RunResult) -> None:
    b: MarketBrief = result.brief
    stats = result.state.get("stats")
    notes = b.run_notes
    st.header(f"{b.role} · {b.location}")

    if notes.wording == "deterministic_fallback" and notes.postings_relevant > 0:
        st.warning("Deterministic fallback brief: the LLM wording failed validation, so all text comes "
                   "from fixed templates over the verified numbers.")
    problems = ([f"{notes.failed_batches} analysis batch(es) failed"] if notes.failed_batches else []) \
        + ([f"{len(notes.errors)} error(s) during the run"] if notes.errors else []) \
        + (["some LLM sentences were rejected and replaced by templates"] if notes.wording == "llm_partial" else [])
    if problems:
        st.warning("Partial result: " + "; ".join(problems) + ". See Run notes.")

    st.write(b.summary)

    o = b.outlook
    st.subheader("Hiring outlook")
    st.markdown(f"**{o.rating}**{' (provisional)' if o.provisional else ''} · confidence "
                f"{CONFIDENCE_ICON[o.confidence]}  \n{o.reason}")
    if o.caveat:
        st.caption(o.caveat)

    if notes.postings_relevant == 0 or stats is None:
        st.info("No relevant postings were found, so there are no statistics, charts or recommendations "
                "for this request. Try a broader role or location.")
        return

    d, s = stats.demand, stats.salary
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Relevant postings", d.n_relevant, help="Postings judged on-role; the base for every number.")
    m2.metric("Distinct employers", d.distinct_employers)
    m3.metric(f"Median pay ({s.currency}, annual)", "n/a" if s.median is None else f"{s.median:,.0f}",
              help=f"From {s.n_disclosed} postings that stated pay.")
    m4.metric("Pay disclosed", f"{s.disclosure_rate:.0%}", help=f"{s.n_disclosed} of {s.n_relevant} postings")

    left, right = st.columns(2)
    with left:
        st.subheader("Top skills")
        if stats.skills:
            top = stats.skills[:10]
            st.bar_chart({"Share of postings (%)": {k.skill: round(k.share * 100, 1) for k in top}},
                         horizontal=True)
            st.caption(f"Share of the {top[0].denominator or stats.n_with_facts} relevant postings analysed "
                       "that mention each skill (counted once per posting).")
        else:
            st.caption("No skills could be extracted from the posting texts.")
    with right:
        st.subheader("Compensation")
        if s.median is None:
            st.caption(s.note or "No posting stated usable pay, so no salary summary is shown.")
        else:
            st.table({"Statistic": ["25th percentile", "Median", "75th percentile", "Postings used"],
                      "Annual": [money(s.p25, s.currency), money(s.median, s.currency),
                                 money(s.p75, s.currency), str(s.n_disclosed)]})
            st.caption(f"{s.n_predicted_excluded} estimated (not employer-stated) salaries excluded.")

    st.subheader("Top hiring employers")
    if d.top_employers:
        st.table({"Employer": [e.name for e in d.top_employers],
                  "Postings": [e.n_postings for e in d.top_employers],
                  "Share": [f"{e.share:.0%}" for e in d.top_employers]})
    else:
        st.caption("No employer names were available.")

    r = b.recommendations
    st.subheader("Recommendations")
    band = (f"{money(r.salary_band.low, r.salary_band.currency)} – {money(r.salary_band.high, r.salary_band.currency)} "
            f"({r.salary_band.basis}; {CONFIDENCE_ICON[r.salary_band.confidence]} confidence)"
            + (f"  \n⚠️ {r.salary_band.caveat}" if r.salary_band.caveat else "")
            if r.salary_band else (r.salary_band_note or "No salary evidence"))
    st.markdown(f"- **Job title:** {r.job_title or r.note}\n- **Salary band:** {band}\n"
                f"- **Top skills:** {', '.join(r.top_skills) or 'none found'}")

    st.subheader("Insights and evidence")
    for ins in b.insights:
        with st.expander(f"{ins.dimension.title()} · {CONFIDENCE_ICON[ins.confidence]} · "
                         f"{ins.n_postings} postings: {ins.statement}"):
            st.caption(f"Confidence reason: {ins.confidence_reason}")
            for e in ins.evidence:
                st.markdown(f"- [Posting {e.posting_id}]({e.url})" if e.url else f"- Posting {e.posting_id} (no URL)")


def downloads_and_notes(result: RunResult) -> None:
    b = result.brief
    with st.expander("Run notes and assumptions"):
        n = b.run_notes
        if n.questions_and_answers:
            st.markdown("**Questions and answers**")
            for qa in n.questions_and_answers:
                st.markdown(f"- {qa['question']} → {qa['answer']}")
        st.markdown(f"**Search queries ({len(n.search_queries)}):** " + ("; ".join(n.search_queries) or "none"))
        st.markdown(f"**Broadening attempts:** {n.broaden_retries} · **Batches:** {n.batches} "
                    f"(failed {n.failed_batches})")
        if n.search_funnel:
            st.markdown("**Search funnel:** " + " · ".join(f"{k.replace('_', ' ')} {v}" for k, v in n.search_funnel.items()))
        for title, items in (("Assumptions", n.assumptions), ("Warnings", n.warnings),
                             ("Errors", n.errors), ("Limitations", n.limitations)):
            if items:
                st.markdown(f"**{title}**\n" + "\n".join(f"- {i}" for i in items))
        st.caption(f"Model: {n.model} · generated {n.generated_at} · wording: {n.wording}")
    with st.expander("Full report (same content as the Markdown download)"):
        st.markdown(result.markdown or "")
    c1, c2 = st.columns(2)
    c1.download_button("Download JSON", json.dumps(b.model_dump(), indent=2, ensure_ascii=False),
                       file_name="market_brief.json", mime="application/json")
    c2.download_button("Download Markdown", result.markdown or "", file_name="market_brief.md", mime="text/markdown")


# ---------------------------------------------------------------- page

if "thread_id" not in st.session_state:
    new_session_run()

st.title("Talent Market Scout")
st.caption("Evidence-backed hiring market briefs from live job postings. "
           "Every number comes from postings fetched in this run.")

problems_env = check_environment()
if problems_env:
    st.error("Missing configuration:\n\n" + "\n".join(f"- {p}" for p in problems_env))
    st.stop()
try:
    for w in check_capabilities():
        st.warning(w)
except CapabilityError as exc:
    st.error(str(exc))
    st.stop()

runner = get_runner()

# After any rerun, trust the checkpointer over the page's memory.
if st.session_state.phase not in ("idle", "error"):
    store(runner.status(st.session_state.thread_id))

phase = st.session_state.phase
if phase == "idle":
    request_form(runner)
elif phase == "needs_input" and st.session_state.result.kind == "plan_approval":
    plan_form(runner, st.session_state.result)
elif phase == "needs_input":
    clarification_form(runner, st.session_state.result)
elif phase == "interrupted":
    interrupted_view(runner)
elif phase == "error":
    st.error(f"The run could not complete. {st.session_state.error}")
elif phase == "done":
    brief_view(st.session_state.result)
    downloads_and_notes(st.session_state.result)

if phase != "idle" and st.button("New analysis"):
    new_session_run()
    st.rerun()
