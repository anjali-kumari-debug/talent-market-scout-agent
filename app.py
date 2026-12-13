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
- The agent runs in a BACKGROUND THREAD, not inside the page script. Streamlit
  stops the page script on any rerun (a click, Enter plus a click, a refresh, a
  brief connection drop). Before this, that silently killed the agent mid-run.
  Now the page only watches the job and re-attaches to it after any rerun.
"""

from __future__ import annotations

import html
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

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

# Light styling only. Colours are never the only signal: every badge also carries text.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea, select {
  font-family: 'Plus Jakarta Sans', system-ui, -apple-system, sans-serif;}
.stApp {background:
  radial-gradient(900px 420px at 100% -10%, rgba(99,102,241,.10), transparent 60%),
  radial-gradient(700px 380px at -10% 10%, rgba(14,165,233,.08), transparent 60%), #FAFBFF;}
.block-container {max-width: 1180px; padding-top: 1.6rem; padding-bottom: 4rem;}
@keyframes tsRise {from {opacity: 0; transform: translateY(10px);} to {opacity: 1; transform: none;}}
@keyframes tsGlow {0%,100% {transform: translate(0,0);} 50% {transform: translate(-30px,18px);}}
@keyframes tsPulse {0%,100% {box-shadow: 0 0 0 0 rgba(74,222,128,.7);} 70% {box-shadow: 0 0 0 8px rgba(74,222,128,0);}}

/* Hero banner */
.ts-hero {position: relative; overflow: hidden; border-radius: 22px; padding: 34px 38px 30px;
  margin-bottom: 1.4rem; color: #E2E8F0; animation: tsRise .5s ease-out both;
  background: linear-gradient(135deg, #0F172A 0%, #1E1B4B 55%, #312E81 100%);
  box-shadow: 0 20px 45px -20px rgba(30,27,75,.55);}
.ts-hero::before {content: ""; position: absolute; inset: 0; opacity: .35;
  background-image: linear-gradient(rgba(255,255,255,.06) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,.06) 1px, transparent 1px);
  background-size: 28px 28px;}
.ts-hero::after {content: ""; position: absolute; width: 380px; height: 380px; right: -90px; top: -150px;
  border-radius: 50%; background: radial-gradient(circle, rgba(56,189,248,.55), rgba(99,102,241,0) 70%);
  animation: tsGlow 9s ease-in-out infinite;}
.ts-hero > * {position: relative; z-index: 1;}
.ts-eyebrow {display: inline-flex; align-items: center; gap: 8px; font-size: .74rem; font-weight: 700;
  letter-spacing: .12em; text-transform: uppercase; color: #C7D2FE; background: rgba(255,255,255,.08);
  border: 1px solid rgba(255,255,255,.14); padding: 5px 12px; border-radius: 999px;}
.ts-dot {width: 8px; height: 8px; border-radius: 50%; background: #4ADE80; animation: tsPulse 2s infinite;}
.ts-hero h1 {font-size: 2.5rem; font-weight: 800; line-height: 1.1; margin: 14px 0 8px; padding: 0;
  color: #FFFFFF; letter-spacing: -.02em;}
.ts-hero h1 span {background: linear-gradient(90deg, #A5B4FC, #67E8F9); -webkit-background-clip: text;
  background-clip: text; color: transparent;}
.ts-hero p {color: #CBD5E1; font-size: 1.04rem; margin: 0; max-width: 680px;}
.ts-chips {display: flex; flex-wrap: wrap; gap: 8px; margin-top: 18px;}
.ts-chip {font-size: .82rem; color: #E0E7FF; background: rgba(255,255,255,.07);
  border: 1px solid rgba(255,255,255,.12); padding: 6px 12px; border-radius: 10px;}

/* How-it-works cards */
.ts-step {background: #FFFFFF; border: 1px solid #E5E7F2; border-radius: 16px; padding: 18px 18px 16px;
  height: 100%; transition: transform .18s ease, box-shadow .18s ease; animation: tsRise .55s ease-out both;}
.ts-step:hover {transform: translateY(-3px); box-shadow: 0 14px 28px -16px rgba(79,70,229,.45);}
.ts-step .ts-icon {width: 40px; height: 40px; border-radius: 12px; display: grid; place-items: center;
  font-size: 1.2rem; margin-bottom: 10px; background: linear-gradient(135deg, #EEF2FF, #E0F2FE);}
.ts-step b {color: #1E1B4B; font-size: 1rem;}
.ts-step .ts-num {float: right; font-size: .72rem; font-weight: 700; color: #6366F1;
  background: #EEF2FF; padding: 2px 8px; border-radius: 999px;}

/* Form as a raised card */
[data-testid="stForm"] {background: #FFFFFF; border: 1px solid #E5E7F2 !important; border-radius: 18px;
  padding: 1.4rem 1.5rem 1.1rem; box-shadow: 0 18px 40px -28px rgba(15,23,42,.35);}
[data-testid="stTextInput"] input {font-size: 1.05rem; padding: .7rem .9rem;}

/* Buttons: gradient primary, pill-shaped examples */
.stButton > button, [data-testid="stFormSubmitButton"] > button, [data-testid="stDownloadButton"] > button {
  border-radius: 12px; font-weight: 600; transition: transform .15s ease, box-shadow .15s ease;}
button[kind="primary"], button[kind="primaryFormSubmit"] {border: 0 !important;
  background: linear-gradient(90deg, #4F46E5, #6366F1 50%, #0EA5E9) !important;
  box-shadow: 0 10px 22px -12px rgba(79,70,229,.8);}
button[kind="primary"]:hover, button[kind="primaryFormSubmit"]:hover {transform: translateY(-1px);
  box-shadow: 0 14px 26px -12px rgba(79,70,229,.9);}
button[kind="secondary"] {border-radius: 999px !important; background: #FFFFFF; border: 1px solid #DDE1F0;}
button[kind="secondary"]:hover {border-color: #6366F1; color: #4338CA; transform: translateY(-1px);}

/* Result header */
.ts-title {font-size: 1.9rem; font-weight: 800; letter-spacing: -.02em; color: #0F172A; margin: 0 0 .35rem 0;}
.ts-kicker {font-size: .75rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; color: #6366F1;}
.ts-badge {display: inline-block; padding: 5px 13px; border-radius: 999px; font-weight: 700;
  font-size: .88rem; margin-right: 6px;}
.ts-fav {background: #DCFCE7; color: #166534;} .ts-comp {background: #FEF3C7; color: #92400E;}
.ts-hard {background: #FEE2E2; color: #991B1B;} .ts-conf {background: #EEF2FF; color: #3730A3;}
.ts-meter {display: flex; gap: 6px; margin: 4px 0 6px;}
.ts-seg {flex: 1; text-align: center; font-size: .74rem; font-weight: 700; padding: 8px 4px;
  border-radius: 10px; background: #F1F5F9; color: #94A3B8;}
.ts-seg.on.ts-fav {background: #22C55E; color: #FFFFFF;} .ts-seg.on.ts-comp {background: #F59E0B; color: #FFFFFF;}
.ts-seg.on.ts-hard {background: #EF4444; color: #FFFFFF;}
.ts-muted {color: #475569; font-size: .92rem;}

/* Bordered containers, metric tiles */
[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 18px !important; background: #FFFFFF;
  animation: tsRise .45s ease-out both;}
[data-testid="stMetric"] {position: relative; padding-top: 6px;}
[data-testid="stMetric"]::before {content: ""; position: absolute; top: -10px; left: 0; width: 42px; height: 4px;
  border-radius: 4px; background: linear-gradient(90deg, #6366F1, #0EA5E9);}
[data-testid="stMetricValue"] {font-weight: 800; font-size: 2rem; color: #1E1B4B; letter-spacing: -.02em;}
[data-testid="stMetricLabel"] p {font-weight: 600; color: #64748B; text-transform: uppercase;
  font-size: .74rem !important; letter-spacing: .06em;}

/* Pill tabs */
[data-testid="stTabs"] [role="tablist"] {gap: 6px; background: #EEF0F8; padding: 5px; border-radius: 14px;
  width: fit-content; border: none;}
[data-testid="stTabs"] button[role="tab"] {border-radius: 10px; padding: 6px 16px; height: auto;}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {background: #FFFFFF;
  box-shadow: 0 4px 12px -6px rgba(15,23,42,.35);}
[data-testid="stTabs"] [data-baseweb="tab-highlight"], [data-testid="stTabs"] [data-baseweb="tab-border"] {display: none;}

/* Evidence expanders, alerts, sidebar */
[data-testid="stExpander"] details {border-radius: 14px; border: 1px solid #E5E7F2; border-left: 4px solid #6366F1;
  background: #FFFFFF;}
[data-testid="stAlert"] {border-radius: 14px;}
[data-testid="stSidebar"] {background: linear-gradient(180deg, #F5F3FF 0%, #F0F9FF 100%);}
.ts-side {background: #FFFFFF; border: 1px solid #E5E7F2; border-radius: 14px; padding: 12px 14px; margin-bottom: 10px;
  font-size: .86rem; color: #475569;}
.ts-side b {color: #1E1B4B; display: block; margin-bottom: 4px;}
.ts-footer {text-align: center; color: #94A3B8; font-size: .8rem; margin-top: 2.5rem;}
</style>
""", unsafe_allow_html=True)

OUTLOOK_CLASS = {"Favourable": "ts-fav", "Competitive": "ts-comp", "Hard to fill": "ts-hard"}
EXAMPLES = ["Data Analyst, Bangalore", "Engineer, Texas", "Registered Nurse, London"]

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


@dataclass
class Job:
    """One agent call (start / resume / continue) running in a background thread."""
    steps: list[str] = field(default_factory=list)
    counts: str = ""
    result: Optional[RunResult] = None
    error: str = ""            # message shown to the user ("" = no error)
    error_kind: str = ""       # busy | not_paused | failed
    thread: Optional[threading.Thread] = None

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()


@st.cache_resource
def get_jobs() -> dict[str, Job]:
    return {}  # thread_id -> Job; shared by the server process, keyed by private per-session ids


def execute(runner: Runner, action) -> None:
    """Start one agent call in a background thread, then watch it from this page."""
    thread_id = st.session_state.thread_id
    jobs = get_jobs()
    if not (thread_id in jobs and jobs[thread_id].running):   # never two calls on one thread
        job = Job()

        def on_progress(node: str, notes: list[str]) -> None:   # background thread: no st.* calls here
            job.steps.append(f"✓ {NODE_LABELS.get(node, node)}" + (f": {notes[-1]}" if notes else ""))
            v = runner.status(thread_id).state                    # read back from the checkpointer
            log, c = v.get("search_log") or [], v.get("search_counts")
            if log:
                line = f"Job searches run: **{len(log)}** · broadening attempts: **{v.get('broaden_retries', 0)}**"
                if c is not None:
                    line += f" · unique postings: **{c.unique}** · matching the role: **{c.title_relevant}**"
                job.counts = line

        def work() -> None:
            try:
                job.result = action(on_progress)
            except RunBusyError:
                job.error_kind, job.error = "busy", "This run is already in progress."
            except NotPausedError:
                job.error_kind = "not_paused"
            except Exception as exc:  # noqa: BLE001 - recorded and shown to the user, never swallowed
                job.error_kind, job.error = "failed", redact_secrets(f"{type(exc).__name__}: {exc}")

        job.thread = threading.Thread(target=work, name=f"agent-{thread_id[:8]}", daemon=True)
        jobs[thread_id] = job
        job.thread.start()
    watch_job(thread_id)


def watch_job(thread_id: str) -> None:
    """Show live progress until the background job ends, then record its outcome.
    If this page script is stopped by a rerun, the job keeps running and the next
    script run calls this again."""
    jobs = get_jobs()
    job = jobs[thread_id]
    with st.status("Running the agent… you can keep this page open; clicks or a refresh will not stop it.",
                   expanded=True) as status:
        counts, steps = st.empty(), st.empty()
        while True:
            alive = job.running
            if job.counts:
                counts.markdown(job.counts)
            steps.markdown("\n\n".join(job.steps) or "Starting…")
            if not alive:
                break
            time.sleep(0.4)
        jobs.pop(thread_id, None)
        if job.error_kind == "busy":
            status.update(label=job.error, state="error")
            return
        if job.error_kind == "not_paused":
            lost_run()
            status.update(label="Could not resume", state="error")
            return
        if job.error_kind == "failed":
            st.session_state.error = job.error
            st.session_state.phase = "error"
            status.update(label="The run failed", state="error")
            return
        labels = {"needs_input": "Paused: the agent has questions", "done": "Brief ready",
                  "interrupted": "Run stopped before finishing"}
        status.update(label=labels[job.result.status], state="complete", expanded=False)
    store(job.result)


# ---------------------------------------------------------------- screens

def use_example(text: str) -> None:
    st.session_state.request_input = text


def request_form(runner: Runner) -> None:
    if msg := st.session_state.pop("flash", None):  # shown once, survives the rerun
        st.error(msg)
    steps = (("💬", "Ask", "Describe the role and place. If it is ambiguous, the agent pauses and asks you."),
             ("🛰️", "Search", "The model chooses live job searches; duplicates and off-role postings are removed."),
             ("📊", "Brief", "Python computes every number; each finding links back to real postings."))
    for i, (col, (icon, title, body)) in enumerate(zip(st.columns(3), steps), start=1):
        col.markdown(f'<div class="ts-step" style="animation-delay:{i * 0.08:.2f}s">'
                     f'<span class="ts-num">STEP {i}</span><div class="ts-icon">{icon}</div>'
                     f'<b>{title}</b><br><span class="ts-muted">{body}</span></div>', unsafe_allow_html=True)
    st.write("")
    with st.form("request"):
        text = st.text_input("Hiring request", placeholder="e.g. Data Analyst, Bangalore", key="request_input",
                             help="Describe the role and location in your own words.")
        c1, c2, c3 = st.columns(3)
        currency = c1.selectbox("Currency (optional)", [ANY, "INR", "USD", "GBP", "EUR", "AUD", "CAD", "SGD"])
        seniority = c2.selectbox("Seniority (optional)", [ANY, "intern", "junior", "mid", "senior", "lead"])
        mode = c3.selectbox("Work mode (optional)", [ANY, "remote", "hybrid", "onsite"])
        approve = st.checkbox("Let me review the search plan before searching",
                              help="Optional. Off: a clear request runs straight through.")
        submitted = st.form_submit_button("Analyse market", type="primary", use_container_width=True)
    st.caption("✨ Or try an example:")
    for col, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
        col.button(example, on_click=use_example, args=(example,), use_container_width=True)
    if submitted:
        if not text.strip():
            st.warning("Please enter a hiring request.")
            return
        prefs = Preferences(currency=None if currency == ANY else currency,
                            seniority=None if seniority == ANY else seniority,
                            work_mode=None if mode == ANY else mode)
        st.session_state.request_text = text.strip()
        tid = st.session_state.thread_id   # read here: the background thread has no session access
        execute(runner, lambda cb: runner.start(text.strip(), on_progress=cb, thread_id=tid,
                                                preferences=prefs, approve_plan=approve))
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
    st.warning("The run stopped before it finished (for example, the server restarted). "
               "Continuing restarts from the last saved step, so finished searches are not repeated.")
    if st.button("Continue run", type="primary"):
        tid = st.session_state.thread_id
        execute(runner, lambda cb: runner.continue_run(tid, on_progress=cb))
        st.rerun()


def money(v: float | None, cur: str) -> str:
    return "n/a" if v is None else f"{cur} {v:,.0f}"


def badge(text: str, css: str) -> str:
    return f'<span class="ts-badge {css}">{html.escape(text)}</span>'


def skills_chart(skills) -> None:
    import altair as alt
    data = [{"Skill": k.skill, "Share (%)": round(k.share * 100, 1), "Postings": k.n_postings} for k in skills]
    base = alt.Chart(alt.Data(values=data)).encode(
        y=alt.Y("Skill:N", sort="-x", title=None),
        x=alt.X("Share (%):Q", title="Share of analysed postings (%)"),
        tooltip=["Skill:N", "Share (%):Q", "Postings:Q"])
    bars = base.mark_bar(color="#4F46E5", cornerRadiusEnd=4)
    labels = base.mark_text(align="left", dx=4, color="#1E293B").encode(
        text=alt.Text("Share (%):Q", format=".0f"))
    st.altair_chart((bars + labels).properties(height=max(180, 28 * len(data))), use_container_width=True)


def brief_view(result: RunResult) -> None:
    b: MarketBrief = result.brief
    stats = result.state.get("stats")
    notes = b.run_notes
    o = b.outlook

    # Header card: role, place, outlook and summary. LLM-written text is escaped before any HTML.
    with st.container(border=True):
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.markdown(f'<div class="ts-kicker">Market brief</div>'
                        f'<div class="ts-title">{html.escape(b.role)} · {html.escape(b.location)}</div>',
                        unsafe_allow_html=True)
            st.write(b.summary)
        with right:
            st.markdown("Hiring outlook: " + badge(o.rating + (" (provisional)" if o.provisional else ""),
                                                   OUTLOOK_CLASS[o.rating])
                        + badge(f"{o.confidence} confidence", "ts-conf"), unsafe_allow_html=True)
            # Visual scale of the three possible ratings; the active one is filled (text label kept).
            st.markdown('<div class="ts-meter">' + "".join(
                f'<div class="ts-seg {css}{" on" if name == o.rating else ""}">{name}</div>'
                for name, css in OUTLOOK_CLASS.items()) + "</div>", unsafe_allow_html=True)
            st.caption(o.reason)
            if o.caveat:
                st.caption(o.caveat)

    if notes.wording == "deterministic_fallback" and notes.postings_relevant > 0:
        st.warning("Deterministic fallback brief: the LLM wording failed validation, so all text comes "
                   "from fixed templates over the verified numbers.")
    problems = ([f"{notes.failed_batches} analysis batch(es) failed"] if notes.failed_batches else []) \
        + ([f"{len(notes.errors)} error(s) during the run"] if notes.errors else []) \
        + (["some LLM sentences were rejected and replaced by templates"] if notes.wording == "llm_partial" else [])
    if problems:
        st.warning("Partial result: " + "; ".join(problems) + ". See Run notes.")

    if notes.postings_relevant == 0 or stats is None:
        st.info("No relevant postings were found, so there are no statistics, charts or recommendations "
                "for this request. Try a broader role or location.")
        return

    d, s = stats.demand, stats.salary
    cards = [("Relevant postings", d.n_relevant, "Postings judged on-role; the base for every number."),
             ("Distinct employers", d.distinct_employers, None),
             (f"Median pay ({s.currency}, annual)", "n/a" if s.median is None else f"{s.median:,.0f}",
              f"From {s.n_disclosed} postings that stated pay."),
             ("Pay disclosed", f"{s.disclosure_rate:.0%}", f"{s.n_disclosed} of {s.n_relevant} postings")]
    for col, (label, value, help_text) in zip(st.columns(4), cards):
        with col.container(border=True):
            st.metric(label, value, help=help_text)

    st.write("")
    overview, skills_pay, employers, evidence = st.tabs(
        ["🧭 Overview", "🛠️ Skills & pay", "🏢 Employers", "🔍 Insights and evidence"])

    with overview:
        r = b.recommendations
        st.subheader("Recommendations")
        band = (f"{money(r.salary_band.low, r.salary_band.currency)} – "
                f"{money(r.salary_band.high, r.salary_band.currency)} "
                f"({r.salary_band.basis}; {CONFIDENCE_ICON[r.salary_band.confidence]} confidence)"
                if r.salary_band else (r.salary_band_note or "No salary evidence"))
        with st.container(border=True):
            st.markdown(f"**Job title:** {r.job_title or r.note}  \n**Salary band:** {band}  \n"
                        f"**Lead the job ad with:** {', '.join(r.top_skills) or 'none found'}")
            if r.salary_band and r.salary_band.caveat:
                st.warning(r.salary_band.caveat)
        st.subheader("Hiring outlook signals")
        st.markdown("\n".join(f"- {sig}" for sig in o.signals))

    with skills_pay:
        left, right = st.columns([3, 2])
        with left:
            st.subheader("Top skills")
            if stats.skills:
                top = stats.skills[:10]
                skills_chart(top)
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

    with employers:
        st.subheader("Top hiring employers")
        if d.top_employers:
            st.dataframe({"Employer": [e.name for e in d.top_employers],
                          "Postings": [e.n_postings for e in d.top_employers],
                          "Share": [f"{e.share:.0%}" for e in d.top_employers]},
                         hide_index=True, use_container_width=True)
        else:
            st.caption("No employer names were available.")

    with evidence:
        st.subheader("Insights and evidence")
        st.caption("Each finding shows how many postings support it, its confidence and links to the postings.")
        for ins in b.insights:
            with st.expander(f"{ins.dimension.title()} · {CONFIDENCE_ICON[ins.confidence]} · "
                             f"{ins.n_postings} postings: {ins.statement}"):
                st.caption(f"Confidence reason: {ins.confidence_reason}")
                for e in ins.evidence:
                    st.markdown(f"- [Posting {e.posting_id}]({e.url})" if e.url
                                else f"- Posting {e.posting_id} (no URL)")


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

st.markdown('<div class="ts-hero"><span class="ts-eyebrow"><span class="ts-dot"></span>Live job-market agent</span>'
            '<h1>Talent Market <span>Scout</span></h1><p>Evidence-backed hiring market briefs from live job '
            'postings. Every number is computed from postings fetched in this run.</p>'
            '<div class="ts-chips"><span class="ts-chip">🔗 Every figure links to postings</span>'
            '<span class="ts-chip">🙋 Asks when a request is unclear</span>'
            '<span class="ts-chip">🧮 Statistics computed in Python</span></div></div>',
            unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 🔎 Talent Market Scout")
    st.markdown('<div class="ts-side"><b>About</b>A LangGraph agent: it pauses to ask when a request is '
                'ambiguous, lets the model choose live job searches, and computes every statistic in Python.</div>'
                '<div class="ts-side"><b>Data</b>Job postings and salary data: the Adzuna API (adzuna.com). '
                'Confidence tags are rule-based, not calibrated probabilities.</div>', unsafe_allow_html=True)
    st.caption(f"Session run id: `{st.session_state.thread_id[:8]}`")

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

# A job still running in the background (the page was rerun or refreshed mid-run): re-attach to it.
if st.session_state.thread_id in get_jobs():
    watch_job(st.session_state.thread_id)
    st.rerun()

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

st.markdown('<div class="ts-footer">Built with LangGraph · Data from Adzuna · Numbers trace back to the '
            'postings fetched in this run</div>', unsafe_allow_html=True)
