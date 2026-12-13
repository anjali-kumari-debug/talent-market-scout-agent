"""Minimal web UI: request -> (optional pause for answers) -> brief.

    streamlit run app.py

How the pause works in a web app: Streamlit re-runs this script on every
click, so nothing in local variables survives. Two things keep a paused run
alive between clicks:
- the compiled graph (and its InMemorySaver checkpointer) is created once with
  @st.cache_resource, so saved checkpoints persist across reruns;
- st.session_state remembers this browser session's thread_id and phase.
Submitting answers calls runner.resume(thread_id, answers), which sends
Command(resume=answers) on the same thread.
"""

from __future__ import annotations

import json
import os

import streamlit as st

# On Streamlit Community Cloud, keys live in st.secrets; copy them into the
# environment before our settings are read. Locally, .env is used instead.
try:
    for key, value in st.secrets.items():
        if isinstance(value, str):
            os.environ.setdefault(key, value)
except Exception:  # no secrets.toml locally: fine
    pass

from talent_scout.llm import CapabilityError, check_capabilities, check_environment  # noqa: E402
from talent_scout.runner import NotPausedError, Runner, RunResult  # noqa: E402

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="centered")


@st.cache_resource
def get_runner() -> Runner:
    return Runner()  # one graph + checkpointer for the whole app process


def init_session() -> None:
    st.session_state.setdefault("phase", "idle")      # idle | needs_input | done
    st.session_state.setdefault("result", None)
    st.session_state.setdefault("request_text", "")


def run_with_progress(action) -> RunResult:
    with st.status("Working…", expanded=True) as status:
        def on_progress(node: str, notes: list[str]) -> None:
            st.write(f"✓ `{node}`" + (f" — {notes[-1]}" if notes else ""))
        result = action(on_progress)
        status.update(label="Paused: the agent has questions" if result.status == "needs_input" else "Done",
                      state="complete", expanded=False)
    return result


def store(result: RunResult) -> None:
    st.session_state.result = result
    st.session_state.phase = result.status


init_session()
st.title("🔎 Talent Market Scout")
st.caption("Turns a hiring request into an evidence-backed market brief from live job postings.")

problems = check_environment()
if problems:
    st.error("Missing configuration:\n\n" + "\n".join(f"- {p}" for p in problems))
    st.stop()
try:
    for w in check_capabilities():
        st.warning(w)
except CapabilityError as exc:
    st.error(str(exc))
    st.stop()

runner = get_runner()

# ---- 1. request ----
if st.session_state.phase == "idle":
    if msg := st.session_state.pop("flash", None):  # shown once, survives the rerun
        st.error(msg)
    with st.form("request"):
        request = st.text_input("Hiring request", placeholder="e.g. Data Analyst, Bangalore")
        if st.form_submit_button("Research market", type="primary") and request.strip():
            st.session_state.request_text = request.strip()
            store(run_with_progress(lambda cb: runner.start(request.strip(), on_progress=cb)))
            st.rerun()

# ---- 2. pause: clarifying questions ----
elif st.session_state.phase == "needs_input":
    result: RunResult = st.session_state.result
    st.info(f"**{st.session_state.request_text}** needs a bit more detail before searching "
            f"(question round {result.round} of {result.max_rounds}).")
    if result.reasons:
        st.caption("Why: " + "; ".join(result.reasons))
    with st.form("answers"):
        # Keys include the round so round 2 starts with empty boxes, not round 1's answers.
        answers = [st.text_input(q, key=f"r{result.round}q{i}") for i, q in enumerate(result.questions)]
        if st.form_submit_button("Continue", type="primary"):
            try:
                store(run_with_progress(lambda cb: runner.resume(result.thread_id, answers, on_progress=cb)))
            except NotPausedError:
                # e.g. the server restarted (in-memory checkpoints are lost) or a double submit.
                st.session_state.phase = "idle"
                st.session_state.flash = "This run is no longer waiting for answers. Please start the request again."
            st.rerun()

# ---- 3. the brief ----
else:
    result = st.session_state.result
    brief = result.brief
    st.markdown(result.markdown)
    col1, col2 = st.columns(2)
    col1.download_button("Download JSON", json.dumps(brief.model_dump(), indent=2, ensure_ascii=False),
                         file_name="market_brief.json", mime="application/json")
    col2.download_button("Download Markdown", result.markdown, file_name="market_brief.md", mime="text/markdown")
    with st.expander("Raw statistics (every number in the brief comes from here)"):
        st.json(result.state["stats"].model_dump())

if st.session_state.phase != "idle" and st.button("New request"):
    st.session_state.phase, st.session_state.result = "idle", None
    st.rerun()
