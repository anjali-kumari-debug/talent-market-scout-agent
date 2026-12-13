"""Start / resume a run. Shared by the CLI and the Streamlit UI.

A run is identified by its thread_id. The checkpointer (inside the compiled
graph) stores state per thread, so:
    start(request)              -> runs until the brief is ready or the graph pauses
    resume(thread_id, answers)  -> Command(resume=answers) on the SAME thread
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from langgraph.types import Command

from talent_scout.config import get_settings, redact_secrets
from talent_scout.graph import build_graph
from talent_scout.schemas.brief import MarketBrief
from talent_scout.state import Preferences

ProgressFn = Callable[[str, list[str]], None]  # (node name, notes from that node)


@dataclass
class RunResult:
    thread_id: str
    status: Literal["needs_input", "done", "interrupted", "lost"]
    kind: Literal["clarification", "plan_approval", ""] = ""   # which pause, when status == needs_input
    plan: dict[str, Any] = field(default_factory=dict)          # the plan to approve (plan_approval only)
    questions: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    round: int = 0          # which clarification round this pause is (1-based)
    max_rounds: int = 0
    brief: Optional[MarketBrief] = None
    markdown: Optional[str] = None
    state: dict[str, Any] = field(default_factory=dict)


class NotPausedError(ValueError):
    """resume() was called for a thread that is not waiting for answers."""


class RunBusyError(RuntimeError):
    """This thread is already executing (e.g. a double click or a UI rerun)."""


class Runner:
    def __init__(self, graph=None):
        self.graph = graph or build_graph()
        self._lock = threading.Lock()
        self._busy: set[str] = set()   # thread ids executing right now

    def start(self, request: str, on_progress: Optional[ProgressFn] = None, *,
              thread_id: Optional[str] = None, preferences: Optional[Preferences] = None,
              approve_plan: Optional[bool] = None) -> RunResult:
        """Start a run. With a caller-chosen thread_id this is idempotent: a thread
        that already has checkpoints is never started a second time (no duplicate
        searches if the UI submits twice); its current status is returned instead."""
        thread_id = thread_id or str(uuid.uuid4())
        if self.graph.get_state(self._config(thread_id)).values:
            return self.status(thread_id)
        payload: dict[str, Any] = {"raw_request": request}
        if preferences and preferences.model_dump(exclude_none=True):
            payload["preferences"] = preferences
        if approve_plan is not None:
            payload["approve_plan"] = approve_plan
        return self._drive(payload, thread_id, on_progress)

    def status(self, thread_id: str) -> RunResult:
        """Rebuild a RunResult from the checkpointer alone (used after a UI rerun)."""
        snap = self.graph.get_state(self._config(thread_id))
        if snap.interrupts:
            return self._paused(thread_id, snap.interrupts[0].value)
        if not snap.values:  # unknown thread, e.g. the server restarted and in-memory checkpoints are gone
            return RunResult(thread_id, "lost")
        if getattr(snap, "next", ()):  # stopped between nodes (e.g. the page was refreshed mid-run)
            return RunResult(thread_id, "interrupted", state=snap.values)
        v = snap.values
        return RunResult(thread_id, "done", brief=v.get("brief"), markdown=v.get("brief_markdown"), state=v)

    def continue_run(self, thread_id: str, on_progress: Optional[ProgressFn] = None) -> RunResult:
        """Finish a run that stopped between nodes. stream(None) restarts from the last
        checkpoint, so nodes that already finished (including tool calls) are not re-run."""
        if not getattr(self.graph.get_state(self._config(thread_id)), "next", ()):
            return self.status(thread_id)
        return self._drive(None, thread_id, on_progress)

    def _config(self, thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id},
                # Bounded parallelism: at most N analysis batches call the LLM at the same time.
                "max_concurrency": get_settings().llm_max_concurrency}

    def _paused(self, thread_id: str, value: dict[str, Any]) -> RunResult:
        if value.get("type") == "plan_approval":
            return RunResult(thread_id, "needs_input", kind="plan_approval", plan=value["plan"],
                             state=self.graph.get_state(self._config(thread_id)).values)
        return RunResult(thread_id, "needs_input", kind="clarification", questions=value["questions"],
                         reasons=value.get("reasons", []),
                         round=value.get("round", 0), max_rounds=value.get("max_rounds", 0),
                         state=self.graph.get_state(self._config(thread_id)).values)

    def pending(self, thread_id: str) -> Optional[dict[str, Any]]:
        """The open clarification request for this thread, or None.

        Read from the checkpointer, so it survives a UI page reload as long as
        the process (and its in-memory checkpointer) is alive.
        """
        snapshot = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        return snapshot.interrupts[0].value if snapshot.interrupts else None

    def resume(self, thread_id: str, answers: list[str] | str | dict[str, Any], on_progress: Optional[ProgressFn] = None) -> RunResult:
        # Without this check, resuming an unknown or finished thread would
        # silently start a NEW run with no request (LangGraph runs from START).
        if self.pending(thread_id) is None:
            raise NotPausedError(f"Run {thread_id} is not waiting for answers (unknown, finished or already resumed).")
        return self._drive(Command(resume=answers), thread_id, on_progress)

    def _drive(self, payload: Any, thread_id: str, on_progress: Optional[ProgressFn]) -> RunResult:
        with self._lock:
            if thread_id in self._busy:
                raise RunBusyError(f"Run {thread_id} is already executing.")
            self._busy.add(thread_id)
        try:
            config = self._config(thread_id)
            # Step timings go to stdout (visible in hosting logs). Only node names and seconds:
            # never the request, posting text or anything secret.
            run_tag, last = thread_id[:8], time.monotonic()
            print(f"[run {run_tag}] started", flush=True)
            for chunk in self.graph.stream(payload, config, stream_mode="updates"):
                for node, update in chunk.items():
                    now = time.monotonic()
                    print(f"[run {run_tag}] {node} finished after {now - last:.1f}s", flush=True)
                    last = now
                    if node == "__interrupt__":
                        return self._paused(thread_id, update[0].value)
                    if on_progress:
                        upd = update if isinstance(update, dict) else {}
                        notes = upd.get("notes", []) + [f"Warning: {w}" for w in upd.get("warnings", [])]
                        on_progress(node, notes)
            return self.status(thread_id)
        finally:
            with self._lock:
                self._busy.discard(thread_id)


def posting_snapshot(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Every analysed posting with the fields the numbers are built from (no full descriptions)."""
    from talent_scout.analytics.skills import canonical_skill
    from talent_scout.nodes.analyse import relevant_postings, select_for_analysis
    analysed, _ = select_for_analysis(state)
    relevant = {p.id for p in relevant_postings(state)}
    facts = {f.posting_id: f for f in state.get("extractions") or []}
    rows = []
    for p in analysed:
        f = facts.get(p.id)
        rows.append({
            "id": p.id, "title": p.title, "company": p.company, "location": p.location, "created": p.created,
            "salary_min": p.salary_min, "salary_max": p.salary_max, "salary_is_predicted": p.salary_is_predicted,
            "salary_currency": p.salary_currency, "url": p.redirect_url, "source_query": p.source_query,
            "relevant": p.id in relevant, "has_facts": f is not None,
            "skills": sorted({canonical_skill(s) for s in f.skills}) if f else [],
            "pay_period_hint": f.pay_period_hint if f else None,
        })
    return rows


SOURCE = {
    "provider": "Adzuna",
    "endpoint": "https://api.adzuna.com/v1/api/jobs/{country}/search/{page} (credentials omitted)",
    "attribution": "Job postings and salary data: the Adzuna API (https://www.adzuna.com).",
    "stored_evidence": "Posting ID, title, company, location, date, stated salary, Adzuna link. "
                       "Description text is not stored.",
}


def run_metadata(result: RunResult, request: str, started_at: Optional[str]) -> dict[str, Any]:
    """Provenance for a saved run: when, which model, which source, every search attempt and the funnel."""
    v, notes = result.state, result.brief.run_notes
    counts = v.get("search_counts")
    return {
        "request": request,
        "thread_id": result.thread_id,
        "started_at": started_at or notes.generated_at,
        "finished_at": notes.generated_at,
        "model": notes.model,
        "source": SOURCE,
        "search_plan": v["search_plan"].model_dump() if v.get("search_plan") else None,
        "search_attempts": [r.model_dump(exclude={"postings"}) for r in v.get("search_log") or []],
        "broaden_retries": notes.broaden_retries,
        "counts": {"fetched_unique": notes.postings_fetched_unique, "title_match": notes.postings_title_match,
                   "analysed": notes.postings_analysed, "relevant": notes.postings_relevant,
                   "batches": notes.batches, "failed_batches": notes.failed_batches,
                   "funnel": counts.model_dump() if counts else {}},
        "questions_and_answers": notes.questions_and_answers,
        "assumptions": notes.assumptions,
        "warnings": notes.warnings,
        "errors": notes.errors,
    }


def save_run(result: RunResult, folder: str | Path, request: str, started_at: Optional[str] = None) -> Path:
    """Write the samples/ format: brief.json, brief.md, questions.md, run_metadata.json,
    stats.json and postings.json. Every file passes through redact_secrets before it is written."""
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    assert result.brief is not None, "only finished runs can be saved"

    def write(name: str, text: str) -> None:
        (out / name).write_text(redact_secrets(text))

    def dump(obj: Any) -> str:
        return json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n"

    write("brief.json", dump(result.brief.model_dump()))
    write("brief.md", result.markdown or "")
    write("run_metadata.json", dump(run_metadata(result, request, started_at)))
    # Traceability: the full statistics and a snapshot of every analysed posting, so each number
    # in the brief can be re-derived (python -m evals.verify_sample <folder>).
    stats = result.state.get("stats")
    if stats is not None:
        write("stats.json", dump(stats.model_dump()))
    write("postings.json", dump(posting_snapshot(result.state)))
    qas = result.brief.run_notes.questions_and_answers
    lines = [f"# Run transcript", "", f"**Request:** {request}", ""]
    if qas:
        lines += ["**The agent paused and asked:**", ""]
        lines += [f"- Q: {qa['question']}\n  - A: {qa['answer']}"
                  + (f" ({qa['status']}: {qa['issue']})" if qa.get("status", "ok") != "ok" else "")
                  for qa in qas]
    else:
        lines.append("The request was clear, so the agent did not pause to ask questions.")
    write("questions.md", "\n".join(lines) + "\n")
    return out
