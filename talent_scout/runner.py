"""Start / resume a run. Shared by the CLI and the Streamlit UI.

A run is identified by its thread_id. The checkpointer (inside the compiled
graph) stores state per thread, so:
    start(request)              -> runs until the brief is ready or the graph pauses
    resume(thread_id, answers)  -> Command(resume=answers) on the SAME thread
"""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from langgraph.types import Command

from talent_scout.config import get_settings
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
            for chunk in self.graph.stream(payload, config, stream_mode="updates"):
                for node, update in chunk.items():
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


def save_run(result: RunResult, folder: str | Path, request: str) -> Path:
    """Write brief.json, brief.md and questions.md (the samples/ format)."""
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    assert result.brief is not None, "only finished runs can be saved"
    (out / "brief.json").write_text(json.dumps(result.brief.model_dump(), indent=2, ensure_ascii=False) + "\n")
    (out / "brief.md").write_text(result.markdown or "")
    qas = result.brief.run_notes.questions_and_answers
    lines = [f"# Run transcript", "", f"**Request:** {request}", ""]
    if qas:
        lines += ["**The agent paused and asked:**", ""]
        lines += [f"- Q: {qa['question']}\n  - A: {qa['answer']}"
                  + (f" ({qa['status']}: {qa['issue']})" if qa.get("status", "ok") != "ok" else "")
                  for qa in qas]
    else:
        lines.append("The request was clear, so the agent did not pause to ask questions.")
    (out / "questions.md").write_text("\n".join(lines) + "\n")
    return out
