"""Start / resume a run. Shared by the CLI and the Streamlit UI.

A run is identified by its thread_id. The checkpointer (inside the compiled
graph) stores state per thread, so:
    start(request)              -> runs until the brief is ready or the graph pauses
    resume(thread_id, answers)  -> Command(resume=answers) on the SAME thread
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from langgraph.types import Command

from talent_scout.config import get_settings
from talent_scout.graph import build_graph
from talent_scout.schemas.brief import MarketBrief

ProgressFn = Callable[[str, list[str]], None]  # (node name, notes from that node)


@dataclass
class RunResult:
    thread_id: str
    status: Literal["needs_input", "done"]
    questions: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    round: int = 0          # which clarification round this pause is (1-based)
    max_rounds: int = 0
    brief: Optional[MarketBrief] = None
    markdown: Optional[str] = None
    state: dict[str, Any] = field(default_factory=dict)


class NotPausedError(ValueError):
    """resume() was called for a thread that is not waiting for answers."""


class Runner:
    def __init__(self, graph=None):
        self.graph = graph or build_graph()

    def start(self, request: str, on_progress: Optional[ProgressFn] = None) -> RunResult:
        thread_id = str(uuid.uuid4())
        return self._drive({"raw_request": request}, thread_id, on_progress)

    def pending(self, thread_id: str) -> Optional[dict[str, Any]]:
        """The open clarification request for this thread, or None.

        Read from the checkpointer, so it survives a UI page reload as long as
        the process (and its in-memory checkpointer) is alive.
        """
        snapshot = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        return snapshot.interrupts[0].value if snapshot.interrupts else None

    def resume(self, thread_id: str, answers: list[str] | str, on_progress: Optional[ProgressFn] = None) -> RunResult:
        # Without this check, resuming an unknown or finished thread would
        # silently start a NEW run with no request (LangGraph runs from START).
        if self.pending(thread_id) is None:
            raise NotPausedError(f"Run {thread_id} is not waiting for answers (unknown, finished or already resumed).")
        return self._drive(Command(resume=answers), thread_id, on_progress)

    def _drive(self, payload: Any, thread_id: str, on_progress: Optional[ProgressFn]) -> RunResult:
        config = {"configurable": {"thread_id": thread_id},
                  # Bounded parallelism: at most N analysis batches call the LLM at the same time.
                  "max_concurrency": get_settings().llm_max_concurrency}
        for chunk in self.graph.stream(payload, config, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    value = update[0].value
                    return RunResult(thread_id, "needs_input", questions=value["questions"],
                                     reasons=value.get("reasons", []),
                                     round=value.get("round", 0), max_rounds=value.get("max_rounds", 0),
                                     state=self.graph.get_state(config).values)
                if on_progress:
                    upd = update if isinstance(update, dict) else {}
                    notes = upd.get("notes", []) + [f"Warning: {w}" for w in upd.get("warnings", [])]
                    on_progress(node, notes)
        state = self.graph.get_state(config).values
        return RunResult(thread_id, "done", brief=state.get("brief"), markdown=state.get("brief_markdown"), state=state)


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
