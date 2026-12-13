"""Steps 1-2: intake the request, decide if it is clear, and pause to ask if not.

Flow:  intake -> assess_clarity --(clear)--> plan_search
                      |
                      +--(unclear)--> ask_user [interrupt] -> intake (re-parse with answers) -> ...

Why ask_user is its own tiny node: when a run resumes, LangGraph re-runs the
interrupted node FROM THE TOP. If the LLM call that writes the questions lived
in the same node, it would run again on resume and could produce different
questions from the ones the user just answered. Keeping ask_user free of LLM
calls makes the re-run harmless.
"""

from __future__ import annotations

from typing import Any, Literal

from langgraph.types import interrupt

from talent_scout.config import SUPPORTED_COUNTRIES, get_settings
from talent_scout.llm import ask_structured
from talent_scout.prompts import CLARITY_SYSTEM, INTAKE_SYSTEM
from talent_scout.state import QA, AgentState, ClarityAssessment, HiringRequest

MAX_QUESTIONS = 3  # spec: 1-3 targeted questions
MAX_ANSWER_CHARS = 500  # an answer is a short clarification, not a document
NO_ANSWER = "(no answer)"


def _qa_block(state: AgentState) -> str:
    qas = state.get("clarifications") or []
    if not qas:
        return ""
    lines = "\n".join(f"- Q: {qa.question}\n  A: {qa.answer}" for qa in qas)
    return f"\n\nClarifying answers so far:\n{lines}"


def intake(state: AgentState) -> dict[str, Any]:
    """Step 1: turn free text (plus any answers) into a typed HiringRequest."""
    req = ask_structured(
        HiringRequest,
        INTAKE_SYSTEM,
        f"Hiring request: {state['raw_request']}{_qa_block(state)}",
    )
    if req.country_code:
        req = req.model_copy(update={"country_code": req.country_code.lower().strip()})
    return {"request": req}


def _hard_rule_problems(req: HiringRequest) -> list[tuple[str, str]]:
    """Checks that don't need an LLM: (reason, question) pairs."""
    problems = []
    if not req.role:
        problems.append(("No role given.", "Which role are you hiring for?"))
    if not req.location:
        problems.append(("No location given.", "Which city or region should we research?"))
    elif req.country_code not in SUPPORTED_COUNTRIES:
        covered = ", ".join(sorted(SUPPORTED_COUNTRIES.values()))
        problems.append((
            f"Location '{req.location}' is outside the jobs data coverage.",
            f"Our job data covers {covered}. Which location in one of these should we use?",
        ))
    return problems


def assess_clarity(state: AgentState) -> dict[str, Any]:
    """Decision 1 input: is the request clear enough to search?

    The LLM judges ambiguity ("Engineer", "Texas"); hard rules catch what must
    never slip through (missing role/location, unsupported country).
    """
    req = state["request"]
    rounds = state.get("clarify_rounds", 0)
    verdict = ask_structured(
        ClarityAssessment,
        CLARITY_SYSTEM,
        f"Original request: {state['raw_request']}\n"
        f"Parsed fields: {req.model_dump_json()}{_qa_block(state)}",
    )

    problems = _hard_rule_problems(req)
    if problems:
        verdict = verdict.model_copy(update={
            "is_clear": False,
            "reasons": [r for r, _ in problems] + verdict.reasons,
            "questions": [q for _, q in problems] + verdict.questions,
        })

    # Enforce the 1-3 question limit in code, not by trusting the model.
    questions = list(dict.fromkeys(q.strip() for q in verdict.questions if q.strip()))[:MAX_QUESTIONS]
    if not verdict.is_clear and not questions:
        questions = ["Could you describe the role and location more specifically?"]
    verdict = verdict.model_copy(update={"questions": questions if not verdict.is_clear else []})

    update: dict[str, Any] = {"clarity": verdict}
    if not verdict.is_clear and rounds >= get_settings().max_clarify_rounds:
        # Vague answers twice in a row: stop asking, proceed, and say so in the brief.
        update["assumptions"] = [
            f"Request still ambiguous after {rounds} clarification round(s); proceeded with defaults."
        ] + verdict.assumptions_if_proceeding
    return update


def route_after_clarity(state: AgentState) -> Literal["ask_user", "plan_search"]:
    """Conditional edge for decision 1: clarify or skip."""
    if state["clarity"].is_clear:
        return "plan_search"
    if state.get("clarify_rounds", 0) >= get_settings().max_clarify_rounds:
        return "plan_search"  # out of rounds; assumptions were recorded
    return "ask_user"


def _clean(answer: Any) -> str:
    text = " ".join(str(answer if answer is not None else "").split())[:MAX_ANSWER_CHARS]
    return text or NO_ANSWER


def _normalise_answers(resume_value: Any, questions: list[str]) -> list[QA]:
    """Turn whatever the caller resumed with into one QA per question.

    Accepted shapes: a list (one answer per question, in order), a dict
    {"answers": [...]} or a single free-text string answering everything.
    Missing answers become "(no answer)"; extra answers are kept as a note on
    the last question rather than silently dropped. Empty or missing answers
    are not an error: assess_clarity simply judges the request still unclear.
    """
    if isinstance(resume_value, dict):
        resume_value = resume_value.get("answers", "")
    if isinstance(resume_value, (list, tuple)):
        answers = [_clean(a) for a in resume_value]
        answers += [NO_ANSWER] * (len(questions) - len(answers))
        if len(answers) > len(questions) and questions:
            extra = "; ".join(a for a in answers[len(questions):] if a != NO_ANSWER)
            answers = answers[: len(questions)]
            if extra:
                answers[-1] = f"{answers[-1]} (also: {extra})"
        return [QA(question=q, answer=a) for q, a in zip(questions, answers)]
    return [QA(question=" / ".join(questions), answer=_clean(resume_value))]


def ask_user(state: AgentState) -> dict[str, Any]:
    """Step 2 pause. interrupt() saves state via the checkpointer and stops the run.

    The caller resumes with Command(resume=answers); interrupt() then RETURNS
    those answers and the node finishes normally.
    """
    questions = state["clarity"].questions
    rounds = state.get("clarify_rounds", 0)
    # Everything the caller needs to show the pause, as plain JSON-safe data.
    resume_value = interrupt({
        "type": "clarification",
        "questions": questions,
        "reasons": state["clarity"].reasons,
        "round": rounds + 1,
        "max_rounds": get_settings().max_clarify_rounds,
    })
    return {
        "clarifications": _normalise_answers(resume_value, questions),
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
    }
