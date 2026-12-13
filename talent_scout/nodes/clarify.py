"""Steps 1-2: intake the request, decide if it is clear, and pause to ask if not.

Flow:  intake -> assess_clarity --(clear)--> plan_search
                      |
                      +--(unclear)--> ask_user [interrupt] -> validate_answers -> intake -> ...

Node jobs:
- intake            LLM: free text (+ checked answers) -> HiringRequest
- assess_clarity    LLM + hard rules: clear or not? writes the 1-3 questions
- ask_user          the pause ONLY (interrupt); stores the raw answers
- validate_answers  code rules + LLM: is each answer vague or contradictory? writes follow-ups

Why ask_user is its own tiny node: when a run resumes, LangGraph re-runs the
interrupted node FROM THE TOP. If the LLM call that writes the questions lived
in the same node, it would run again on resume and could produce different
questions from the ones the user just answered. Keeping ask_user free of LLM
calls makes the re-run harmless.
"""

from __future__ import annotations

from typing import Any, Literal

from langgraph.types import interrupt

from talent_scout.config import SUPPORTED_COUNTRIES, get_settings, redact_secrets
from talent_scout.llm import ask_structured
from talent_scout.prompts import ANSWER_CHECK_SYSTEM, CLARITY_SYSTEM, INTAKE_SYSTEM
from talent_scout.state import QA, AgentState, AnswerReview, ClarityAssessment, HiringRequest

MAX_QUESTIONS = 3  # spec: 1-3 targeted questions
MAX_ANSWER_CHARS = 500  # an answer is a short clarification, not a document
NO_ANSWER = "(no answer)"


def _qa_block(state: AgentState) -> str:
    qas = state.get("clarifications") or []
    if not qas:
        return ""
    lines = "\n".join(
        f"- Q: {qa.question}\n  A: {qa.answer}" + (f"  [{qa.status}: {qa.issue}]" if qa.status != "ok" else "")
        for qa in qas
    )
    return f"\n\nClarifying answers so far:\n{lines}"


def intake(state: AgentState) -> dict[str, Any]:
    """Step 1: turn free text (plus any answers) into a typed HiringRequest."""
    errors: list[str] = []
    try:
        req = ask_structured(
            HiringRequest,
            INTAKE_SYSTEM,
            f"Hiring request: {state['raw_request']}{_qa_block(state)}",
        )
    except Exception as exc:  # malformed output after retries; no interrupt() in this node
        # Recovery: an empty request. The hard rules then ask the user for role and location.
        req = HiringRequest()
        errors.append(redact_secrets(f"intake: request parsing failed ({type(exc).__name__}); asking the user instead."))
    if req.country_code:
        req = req.model_copy(update={"country_code": req.country_code.lower().strip()})
    prefs = state.get("preferences")
    if prefs:  # explicit form choices win over what the LLM read from the text
        req = req.model_copy(update=prefs.model_dump(exclude_none=True))
    return {"request": req, **({"errors": errors} if errors else {})}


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
    llm_error = None
    try:
        verdict = ask_structured(
            ClarityAssessment,
            CLARITY_SYSTEM,
            f"Original request: {state['raw_request']}\n"
            f"Parsed fields: {req.model_dump_json()}{_qa_block(state)}",
        )
    except Exception as exc:  # malformed output after retries
        # Recovery: judge by the hard rules alone (missing role/location, unsupported country).
        verdict = ClarityAssessment(is_clear=True, reasons=["LLM clarity check unavailable; hard rules only."],
                                    questions=[], assumptions_if_proceeding=[])
        llm_error = redact_secrets(f"assess_clarity: LLM check failed ({type(exc).__name__}); used hard rules only.")

    problems = _hard_rule_problems(req)
    if problems:
        verdict = verdict.model_copy(update={
            "is_clear": False,
            "reasons": [r for r, _ in problems] + verdict.reasons,
            "questions": [q for _, q in problems] + verdict.questions,
        })

    # Answers that validate_answers flagged force another round, whatever the LLM
    # thought of the re-parsed request. Its follow-ups replace the LLM's own
    # questions so the user is not asked the same thing twice in different words.
    follow_ups = state.get("follow_up_questions") or []
    if follow_ups:
        verdict = verdict.model_copy(update={
            "is_clear": False,
            # Drop the LLM's reasons if it thought the request was clear: they'd contradict the override.
            "reasons": ["Some answers were vague or contradictory."] + ([] if verdict.is_clear else verdict.reasons),
            "questions": [q for _, q in problems] + follow_ups,
        })

    # Enforce the 1-3 question limit in code, not by trusting the model.
    questions = list(dict.fromkeys(q.strip() for q in verdict.questions if q.strip()))[:MAX_QUESTIONS]
    if not verdict.is_clear and not questions:
        questions = ["Could you describe the role and location more specifically?"]
    verdict = verdict.model_copy(update={"questions": questions if not verdict.is_clear else []})

    update: dict[str, Any] = {"clarity": verdict}
    if llm_error:
        update["errors"] = [llm_error]
    if not verdict.is_clear and rounds >= get_settings().max_clarify_rounds:
        # Vague answers twice in a row: stop asking, proceed, and say so in the brief.
        update["assumptions"] = [
            f"Request still ambiguous after {rounds} clarification round(s); proceeded with defaults."
        ] + verdict.assumptions_if_proceeding
        # Transparency: say exactly what stayed unresolved, in the brief's warnings.
        update["warnings"] = [f"Unresolved after {rounds} round(s): {q}" for q in questions]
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
    # Only cheap, repeat-safe work after interrupt(): this node re-runs from the
    # top on resume, so the LLM check of the answers lives in validate_answers.
    return {
        "pending_answers": _normalise_answers(resume_value, questions),
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
    }


# Answers that never need an LLM to be judged vague.
VAGUE_ANSWERS = {
    "dunno", "idk", "i dont know", "i don't know", "don't know", "dont know", "not sure", "no idea",
    "whatever", "any", "anything", "anywhere", "anyone", "doesn't matter", "doesnt matter",
    "no preference", "n/a", "na", "none", "?", "-", "same", "you decide", "up to you",
}


def _rule_status(answer: str) -> str | None:
    """'unanswered' / 'vague' from simple rules, or None if the LLM must judge it."""
    if answer == NO_ANSWER:
        return "unanswered"
    if answer.lower().strip(" .!?") in VAGUE_ANSWERS or len(answer.strip()) < 2:
        return "vague"
    return None


def validate_answers(state: AgentState) -> dict[str, Any]:
    """Check this round's answers: unanswered, vague or contradictory?

    Cheap rules first ("dunno", blank); the LLM judges the rest, because only it
    can see that "Denver" contradicts "Texas". Flagged answers get a follow-up
    question that assess_clarity will ask next round (bounded by max rounds).
    """
    pending = state.get("pending_answers") or []
    checked = [qa.model_copy() for qa in pending]
    follow_ups: list[str] = []
    notes: list[str] = []

    for qa in checked:
        status = _rule_status(qa.answer)
        if status:
            qa.status = status
            qa.issue = "no answer given" if status == "unanswered" else f"'{qa.answer}' does not pick an option"

    to_judge = [i for i, qa in enumerate(checked) if qa.status == "ok"]
    if to_judge:
        listing = "\n".join(f"[{i}] Q: {checked[i].question}\n    A: {checked[i].answer}" for i in to_judge)
        try:
            review = ask_structured(
                AnswerReview, ANSWER_CHECK_SYSTEM,
                f"Original request: {state['raw_request']}\n\nAnswers to check:\n{listing}",
            )
            for v in review.verdicts:
                if v.question_index in to_judge and v.status != "clear":
                    qa = checked[v.question_index]
                    qa.status, qa.issue = v.status, v.reason
                    if v.follow_up.strip():
                        follow_ups.append(v.follow_up.strip())
        except Exception as exc:  # no interrupt() in this node, so nothing to swallow
            notes.append(f"Answer check failed ({exc.__class__.__name__}); answers accepted as given.")

    # Rule-flagged answers re-ask the original question, saying why.
    for qa in checked:
        if qa.status in ("unanswered", "vague") and not any(qa.question in f for f in follow_ups):
            prefix = "Still needed" if qa.status == "unanswered" else "Please be more specific"
            follow_ups.insert(0, f"{prefix}: {qa.question}")

    flagged = [qa for qa in checked if qa.status != "ok"]
    if flagged:
        notes.append(f"Answer check: {len(flagged)} of {len(checked)} answer(s) need a follow-up.")
    return {
        "clarifications": checked,
        "pending_answers": [],
        "follow_up_questions": list(dict.fromkeys(follow_ups))[:MAX_QUESTIONS],
        "notes": notes,
    }
