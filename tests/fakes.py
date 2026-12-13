"""A scriptable fake LLM so the whole graph can be tested offline, for free.

`FakeLLM.ask_structured` replaces talent_scout.llm.ask_structured: it looks at
the requested schema and returns a sensible object. `FakeLLM.tool_llm` replaces
get_tool_llm: it emits search_jobs tool calls after each human message.
Tests flip the attributes to simulate failures.
"""

from __future__ import annotations

import re
import uuid

from langchain_core.messages import AIMessage, HumanMessage

from talent_scout.schemas.brief import BatchExtraction, BriefNarrative, InsightWording, PostingFacts
from talent_scout.state import AnswerReview, AnswerVerdict, ClarityAssessment, HiringRequest, SearchPlan


class FakeLLM:
    def __init__(self):
        self.searches_per_turn = 1          # tool calls per fetch turn
        self.fail_batch_with_id: str | None = None  # raise for the batch containing this posting id
        self.always_vague = False           # clarity never satisfied
        self.narrative_summary = "The market for this role is active. Several employers are hiring now."
        self.narrative_invents_number = False
        self.scripted_searches: list[list[dict]] = []  # per human turn: the search_jobs args to emit
        self.contradictory_answers: set[str] = set()  # answers the answer-check flags as contradictory
        self.calls: dict[str, int] = {}

    # ---- structured output ----
    def ask_structured(self, schema, system, user):
        self.calls[schema.__name__] = self.calls.get(schema.__name__, 0) + 1
        answered = "Clarifying answers" in user
        vague = ("Engineer, Texas" in user and not answered) or self.always_vague

        if schema is HiringRequest:
            if "Engineer, Texas" in user and not vague:
                return HiringRequest(role="Software Engineer", location="Austin, Texas", country_code="us")
            if "Engineer, Texas" in user:
                return HiringRequest(role="Engineer", location="Texas", country_code="us")
            return HiringRequest(role="Data Analyst", location="Bangalore", country_code="in")

        if schema is ClarityAssessment:
            return ClarityAssessment(
                is_clear=not vague,
                reasons=["'Engineer' is ambiguous"] if vague else ["clear"],
                questions=["Which kind of engineer?", "Which city in Texas?"] if vague else [],
                assumptions_if_proceeding=["Assume software engineer in Austin"],
            )

        if schema is AnswerReview:
            verdicts = []
            for idx, answer in re.findall(r"^\[(\d+)\] Q: .*\n\s+A: (.*)$", user, flags=re.M):
                bad = answer.strip() in self.contradictory_answers
                verdicts.append(AnswerVerdict(
                    question_index=int(idx), status="contradictory" if bad else "clear",
                    reason=f"'{answer.strip()}' is not in Texas" if bad else "specific",
                    follow_up="You said Texas, but that city is elsewhere. Which Texas city?" if bad else "",
                ))
            return AnswerReview(verdicts=verdicts)

        if schema is SearchPlan:
            return SearchPlan(title_variants=["Data Analyst"], where="Bangalore", country_code="in",
                              max_days_old=30, target_postings=100, rationale="test")

        if schema is BatchExtraction:
            ids = re.findall(r"^\[(\S+)\]", user, flags=re.M)
            if self.fail_batch_with_id and self.fail_batch_with_id in ids:
                raise ValueError("simulated malformed output")
            return BatchExtraction(items=[
                PostingFacts(posting_id=i, is_relevant=True, relevance_reason="match",
                             skills=["SQL", "Postgres", "PostgreSQL", "python"],
                             seniority="mid", work_mode="hybrid", work_mode_basis="stated",
                             pay_period_hint="unknown", evidence=["Hybrid role"])
                for i in ids
            ])

        if schema is BriefNarrative:
            ids = re.findall(r"- id=(\S+)", user)
            words = [InsightWording(insight_id=i, statement=f"Rewritten {i}.") for i in ids]
            if self.narrative_invents_number and words:
                words[0] = InsightWording(insight_id=ids[0], statement="About 98765 roles are open.")
            return BriefNarrative(summary=self.narrative_summary, insights=words, recommended_title="Data Analyst")

        raise AssertionError(f"unexpected schema {schema}")

    # ---- tool calling ----
    def tool_llm(self, tools):
        fake = self

        class Bound:
            def invoke(self, messages):
                if isinstance(messages[-1], HumanMessage):
                    if fake.scripted_searches:  # tests choose exactly what the "model" searches
                        turn = fake.scripted_searches.pop(0)
                        return AIMessage("", tool_calls=[
                            {"name": "search_jobs", "id": f"call_{uuid.uuid4().hex[:8]}", "args": args}
                            for args in turn])
                    return AIMessage("", tool_calls=[{
                        "name": "search_jobs", "id": f"call_{uuid.uuid4().hex[:8]}",
                        "args": {"what": f"data analyst {k}", "where": "Bangalore", "country": "in", "pages": 1},
                    } for k in range(fake.searches_per_turn)])
                return AIMessage("Searched the plan's titles.")

        return Bound()
