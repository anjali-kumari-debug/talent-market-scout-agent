"""LLM construction. Every LLM call in the project goes through here."""

from __future__ import annotations

from typing import TypeVar

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from talent_scout.config import get_settings

T = TypeVar("T", bound=BaseModel)


def get_llm() -> ChatAnthropic:
    s = get_settings()
    return ChatAnthropic(
        model=s.llm_model,
        effort=s.llm_effort,   # sets output_config.effort (low = faster/cheaper)
        max_tokens=16000,
        max_retries=2,         # SDK retries 429/5xx/connection errors itself
        timeout=120,
    )


def ask_structured(schema: type[T], system: str, user: str) -> T:
    """Call the LLM and get back a validated Pydantic object (never free text).

    method="json_schema" uses the API's native structured-output feature: the
    response is constrained to the schema, then validated by Pydantic.
    .with_retry() re-asks once if validation still fails (malformed output).
    """
    runnable = get_llm().with_structured_output(schema, method="json_schema").with_retry(
        stop_after_attempt=2
    )
    return runnable.invoke([SystemMessage(system), HumanMessage(user)])
