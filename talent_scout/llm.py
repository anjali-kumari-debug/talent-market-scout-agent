"""LLM construction. Every LLM call in the project goes through here.

The provider is configurable: LLM_MODEL="provider:model" is passed to
LangChain's init_chat_model, e.g.
    anthropic:claude-opus-5-5   (default)
    openai:<model>              (needs `pip install langchain-openai`)
    google_genai:<model>        (needs `pip install langchain-google-genai`)

Because the agent depends on tool calling and structured output, we check the
model's capability profile before a run and refuse models that lack either.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Sequence, TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from talent_scout.config import get_settings

T = TypeVar("T", bound=BaseModel)

# Environment variable each provider reads its key from.
PROVIDER_KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google_genai": "GOOGLE_API_KEY",
}


class CapabilityError(RuntimeError):
    pass


def provider_of(model_id: str) -> str:
    return model_id.split(":", 1)[0] if ":" in model_id else "anthropic"


def _build(model_id: str) -> BaseChatModel:
    kwargs: dict[str, Any] = {"max_tokens": 16000, "max_retries": 2, "timeout": 120}
    if provider_of(model_id) == "anthropic":
        # Anthropic-only setting: how much the model thinks (low = faster, cheaper).
        kwargs["effort"] = get_settings().llm_effort
    if ":" not in model_id:
        model_id = f"anthropic:{model_id}"
    return init_chat_model(model_id, **kwargs)


@lru_cache
def get_llm() -> BaseChatModel:
    return _build(get_settings().llm_model)


@lru_cache
def get_fallback_llm() -> BaseChatModel | None:
    fallback = get_settings().llm_fallback_model
    return _build(fallback) if fallback else None


def check_capabilities(model: BaseChatModel | None = None) -> list[str]:
    """Fail fast if the model can't do tool calling or structured output.

    LangChain models expose a capability `profile` (a dict). Returns warnings
    when the profile is missing, since we can't verify in that case.
    """
    model = model or get_llm()
    profile = getattr(model, "profile", None) or {}
    if not profile:
        return [f"No capability profile for {get_settings().llm_model}; tool calling and structured output are unverified."]
    missing = [cap for cap in ("tool_calling", "structured_output") if profile.get(cap) is False]
    if missing:
        raise CapabilityError(f"Model {get_settings().llm_model} lacks required capabilities: {', '.join(missing)}.")
    return []


def check_environment() -> list[str]:
    """Problems that would stop a real run (missing keys), as readable messages."""
    s = get_settings()
    problems = []
    for model_id in filter(None, [s.llm_model, s.llm_fallback_model]):
        key = PROVIDER_KEY_ENV.get(provider_of(model_id))
        if key and not os.getenv(key):
            problems.append(f"{key} is not set (needed for {model_id}).")
    missing = [name for name, value in (("ADZUNA_APP_ID", s.adzuna_app_id), ("ADZUNA_APP_KEY", s.adzuna_app_key))
               if not value]
    if missing:  # name only what is actually missing
        problems.append(f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} not set.")
    return problems


def _structured(model: BaseChatModel, schema: type[T]) -> Runnable:
    # method="json_schema" uses the provider's native structured-output mode.
    # (Some newer Claude models reject the older "forced tool call" approach.)
    return model.with_structured_output(schema, method="json_schema")


def ask_structured(schema: type[T], system: str, user: str) -> T:
    """Call the LLM and get back a validated Pydantic object (never free text).

    Reliability layers, in order:
    1. the SDK retries API errors (max_retries=2)
    2. .with_retry() re-asks once if the output fails validation
    3. .with_fallbacks() switches to LLM_FALLBACK_MODEL if it is configured
    """
    runnable = _structured(get_llm(), schema).with_retry(stop_after_attempt=2)
    fallback = get_fallback_llm()
    if fallback is not None:
        runnable = runnable.with_fallbacks([_structured(fallback, schema)])
    return runnable.invoke([SystemMessage(system), HumanMessage(user)])


def get_tool_llm(tools: Sequence[Any]) -> Runnable:
    """The model with tools bound (the model decides which tool calls to make)."""
    runnable = get_llm().bind_tools(tools)
    fallback = get_fallback_llm()
    if fallback is not None:
        runnable = runnable.with_fallbacks([fallback.bind_tools(tools)])
    return runnable

