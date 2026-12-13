"""Token-aware batching for LLM analysis.

Each posting is turned into a compact text line. Batches are closed when they
reach a token budget OR a posting count, whichever comes first.

Tokens are ESTIMATED as characters / 4 (a standard rule of thumb for English).
That is free and works offline; the budget is generous enough that a +/-20%
estimation error never matters.
"""

from __future__ import annotations

from talent_scout.state import Posting

DESCRIPTION_CHARS = 1200  # Adzuna snippets are short anyway; this caps outliers


def estimate_tokens(text: str) -> int:
    return len(text) // 4 + 1


def posting_line(p: Posting) -> str:
    desc = " ".join(p.description.split())[:DESCRIPTION_CHARS]
    return f"[{p.id}] {p.title} | {p.company or 'unknown company'} | {p.location or ''}\n{desc}"


def make_batches(postings: list[Posting], max_postings: int, token_budget: int) -> list[list[Posting]]:
    batches: list[list[Posting]] = []
    current: list[Posting] = []
    used = 0
    for p in postings:
        cost = estimate_tokens(posting_line(p))
        if current and (len(current) >= max_postings or used + cost > token_budget):
            batches.append(current)
            current, used = [], 0
        current.append(p)
        used += cost
    if current:
        batches.append(current)
    return batches
