"""Stage-1 relevance: a cheap, deterministic title check.

Job searches return noise ("Data Entry Clerk" for "Data Analyst"). This filter
decides which postings count toward the "enough postings?" decision. The LLM
does a second, more careful relevance check during analysis (stage 2).

Rule: after dropping seniority and filler words, a title matches a title
variant if it contains the variant's HEAD NOUN (its last word: analyst,
engineer, nurse) and shares MORE than half of the variant's words. So for a
two-word variant like "Data Analyst" both words must appear: "Financial
Analyst" does not count. Several title variants keep recall up.
"""

from __future__ import annotations

import re

SENIORITY_WORDS = {
    "senior", "sr", "junior", "jr", "lead", "principal", "staff", "head", "chief",
    "intern", "internship", "trainee", "associate", "entry", "level", "mid",
    "graduate", "i", "ii", "iii", "iv", "1", "2", "3",
}
FILLER_WORDS = {"and", "of", "the", "a", "an", "for", "with", "in", "to", "at", "or"}


def _stem(word: str) -> str:
    """Very small plural stripper: engineers -> engineer, analysts -> analyst."""
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def title_tokens(title: str) -> list[str]:
    words = re.sub(r"[^a-z0-9+#]+", " ", title.lower()).split()
    return [_stem(w) for w in words if w not in SENIORITY_WORDS and w not in FILLER_WORDS]


def title_matches(title: str, variants: list[str]) -> bool:
    tokens = set(title_tokens(title))
    if not tokens:
        return False
    for variant in variants:
        v_tokens = title_tokens(variant)
        if not v_tokens:
            continue
        head = v_tokens[-1]
        if head not in tokens:
            continue
        overlap = len(set(v_tokens) & tokens) / len(set(v_tokens))
        if overlap > 0.5:
            return True
    return False


# Seniority words that clearly contradict a requested level. Only explicit
# conflicts are filtered here; anything subtler is left to the LLM (stage 2).
JUNIOR_WORDS = {"intern", "internship", "trainee", "junior", "jr", "graduate", "entry", "apprentice", "fresher"}
SENIOR_WORDS = {"senior", "sr", "lead", "principal", "staff", "head", "director", "vp", "chief"}
CONFLICTS = {
    "senior": JUNIOR_WORDS, "lead": JUNIOR_WORDS,
    "intern": SENIOR_WORDS, "junior": SENIOR_WORDS,
    "mid": {"intern", "internship", "trainee", "apprentice", "principal", "director", "vp", "chief", "head"},
}


def seniority_conflict(title: str, seniority: str | None) -> bool:
    """True if the title's own words contradict the requested seniority."""
    words = set(re.sub(r"[^a-z0-9]+", " ", title.lower()).split())
    return bool(words & CONFLICTS.get(seniority or "", set()))
