"""Check the LLM's per-posting facts against the posting text itself.

The extraction model reads untrusted text and can misread or be misled, so
nothing it returns is used until it is checked here:
- every skill must appear in the posting (alias-aware: "Postgres" backs "PostgreSQL")
- every evidence quote must be copied verbatim (whitespace and case ignored)
- a work mode counts only if it was STATED, not inferred
- a pay period hint needs pay-period wording in the text
"""

from __future__ import annotations

import re

from talent_scout.analytics.skills import ALIASES, canonical_skill
from talent_scout.schemas.brief import ExtractionAudit, PostingFacts
from talent_scout.state import Posting

PAY_PERIOD_WORDS = re.compile(
    r"per\s+(hour|hr|day|month|annum|year)|hourly|daily|monthly|annual(ly)?|yearly|\bp\.\s?a\b\.?|/\s?(hr|hour|day|month|mo|year|yr)\b"
    r"|\bpa\b|\blpa\b|\bctc\b",
    re.IGNORECASE,
)


def _norm(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9+#]+", " ", text.lower()).strip() + " "


def posting_text(p: Posting) -> str:
    return f"{p.title} {p.company or ''} {p.description}"


def skill_supported(skill: str, text_norm: str) -> bool:
    canon = canonical_skill(skill).lower()
    candidates = {_norm(skill).strip(), _norm(canon).strip()}
    candidates |= {k for k, v in ALIASES.items() if v.lower() == canon}
    return any(c and f" {c} " in text_norm for c in candidates)


def verify_facts(item: PostingFacts, posting: Posting, audit: ExtractionAudit) -> PostingFacts:
    raw = posting_text(posting)
    text_norm = _norm(raw)
    squashed = " ".join(raw.lower().split())

    skills = [s for s in item.skills if s.strip() and skill_supported(s, text_norm)]
    audit.unsupported_skills += len([s for s in item.skills if s.strip()]) - len(skills)

    evidence = [q for q in item.evidence if q.strip() and " ".join(q.lower().split()) in squashed][:3]
    audit.unsupported_evidence += len([q for q in item.evidence if q.strip()]) - len(evidence)

    update: dict = {"skills": skills, "evidence": evidence}
    if item.work_mode != "unknown" and item.work_mode_basis != "stated":
        update |= {"work_mode": "unknown", "work_mode_basis": "unknown"}
        audit.inferred_work_mode_cleared += 1
    if item.pay_period_hint != "unknown" and not PAY_PERIOD_WORDS.search(raw):
        update["pay_period_hint"] = "unknown"
        audit.unsupported_pay_period_cleared += 1
    return item.model_copy(update=update)
