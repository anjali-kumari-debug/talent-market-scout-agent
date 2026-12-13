"""Skill aggregation: canonical names, counted once per posting.

The LLM is asked for canonical names, but models are not perfectly consistent,
so a small alias table merges the common spelling variants afterwards
("Postgres" and "PostgreSQL" become one skill).
"""

from __future__ import annotations

import re
from collections import defaultdict

from talent_scout.schemas.brief import PostingFacts, SkillStat

# lowercase, punctuation-free variant -> canonical name
ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ts": "TypeScript", "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js", "node js": "Node.js",
    "react": "React", "reactjs": "React", "react js": "React",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel", "advanced excel": "Excel",
    "power bi": "Power BI", "powerbi": "Power BI", "microsoft power bi": "Power BI",
    "sql": "SQL", "structured query language": "SQL",
    "python": "Python", "python3": "Python", "python 3": "Python",
    "aws": "AWS", "amazon web services": "AWS", "gcp": "Google Cloud", "google cloud platform": "Google Cloud",
    "azure": "Azure", "microsoft azure": "Azure",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "ai": "AI", "artificial intelligence": "AI",
    "c sharp": "C#", "c#": "C#", "golang": "Go", "go": "Go",
    "tableau": "Tableau", "git": "Git", "github": "GitHub",
    "communication": "Communication", "communication skills": "Communication",
}


def canonical_skill(name: str) -> str:
    key = re.sub(r"[^a-z0-9+#]+", " ", name.lower()).strip()
    if key in ALIASES:
        return ALIASES[key]
    return name.strip()


def aggregate_skills(facts: list[PostingFacts], n_relevant: int, top_n: int = 15) -> list[SkillStat]:
    """Count each skill once per posting, across relevant postings only."""
    postings_by_skill: dict[str, list[str]] = defaultdict(list)
    display_name: dict[str, str] = {}
    for f in facts:
        if not f.is_relevant:
            continue
        seen: set[str] = set()
        for raw in f.skills:
            if not raw.strip():
                continue
            canon = canonical_skill(raw)
            key = canon.lower()
            if key in seen:
                continue  # once per posting
            seen.add(key)
            display_name.setdefault(key, canon)
            postings_by_skill[key].append(f.posting_id)

    ranked = sorted(postings_by_skill.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:top_n]
    return [
        SkillStat(
            skill=display_name[key],
            n_postings=len(ids),
            share=round(len(ids) / n_relevant, 3) if n_relevant else 0.0,
            denominator=n_relevant,
            evidence_ids=ids,
        )
        for key, ids in ranked
    ]
