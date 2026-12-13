from talent_scout.analytics.batching import make_batches
from talent_scout.analytics.relevance import title_matches
from talent_scout.analytics.skills import aggregate_skills, canonical_skill
from talent_scout.schemas.brief import PostingFacts
from talent_scout.state import Posting


def f(i, skills, relevant=True):
    return PostingFacts(posting_id=str(i), is_relevant=relevant, relevance_reason="", skills=skills,
                        seniority="mid", work_mode="unknown", pay_period_hint="unknown")


# ---- skills ----

def test_variants_merge_and_count_once_per_posting():
    stats = aggregate_skills([f(1, ["Postgres", "PostgreSQL", "postgres"]), f(2, ["PostgreSQL"])], n_relevant=2)
    assert [(s.skill, s.n_postings, s.share) for s in stats] == [("PostgreSQL", 2, 1.0)]


def test_irrelevant_postings_ignored_and_ranked():
    stats = aggregate_skills([f(1, ["SQL", "JS"]), f(2, ["SQL"]), f(3, ["Cobol"], relevant=False)], n_relevant=2)
    assert [s.skill for s in stats] == ["SQL", "JavaScript"]


def test_canonical_skill():
    assert canonical_skill("MS Excel") == "Excel"
    assert canonical_skill("node.js") == "Node.js"
    assert canonical_skill("Snowflake") == "Snowflake"   # unknown names kept as written


# ---- relevance (stage 1) ----

def test_title_rule():
    v = ["Data Analyst", "Business Data Analyst"]
    assert title_matches("Senior Data Analyst", v)
    assert title_matches("Data Analysts - Remote", v)
    assert not title_matches("Data Entry Clerk", v)        # head noun 'analyst' missing
    assert not title_matches("Financial Analyst", ["Data Analyst"])  # head noun alone is not enough
    assert title_matches("Business Analyst", ["Business Data Analyst"])  # 2 of 3 words incl. head
    assert title_matches("Registered Nurse", ["Nurse"])
    assert not title_matches("", v)


# ---- batching ----

def posts(n, desc=""):
    return [Posting(id=str(i), title="Data Analyst", description=desc) for i in range(n)]


def test_batches_split_by_count():
    batches = make_batches(posts(250), max_postings=40, token_budget=100_000)
    assert [len(b) for b in batches] == [40] * 6 + [10]


def test_batches_split_by_token_budget():
    batches = make_batches(posts(10, desc="x" * 4000), max_postings=40, token_budget=1000)
    # each posting ~ 300+ tokens (description capped at 1200 chars) -> 3 per batch
    assert all(len(b) <= 3 for b in batches) and sum(map(len, batches)) == 10


def test_no_postings_no_batches():
    assert make_batches([], 40, 12_000) == []
