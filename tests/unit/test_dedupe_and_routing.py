from talent_scout.nodes.search import dedupe_postings, route_enough_postings
from talent_scout.state import Posting


def p(id, title="Data Analyst", company="Acme", location="Bangalore", title_match=True, description=""):
    return Posting(id=id, title=title, company=company, location=location, title_match=title_match,
                   description=description)


def test_dedupe_same_id():
    assert len(dedupe_postings([p("1"), p("1")])) == 1


def test_dedupe_same_job_on_two_boards():
    # Different ids, same normalised title/company/location AND the same ad text (punctuation, case).
    ad = "Join our analytics team to build SQL dashboards."
    assert len(dedupe_postings([p("1", title="Data Analyst", description=ad),
                                p("2", title="data analyst!", description=ad.upper())])) == 1


def test_dedupe_keeps_two_real_openings_at_one_employer():
    # Same title/company/city but different ad text (or no text to compare): two openings, keep both.
    assert len(dedupe_postings([p("1", description="Marketing analytics team."),
                                p("2", description="Finance reporting team.")])) == 2
    assert len(dedupe_postings([p("1"), p("2")])) == 2


def test_dedupe_keeps_unknown_company_jobs():
    assert len(dedupe_postings([p("1", company=None), p("2", company=None)])) == 2


def test_enough_postings_routing():
    many = [p(str(i), company=f"C{i}") for i in range(30)]
    few = many[:3]
    assert route_enough_postings({"postings": many, "broaden_retries": 0}) == "enough"
    assert route_enough_postings({"postings": few, "broaden_retries": 0}) == "broaden"
    assert route_enough_postings({"postings": few, "broaden_retries": 2}) == "enough"  # retries used up
    # Only title-matched postings count toward "enough".
    noisy = [p(str(i), company=f"C{i}", title_match=False) for i in range(30)]
    assert route_enough_postings({"postings": noisy, "broaden_retries": 0}) == "broaden"
