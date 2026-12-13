import httpx

from talent_scout.tools.adzuna import fetch_postings, search_jobs
from tests.conftest import make_result


def test_parses_postings_and_predicted_salary(fake_adzuna):
    fake_adzuna.handler = lambda req: httpx.Response(
        200, json={"count": 2, "results": [make_result(1), make_result(2, predicted="1")]}
    )
    postings, total, errors = fetch_postings("data analyst", "Bangalore", "in", 30, pages=1)
    assert total == 2 and not errors
    assert postings[0].company == "Company 1"
    assert postings[0].salary_is_predicted is False
    assert postings[1].salary_is_predicted is True


def test_retries_rate_limit_then_succeeds(fake_adzuna):
    responses = iter([httpx.Response(429), httpx.Response(200, json={"count": 1, "results": [make_result(1)]})])
    fake_adzuna.handler = lambda req: next(responses)
    postings, _, errors = fetch_postings("data analyst", "", "in", 30, pages=1)
    assert len(postings) == 1 and not errors
    assert len(fake_adzuna.calls) == 2


def test_auth_error_fails_fast_without_crashing(fake_adzuna):
    fake_adzuna.handler = lambda req: httpx.Response(401, text="bad key")
    postings, _, errors = fetch_postings("data analyst", "", "in", 30, pages=1)
    assert postings == [] and "HTTP 401" in errors[0]
    assert len(fake_adzuna.calls) == 1  # no pointless retries


def test_timeout_is_reported_not_raised(fake_adzuna):
    def boom(req):
        raise httpx.ReadTimeout("slow")
    fake_adzuna.handler = boom
    content, artifact = search_jobs.func("data analyst", "", "in")
    assert content.startswith("ERROR") and artifact["postings"] == []


def test_unsupported_country_is_rejected(fake_adzuna):
    content, artifact = search_jobs.func("data analyst", "Lagos", "ng")
    assert "not supported" in content and artifact["postings"] == []
    assert fake_adzuna.calls == []


def test_pagination_stops_on_short_page(fake_adzuna):
    fake_adzuna.results_per_call = 10  # fewer than 50 -> last page
    postings, _, _ = fetch_postings("data analyst", "", "in", 30, pages=4)
    assert len(postings) == 10 and len(fake_adzuna.calls) == 1


def test_posting_links_drop_tracking_params_that_carry_the_app_id(fake_adzuna):
    """Regression: Adzuna puts the caller's app id in utm_source; it must never reach saved artifacts."""
    import httpx

    from talent_scout.tools.adzuna import fetch_postings
    from tests.conftest import make_result
    r = make_result(1)
    r["redirect_url"] = "https://www.adzuna.in/land/ad/123?se=abc&utm_medium=api&utm_source=test-id&v=XYZ"
    fake_adzuna.handler = lambda req: httpx.Response(200, json={"count": 1, "results": [r]})
    postings, _, _ = fetch_postings("data analyst", "", "in", 30, pages=1)
    url = postings[0].redirect_url
    assert "test-id" not in url and "utm_" not in url
    assert url.startswith("https://www.adzuna.in/land/ad/123") and "se=abc" in url and "v=XYZ" in url
