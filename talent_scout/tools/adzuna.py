"""The jobs API (Adzuna) exposed as a LangChain tool.

Design choices worth explaining:

1. `response_format="content_and_artifact"`: the tool returns two things.
   - content: a short text summary. This is all the LLM sees, so 200 postings
     don't flood its context window.
   - artifact: {"postings": [...], "total_available": N}. LangGraph stores it
     on the ToolMessage, and our own code (collect_postings) reads it there.

2. Failures never raise out of the tool. Rate limits (429), server errors (5xx)
   and timeouts are retried with exponential backoff; if they still fail, the
   tool returns an "ERROR: ..." summary and an empty artifact, so the graph
   keeps going and the brief can report the problem.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Optional

import httpx
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from langchain_core.tools import tool

from talent_scout.config import COUNTRY_CURRENCY, SUPPORTED_COUNTRIES, get_settings, redact_secrets
from talent_scout.state import Posting

BASE_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
MAX_HTTP_ATTEMPTS = 3

# Tests replace these: a client with a fake transport, and a no-wait sleep.
_http_client: Optional[httpx.Client] = None
_sleep = time.sleep


def _client() -> httpx.Client:
    global _http_client
    if _http_client is None:
        _http_client = httpx.Client(timeout=get_settings().http_timeout_s)
    return _http_client


class JobsApiError(Exception):
    pass


def _get_page(country: str, page: int, params: dict[str, Any]) -> dict[str, Any]:
    """GET one results page, retrying transient failures with backoff."""
    url = BASE_URL.format(country=country, page=page)
    last_problem = "unknown error"
    for attempt in range(MAX_HTTP_ATTEMPTS):
        try:
            resp = _client().get(url, params=params)
        except httpx.TimeoutException:
            last_problem = "timeout"
        except httpx.HTTPError as exc:
            last_problem = f"network error: {exc.__class__.__name__}"
        else:
            if resp.status_code == 200:
                try:
                    data = resp.json()
                except ValueError:
                    raise JobsApiError("malformed response: body is not JSON") from None
                if not isinstance(data, dict):
                    raise JobsApiError(f"malformed response: expected a JSON object, got {type(data).__name__}")
                return data
            if resp.status_code in (401, 403):
                raise JobsApiError(f"HTTP {resp.status_code}: authentication failed (check ADZUNA_APP_ID / ADZUNA_APP_KEY)")
            if resp.status_code not in RETRYABLE_STATUS:
                # 400/401/403 etc. won't fix themselves; fail fast.
                raise JobsApiError(redact_secrets(f"HTTP {resp.status_code}: {resp.text[:200]}"))
            last_problem = f"HTTP {resp.status_code}"
            retry_after = resp.headers.get("Retry-After")
            if retry_after and retry_after.isdigit():
                _sleep(min(int(retry_after), 10))
                continue
        if attempt < MAX_HTTP_ATTEMPTS - 1:
            _sleep(2**attempt)  # 1s, 2s
    raise JobsApiError(f"gave up after {MAX_HTTP_ATTEMPTS} attempts ({last_problem})")


def _clean(text: Any) -> str:
    return " ".join(str(text or "").split())


def _iso_utc(value: Any) -> Optional[str]:
    """Adzuna dates like '2026-12-01T10:00:00Z' -> '2026-12-01T10:00:00+00:00'; junk -> None."""
    try:
        ts = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc).isoformat(timespec="seconds")


def _url(value: Any) -> Optional[str]:
    """http(s) links only, without tracking parameters.

    Adzuna puts the caller's app id in `utm_source`; keeping it would leak a credential
    into saved briefs. Any parameter carrying the app id is dropped as well.
    """
    url = str(value or "").strip()
    if not url.startswith(("https://", "http://")):
        return None
    app_id = get_settings().adzuna_app_id
    parts = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
             if not k.lower().startswith("utm_") and not (app_id and v == app_id)]
    return urlunsplit(parts._replace(query=urlencode(query)))


def _to_posting(raw: dict[str, Any], source_query: str, country: str = "") -> Optional[Posting]:
    """Map one Adzuna result to our Posting model. None if it lacks an id or title."""

    def _num(value: Any) -> Optional[float]:
        try:
            num = float(value) if value not in (None, "") else None
        except (TypeError, ValueError):
            return None
        return num if num is not None and num > 0 else None

    def _name(obj: Any) -> Optional[str]:
        return _clean(obj.get("display_name")) or None if isinstance(obj, dict) else None

    job_id, title = _clean(raw.get("id")), _clean(raw.get("title"))
    if not job_id or not title:
        return None
    salary_min, salary_max = _num(raw.get("salary_min")), _num(raw.get("salary_max"))
    return Posting(
        id=job_id,
        title=title,
        company=_name(raw.get("company")),
        location=_name(raw.get("location")),
        salary_min=salary_min,
        salary_max=salary_max,
        # Adzuna sends 1/0 (number or string): 1 = Adzuna estimated the pay, the employer did not state it.
        salary_is_predicted=str(raw.get("salary_is_predicted", "0")).strip() == "1",
        salary_currency=COUNTRY_CURRENCY.get(country) if (salary_min or salary_max) else None,
        created=_iso_utc(raw.get("created")),
        description=_clean(raw.get("description")),  # Adzuna returns a snippet, not the full ad
        contract_time=raw.get("contract_time") if isinstance(raw.get("contract_time"), str) else None,
        category=(raw.get("category") or {}).get("label") if isinstance(raw.get("category"), dict) else None,
        redirect_url=_url(raw.get("redirect_url")),
        source_query=source_query,
        country=country,
    )


def fetch_postings(what: str, where: str, country: str, max_days_old: int, pages: int,
                   exclude_terms: list[str] | None = None) -> tuple[list[Posting], int, list[str]]:
    """Fetch up to `pages` pages. Returns (postings, total_available, errors).

    Plain function (not the tool) so tests and other code can call it directly.
    """
    s = get_settings()
    params: dict[str, Any] = {
        "app_id": s.adzuna_app_id,
        "app_key": s.adzuna_app_key,
        "what": what,
        "results_per_page": s.results_per_page,
        "max_days_old": max_days_old,
        "content-type": "application/json",
    }
    if where.strip():
        params["where"] = where  # omitted = whole country
    if exclude_terms:
        params["what_exclude"] = " ".join(t.strip() for t in exclude_terms if t.strip())

    postings: list[Posting] = []
    total, errors = 0, []
    query_label = f"{what} | {where or 'all of ' + country.upper()}"
    for page in range(1, pages + 1):
        try:
            data = _get_page(country, page, params)
        except JobsApiError as exc:
            errors.append(redact_secrets(f"search '{query_label}' page {page}: {exc}"))
            break  # keep what we already have
        results = data.get("results")
        if not isinstance(results, list):
            errors.append(f"search '{query_label}' page {page}: malformed response (no 'results' list)")
            break
        try:
            total = int(data.get("count") or total)
        except (TypeError, ValueError):
            pass  # a bad count is not worth losing the postings over
        parsed = [_to_posting(r, query_label, country) if isinstance(r, dict) else None for r in results]
        skipped = sum(p is None for p in parsed)
        if skipped:
            errors.append(f"search '{query_label}' page {page}: skipped {skipped} malformed result(s)")
        postings.extend(p for p in parsed if p is not None)
        if len(results) < s.results_per_page:
            break  # last page reached
    return postings, total, errors


def _artifact(postings: list[Posting], total: int) -> dict:
    return {"postings": [p.model_dump() for p in postings], "total_available": total}


@tool(response_format="content_and_artifact", parse_docstring=True)
def search_jobs(what: str, where: str, country: str, max_days_old: int = 30, pages: int = 1,
                exclude_terms: list[str] | None = None) -> tuple[str, dict]:
    """Search live job postings on Adzuna.

    Args:
        what: Job title or keywords, e.g. "data analyst". Use one title per call.
        where: City or region, e.g. "Bangalore". Empty string searches the whole country.
        country: Two-letter lowercase country code, e.g. "in", "us", "gb".
        max_days_old: Only return postings created in the last N days.
        pages: Number of 50-result pages to fetch (1-4). Use more pages for common roles.
        exclude_terms: Optional words to exclude, e.g. ["intern"]. Use the plan's exclude_terms.
    """
    s = get_settings()
    country = country.lower().strip()
    if country not in SUPPORTED_COUNTRIES:
        return f"ERROR: country '{country}' is not supported. Supported: {', '.join(sorted(SUPPORTED_COUNTRIES))}.", _artifact([], 0)
    if not (s.adzuna_app_id and s.adzuna_app_key):
        return "ERROR: Adzuna credentials are missing (set ADZUNA_APP_ID and ADZUNA_APP_KEY).", _artifact([], 0)

    pages = max(1, min(int(pages), s.max_pages_per_call))
    max_days_old = max(1, min(int(max_days_old), 90))
    postings, total, errors = fetch_postings(what, where, country, max_days_old, pages, exclude_terms)

    titles = sorted({p.title for p in postings})[:8]
    summary = (
        f"Fetched {len(postings)} postings for '{what}' in '{where or country.upper()}' "
        f"(about {total} available, last {max_days_old} days). Sample titles: {titles}."
    )
    if errors:
        summary = "ERROR (partial results kept): " + "; ".join(errors) + " " + summary
    return summary, _artifact(postings, total)
