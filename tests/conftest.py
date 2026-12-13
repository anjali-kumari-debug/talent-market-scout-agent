"""Shared test fixtures: fake Adzuna HTTP responses and settings without real keys."""

from __future__ import annotations

import httpx
import pytest

from talent_scout import config
from talent_scout.tools import adzuna


def make_result(i: int, title: str = "Data Analyst", company: str | None = None, predicted: str = "0") -> dict:
    return {
        "id": str(i),
        "title": title,
        "company": {"display_name": company or f"Company {i}"},
        "location": {"display_name": "Bangalore, Karnataka"},
        "salary_min": 600000,
        "salary_max": 900000,
        "salary_is_predicted": predicted,
        "created": "2026-12-01T10:00:00Z",
        "description": "SQL, Python, Postgres and Tableau. Hybrid role.",
        "redirect_url": f"https://example.com/{i}",
        "category": {"label": "IT Jobs"},
    }


@pytest.fixture(autouse=True)
def fake_settings(request, monkeypatch):
    if request.node.get_closest_marker("live"):
        yield  # live tests use the real keys from .env
        return
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    monkeypatch.setattr(adzuna, "_sleep", lambda *_: None)  # no real backoff waits (this module only)
    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()
    adzuna._http_client = None


@pytest.fixture
def fake_adzuna():
    """Install a fake HTTP transport. Set `.handler` to control responses."""

    class Fake:
        calls: list[httpx.Request] = []
        results_per_call = 50

        def handler(self, request: httpx.Request) -> httpx.Response:
            n = self.results_per_call
            base = len(self.calls) * 1000
            return httpx.Response(200, json={"count": n, "results": [make_result(base + i) for i in range(n)]})

    fake = Fake()
    fake.calls = []

    def transport(request: httpx.Request) -> httpx.Response:
        fake.calls.append(request)
        return fake.handler(request)

    adzuna._http_client = httpx.Client(transport=httpx.MockTransport(transport))
    return fake
