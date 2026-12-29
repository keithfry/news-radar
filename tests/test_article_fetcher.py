"""Tests for article download, retries and skipped sites."""

from __future__ import annotations

import pytest
import requests

from newsradar import article_fetcher

URL = "https://news.example.com/story"
GUARDIAN = "https://www.theguardian.com/technology/2026/dec/29/story"
PAGE = "<html><title>Story</title><article>" + "Some article text. " * 50 + "</article></html>"


class FakeResponse:
    def __init__(self, status: int = 200, headers=None, url: str = URL):
        self.status_code = status
        self.text = PAGE
        self.url = url
        self.headers = requests.structures.CaseInsensitiveDict({"content-type": "text/html", **(headers or {})})

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Error", response=self)


@pytest.fixture
def web(monkeypatch):
    """Serve the given responses in order; record requested URLs and waits."""
    class Web:
        responses: list = []
        requested: list = []
        waits: list = []

    web = Web()
    web.responses, web.requested, web.waits = [], [], []

    def fake_get(url, **kwargs):
        web.requested.append(url)
        return web.responses.pop(0)

    monkeypatch.setattr(article_fetcher.requests, "get", fake_get)
    monkeypatch.setattr(article_fetcher.time, "sleep", web.waits.append)
    return web


def test_server_error_is_retried_once(web):
    web.responses = [FakeResponse(520), FakeResponse()]
    text, title = article_fetcher.fetch_article_text_and_title(URL)
    assert "Some article text." in text
    assert title == "Story"
    assert web.waits == [article_fetcher._RETRY_WAIT]


def test_gives_up_after_second_server_error(web):
    web.responses = [FakeResponse(520), FakeResponse(520)]
    assert article_fetcher.fetch_article_text(URL) is None
    assert len(web.requested) == 2


@pytest.mark.parametrize("asked, waited", [("30", 30), ("3600", article_fetcher._MAX_RETRY_WAIT)])
def test_retry_after_is_followed_up_to_the_cap(web, asked, waited):
    web.responses = [FakeResponse(503, {"Retry-After": asked}), FakeResponse()]
    assert article_fetcher.fetch_article_text(URL)
    assert web.waits == [waited]


@pytest.mark.parametrize("status", [401, 403, 404, 429])
def test_client_errors_are_not_retried(web, status):
    web.responses = [FakeResponse(status)]
    assert article_fetcher.fetch_article_text(URL) is None
    assert len(web.requested) == 1
    assert web.waits == []


@pytest.mark.parametrize("url", [GUARDIAN, "https://theguardian.com/x", "https://amp.theguardian.com/x"])
def test_guardian_pages_are_never_requested(web, url):
    assert article_fetcher.fetch_article_text(url) is None
    assert web.requested == []


def test_redirect_to_the_guardian_is_discarded(web):
    web.responses = [FakeResponse(url=GUARDIAN)]
    assert article_fetcher.fetch_article_text("https://links.example.com/abc") is None


def test_similar_domain_is_not_skipped(web):
    web.responses = [FakeResponse(url="https://nottheguardian.com/x")]
    assert article_fetcher.fetch_article_text("https://nottheguardian.com/x")


def test_skipped_site_keeps_the_feed_summary(web):
    articles = [{"link": GUARDIAN, "summary": "Feed blurb"}]
    article_fetcher.enrich_with_full_text(articles, url_workers=1, char_cap=100, log=lambda _: None)
    assert articles[0]["body"] == "Feed blurb"
