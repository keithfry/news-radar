"""Tests for feed download and error reporting."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from types import SimpleNamespace

import pytest
import requests

from newsradar import feed_fetcher

CUTOFF = datetime(2026, 10, 1, tzinfo=timezone.utc)

RSS = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>T</title>
<item><title>Fresh</title><link>https://x/1</link><pubDate>Thu, 15 Oct 2026 10:00:00 GMT</pubDate></item>
<item><title>Old</title><link>https://x/2</link><pubDate>Thu, 01 Jan 2026 10:00:00 GMT</pubDate></item>
</channel></rss>"""


class FakeResponse:
    def __init__(self, status: int, content: bytes, content_type: str = "application/rss+xml", headers=None):
        self.status_code = status
        self.content = content
        self.headers = requests.structures.CaseInsensitiveDict({"content-type": content_type, **(headers or {})})

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Client Error", response=self)


@pytest.fixture
def serve(monkeypatch):
    def _serve(response=None, exc=None):
        def fake_get(url, **kwargs):
            if exc:
                raise exc
            return response
        monkeypatch.setattr(feed_fetcher.requests, "get", fake_get)
    return _serve


def test_parses_items_inside_window(serve):
    serve(FakeResponse(200, RSS))
    result = feed_fetcher.fetch_feed("S", "https://x/feed", CUTOFF)
    assert "error" not in result
    assert [i["title"] for i in result["items"]] == ["Fresh"]


def test_http_error_is_reported(serve):
    serve(FakeResponse(403, b"<html>forbidden</html>", "text/html"))
    result = feed_fetcher.fetch_feed("S", "https://x/feed", CUTOFF)
    assert "403" in result["error"]


def test_connection_error_is_reported(serve):
    serve(exc=requests.exceptions.SSLError("certificate verify failed"))
    result = feed_fetcher.fetch_feed("S", "https://x/feed", CUTOFF)
    assert "certificate verify failed" in result["error"]


def test_html_page_is_reported(serve):
    serve(FakeResponse(200, b"<!DOCTYPE html><html><body><p>blog</body></html>", "text/html"))
    result = feed_fetcher.fetch_feed("S", "https://x/feed", CUTOFF)
    assert result["error"].startswith("not a feed")


def test_empty_valid_feed_is_not_an_error(serve):
    serve(FakeResponse(200, b'<?xml version="1.0"?><rss version="2.0"><channel><title>T</title></channel></rss>'))
    result = feed_fetcher.fetch_feed("S", "https://x/feed", CUTOFF)
    assert result["items"] == []


# --- Retries ----------------------------------------------------------------

RESET = requests.exceptions.ConnectionError("Connection reset by peer")


def ok(title: str) -> FakeResponse:
    return FakeResponse(200, RSS.replace(b"Fresh", title.encode()))


def status(code: int, **headers) -> FakeResponse:
    return FakeResponse(code, b"", headers={k.replace("_", "-"): v for k, v in headers.items()})


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Run fetch_all_feeds over {name: [outcome per attempt]}.

    The last outcome repeats. The returned events list holds feed names, in
    request order, and the number of seconds slept between passes.
    """
    def _run(feeds: dict[str, list]):
        events = []
        remaining = {name: list(outcomes) for name, outcomes in feeds.items()}

        def fake_get(url, **kwargs):
            name = url.rsplit("/", 1)[-1]
            events.append(name)
            outcomes = remaining[name]
            outcome = outcomes.pop(0) if len(outcomes) > 1 else outcomes[0]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(feed_fetcher.requests, "get", fake_get)
        monkeypatch.setattr("time.sleep", events.append)
        csv_path = tmp_path / "feeds.csv"
        csv_path.write_text("Company / Source,Verified,Feed URL,Summary\n" + "".join(
            f"{name},Y,https://x/{name},\n" for name in feeds))
        config = SimpleNamespace(feeds_csv=csv_path, pipeline=SimpleNamespace(lookback_hours=24, arxiv_max_papers=1))
        topic = SimpleNamespace(feeds_csv=None)
        as_of = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
        articles, errors = feed_fetcher.fetch_all_feeds(config, topic, as_of=as_of)
        return [a["title"] for a in articles], errors, events
    return _run


def test_failed_feed_is_retried_after_the_other_feeds(run):
    titles, errors, events = run({"a": [RESET, ok("A")], "b": [ok("B")]})
    assert events == ["a", "b", 15, "a"]
    assert errors == []
    assert titles == ["A", "B"]  # recovered items keep the feed-list order


def test_feed_failing_every_attempt_is_reported_once(run):
    titles, errors, events = run({"a": [RESET], "b": [ok("B")]})
    assert events == ["a", "b", 15, "a", 60, "a"]
    assert errors == [{"source": "a", "feed_url": "https://x/a", "error": "Connection reset by peer"}]
    assert titles == ["B"]


def test_no_wait_when_every_feed_succeeds(run):
    _, _, events = run({"a": [ok("A")], "b": [ok("B")]})
    assert events == ["a", "b"]


def test_waits_are_shared_by_all_failed_feeds(run):
    _, _, events = run({"a": [RESET], "b": [RESET, ok("B")]})
    assert events == ["a", "b", 15, "a", "b", 60, "a"]


@pytest.mark.parametrize("failure", [
    requests.exceptions.ReadTimeout("Read timed out."),
    requests.exceptions.ConnectTimeout("connect timed out"),
    requests.exceptions.ChunkedEncodingError("incomplete read"),
    status(429),
    status(500),
    status(503),
], ids=["read-timeout", "connect-timeout", "cut-off-body", "429", "500", "503"])
def test_temporary_failure_is_retried(run, failure):
    titles, errors, _ = run({"a": [failure, ok("A")]})
    assert titles == ["A"]
    assert errors == []


@pytest.mark.parametrize("failure", [
    requests.exceptions.SSLError("certificate verify failed"),
    requests.exceptions.InvalidURL("bad url"),
    status(403),
    status(404),
    status(410),
    FakeResponse(200, b"<!DOCTYPE html><html><body><p>blog</body></html>", "text/html"),
], ids=["tls", "bad-url", "403", "404", "410", "not-a-feed"])
def test_permanent_failure_is_not_retried(run, failure):
    _, errors, events = run({"a": [failure, ok("A")]})
    assert events == ["a"]
    assert set(errors[0]) == {"source", "feed_url", "error"}


def test_permanent_failure_on_a_retry_stops_retrying(run):
    _, errors, events = run({"a": [RESET, status(404)]})
    assert events == ["a", 15, "a"]
    assert "404" in errors[0]["error"]


def test_retry_after_seconds_lengthens_the_wait(run):
    _, _, events = run({"a": [status(429, Retry_After="40"), ok("A")]})
    assert events == ["a", 40, "a"]


def test_retry_after_never_shortens_the_wait(run):
    _, _, events = run({"a": [status(429, Retry_After="2"), ok("A")]})
    assert events == ["a", 15, "a"]


def test_retry_after_is_capped(run):
    _, _, events = run({"a": [status(503, Retry_After="3600"), ok("A")]})
    assert events == ["a", 120, "a"]


def test_retry_after_date_is_honored(run):
    when = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=60), usegmt=True)
    _, _, events = run({"a": [status(503, Retry_After=when), ok("A")]})
    assert 50 <= events[1] <= 60


def test_unreadable_retry_after_is_ignored(run):
    _, _, events = run({"a": [status(429, Retry_After="soon"), ok("A")]})
    assert events == ["a", 15, "a"]


def test_arxiv_limit_applies_to_a_recovered_feed(run):
    two = RSS.replace(b"<item><title>Old", b"<item><title>Second</title><pubDate>Thu, 15 Oct 2026 09:00:00 GMT"
                      b"</pubDate></item><item><title>Old")
    titles, _, _ = run({"arXiv": [RESET, FakeResponse(200, two)]})
    assert titles == ["Fresh"]
