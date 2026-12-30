"""Fetch recent feed entries for a topic."""

import csv
import re
import sys
import time
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path

import feedparser
import requests

from .config import Config
from .topics import Topic

_FEED_TIMEOUT = 30
# Seconds to wait before each retry pass over the feeds that failed.
_RETRY_WAITS = (15, 60)
# Longest wait a server's Retry-After header can ask for.
_MAX_RETRY_WAIT = 120
# A time of exactly midnight in a raw timestamp. The lookbehind keeps it from
# matching inside 10:00:00 or the +00:00 offset.
_MIDNIGHT = re.compile(r"(?<![\d:+-])00:00(:00(\.0+)?)?(?![\d:.])")


def load_feeds(csv_path: Path) -> list[dict]:
    """Load verified feeds from a topic's feeds CSV.

    The optional Dates column takes "day" for a feed whose clock times are
    nominal, such as one that stamps every post 12:00 but puts it up later.
    """
    feeds = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("Verified", "").strip().upper() != "Y":
                continue
            url = row.get("Feed URL", "").strip()
            source = row.get("Company / Source", "").strip()
            if not url or not source:
                continue
            dates = (row.get("Dates") or "").strip().lower()
            if dates not in ("", "day"):
                raise ValueError(f"{csv_path}: Dates for {source!r} must be \"day\" or empty, got {dates!r}")
            feeds.append({"source": source, "feed_url": url, "date_only": dates == "day"})
    return feeds


def parse_entry_date(entry) -> datetime | None:
    for attr in ("published_parsed", "updated_parsed"):
        t = getattr(entry, attr, None)
        if t:
            try:
                return datetime(*t[:6], tzinfo=timezone.utc)
            except Exception:
                pass
    return None


def _is_date_only(entry) -> bool:
    """True when the entry's timestamp gives a day but no real time."""
    raw = (entry.get("published") if entry.get("published_parsed") else entry.get("updated")) or ""
    return ":" not in raw or _MIDNIGHT.search(raw) is not None


def _window_time(entry, pub: datetime, source: str, date_only: bool) -> datetime:
    """The time that decides which run a post belongs to.

    A post with only a date counts as published when that day ends. A morning
    run would otherwise find it too old the day after it appeared. Back-to-back
    windows still pick it up exactly once.
    """
    if date_only:
        return pub.replace(hour=0, minute=0, second=0) + timedelta(days=1)
    # arXiv really does announce at midnight, and drops the papers a day later.
    if _is_date_only(entry) and not is_arxiv(source):
        return pub + timedelta(days=1)
    return pub


def _feed_error(source: str, feed_url: str, error: str) -> dict:
    print(f"[warn] failed to fetch {feed_url}: {error}", file=sys.stderr)
    return {"source": source, "feed_url": feed_url, "error": error}


def _is_temporary(error: requests.RequestException) -> bool:
    """True when the same request might succeed a minute later."""
    if isinstance(error, requests.HTTPError):
        status = error.response.status_code
        return status == 429 or status >= 500
    # SSLError is a ConnectionError, but a bad certificate stays bad.
    if isinstance(error, requests.exceptions.SSLError):
        return False
    return isinstance(
        error,
        (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError),
    )


def _retry_after_seconds(error: requests.RequestException) -> float:
    """Seconds asked for by a Retry-After header, or 0 if absent or unreadable."""
    value = error.response.headers.get("Retry-After", "") if error.response is not None else ""
    if value.isdecimal():
        return int(value)
    try:
        return (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds()
    except (TypeError, ValueError):
        return 0


def fetch_feed(
    source: str,
    feed_url: str,
    cutoff: datetime,
    as_of: datetime | None = None,
    date_only: bool = False,
) -> dict:
    """Fetch one feed once. date_only ignores the clock times in its timestamps.

    Returns {source, feed_url, items}, or {source, feed_url, error}. A temporary
    failure also has retry_after, the seconds the server asked us to wait (0 if
    it didn't say).
    """
    # Download with requests rather than letting feedparser fetch: requests
    # verifies TLS against certifi (the macOS system bundle lacks some roots)
    # and raises on HTTP errors, which feedparser silently returns as an
    # empty feed.
    try:
        resp = requests.get(feed_url, headers={"User-Agent": feedparser.USER_AGENT}, timeout=_FEED_TIMEOUT)
        resp.raise_for_status()
    except requests.RequestException as e:
        result = _feed_error(source, feed_url, str(e))
        if _is_temporary(e):
            result["retry_after"] = _retry_after_seconds(e)
        return result

    parsed = feedparser.parse(resp.content, response_headers={"content-type": resp.headers.get("content-type", "")})
    if parsed.bozo and not parsed.entries:
        return _feed_error(source, feed_url, f"not a feed: {parsed.bozo_exception}")

    items = []
    for entry in parsed.entries:
        pub = parse_entry_date(entry)
        if pub:
            window_time = _window_time(entry, pub, source, date_only)
            if window_time <= cutoff or (as_of and window_time > as_of):
                continue

        summary = getattr(entry, "summary", "") or ""
        summary = re.sub(r"<[^>]+>", "", summary).strip()

        items.append({
            "title": getattr(entry, "title", "").strip(),
            "link": getattr(entry, "link", "").strip(),
            "published": pub.isoformat() if pub else None,
            "summary": summary,
            "source": source,
            "feed_url": feed_url,
        })

    return {"source": source, "feed_url": feed_url, "items": items}


def is_arxiv(source: str) -> bool:
    return "arxiv" in source.lower()


def fetch_all_feeds(
    config: Config,
    topic: Topic,
    hours: int | None = None,
    as_of: datetime | None = None,
) -> tuple[list[dict], list[dict]]:
    """Fetch verified feeds for the given topic.

    Every feed is tried once, then the feeds that failed for a temporary reason
    are tried again after each wait in _RETRY_WAITS.

    Args:
        config: loaded Config, provides the default feeds_csv path and pipeline defaults.
        topic:  Topic whose feeds to fetch. Uses topic.feeds_csv instead of
                config.feeds_csv if the topic overrides it.
        hours:  Lookback window in hours (defaults to config.pipeline.lookback_hours).
        as_of:  Upper bound for item publication time (defaults to now).

    Returns:
        (articles, errors) where articles is a flat list of item dicts and
        errors is a list of {source, feed_url, error} dicts.
    """
    if hours is None:
        hours = config.pipeline.lookback_hours

    feeds = load_feeds(topic.feeds_csv or config.feeds_csv)
    reference = as_of or datetime.now(timezone.utc)
    cutoff = reference - timedelta(hours=hours)

    articles: list[dict] = []
    errors: list[dict] = []

    def fetch(feed: dict) -> dict:
        return fetch_feed(feed["source"], feed["feed_url"], cutoff, as_of=as_of, date_only=feed["date_only"])

    results = [fetch(feed) for feed in feeds]
    for wait in _RETRY_WAITS:
        retry = [i for i, result in enumerate(results) if "retry_after" in result]
        if not retry:
            break
        asked = max(results[i]["retry_after"] for i in retry)
        wait = max(wait, min(asked, _MAX_RETRY_WAIT))
        print(f"[info] retrying {len(retry)} failed feed(s) in {wait:.0f}s", file=sys.stderr)
        time.sleep(wait)
        for i in retry:
            results[i] = fetch(feeds[i])

    for feed, result in zip(feeds, results):
        if "error" in result:
            result.pop("retry_after", None)
            errors.append(result)
        else:
            items = result["items"]
            if is_arxiv(feed["source"]):
                items = items[: config.pipeline.arxiv_max_papers]
            articles.extend(items)

    return articles, errors
