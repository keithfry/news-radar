"""Tests for the read-along transcript on digest pages."""

from __future__ import annotations

import re
from datetime import datetime
from zoneinfo import ZoneInfo

from newsradar.html_generator import _CSS, _READ_ALONG_JS, generate_html

_DATE = datetime(2026, 12, 19, 8, 0, tzinfo=ZoneInfo("America/New_York"))
_MP3 = "https://example.com/techradar/AI/2026-12/ai-radar-2026-12-19.mp3"


def _digest(**kwargs) -> str:
    return generate_html(
        newsletters=[],
        articles=[{"title": "New model release", "link": "https://example.com/a1",
                   "source": "Example Blog", "summary": "A model came out.", "tags": ["model"]}],
        papers=[],
        errors=[],
        date=_DATE,
        **kwargs,
    )


def _player(html: str) -> str:
    return re.search(r'<div class="podcast-player"[^>]*>', html).group(0)


def test_player_links_transcript_and_chapters_next_to_the_audio():
    player = _player(_digest(mp3_url=_MP3))
    base = _MP3.removesuffix(".mp3")
    assert f'data-transcript="{base}.transcript.json"' in player
    assert f'data-chapters="{base}.chapters.json"' in player


def test_m4a_audio_links_the_same_files():
    player = _player(_digest(mp3_url="https://example.com/x/ai-radar-2026-12-19.m4a"))
    assert 'data-transcript="https://example.com/x/ai-radar-2026-12-19.transcript.json"' in player


def test_transcript_url_is_escaped():
    player = _player(_digest(mp3_url='https://example.com/a"b&c.mp3'))
    assert 'data-transcript="https://example.com/a&quot;b&amp;c.transcript.json"' in player


def test_panel_starts_hidden_after_the_player_and_before_the_help_line():
    html = _digest(mp3_url=_MP3)
    panel = '<details class="read-along" hidden><summary>Read along</summary><div class="ra-body"></div></details>'
    assert html.count(panel) == 1
    assert html.index('class="podcast-player"') < html.index(panel) < html.index('class="kb-help"')


def test_script_runs_last_on_podcast_pages():
    html = _digest(mp3_url=_MP3)
    assert html.count(_READ_ALONG_JS) == 1
    assert html.endswith(_READ_ALONG_JS + "</body>\n</html>\n")


def test_pages_without_audio_have_no_read_along():
    html = _digest()
    assert '<details class="read-along"' not in html
    assert "data-transcript" not in html
    assert _READ_ALONG_JS not in html


def test_script_follows_audio_and_seeks_on_click():
    js = _READ_ALONG_JS
    for event in ("'timeupdate'", "'seeked'", "'toggle'", "'play'"):
        assert event in js, event
    # Per-frame checks keep the highlight on time at 1.5x and 2x speed.
    assert "requestAnimationFrame(tick)" in js
    assert "audio.currentTime = t" in js
    assert "getAttribute('href')" in js
    for cls in ("ra-line", "ra-chapter", "ra-via", "ra-seek", "ra-play", "now-playing", "active"):
        assert cls in js, cls
    # Each story shows its card's source line and headline, linked when the card is.
    assert "querySelector('.via')" in js
    assert "a.href = link.getAttribute('href')" in js
    assert "a.rel = 'noopener'" in js
    # The panel scrolls itself, never the page.
    assert "scrollIntoView" not in js


def test_inline_css_styles_the_panel_and_playing_card():
    for selector in (".read-along", ".ra-body", ".ra-chapter", ".ra-via", ".ra-seek", ".ra-line.active",
                     ".card.now-playing", ".card.kb-selected.now-playing", ".ra-play", ".ra-keys .ra-body"):
        assert selector in _CSS, selector
