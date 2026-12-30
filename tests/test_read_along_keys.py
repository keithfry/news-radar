"""Browser tests for the keys that move through the read-along panel.

They need Playwright, plus a browser it installed or Google Chrome, and are
skipped without them:

    uv run --with pytest --with playwright python -m pytest tests/test_read_along_keys.py
"""

from __future__ import annotations

import json
from datetime import datetime

import pytest

from newsradar.html_generator import generate_html

sync_api = pytest.importorskip("playwright.sync_api")

_SITE = "https://example.com"
_MP3 = f"{_SITE}/ai-radar-2026-12-19.mp3"
_CHAPTERS = [
    {"startTime": 0, "title": "Introduction"},
    {"startTime": 10, "title": "Story A", "url": f"{_SITE}/a"},
    {"startTime": 30, "title": "Story B", "url": f"{_SITE}/b"},
    {"startTime": 50, "title": "Newsletter C"},
    {"startTime": 70, "title": "Sign Off"},
]
_SEGMENTS = [{"startTime": t + 0.075, "endTime": t + 10.075, "text": f"Sentence at {t}."} for t in range(0, 80, 10)]
_SEGMENTS[0]["startTime"] = 0.0

# Audio without a file: a clock the test sets, and the events a real player fires.
_FAKE_AUDIO = """
(() => {
  const p = HTMLMediaElement.prototype, state = { t: 0, paused: true, ended: false };
  const fire = (el, name) => setTimeout(() => el.dispatchEvent(new Event(name)), 0);
  Object.defineProperty(p, 'currentTime', { get: () => state.t,
    set(v) { state.t = v; state.ended = false; fire(this, 'seeked'); } });
  Object.defineProperty(p, 'paused', { get: () => state.paused });
  Object.defineProperty(p, 'ended', { get: () => state.ended });
  Object.defineProperty(p, 'readyState', { get: () => 4 });
  p.play = function () { if (state.paused) { state.paused = false; fire(this, 'play'); } return Promise.resolve(); };
  p.pause = function () { if (!state.paused) { state.paused = true; fire(this, 'pause'); } };
  window.fakeAudio = state;
})();
"""


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        for options in ({}, {"channel": "chrome"}):
            try:
                browser = p.chromium.launch(**options)
                break
            except sync_api.Error:
                continue
        else:
            pytest.skip("no Playwright browser and no Google Chrome")
        yield browser
        browser.close()


@pytest.fixture
def page(browser):
    items = [{"title": t, "link": link, "source": "Blog", "summary": "Text. " * 40, "tags": tags}
             for t, link, tags in (("Story A", f"{_SITE}/a", ["model", "voice"]), ("Story B", f"{_SITE}/b", ["model"]),
                                   ("Newsletter C", "", ["model", "voice"]))]
    html = generate_html(newsletters=[], articles=items, papers=[], errors=[],
                         date=datetime(2026, 12, 19, 8, 0), mp3_url=_MP3)

    def serve(route):
        url = route.request.url
        if url.endswith(".transcript.json"):
            route.fulfill(content_type="application/json", body=json.dumps({"segments": _SEGMENTS}))
        elif url.endswith(".chapters.json"):
            route.fulfill(content_type="application/json", body=json.dumps({"chapters": _CHAPTERS}))
        elif url == f"{_SITE}/":
            route.fulfill(content_type="text/html; charset=utf-8", body=html)
        else:
            route.fulfill(status=404, body="")

    page = browser.new_page()
    page.set_default_timeout(5000)
    page.add_init_script(_FAKE_AUDIO)
    page.route("**/*", serve)
    page.goto(f"{_SITE}/")
    page.wait_for_selector(".read-along:not([hidden])")
    yield page
    page.close()


def _settle(page):
    page.wait_for_timeout(60)


def _press(page, key):
    page.keyboard.press(key)
    _settle(page)


def _play(page):
    page.evaluate("document.querySelector('audio').play()")
    _settle(page)


def _pause(page):
    page.evaluate("document.querySelector('audio').pause()")
    _settle(page)


def _at(page, t):
    page.evaluate("t => { document.querySelector('audio').currentTime = t; }", t)
    _settle(page)


def _time(page):
    return page.evaluate("fakeAudio.t")


def _playing(page):
    return not page.evaluate("fakeAudio.paused")


def _keys_on_read_along(page):
    return page.evaluate("document.body.classList.contains('ra-keys')")


def _selected(page):
    return page.evaluate("(document.querySelector('.kb-selected h3') || {}).textContent || null")


def _open(page):
    page.click(".read-along > summary")
    _settle(page)


def test_keys_move_between_cards_until_read_along_is_focused(page):
    _press(page, "n")
    assert _selected(page) == "Story A"
    assert not _keys_on_read_along(page) and not _playing(page)


@pytest.mark.parametrize("change", [_play, _pause])
def test_play_and_pause_focus_read_along(page, change):
    if change is _pause:
        _play(page)
        _press(page, "Escape")
        assert not _keys_on_read_along(page)
    change(page)
    assert _keys_on_read_along(page)


def test_reaching_the_end_does_not_take_the_keys(page):
    _play(page)
    _press(page, "Escape")
    page.evaluate("fakeAudio.ended = true")
    _pause(page)
    assert not _keys_on_read_along(page)


@pytest.mark.parametrize("forward, back", [("n", "b"), ("ArrowDown", "ArrowUp")])
def test_keys_play_the_next_and_previous_section(page, forward, back):
    _play(page)
    _press(page, forward)
    assert _time(page) == 10.075
    _press(page, forward)
    assert _time(page) == 30.075
    _press(page, back)
    assert _time(page) == 10.075
    assert _selected(page) is None


def test_next_starts_playback_when_paused(page):
    _play(page)
    _at(page, 5)
    _pause(page)
    _press(page, "n")
    assert _playing(page) and _time(page) == 10.075


def test_first_press_before_any_playback_starts_at_the_beginning(page):
    _open(page)
    _press(page, "n")
    assert _playing(page) and _time(page) == 0
    _press(page, "n")
    assert _time(page) == 10.075


def test_previous_restarts_a_section_more_than_three_seconds_in(page):
    _play(page)
    _at(page, 45)
    _press(page, "b")
    assert _time(page) == 30.075
    _press(page, "b")
    assert _time(page) == 10.075


def test_seek_landing_just_short_of_a_section_still_counts_as_that_section(page):
    # Browsers round currentTime, so a seek to 30.075 can read back lower.
    _play(page)
    _at(page, 30.0749)
    _press(page, "n")
    assert _time(page) == 50.075


def test_next_on_the_last_section_does_nothing(page):
    _play(page)
    _at(page, 75)
    _press(page, "n")
    assert _time(page) == 75


def _filter(page, tag):
    page.click(f".filter-chip[data-tag={tag}]")


def test_keys_skip_stories_hidden_by_a_tag_filter(page):
    _filter(page, "voice")
    _play(page)
    _at(page, 12)
    _press(page, "n")
    assert _time(page) == 50.075  # Newsletter C, past the hidden Story B
    _press(page, "b")
    assert _time(page) == 10.075
    _press(page, "b")
    assert _time(page) == 0  # The introduction has no card, so no filter hides it.


def test_previous_leaves_a_hidden_story_instead_of_restarting_it(page):
    _filter(page, "voice")
    _play(page)
    _at(page, 45)  # Playback ran on into Story B.
    _press(page, "b")
    assert _time(page) == 10.075


def test_clearing_the_filter_brings_the_stories_back(page):
    _filter(page, "voice")
    _filter(page, "voice")
    _play(page)
    _at(page, 12)
    _press(page, "n")
    assert _time(page) == 30.075


def test_holding_a_key_moves_one_section(page):
    _play(page)
    page.keyboard.down("n")
    page.keyboard.down("n")
    page.keyboard.down("n")
    page.keyboard.up("n")
    assert _time(page) == 10.075


def test_opening_focuses_and_closing_gives_the_keys_back(page):
    _open(page)
    assert _keys_on_read_along(page)
    _open(page)
    assert not _keys_on_read_along(page)


def test_clicking_in_the_panel_focuses_and_clicking_a_card_gives_the_keys_back(page):
    _open(page)
    page.click(".card p")
    assert not _keys_on_read_along(page)
    _press(page, "n")
    assert _selected(page) == "Story B"  # the next card after the clicked one
    page.click(".ra-body", position={"x": 5, "y": 5})
    assert _keys_on_read_along(page)


def test_escape_gives_the_keys_back_and_keeps_playing(page):
    _play(page)
    _press(page, "Escape")
    assert not _keys_on_read_along(page) and _playing(page)
    _press(page, "n")
    assert _selected(page) and _time(page) == 0


def test_listen_button_focuses_even_when_already_playing(page):
    _play(page)
    _press(page, "Escape")
    page.click(".card >> nth=1 >> .ra-play")
    _settle(page)
    assert _keys_on_read_along(page) and _time(page) == 30.075
    _press(page, " ")
    assert not _playing(page) and _time(page) == 30.075  # not a second click on Listen


def test_space_plays_and_pauses_after_moving(page):
    _open(page)
    _press(page, " ")
    assert _playing(page) and page.evaluate("document.querySelector('.read-along').open")
    _press(page, "n")
    _press(page, " ")
    assert not _playing(page)
    assert page.evaluate("scrollY") == 0


def test_enter_opens_the_story_being_read(page):
    _open(page)
    _at(page, 12)
    _press(page, "n")
    with page.expect_popup() as popup:
        page.keyboard.press("Enter")
    assert popup.value.url == f"{_SITE}/b"
    assert _keys_on_read_along(page)


def test_enter_follows_playback_into_the_next_story(page):
    _open(page)
    _at(page, 1)
    _press(page, "n")
    _at(page, 35)  # Story A ended and Story B began on its own.
    with page.expect_popup() as popup:
        page.keyboard.press("Enter")
    assert popup.value.url == f"{_SITE}/b"


def test_a_selected_card_loses_enter_when_read_along_takes_the_keys(page):
    _press(page, "n")
    _play(page)
    assert page.evaluate("document.activeElement === document.body")


def test_a_mouse_action_in_the_player_leaves_the_keys_to_the_page(page):
    # Chrome's player controls keep key presses to themselves while focused.
    page.focus("audio")
    page.hover("audio")
    _play(page)
    assert page.evaluate("document.activeElement === document.body")


def test_tabbing_to_the_player_keeps_focus_there(page):
    page.mouse.move(0, 0)
    page.focus("audio")
    _play(page)
    assert page.evaluate("document.activeElement.tagName") == "AUDIO"


def test_shortcuts_with_modifiers_are_left_alone(page):
    _play(page)
    _press(page, "Control+n")
    assert _time(page) == 0


def test_touch_buttons_follow_the_keys(page):
    page.add_style_tag(content=".nav-buttons { display: block !important; }")
    page.click(".nav-next")
    assert _selected(page) == "Story A"
    _play(page)
    page.click(".nav-next")
    _settle(page)
    assert _keys_on_read_along(page) and _time(page) == 10.075
    assert _selected(page) == "Story A"


def test_touch_buttons_stay_on_read_along_while_audio_plays(page):
    page.add_style_tag(content=".nav-buttons { display: block !important; }")
    _play(page)
    page.click(".card p")
    assert not _keys_on_read_along(page)
    selected = _selected(page)
    page.click(".nav-next")
    _settle(page)
    assert _keys_on_read_along(page) and _time(page) == 10.075
    assert _selected(page) == selected


def test_touch_buttons_move_cards_after_a_tap_while_paused(page):
    page.add_style_tag(content=".nav-buttons { display: block !important; }")
    _play(page)
    page.evaluate("document.querySelector('audio').pause()")
    _settle(page)
    page.click(".card p")
    before = _time(page)
    page.click(".nav-next")
    assert not _keys_on_read_along(page) and _time(page) == before


def test_help_line_matches_what_the_keys_do(page):
    assert "next item" in page.inner_text(".kb-help:not([hidden])")
    _play(page)
    assert "next story" in page.inner_text(".kb-help:not([hidden])")
    _press(page, "Escape")
    assert "next item" in page.inner_text(".kb-help:not([hidden])")
