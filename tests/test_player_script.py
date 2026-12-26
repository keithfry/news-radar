"""Tests for the opt-in shared player script on digest pages with audio."""

from __future__ import annotations

import shutil
from datetime import datetime

from newsradar.config import SiteConfig, load_config
from newsradar.html_generator import generate_html, player_script_href

from conftest import EXAMPLE_CONFIG

_MP3 = "https://example.com/AI/2026-12/ai-radar-2026-12-26.mp3"
_TAG = '<script src="../../player.js"></script>\n</body>\n</html>\n'


def _digest(**kwargs) -> str:
    return generate_html(newsletters=[], articles=[], papers=[], errors=[],
                         date=datetime(2026, 12, 26, 8, 0), **kwargs)


def test_podcast_page_ends_with_the_script():
    assert _digest(mp3_url=_MP3, player_script_href="../../player.js").endswith(_TAG)


def test_page_without_audio_has_no_script():
    assert "player.js" not in _digest(player_script_href="../../player.js")


def test_href_climbs_to_the_output_root():
    site = SiteConfig(player_script="player.js")
    assert player_script_href(site, "AI") == "../../player.js"
    assert player_script_href(site, "news/ai") == "../../../player.js"


def test_off_by_default():
    assert player_script_href(SiteConfig(), "AI") is None
    assert load_config(EXAMPLE_CONFIG).site.player_script == ""


def test_config_key_loads(tmp_path):
    examples = tmp_path / "examples"
    shutil.copytree(EXAMPLE_CONFIG.parent, examples)
    cfg = examples / EXAMPLE_CONFIG.name
    cfg.write_text(cfg.read_text().replace("[site]\n", '[site]\nplayer_script = "player.js"\n', 1))
    assert load_config(cfg).site.player_script == "player.js"
