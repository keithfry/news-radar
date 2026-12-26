"""Audio scripts are written from the article text, which is never published."""

import json
from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from newsradar import cli, enricher, llm
from newsradar.config import load_config

from conftest import EXAMPLE_CONFIG

SECRET = "full article text about BluMorpho"
ITEM = {"title": "Tiny trackers", "source": "MIT", "summary": "Short summary."}


@pytest.fixture
def prompts(monkeypatch):
    seen = []

    def chat(prompt, model, **kwargs):
        seen.append((prompt, kwargs))
        return " a script "

    monkeypatch.setattr(llm, "_chat", chat)
    return seen


def test_script_prompt_uses_the_article_text(prompts):
    assert llm.generate_audio_script({**ITEM, "_article_text": SECRET}, "m") == "a script"
    prompt, kwargs = prompts[0]
    assert SECRET in prompt and "Short summary." not in prompt
    assert 'From MIT, "Tiny trackers".' in prompt
    assert kwargs["num_ctx"] == llm._SUMMARIZE_NUM_CTX


def test_script_prompt_falls_back_to_the_summary(prompts):
    llm.generate_audio_script(ITEM, "m")
    assert "Short summary." in prompts[0][0]


def test_script_prompt_caps_the_article_text(prompts):
    llm.generate_audio_script({**ITEM, "_article_text": "x" * (llm._ARTICLE_CHAR_LIMIT + 5000)}, "m")
    assert "x" * llm._ARTICLE_CHAR_LIMIT in prompts[0][0]
    assert "x" * (llm._ARTICLE_CHAR_LIMIT + 1) not in prompts[0][0]


@pytest.mark.parametrize("words,target", [(10, 50), (150, 90), (5000, 140)])
def test_script_length_follows_the_source_length(words, target):
    assert llm._script_target_words("word " * words) == target


def test_process_one_keeps_the_article_text_for_the_script(monkeypatch):
    config = load_config(EXAMPLE_CONFIG)
    monkeypatch.setattr(cli, "_classify_ad_once", lambda *a: (False, ""))
    monkeypatch.setattr(cli, "classify_topic", lambda *a: True)
    monkeypatch.setattr(cli, "summarize", lambda *a: "Short summary.")
    monkeypatch.setattr(cli, "tag", lambda *a: ["research"])
    out = cli._process_one(1, 1, {"title": "AI trackers", "body": SECRET}, "rss", config.topic("ai"), config, [])
    assert out["_article_text"] == SECRET


def test_article_text_never_reaches_the_published_json(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "rank_items", lambda its, model: [dict(i, rank=n) for n, i in enumerate(its, 1)])
    monkeypatch.setattr(llm, "generate_audio_script", lambda item, model: "script")
    monkeypatch.setattr(llm, "generate_intro_script", lambda *a, **k: "intro")
    monkeypatch.setattr(llm, "generate_outro_script", lambda *a, **k: "outro")
    monkeypatch.setattr(llm, "generate_episode_tagline", lambda *a, **k: "tagline")
    monkeypatch.setattr(llm, "unload_all_models", lambda: [])
    items = [{**ITEM, "title": t, "_article_text": SECRET, "_is_arxiv": t == "paper"}
             for t in ("narrated", "past the cap", "paper")]
    topic = SimpleNamespace(papers="include", podcast_max_items=1, display_name="AI")
    path = tmp_path / "out.json"
    enricher.enrich(items, datetime(2026, 12, 26, tzinfo=ZoneInfo("America/New_York")), path,
                    summarize_model="m", rank_model="m", topic=topic, llm_workers=1, log=lambda *_: None)
    assert len(json.loads(path.read_text())["items"]) == 3
    assert SECRET not in path.read_text() and "_article_text" not in path.read_text()
