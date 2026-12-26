"""The model comparison judges with Claude, blind to the model names."""

import re

import pytest

pytest.importorskip("matplotlib")

from newsradar.claude_cli import ClaudeCallError, ClaudeResult
from newsradar.config import TuningConfig
from newsradar.model_compare import compare_models as cm

SUMMARIES = {"gemma4:e2b": "text from e2b", "gemma4:e4b-mlx": "text from e4b"}


def test_judge_defaults_to_the_tuning_judge():
    assert cm.JUDGE_MODEL == TuningConfig().judge_model == "claude-opus-5-6"


def test_judge_hides_model_names_and_maps_scores_back(monkeypatch):
    def fake(prompt, model, **kwargs):
        assert model == cm.JUDGE_MODEL
        assert not any(name in prompt for name in SUMMARIES)
        by_text = {text: label for label, text in re.findall(r"=== Summary (\w) ===\n(.+)", prompt)}
        good, bad = by_text["text from e4b"], by_text["text from e2b"]
        assert set(kwargs["json_schema"]["properties"]["scores"]["properties"]) == {good, bad}
        return ClaudeResult("", {"scores": {good: 9, bad: 4}, "winner": good, "reasoning": "r"}, {}, 0.0)

    monkeypatch.setattr(cm, "run_claude", fake)
    for number in range(1, 6):  # the label order changes with the article number
        out = cm._judge(number, "Title", "Source", SUMMARIES)
        assert out["scores"] == {"gemma4:e2b": 4.0, "gemma4:e4b-mlx": 9.0}
        assert out["winner"] == "gemma4:e4b-mlx"


def test_failed_judge_calls_leave_no_scores(monkeypatch):
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        raise ClaudeCallError("down")

    monkeypatch.setattr(cm, "run_claude", fail)
    out = cm._judge(1, "Title", "Source", SUMMARIES)
    assert len(calls) == cm.JUDGE_MAX_RETRIES + 1
    assert out["scores"] == {} and out["winner"] == "unknown"
