"""Tests for the per-day ad and dedup evidence recorder."""

from __future__ import annotations

import json
import logging

import pytest

from newsradar import cli
from newsradar.config import load_config
from newsradar.tuning.evidence import (
    JUDGED_FILE,
    EvidenceRecorder,
    JudgedAd,
    load_day,
    load_days,
    load_judged,
    prune_evidence,
    save_judged,
)

from conftest import EXAMPLE_CONFIG

DATE = "2026-11-23"


def test_records_ad_once_per_run_across_topics(tmp_path):
    rec = EvidenceRecorder(tmp_path, DATE)
    for topic in ("ai", "robotics"):
        rec.record_ad(topic=topic, item={"link": "https://x/1", "source": "S"}, title="T", text="body " * 500,
                      source_type="email", verdict="ad", reason="r", model="ad-detector")
    ads, dedups, bad = load_day(tmp_path, DATE)
    assert len(ads) == 1 and ads[0].topic == "ai"
    assert ads[0].text_sent == ("body " * 500)[:1000] and len(ads[0].text_full) <= 4000


def test_records_dedup_batch(tmp_path):
    rec = EvidenceRecorder(tmp_path, DATE)
    rec.record_dedup(topic="ai", titles=["A", "A again", "B"], dropped=[1])
    _, dedups, _ = load_day(tmp_path, DATE)
    assert dedups[0].titles == ["A", "A again", "B"] and dedups[0].dropped == [1]


def test_truncated_last_line_is_skipped_and_counted(tmp_path):
    rec = EvidenceRecorder(tmp_path, DATE)
    rec.record_ad(topic="ai", item={}, title="T", text="x", source_type="feed", verdict="not_ad", reason="", model="m")
    f = tmp_path / "evidence" / DATE / "ai.jsonl"
    f.write_text(f.read_text() + '{"kind": "ad", "title": "cut')
    ads, _, bad = load_day(tmp_path, DATE)
    assert len(ads) == 1 and bad == 1


def test_second_scan_same_day_keeps_last_record_per_key(tmp_path):
    for verdict in ("ad", "not_ad"):
        EvidenceRecorder(tmp_path, DATE).record_ad(topic="ai", item={}, title="T", text="x",
                                                   source_type="feed", verdict=verdict, reason="", model="m")
    ads, _, _ = load_day(tmp_path, DATE)
    assert [a.verdict for a in ads] == ["not_ad"]


def test_prune_removes_days_older_than_keep(tmp_path):
    for d in ("2026-10-20", "2026-10-25", DATE):
        (tmp_path / "evidence" / d).mkdir(parents=True)
    assert prune_evidence(tmp_path, DATE, 30) == ["2026-10-20"]


def test_load_days_merges_days_and_keeps_the_last_record_per_key(tmp_path):
    for day, verdict in (("2026-11-21", "ad"), ("2026-11-22", "not_ad")):
        rec = EvidenceRecorder(tmp_path, day)
        rec.record_ad(topic="ai", item={}, title="Same item", text="x", source_type="feed", verdict=verdict,
                      reason="", model="m")
        rec.record_ad(topic="ai", item={}, title=f"Only on {day}", text="x", source_type="feed",
                      verdict="not_ad", reason="", model="m")
    ads, _, bad = load_days(tmp_path, ["2026-11-20", "2026-11-21", "2026-11-22"])
    by_title = {a.title: a for a in ads}
    assert sorted(by_title) == ["Only on 2026-11-21", "Only on 2026-11-22", "Same item"] and bad == 0
    assert by_title["Same item"].verdict == "not_ad" and by_title["Same item"].date == "2026-11-22"


def test_judged_file_round_trips_merges_and_is_not_read_as_evidence(tmp_path):
    for d in ("2026-11-22", DATE):
        (tmp_path / "evidence" / d).mkdir(parents=True)
    save_judged(tmp_path, {"a": JudgedAd(True, True, "2026-11-22")}, {"d1": "2026-11-22"})
    save_judged(tmp_path, {"b": JudgedAd(None, False, "2026-11-22"), "a2": JudgedAd(False, True, DATE)}, {"d2": DATE})
    ads, dedups = load_judged(tmp_path, ["2026-11-20", "2026-11-22", DATE])
    assert ads == {"a": JudgedAd(True, True, "2026-11-22"), "b": JudgedAd(None, False, "2026-11-22"),
                   "a2": JudgedAd(False, True, DATE)}
    assert dedups == {"d1", "d2"}
    assert load_days(tmp_path, ["2026-11-22", DATE]) == ([], [], 0)


def test_damaged_judged_file_counts_as_nothing_judged(tmp_path):
    day = tmp_path / "evidence" / DATE
    day.mkdir(parents=True)
    (day / JUDGED_FILE).write_text("{not json")
    assert load_judged(tmp_path, [DATE]) == ({}, set())


@pytest.mark.parametrize("mode, score, kept", [
    ("apply", 0.1, True), ("apply", 0.5, False), ("apply", 0.9, False), ("apply", None, False), ("log", 0.1, False),
])
def test_second_check_decides_only_in_apply_mode_and_evidence_keeps_the_detectors_verdict(
        monkeypatch, tmp_path, _clean_cache, mode, score, kept):
    monkeypatch.setattr(cli, "classify_ad", lambda *a: (True, "pitch"))
    calls = []
    monkeypatch.setattr(cli, "second_check_ad", lambda *a: calls.append(a) or score)
    removed: list[dict] = []
    ads = _scan(monkeypatch, tmp_path, {"title": "T", "body": "b", "source": "X"}, removed=removed,
                ad_second_model="ollama/decider", ad_second_mode=mode)
    assert calls == [("T", "b", "ollama/decider")]
    assert [(a.verdict, a.second_score) for a in ads] == [("ad", score)]
    assert (removed == []) is kept


def test_naming_a_second_model_is_enough_to_use_it(monkeypatch, tmp_path, _clean_cache):
    monkeypatch.setattr(cli, "classify_ad", lambda *a: (True, "pitch"))
    monkeypatch.setattr(cli, "second_check_ad", lambda *a: 0.1)
    removed: list[dict] = []
    _scan(monkeypatch, tmp_path, {"title": "T", "body": "b", "source": "X"}, removed=removed, ad_second_model="d")
    assert removed == []


@pytest.mark.parametrize("is_ad, model", [(False, "ollama/decider"), (True, "")])
def test_second_check_skips_kept_items_and_is_off_without_a_model(monkeypatch, tmp_path, _clean_cache, is_ad, model):
    monkeypatch.setattr(cli, "classify_ad", lambda *a: (is_ad, ""))

    def boom(*a):
        raise AssertionError("the second check ran")

    monkeypatch.setattr(cli, "second_check_ad", boom)
    ads = _scan(monkeypatch, tmp_path, {"title": "T", "body": "b", "source": "X"}, ad_second_model=model,
                ad_second_mode="apply")
    assert ads[0].second_score is None


def test_write_failure_does_not_raise(tmp_path):
    blocker = tmp_path / "evidence"
    blocker.write_text("a file, not a folder")
    EvidenceRecorder(tmp_path, DATE).record_dedup(topic="ai", titles=["A"], dropped=[])


def test_recorder_error_of_any_kind_is_logged_not_raised(tmp_path, monkeypatch, caplog):
    def broken(self, topic, obj):
        raise ValueError("bad value")

    monkeypatch.setattr(EvidenceRecorder, "_append", broken)
    rec = EvidenceRecorder(tmp_path, DATE)
    with caplog.at_level(logging.WARNING, logger="newsradar.tuning.evidence"):
        rec.record_ad(topic="ai", item={}, title="T", text="x", source_type="feed", verdict="ad",
                      reason="", model="m")
        rec.record_dedup(topic="ai", titles=["A", "B"], dropped=[])
    assert caplog.text.count("bad value") == 2


@pytest.fixture
def _clean_cache():
    cli._ad_verdicts.clear()
    cli._ad_scores.clear()
    yield
    cli._ad_verdicts.clear()
    cli._ad_scores.clear()


def _scan(monkeypatch, tmp_path, item, source_type="rss", removed=None, **model_settings):
    config = load_config(EXAMPLE_CONFIG)
    for models in [config.models] + [t.models for t in config.topics.values() if t.models]:
        for name, value in model_settings.items():
            setattr(models, name, value)
    # A kept item goes on to the topic check, summary and tags; none of them may reach Ollama.
    monkeypatch.setattr(cli, "classify_topic", lambda *a, **kw: True)
    monkeypatch.setattr(cli, "summarize", lambda *a, **kw: "summary")
    monkeypatch.setattr(cli, "tag", lambda *a, **kw: [])
    monkeypatch.setattr(cli, "_evidence", EvidenceRecorder(tmp_path, DATE))
    cli._process_one(1, 1, item, source_type, config.topic("ai"), config, [] if removed is None else removed)
    return load_day(tmp_path, DATE)[0]


def test_scan_records_ad_decisions_when_tuning_enabled(monkeypatch, tmp_path, _clean_cache):
    monkeypatch.setattr(cli, "classify_ad", lambda *a: (True, "pitch"))
    item = {"title": "Acme platform news", "body": "Buy our thing", "link": "https://x/1", "source": "X"}
    ads = _scan(monkeypatch, tmp_path, item)
    assert [a.verdict for a in ads] == ["ad"]
    assert ads[0].source_type == "feed" and ads[0].reason == "pitch"


def test_ad_phrase_title_goes_to_the_model_and_linked_source_type(monkeypatch, tmp_path, _clean_cache):
    monkeypatch.setattr(cli, "classify_ad", lambda *a: (False, ""))
    item = {"title": "Gadgets: shop now", "link": "https://x/2", "source": "X", "_from_email_link": True}
    ads = _scan(monkeypatch, tmp_path, item)
    assert [(a.verdict, a.source_type) for a in ads] == [("not_ad", "linked_article")]


def test_load_day_skips_old_heuristic_records(tmp_path):
    day = tmp_path / "evidence" / "2026-11-20"
    day.mkdir(parents=True)
    old = {"kind": "ad", "key": "h", "date": "2026-11-20", "topic": "AI", "title": "Buy now", "link": "",
           "source": "X", "source_type": "feed", "text_sent": "", "text_full": "", "verdict": "heuristic",
           "reason": "title phrase", "model": ""}
    (day / "AI.jsonl").write_text(json.dumps(old) + "\n" + json.dumps({**old, "key": "k", "verdict": "ad"}) + "\n")
    ads, dedups, bad = load_day(tmp_path, "2026-11-20")
    assert [a.key for a in ads] == ["k"] and dedups == [] and bad == 0


def test_no_evidence_when_recorder_is_none(monkeypatch, tmp_path, _clean_cache):
    monkeypatch.setattr(cli, "classify_ad", lambda *a: (True, "pitch"))
    monkeypatch.setattr(cli, "_evidence", None)
    config = load_config(EXAMPLE_CONFIG)
    cli._process_one(1, 1, {"title": "T", "body": "b"}, "rss", config.topic("ai"), config, [])
    assert not (tmp_path / "evidence").exists()
