"""Per-day evidence of what the ad gate and the dedup check saw and decided."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import threading
from dataclasses import asdict, dataclass, fields
from datetime import date as _date, timedelta
from pathlib import Path

log = logging.getLogger(__name__)

TEXT_SENT_CHARS = 1000
TEXT_FULL_CHARS = 4000
JUDGED_FILE = "judged.json"  # in each day's folder, next to the topics' .jsonl files


@dataclass
class AdRecord:
    key: str
    date: str
    topic: str
    title: str
    link: str
    source: str
    source_type: str
    text_sent: str
    text_full: str
    verdict: str  # "ad" or "not_ad"
    reason: str
    model: str
    second_score: float | None = None  # the second check's ad probability, when it ran


@dataclass
class JudgedAd:
    """What the judge said about one record, kept so later runs can score
    models on it without paying for it again."""
    is_ad: bool | None  # None when the second opinion disputed the judge
    visible: bool  # false when the excerpt doesn't show the answer
    date: str  # the evidence day the judged record came from


@dataclass
class DedupRecord:
    key: str
    date: str
    topic: str
    titles: list[str]
    dropped: list[int]


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class EvidenceRecorder:
    def __init__(self, data_dir: Path, date: str):
        self.data_dir = Path(data_dir)
        self.date = date
        self._lock = threading.Lock()
        self._seen: set[str] = set()

    def _append(self, topic: str, obj: dict) -> None:
        path = self.data_dir / "evidence" / self.date / f"{topic}.jsonl"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        except OSError as exc:
            log.warning("could not write evidence to %s: %s", path, exc)

    def record_ad(
        self, *, topic: str, item: dict, title: str, text: str, source_type: str,
        verdict: str, reason: str, model: str, second_score: float | None = None,
    ) -> None:
        """Never raises: a recorder bug must not stop the scan."""
        try:
            text_sent = text[:TEXT_SENT_CHARS]
            key = _sha1(title + "\n" + text_sent)
            with self._lock:
                if key in self._seen:
                    return
                self._seen.add(key)
                rec = AdRecord(
                    key=key, date=self.date, topic=topic, title=title,
                    link=item.get("link", ""), source=item.get("source", ""),
                    source_type=source_type, text_sent=text_sent,
                    text_full=text[:TEXT_FULL_CHARS], verdict=verdict,
                    reason=reason, model=model, second_score=second_score,
                )
                self._append(topic, {"kind": "ad", **asdict(rec)})
        except Exception as exc:
            log.warning("could not record ad evidence for %r: %s: %s", title[:60], type(exc).__name__, exc)

    def record_dedup(self, *, topic: str, titles: list[str], dropped: list[int]) -> None:
        """Never raises: a recorder bug must not stop the scan."""
        try:
            key = _sha1(topic + "\n" + "\n".join(titles))
            with self._lock:
                if key in self._seen:
                    return
                self._seen.add(key)
                rec = DedupRecord(key=key, date=self.date, topic=topic, titles=list(titles),
                                  dropped=list(dropped))
                self._append(topic, {"kind": "dedup", **asdict(rec)})
        except Exception as exc:
            log.warning("could not record dedup evidence for topic %s: %s: %s", topic, type(exc).__name__, exc)


def load_day(data_dir: Path, date: str) -> tuple[list[AdRecord], list[DedupRecord], int]:
    """Load one day's records. See load_days."""
    return load_days(data_dir, [date])


def load_days(data_dir: Path, dates: list[str]) -> tuple[list[AdRecord], list[DedupRecord], int]:
    """Load the records of every day in dates, oldest first. The last record
    per key wins, so an item seen on several days counts once, with its latest
    verdict. Returns bad lines skipped.

    Evidence written before the title-phrase check was removed can hold ad
    records with verdict "heuristic". They are skipped and not counted.
    """
    ads: dict[str, AdRecord] = {}
    dedups: dict[str, DedupRecord] = {}
    bad = 0
    ad_fields = {f.name for f in fields(AdRecord)}
    dedup_fields = {f.name for f in fields(DedupRecord)}
    for date in sorted(dates):
        day_dir = Path(data_dir) / "evidence" / date
        if not day_dir.is_dir():
            continue
        for path in sorted(day_dir.glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    kind = obj.get("kind")
                    if kind == "ad" and obj.get("verdict") == "heuristic":
                        continue
                    if kind == "ad":
                        rec = AdRecord(**{k: v for k, v in obj.items() if k in ad_fields})
                        ads.pop(rec.key, None)  # re-insert so the order follows the latest sighting
                        ads[rec.key] = rec
                    elif kind == "dedup":
                        drec = DedupRecord(**{k: v for k, v in obj.items() if k in dedup_fields})
                        dedups.pop(drec.key, None)
                        dedups[drec.key] = drec
                    else:
                        bad += 1
                except (ValueError, TypeError, AttributeError):
                    bad += 1
    return list(ads.values()), list(dedups.values()), bad


def evidence_dates(end: str, days: int) -> list[str]:
    """The days dates from end - days + 1 through end, oldest first."""
    if days < 1:
        raise ValueError(f"days must be at least 1, got {days}")
    last = _date.fromisoformat(end)
    return [(last - timedelta(days=n)).isoformat() for n in range(days - 1, -1, -1)]


def save_judged(data_dir: Path, ads: dict[str, JudgedAd], dedups: dict[str, str]) -> None:
    """Add verdicts to the judged file of each record's day, so they are pruned
    with that day's evidence. dedups maps a judged batch's key to its day."""
    days: dict[str, dict] = {}
    for key, j in ads.items():
        days.setdefault(j.date, {"ads": {}, "dedup": []})["ads"][key] = {"is_ad": j.is_ad, "visible": j.visible}
    for key, date in dedups.items():
        days.setdefault(date, {"ads": {}, "dedup": []})["dedup"].append(key)
    for date, new in days.items():
        path = Path(data_dir) / "evidence" / date / JUDGED_FILE
        old = _read_judged(path)
        data = {"ads": {**old["ads"], **new["ads"]}, "dedup": sorted({*old["dedup"], *new["dedup"]})}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
        tmp.replace(path)


def _read_judged(path: Path) -> dict:
    """The file's contents, or empty ones when it is missing or damaged. Losing
    it only means those records are judged again."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {"ads": dict(data["ads"]), "dedup": list(data["dedup"])}
    except FileNotFoundError:
        pass
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.warning("ignoring the damaged %s: %s: %s", path, type(exc).__name__, exc)
    return {"ads": {}, "dedup": []}


def load_judged(data_dir: Path, dates: list[str]) -> tuple[dict[str, JudgedAd], set[str]]:
    """(judged ads by record key, judged dedup keys) for the days. The latest day wins."""
    ads: dict[str, JudgedAd] = {}
    dedups: set[str] = set()
    for date in sorted(dates):
        data = _read_judged(Path(data_dir) / "evidence" / date / JUDGED_FILE)
        dedups.update(data["dedup"])
        for key, v in data["ads"].items():
            if isinstance(v, dict) and v.get("is_ad") in (True, False, None):
                ads[key] = JudgedAd(is_ad=v.get("is_ad"), visible=bool(v.get("visible", True)), date=date)
    return ads, dedups


def prune_evidence(data_dir: Path, today: str, keep_days: int) -> list[str]:
    """Delete evidence day folders older than keep_days. Returns the dates removed."""
    root = Path(data_dir) / "evidence"
    if not root.is_dir():
        return []
    cutoff = _date.fromisoformat(today) - timedelta(days=keep_days)
    removed: list[str] = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        try:
            day = _date.fromisoformat(d.name)
        except ValueError:
            continue
        if day < cutoff:
            shutil.rmtree(d, ignore_errors=True)
            removed.append(d.name)
    return removed
