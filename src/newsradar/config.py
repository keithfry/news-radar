"""Config loader — reads a TOML config file + .env for secrets.

No hardcoded identity, output paths, or topics. Secrets (Gmail client id/secret,
ANTHROPIC_API_KEY, etc.) are read only from the environment / .env — never from
the TOML file — so config files are safe to commit to a public repo.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

from dotenv import load_dotenv

from .topics import PAPERS_MODES, Topic

DEFAULT_TOKEN_DIR = Path.home() / ".config" / "newsradar"
GMAIL_SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
REPO_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@dataclass
class GmailConfig:
    client_id: str = ""
    client_secret: str = ""
    credentials_path: Path | None = None
    token_path: Path = field(default_factory=lambda: DEFAULT_TOKEN_DIR / "token.json")
    scopes: list[str] = field(default_factory=lambda: list(GMAIL_SCOPES))


@dataclass
class SiteConfig:
    title: str = "News Radar"
    base_url: str = ""
    author_name: str = ""
    author_email: str = ""
    # URL path segment between base_url and each topic's output_dir, for when
    # output_root is NOT itself the published docroot (e.g. output_root is a
    # subdirectory of a larger site). Empty (default) means output_root IS the
    # docroot, so URLs are just f"{base_url}/{topic.output_dir}/...".
    public_path_prefix: str = ""
    # Opt-in page chrome. All empty (default) keeps the inline stylesheet and
    # no site bar. stylesheet is a path relative to output_root; pages link it
    # by relative URL. home_url turns on a bar linking back to the parent site.
    stylesheet: str = ""
    # Script linked from pages with an audio player, relative to output_root.
    player_script: str = ""
    home_url: str = ""
    home_label: str = ""
    # First breadcrumb in the site bar; falls back to title when empty.
    section_label: str = ""


@dataclass
class ModelsConfig:
    summarize_model: str = "llama3.2"
    rank_model: str = "qwen3.5:9b"
    dedup_model: str = "llama3.2"
    # Items per dedup LLM call. 0 sends every item in one call, so duplicates
    # can't hide in different batches; set >0 for models with small contexts.
    dedup_batch_size: int = 0
    ad_detector_model: str = "ad-detector"
    ad_gate_enabled: bool = True
    # A second model that scores only the items the ad detector wants to remove.
    # Naming one turns the second pass on; empty means no second pass. It must be
    # an Ollama "decision" model (/v1/systemone). "apply" keeps an item whose ad
    # probability is under the threshold. "log" only records the score.
    ad_second_model: str = ""
    ad_second_mode: str = "apply"
    ad_second_threshold: float = 0.5
    # Topic relevance classification is a judgment call, not prose generation —
    # defaults to rank_model (already a judgment-task model, already loaded)
    # rather than summarize_model, which is too weak for multi-clause prompts.
    classify_model: str = "qwen3.5:9b"


@dataclass
class PipelineConfig:
    lookback_hours: int = 24
    llm_workers: int = 2
    url_workers: int = 10
    article_body_char_cap: int = 20000
    tts_workers: int = 2
    arxiv_max_papers: int = 10


@dataclass
class TuningConfig:
    enabled: bool = False
    data_dir: Path = REPO_DATA_DIR
    judge_model: str = "claude-opus-5-6"
    judge_effort: str = "medium"
    max_items_per_run: int = 300
    max_new_examples_per_day: int = 8
    learned_examples_per_class: int = 24
    max_rules_chars: int = 1500
    # How long evidence, snapshots and reports are kept. It is also the window
    # the ads gate draws earlier judged records from.
    evidence_days: int = 30
    # The most of today's records the ads gate scores, as a safety cap. It
    # equals max_items_per_run, so a normal day scores every record. Mistakes
    # and removals are always scored and fill it first; records that passed
    # fill the rest, never fewer than 20 of them.
    max_gate_today_cases: int = 300
    # The most earlier judged records the ads gate also scores. Each costs one
    # call to the live model and one to the candidate. 0 turns them off.
    max_gate_past_cases: int = 600


@dataclass
class Config:
    config_path: Path
    repo_root: Path  # directory containing the config file; base for relative paths
    site: SiteConfig
    models: ModelsConfig
    pipeline: PipelineConfig
    gmail: GmailConfig
    output_root: Path
    feeds_csv: Path
    topics: dict[str, Topic]
    publish_hook: str | None = None  # dotted path "module:function", e.g. "hooks.publish:publish"
    tuning: TuningConfig = field(default_factory=TuningConfig)

    def topic(self, name: str) -> Topic:
        try:
            return self.topics[name]
        except KeyError:
            raise ValueError(
                f"Unknown topic {name!r}; configured topics: {sorted(self.topics)}"
            ) from None


def effective_models(config: "Config", topic: Topic) -> ModelsConfig:
    """A topic's models, layered over the base config's models.

    A topic file's [models] table only needs to set the fields it wants to
    override; anything it omits falls back to config.models.
    """
    return topic.models if topic.models is not None else config.models


def _resolve_path(base: Path, value: str) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else (base / p)


def _bool_env(env_value: str | None, default: bool) -> bool:
    if env_value is None:
        return default
    return env_value not in ("0", "false", "False", "no")


_MODELS_FIELDS = {f.name for f in fields(ModelsConfig)}
AD_SECOND_MODES = ("log", "apply")


def _check_second(models: ModelsConfig, where: str) -> None:
    if models.ad_second_mode not in AD_SECOND_MODES:
        raise ValueError(f"{where}: ad_second_mode must be one of {AD_SECOND_MODES}, got {models.ad_second_mode!r}")


def _load_topic_file(topic_path: Path, base_models: ModelsConfig) -> Topic:
    """Load a single topic file (a [topic] table, plus optional [models]/[paths] overrides)."""
    with open(topic_path, "rb") as f:
        raw = tomllib.load(f)

    t = raw.get("topic")
    if t is None:
        raise ValueError(f"Topic file {topic_path} missing required [topic] table")
    if "name" not in t:
        raise ValueError(f"Topic file {topic_path} missing required 'name' field")
    if "classifier_prompt" not in t:
        raise ValueError(f"Topic {t['name']!r} ({topic_path}) missing required 'classifier_prompt' field")

    kwargs = dict(
        name=t["name"],
        display_name=t.get("display_name", t["name"]),
        output_dir=t.get("output_dir", t["name"]),
        file_prefix=t.get("file_prefix", f"{t['name']}-radar"),
        classifier_prompt=t["classifier_prompt"],
        keywords=t.get("keywords", []),
        fail_open=t.get("fail_open", True),
    )
    for field_name in ("accent_color", "accent_color_light", "bg_top_color", "bg_mid_color"):
        if field_name in t:
            kwargs[field_name] = tuple(t[field_name])

    papers = t.get("papers", "include")
    if papers not in PAPERS_MODES:
        raise ValueError(f"Topic {t['name']!r}: papers must be one of {PAPERS_MODES}, got {papers!r}")
    kwargs["papers"] = papers

    if "podcast_max_items" in t:
        cap = t["podcast_max_items"]
        if not isinstance(cap, int) or isinstance(cap, bool) or cap < 1:
            raise ValueError(f"Topic {t['name']!r}: podcast_max_items must be a positive integer, got {cap!r}")
        kwargs["podcast_max_items"] = cap

    kwargs["exclude_topics"] = list(t.get("exclude_topics", []))

    models_raw = raw.get("models")
    if models_raw:
        overrides = {k: v for k, v in models_raw.items() if k in _MODELS_FIELDS}
        kwargs["models"] = replace(base_models, **overrides)
        _check_second(kwargs["models"], f"Topic {t['name']!r}")

    paths_raw = raw.get("paths", {})
    if "feeds_csv" in paths_raw:
        kwargs["feeds_csv"] = _resolve_path(topic_path.parent, paths_raw["feeds_csv"])

    return Topic(**kwargs)


def load_config(config_path: str | Path, env_file: str | Path | None = None) -> Config:
    """Load a news-radar TOML config file plus environment/.env secrets."""
    config_path = Path(config_path).resolve()
    base = config_path.parent

    load_dotenv(env_file if env_file is not None else base / ".env")

    with open(config_path, "rb") as f:
        raw = tomllib.load(f)

    site_raw = raw.get("site", {})
    site = SiteConfig(
        title=site_raw.get("title", "News Radar"),
        base_url=site_raw.get("base_url", ""),
        author_name=site_raw.get("author_name", ""),
        author_email=site_raw.get("author_email", ""),
        public_path_prefix=site_raw.get("public_path_prefix", "").strip("/"),
        stylesheet=site_raw.get("stylesheet", ""),
        player_script=site_raw.get("player_script", ""),
        home_url=site_raw.get("home_url", ""),
        home_label=site_raw.get("home_label", ""),
        section_label=site_raw.get("section_label", ""),
    )

    models_raw = raw.get("models", {})
    rank_model = os.environ.get("RANK_MODEL", models_raw.get("rank_model", "qwen3.5:9b"))
    models = ModelsConfig(
        summarize_model=os.environ.get("SUMMARIZE_MODEL", models_raw.get("summarize_model", "llama3.2")),
        rank_model=rank_model,
        dedup_model=os.environ.get("DEDUP_MODEL", models_raw.get("dedup_model", "llama3.2")),
        dedup_batch_size=int(
            os.environ.get("DEDUP_BATCH_SIZE", models_raw.get("dedup_batch_size", 0))
        ),
        ad_detector_model=os.environ.get(
            "AD_DETECTOR_MODEL", models_raw.get("ad_detector_model", "ad-detector")
        ),
        ad_gate_enabled=_bool_env(
            os.environ.get("AD_GATE_ENABLED"), bool(models_raw.get("ad_gate_enabled", True))
        ),
        # Defaults to rank_model — not summarize_model — since classification is
        # a judgment call, not prose generation. Unaffected by RANK_MODEL env
        # override unless CLASSIFY_MODEL is also left unset in the TOML.
        classify_model=os.environ.get("CLASSIFY_MODEL", models_raw.get("classify_model", rank_model)),
        ad_second_model=str(models_raw.get("ad_second_model", "")),
        ad_second_mode=str(models_raw.get("ad_second_mode", "apply")),
        ad_second_threshold=float(models_raw.get("ad_second_threshold", 0.5)),
    )
    _check_second(models, "[models]")

    pipeline_raw = raw.get("pipeline", {})
    pipeline = PipelineConfig(
        lookback_hours=int(os.environ.get("LOOKBACK_HOURS", pipeline_raw.get("lookback_hours", 24))),
        llm_workers=int(os.environ.get("LLM_WORKERS", pipeline_raw.get("llm_workers", 2))),
        url_workers=int(os.environ.get("URL_WORKERS", pipeline_raw.get("url_workers", 10))),
        article_body_char_cap=int(
            os.environ.get("ARTICLE_BODY_CHAR_CAP", pipeline_raw.get("article_body_char_cap", 20000))
        ),
        tts_workers=int(os.environ.get("TTS_WORKERS", pipeline_raw.get("tts_workers", 2))),
        arxiv_max_papers=int(pipeline_raw.get("arxiv_max_papers", 10)),
    )

    gmail_raw = raw.get("gmail", {})
    token_path = _resolve_path(
        base, gmail_raw.get("token_path", str(DEFAULT_TOKEN_DIR / "token.json"))
    )
    creds_value = gmail_raw.get("credentials_path")
    gmail = GmailConfig(
        client_id=os.environ.get("GMAIL_CLIENT_ID", ""),
        client_secret=os.environ.get("GMAIL_CLIENT_SECRET", ""),
        credentials_path=_resolve_path(base, creds_value) if creds_value else None,
        token_path=token_path,
    )

    paths_raw = raw.get("paths", {})
    output_root = _resolve_path(base, paths_raw.get("output_root", "output"))
    feeds_csv = _resolve_path(base, paths_raw.get("feeds_csv", "feeds.csv"))

    topic_files = raw.get("topics", {}).get("files", [])
    if not topic_files:
        raise ValueError(f"Config {config_path} defines no [topics] files = [...]")

    topics: dict[str, Topic] = {}
    for rel_path in topic_files:
        topic = _load_topic_file(_resolve_path(base, rel_path), models)
        topics[topic.name] = topic

    for topic in topics.values():
        unknown = [n for n in topic.exclude_topics if n not in topics or n == topic.name]
        if unknown:
            raise ValueError(f"Topic {topic.name!r}: exclude_topics names unknown topics {unknown}")

    publish_hook = raw.get("publish", {}).get("hook")

    tuning_raw = raw.get("tuning", {})
    tuning_defaults = TuningConfig()
    tuning = TuningConfig(
        enabled=bool(tuning_raw.get("enabled", tuning_defaults.enabled)),
        data_dir=(
            _resolve_path(base, tuning_raw["data_dir"])
            if "data_dir" in tuning_raw
            else tuning_defaults.data_dir
        ),
        judge_model=str(tuning_raw.get("judge_model", tuning_defaults.judge_model)),
        judge_effort=str(tuning_raw.get("judge_effort", tuning_defaults.judge_effort)),
        max_items_per_run=int(tuning_raw.get("max_items_per_run", tuning_defaults.max_items_per_run)),
        max_new_examples_per_day=int(
            tuning_raw.get("max_new_examples_per_day", tuning_defaults.max_new_examples_per_day)
        ),
        learned_examples_per_class=int(
            tuning_raw.get("learned_examples_per_class", tuning_defaults.learned_examples_per_class)
        ),
        max_rules_chars=int(tuning_raw.get("max_rules_chars", tuning_defaults.max_rules_chars)),
        evidence_days=int(tuning_raw.get("evidence_days", tuning_defaults.evidence_days)),
        max_gate_today_cases=int(tuning_raw.get("max_gate_today_cases", tuning_defaults.max_gate_today_cases)),
        max_gate_past_cases=int(tuning_raw.get("max_gate_past_cases", tuning_defaults.max_gate_past_cases)),
    )

    return Config(
        config_path=config_path,
        repo_root=base,
        site=site,
        models=models,
        pipeline=pipeline,
        gmail=gmail,
        output_root=output_root,
        feeds_csv=feeds_csv,
        topics=topics,
        publish_hook=publish_hook,
        tuning=tuning,
    )
