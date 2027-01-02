"""Thin multi-provider LLM wrapper for all LLM operations in the pipeline.

Model names use an optional "provider/model" prefix (e.g. "ollama/llama3.2:3b",
"anthropic/claude-haiku-4-5"). A bare name with no recognized provider prefix
(e.g. "llama3.2:3b", or an Ollama registry path like "hf.co/user/model") is
treated as an Ollama model name — Ollama is the default provider.
"""

import functools
import html
import itertools
import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass

import httpx
import json_repair
import ollama

from .claude_cli import ClaudeCallError, run_claude
from .topics import Topic

_llm_call_lock = threading.Lock()
_llm_call_count = 0
_llm_total_duration = 0.0

_KNOWN_PROVIDERS = {"ollama", "anthropic"}


def llm_stats() -> tuple[int, float]:
    """Return (call_count, total_duration_seconds) accumulated so far."""
    with _llm_call_lock:
        return _llm_call_count, _llm_total_duration


def unload_all_models() -> list[str]:
    """Evict all loaded Ollama models from VRAM/RAM. Returns names unloaded."""
    loaded = [m.model for m in ollama.ps().models]
    for name in loaded:
        ollama.generate(model=name, prompt="", keep_alive=0)
    return loaded


def _parse_json(text: str) -> dict:
    return json_repair.loads(text)


def _parse_model(model: str) -> tuple[str, str]:
    """Split "provider/model" into (provider, model_name). Defaults to ollama."""
    provider, sep, rest = model.partition("/")
    if sep and provider in _KNOWN_PROVIDERS:
        return provider, rest
    return "ollama", model


@dataclass
class ChatResult:
    """LLM reply plus the metadata needed to spot truncation.

    done_reason and prompt_eval_count come from Ollama; they're None for
    providers that don't report them.
    """
    text: str
    done_reason: str | None = None
    prompt_eval_count: int | None = None


def _chat(prompt: str, model: str, json_mode: bool = False, think: bool = False, num_ctx: int | None = None, _retries: int = 3) -> str:
    return _chat_meta(prompt, model, json_mode=json_mode, think=think, num_ctx=num_ctx, _retries=_retries).text


def _chat_meta(prompt: str, model: str, json_mode: bool = False, think: bool = False, num_ctx: int | None = None, _retries: int = 3) -> ChatResult:
    provider, model_name = _parse_model(model)
    if provider == "anthropic":
        return ChatResult(_chat_anthropic(prompt, model_name, json_mode=json_mode))
    return _chat_ollama(prompt, model_name, json_mode=json_mode, think=think, num_ctx=num_ctx, _retries=_retries, _log_model=model)


def _chat_ollama(prompt: str, model: str, json_mode: bool = False, think: bool = False, num_ctx: int | None = None, _retries: int = 3, _log_model: str | None = None) -> ChatResult:
    global _llm_call_count, _llm_total_duration

    kwargs: dict = {"think": think}
    if json_mode:
        kwargs["format"] = "json"
    if num_ctx is not None:
        kwargs["options"] = {"num_ctx": num_ctx}

    t0 = time.perf_counter()
    for attempt in range(_retries):
        try:
            response = ollama.chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                **kwargs,
            )
            break
        except (httpx.RemoteProtocolError, httpx.ConnectError) as exc:
            if attempt == _retries - 1:
                raise
            wait = 10 * (attempt + 1)
            print(f"  [llm] Ollama disconnected ({exc.__class__.__name__}), retry {attempt+1}/{_retries-1} in {wait}s...", flush=True)
            time.sleep(wait)
    elapsed = time.perf_counter() - t0

    with _llm_call_lock:
        _llm_call_count += 1
        _llm_total_duration += elapsed
        cnt = _llm_call_count

    print(f"  [llm:{cnt}] {_log_model or model} {elapsed:.3f}s", flush=True)

    return ChatResult(
        text=response["message"]["content"].strip(),
        done_reason=response.get("done_reason"),
        prompt_eval_count=response.get("prompt_eval_count"),
    )


def _chat_anthropic(prompt: str, model: str, json_mode: bool = False) -> str:
    """Shell out to the local `claude` CLI — relies on it being installed and
    authenticated locally, not the Anthropic API/ANTHROPIC_API_KEY directly."""
    global _llm_call_count, _llm_total_duration

    t0 = time.perf_counter()
    result = run_claude(prompt, model)
    elapsed = time.perf_counter() - t0

    with _llm_call_lock:
        _llm_call_count += 1
        _llm_total_duration += elapsed
        cnt = _llm_call_count

    print(f"  [llm:{cnt}] anthropic/{model} {elapsed:.3f}s", flush=True)

    return result.text.strip()


_ARTICLE_CHAR_LIMIT = 24000  # ~6k tokens, leaves headroom for prompt+output in a 32k ctx window
_SUMMARIZE_NUM_CTX = 32768


def summarize_title(text: str, model: str) -> str:
    """Derive a concise article title from body text."""
    prompt = (
        "Write a concise, specific headline (under 12 words) for the following article. "
        "Return only the headline, no punctuation at the end, no quotes.\n\n"
        f"Article:\n{text[:_ARTICLE_CHAR_LIMIT]}\n\n"
        "Headline:"
    )
    return _chat(prompt, model, num_ctx=_SUMMARIZE_NUM_CTX).strip('"').strip()


def summarize(title: str, text: str, model: str) -> str:
    """Summarize an article in under 5 sentences."""
    prompt = (
        f"Summarize the following article in under 5 sentences. "
        f"Be specific and factual. Do not start with 'The article' or 'This article'. "
        f"Return only the summary text, no preamble.\n\n"
        f"Title: {title}\n\n"
        f"Content:\n{text[:_ARTICLE_CHAR_LIMIT]}"
    )
    return _chat(prompt, model, num_ctx=_SUMMARIZE_NUM_CTX)


def tag(title: str, summary: str, model: str) -> list[str]:
    """Assign 1-3 tags from the predefined set.

    Valid tag keys: policy, model, agents, safety, robotics, voice, health, research, ethics
    """
    prompt = (
        "Assign 1 to 3 tags to this AI/tech article from the following list ONLY. "
        "Return a JSON object with a single key 'tags' containing a list of tag strings.\n\n"
        "Tag definitions — only use a tag if the article is clearly about that topic:\n"
        "  policy   — government regulation, legislation, corporate AI policy, legal cases\n"
        "  model    — LLMs, model releases, benchmarks, training, quantization, inference, local models\n"
        "  agents   — AI agents, autonomous systems, multi-agent frameworks, agentic workflows\n"
        "  safety   — AI safety, alignment, security vulnerabilities, privacy, guardrails\n"
        "  robotics — physical robots, embodied AI, robotic hardware, autonomous vehicles\n"
        "  voice    — speech recognition, voice assistants, text-to-speech, audio AI\n"
        "  health   — healthcare, medical AI, biotech, drug discovery\n"
        "  research — academic papers, datasets, novel ML techniques, experiments\n"
        "  ethics   — bias, fairness, misinformation, AI misuse, societal impact\n\n"
        f"Title: {title}\n"
        f"Summary: {summary}\n\n"
        'Example response: {"tags": ["model", "research"]}'
    )
    raw = _chat(prompt, model, json_mode=True)
    try:
        data = _parse_json(raw)
        tags = data.get("tags", [])
        valid = {
            "policy",
            "model",
            "agents",
            "safety",
            "robotics",
            "voice",
            "health",
            "research",
            "ethics",
        }
        return [t for t in tags if t in valid][:3]
    except (json.JSONDecodeError, AttributeError):
        print(f"[warn] tag() failed to parse JSON: {raw!r}", file=sys.stderr)
        return ["research"]


def classify_topic(title: str, summary: str, model: str, topic: Topic) -> bool:
    """Return True if the content belongs in this topic's digest.

    Prompt is built entirely from topic.classifier_prompt. On JSON parse failure,
    falls back to topic.fail_open (preserves per-topic fail-open/fail-closed behavior).
    """
    prompt = topic.classifier_prompt + f"\n\nTitle: {title}\nContent: {summary[:3000]}"
    raw = _chat(prompt, model, json_mode=True)
    try:
        return bool(_parse_json(raw).get("relevant", False))
    except (json.JSONDecodeError, AttributeError):
        return topic.fail_open


@functools.lru_cache(maxsize=None)
def _has_system_prompt(model: str) -> bool:
    """True when an Ollama model ships its own SYSTEM prompt, like the packaged
    ad-detector. False for other providers or when Ollama can't be asked."""
    provider, name = _parse_model(model)
    if provider != "ollama":
        return False
    try:
        modelfile = ollama.show(name).modelfile or ""
    except Exception:
        return False
    return any(line.startswith("SYSTEM") for line in modelfile.splitlines())


def classify_ad(title: str, summary: str, model: str) -> tuple[bool, str]:
    """Return (is_ad, reason). Fails open — returns (False, 'parse error') on JSON failure.

    A model with its own SYSTEM prompt (the ad-detector) already carries the
    rules and examples, so it gets only the item. Repeating the instructions
    roughly doubles prompt time and overflows its 4096-token context on long
    items. A base model gets the full instructions inline.
    """
    if _has_system_prompt(model):
        prompt = f"Title: {title}\nSummary: {summary}"
    else:
        prompt = _ad_instructions(title, summary)
    raw = _chat(prompt, model, json_mode=True)
    try:
        data = _parse_json(raw)
        return bool(data.get("is_ad", False)), str(data.get("reason", ""))
    except (json.JSONDecodeError, AttributeError):
        print(f"[warn] classify_ad() failed to parse JSON: {raw!r}", file=sys.stderr)
        return False, "parse error"


_SECOND_AD_QUESTION = (
    "Is this item an advertisement or promotion as a whole, rather than news, analysis, opinion or research?"
)
_SECOND_AD_CRITERIA = {
    "true": "The whole item exists to sell or promote something to the reader: a referral offer, lead-capture "
            "download, subscription or membership pitch, ad-slot sales page, or a vendor's own event, webinar "
            "or product pitch.",
    "false": "The item carries news, analysis, opinion, commentary or research, even if it also has sponsor "
             "blocks, subscribe banners, discount offers or a paywall. Also a company blog post announcing a "
             "product without a purchase pitch. Choose this when unsure.",
}
_SECOND_AD_NUM_CTX = 12288
_SECOND_AD_TIMEOUT = 120


def _ollama_url(path: str) -> str:
    host = os.environ.get("OLLAMA_HOST") or "127.0.0.1:11434"
    if "://" not in host:
        host = f"http://{host}"
    return host.rstrip("/") + path


def second_check_ad(title: str, summary: str, model: str) -> float | None:
    """The probability, 0 to 1, that the item is an ad, from an Ollama decision
    model. Returns None when the call fails or the reply has no usable score,
    so the caller can keep the ad detector's verdict. Never raises."""
    global _llm_call_count, _llm_total_duration

    _, name = _parse_model(model)
    t0 = time.perf_counter()
    try:
        reply = httpx.post(_ollama_url("/v1/systemone"), timeout=_SECOND_AD_TIMEOUT, json={
            "model": name,
            "state": f"Title: {title}\nSummary: {summary}",
            "questions": {"is_ad": {"type": "noul", "instructions": _SECOND_AD_QUESTION,
                                    "criteria": _SECOND_AD_CRITERIA}},
            "options": {"num_ctx": _SECOND_AD_NUM_CTX},
        })
        reply.raise_for_status()
        score = float(reply.json()["answers"]["is_ad"]["noul"])
        if not 0 <= score <= 1:
            raise ValueError(f"score {score} is not between 0 and 1")
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, KeyError, TypeError) as exc:
        print(f"[warn] second_check_ad() gave no score: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None
    elapsed = time.perf_counter() - t0
    with _llm_call_lock:
        _llm_call_count += 1
        _llm_total_duration += elapsed
        cnt = _llm_call_count
    print(f"  [llm:{cnt}] {model} {elapsed:.3f}s", flush=True)
    return score


def _ad_instructions(title: str, summary: str) -> str:
    return (
        "You are a content classifier. Identify promotional, advertising, or non-editorial "
        "content that should be excluded from a curated AI/tech news feed.\n\n"
        "Mark is_ad: true if the item primarily does ONE of these:\n\n"
        "1. REFERRAL PROGRAM — asks reader to share a link for rewards/prizes.\n"
        "   Signals: \"share your link\", \"refer a friend\", \"earn rewards\", \"prizes available\"\n\n"
        "2. LEAD-GEN OFFER — free guide/ebook/template/checklist as lead capture.\n"
        "   Signals: \"free guide\", \"download now\", \"150+ prompts\", \"get access\", \"free stack\"\n\n"
        "3. NEWSLETTER CTA — asks reader to confirm subscription or re-engage to avoid removal.\n"
        "   Signals: \"still interested?\", \"click to confirm\", \"monitoring subscriber activity\", "
        "\"high email costs\", \"vote to stay\"\n\n"
        "4. ADVERTISING PITCH — promotes buying ad slots in a newsletter or marketing platform.\n"
        "   Signals: \"advertise in\", \"reach X million\", \"ROI\", \"pipeline value\", \"ad slot\"\n\n"
        "5. SUBSCRIPTION PRODUCT — paid membership, exclusive access, or recurring service pitch.\n"
        "   Signals: \"exclusive zip code\", \"one agent per city\", \"$X/year\", \"weekly leads\", "
        "\"apply now\", \"acceptance rate\"\n\n"
        "6. PRODUCT FEATURE DISGUISED AS NEWS — product email written to drive feature adoption.\n"
        "   Signals: imperative language (\"start shopping\", \"try it\"), reader is the target "
        "user, written from product POV\n\n"
        "Do NOT mark as ad: news about product launches (neutrally reported by third parties), "
        "research papers, analysis/opinion, technical tutorials, press releases from official "
        "company blogs with no purchase CTA.\n\n"
        "Examples:\n"
        "Title: \"Refer Friends and Get Rewards with The Hustle Program\"\n"
        "Summary: \"Share a unique link. Prizes are available for purchase.\"\n"
        '→ {"is_ad": true, "reason": "referral program with prize incentive"}\n\n'
        "Title: \"Free Guide to 150+ AI Prompts for Solopreneurs\"\n"
        "Summary: \"A free guide provides 150+ plug-and-play AI prompts. Download your free stack.\"\n"
        '→ {"is_ad": true, "reason": "lead-gen gated content offer"}\n\n'
        "Title: \"Top-Tier Tech Marketers Advertise in TLDR Newsletter\"\n"
        "Summary: \"Reach over 7 million tech professionals. Results: $382k in pipeline, 20.1x ROI.\"\n"
        '→ {"is_ad": true, "reason": "newsletter advertising network pitch"}\n\n'
        "Title: \"A faster way to shop\"\n"
        "Summary: \"ChatGPT helps you browse and compare products side-by-side. Start shopping.\"\n"
        '→ {"is_ad": true, "reason": "product feature pitch disguised as editorial"}\n\n'
        "Title: \"Still interested in Tech news?\"\n"
        "Summary: \"Due to high email costs, we monitor subscriber activity. Click to confirm.\"\n"
        '→ {"is_ad": true, "reason": "newsletter re-engagement CTA"}\n\n'
        "Title: \"Exclusive Real Estate Agent Program for Proven Performers Only\"\n"
        "Summary: \"One agent per city. Apply now. 15+ closings required. $2000/year.\"\n"
        '→ {"is_ad": true, "reason": "subscription product pitch with exclusivity framing"}\n\n'
        "Title: \"Gemini 3.5 Flash, Karpathy joins Anthropic, OpenAI Guaranteed Capacity\"\n"
        "Summary: \"Google introduced Gemini 3.5 Flash. Karpathy joins Anthropic.\"\n"
        '→ {"is_ad": false, "reason": "neutral news digest about AI developments"}\n\n'
        "Title: \"GPT-4o Gets New Voice Mode Capabilities\"\n"
        "Summary: \"OpenAI released an update adding real-time voice conversation.\"\n"
        '→ {"is_ad": false, "reason": "factual product capability news"}\n\n'
        "Title: \"Andrej Karpathy Joins Anthropic: What Happens Next\"\n"
        "Summary: \"Karpathy joins Anthropic as a researcher focused on AI capabilities.\"\n"
        '→ {"is_ad": false, "reason": "industry hiring news, third-party analysis"}\n\n'
        f"Now classify:\n"
        f"Title: {title}\n"
        f"Summary: {summary}\n\n"
        'Respond ONLY with JSON: {"is_ad": true/false, "reason": "brief explanation"}'
    )


_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "is", "are", "for",
    "on", "at", "by", "with", "that", "this", "from", "its", "it", "be",
    "as", "was", "has", "have", "how", "why", "what", "can", "new", "about",
    "up", "out", "into", "will", "more", "than", "but", "not", "all",
}


def _title_tokens(title: str) -> set[str]:
    """Lowercase words stripped of punctuation, minus stopwords."""
    words = re.findall(r"[a-z0-9]+", title.lower())
    return {w for w in words if w not in _STOPWORDS and len(w) > 1}


def _overlap_coefficient(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def _keyword_duplicate_groups(items: list[dict], threshold: float = 0.40, min_shared: int = 4) -> list[list[int]]:
    """Fast pre-pass: group items whose title token overlap exceeds threshold.

    Requires at least `min_shared` tokens in common to avoid short-title false positives.
    """
    token_sets = [_title_tokens(item.get("title", "")) for item in items]
    parent = list(range(len(items)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            shared = token_sets[i] & token_sets[j]
            if len(shared) >= min_shared and _overlap_coefficient(token_sets[i], token_sets[j]) >= threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj

    groups: dict[int, list[int]] = {}
    for i in range(len(items)):
        r = find(i)
        groups.setdefault(r, []).append(i)
    return [g for g in groups.values() if len(g) >= 2]


_DEDUP_CONFIDENCE_THRESHOLD = 0.5
# Below this many items a failed batch is kept whole instead of split again.
_DEDUP_MIN_BATCH = 10
# More than this fraction dropped from a batch of _DEDUP_MIN_BATCH+ items is
# treated as a bad response, not a real result.
_DEDUP_MAX_DROP_FRACTION = 0.5
# Each batch is deduplicated this many times; an item is dropped only when
# most successful runs drop it. A single run misses different duplicates on
# identical input and sometimes cites the wrong ids.
_DEDUP_VOTES = 3
_DEDUP_MIN_NUM_CTX = 8192
_DEDUP_MAX_NUM_CTX = 65536
# Ollama silently trims prompts that overflow num_ctx; a prompt filling this
# much of the window is assumed trimmed.
_DEDUP_TRUNCATION_FRACTION = 0.9
# A truncated echo must keep at least this many characters to match.
_DEDUP_MIN_ECHO_PREFIX = 20


class _DedupFailed(Exception):
    """A dedup batch produced no trustworthy result; caller may split it."""


def _dedup_num_ctx(prompt: str) -> int:
    """Context window for a dedup prompt: 2x a conservative (3 chars/token)
    estimate, leaving room for the reply, clamped and rounded to 1K."""
    want = 2 * len(prompt) // 3
    want = -(-want // 1024) * 1024
    return max(_DEDUP_MIN_NUM_CTX, min(_DEDUP_MAX_NUM_CTX, want))


def _normalize_title(title: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", html.unescape(title).casefold()).split())


def _titles_match(echoed: str, actual: str) -> bool:
    """True when the title the model echoed back is the one at that id.
    Ignores case, punctuation, quote style and HTML entities, and allows a
    truncated echo. Anything else is treated as a different article, which
    errs toward keeping items."""
    e, a = _normalize_title(echoed), _normalize_title(actual)
    if not e:
        return False
    return e == a or (len(e) >= _DEDUP_MIN_ECHO_PREFIX and a.startswith(e))


# Learned duplicate-check examples from the tuner. "" means none. Assigning a str is atomic,
# so dedup worker threads can read it without a lock.
_learned_dedup_examples = ""


def set_learned_dedup_examples(block: str) -> None:
    global _learned_dedup_examples
    _learned_dedup_examples = block


def learned_dedup_examples() -> str:
    return _learned_dedup_examples


def _dedup_batch(batch: list[tuple[int, dict]], model: str) -> dict[int, int]:
    """Send one batch to LLM. Returns {dropped original index: kept index}.

    The model lists groups of duplicates and which member of each to keep;
    anything it leaves out is kept, so an incomplete reply errs toward
    keeping items. Each member carries its title back, and a member whose
    title doesn't match its id is ignored, so a miscounted id can't drop an
    unrelated story. Raises _DedupFailed when the reply can't be trusted
    (server error, truncation, unparseable or implausible output).
    """
    if len(batch) <= 1:
        return {}

    payload = [{"id": str(orig_i), "title": item["title"]} for orig_i, item in batch]
    learned = _learned_dedup_examples.strip()
    learned_section = f"{learned}\n\n" if learned else ""
    prompt = (
        "You are a news deduplication filter. Given a list of article titles, "
        "group duplicates — articles covering the same story, product release, "
        "or announcement, even if phrased differently or from different sources. "
        "A shared product name + version (e.g. 'Gemma 4 12B') means duplicate. "
        "Identical or near-identical titles are always duplicates.\n\n"
        "Return a JSON object with key 'groups': one object per story that appears "
        "more than once. Each object: {\"members\": [{\"id\": \"<id>\", \"title\": "
        "\"<that article's title, copied exactly>\"}, ...every article covering that story], "
        "\"keep\": \"<id with the most informative title>\", \"confidence\": <0.0-1.0>} "
        "where confidence is how certain you are they cover the same story. "
        "List every member of each group. Articles that appear only once must not "
        "be listed. If there are no duplicates, return {\"groups\": []}.\n\n"
        f"{learned_section}"
        f"Articles:\n{json.dumps(payload, indent=2)}\n\n"
        "Response (JSON only):"
    )

    num_ctx = _dedup_num_ctx(prompt)
    try:
        result = _chat_meta(prompt, model, json_mode=True, num_ctx=num_ctx)
    except (ollama.ResponseError, ClaudeCallError) as exc:
        raise _DedupFailed(f"{exc.__class__.__name__}: {exc}") from exc

    if result.done_reason == "length":
        raise _DedupFailed("reply truncated (done_reason=length)")
    if result.prompt_eval_count is not None and result.prompt_eval_count >= _DEDUP_TRUNCATION_FRACTION * num_ctx:
        raise _DedupFailed(f"prompt likely truncated ({result.prompt_eval_count} tokens, num_ctx={num_ctx})")

    try:
        parsed = _parse_json(result.text)
    except (json.JSONDecodeError, ValueError) as exc:
        raise _DedupFailed(f"unparseable JSON: {result.text[:200]!r}") from exc
    groups = parsed.get("groups") if isinstance(parsed, dict) else None
    if not isinstance(groups, list):
        raise _DedupFailed(f"no 'groups' list in reply: {result.text[:200]!r}")

    titles = {str(orig_i): item["title"] for orig_i, item in batch}
    valid_ids = {str(orig_i): orig_i for orig_i, _ in batch}
    accepted: list[tuple[int, set[int]]] = []
    mismatched = 0
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("members"), list):
            continue
        try:
            confidence = float(group.get("confidence", 1.0))
        except (TypeError, ValueError):
            continue
        members: set[int] = set()
        for m in group["members"]:
            if not isinstance(m, dict) or str(m.get("id")) not in valid_ids:
                continue
            if not _titles_match(str(m.get("title", "")), titles[str(m["id"])]):
                mismatched += 1
                continue
            members.add(valid_ids[str(m["id"])])
        keep = valid_ids.get(str(group.get("keep", "")))
        if keep is None or keep not in members or len(members) < 2:
            continue
        if confidence < _DEDUP_CONFIDENCE_THRESHOLD:
            continue
        accepted.append((keep, members))

    if mismatched:
        print(f"[dedup] ignored {mismatched} group member(s) whose title didn't match its id", file=sys.stderr)

    # An item kept by any group survives, even if another group lists it as
    # a duplicate — so overlapping groups can't remove a whole story.
    kept = {keep for keep, _ in accepted}
    dropped = {i: keep for keep, members in accepted for i in members if i not in kept}

    if len(batch) >= _DEDUP_MIN_BATCH and len(dropped) > _DEDUP_MAX_DROP_FRACTION * len(batch):
        raise _DedupFailed(f"dropped {len(dropped)}/{len(batch)} items — implausible")

    return dropped


def _dedup_voted(batch: list[tuple[int, dict]], model: str) -> set[int]:
    """Run _dedup_batch _DEDUP_VOTES times and drop what most runs agree on.

    Votes are on pairs: two items count as the same story when most
    successful runs group them, so runs that agree on a story but keep
    different members still agree. Each resulting group keeps the member
    runs chose to keep most often (the earliest on a tie) and drops the rest.
    Failed runs don't vote; fewer than two good runs (or one, when voting is
    off) raises _DedupFailed.
    """
    runs: list[dict[int, int]] = []
    errors: list[str] = []
    for _ in range(_DEDUP_VOTES):
        try:
            runs.append(_dedup_batch(batch, model))
        except _DedupFailed as exc:
            errors.append(str(exc))
    if len(runs) < min(2, _DEDUP_VOTES):
        raise _DedupFailed("; ".join(errors) or "no successful dedup runs")

    needed = len(runs) // 2 + 1
    pair_votes: dict[tuple[int, int], int] = {}
    keep_votes: dict[int, int] = {}
    for run in runs:
        groups: dict[int, set[int]] = {}
        for dropped_i, keep in run.items():
            groups.setdefault(keep, {keep}).add(dropped_i)
        for keep, members in groups.items():
            keep_votes[keep] = keep_votes.get(keep, 0) + 1
            for pair in itertools.combinations(sorted(members), 2):
                pair_votes[pair] = pair_votes.get(pair, 0) + 1

    parent: dict[int, int] = {}

    def find(i: int) -> int:
        while parent.setdefault(i, i) != i:
            i = parent[i]
        return i

    for (i, j), n in pair_votes.items():
        if n >= needed:
            parent[find(i)] = find(j)

    stories: dict[int, list[int]] = {}
    for i in parent:
        stories.setdefault(find(i), []).append(i)
    dropped: set[int] = set()
    for members in stories.values():
        if len(members) < 2:
            continue
        keep = min(members, key=lambda i: (-keep_votes.get(i, 0), i))
        dropped.update(i for i in members if i != keep)

    if len(runs) > 1:
        print(f"[dedup] {len(runs)} runs dropped {[len(r) for r in runs]} items; "
              f"{len(dropped)} agreed by {needed}+ runs", file=sys.stderr)
    return dropped


def _dedup_with_fallback(batch: list[tuple[int, dict]], model: str) -> set[int]:
    """Dedup a batch, splitting it in half on failure. Duplicates that land
    in different halves are missed, but that beats keeping everything."""
    try:
        return _dedup_voted(batch, model)
    except _DedupFailed as exc:
        if len(batch) < 2 * _DEDUP_MIN_BATCH:
            print(f"[warn] [dedup] {len(batch)} items failed ({exc}) — keeping all", file=sys.stderr)
            return set()
        mid = len(batch) // 2
        print(f"[dedup] {len(batch)} items failed ({exc}) → splitting {mid}/{len(batch) - mid}", file=sys.stderr)
        return _dedup_with_fallback(batch[:mid], model) | _dedup_with_fallback(batch[mid:], model)


def _exact_title_duplicates(items: list[dict]) -> set[int]:
    """Indices of items whose title matches another's, ignoring case and
    whitespace. Of each match, the item with the longest summary is kept
    (the first one on a tie)."""
    keys = [" ".join(item.get("title", "").split()).casefold() for item in items]
    best: dict[str, int] = {}
    for i, key in enumerate(keys):
        if not key:
            continue
        if key not in best or len(items[i].get("summary", "")) > len(items[best[key]].get("summary", "")):
            best[key] = i
    kept = set(best.values())
    return {i for i, key in enumerate(keys) if key and i not in kept}


def removal_record(item: dict, reason: str) -> dict:
    return {
        "title": item.get("title", ""),
        "link": item.get("link", ""),
        "source": item.get("source", ""),
        "reason": reason,
    }


def removed_counts(removed: list[dict]) -> list[tuple[str, int]]:
    """(reason, count) pairs for removal records, most common first."""
    counts: dict[str, int] = {}
    for r in removed:
        counts[r["reason"]] = counts.get(r["reason"], 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def deduplicate(
    items: list[dict], model: str, batch_size: int | None = 0, removed: list[dict] | None = None,
) -> list[dict]:
    """Remove duplicate items: exact-title pre-pass, then batched LLM filter.

    arXiv papers (``_is_arxiv``) go through the exact-title pass, which
    catches cross-listed papers, but not the LLM pass: they don't duplicate
    news stories and only lengthen the list.

    batch_size is items per LLM call; 0 or None sends all items in one call.
    When removed is given, each dropped item is appended to it with its reason.
    """
    if len(items) <= 1:
        return items

    # Keyword pre-pass disabled — LLM handles all dedup
    # pre_groups = _keyword_duplicate_groups(items)
    # pre_drop: set[int] = set()
    # for group in pre_groups:
    #     best = max(group, key=lambda i: len(items[i].get("summary", "")))
    #     pre_drop.update(i for i in group if i != best)
    # if pre_drop:
    #     print(f"[dedup] keyword pre-pass removed {len(pre_drop)} items", file=sys.stderr)
    pre_drop = _exact_title_duplicates(items)
    if pre_drop:
        print(f"[dedup] exact-title pre-pass removed {len(pre_drop)} items", file=sys.stderr)

    surviving = [
        (orig_i, item) for orig_i, item in enumerate(items)
        if orig_i not in pre_drop and not item.get("_is_arxiv")
    ]
    if len(surviving) <= 1:
        if removed is not None:
            removed.extend(removal_record(items[i], "duplicate (same title)") for i in sorted(pre_drop))
        return [item for i, item in enumerate(items) if i not in pre_drop]

    # Batched LLM pass over surviving items
    step = batch_size or len(surviving)
    llm_drop: set[int] = set()
    for start in range(0, len(surviving), step):
        batch = surviving[start:start + step]
        llm_drop |= _dedup_with_fallback(batch, model)

    if llm_drop:
        print(f"[dedup] LLM pass removed {len(llm_drop)} items", file=sys.stderr)

    if removed is not None:
        removed.extend(removal_record(items[i], "duplicate (same title)") for i in sorted(pre_drop))
        removed.extend(removal_record(items[i], "duplicate") for i in sorted(llm_drop))

    all_drop = pre_drop | llm_drop
    return [item for i, item in enumerate(items) if i not in all_drop]


def rank_items(items: list[dict], model: str) -> list[dict]:
    """Rank items by AI/robotics relevance and newsworthiness, 1 = most important.

    Returns a new list sorted by rank with a 'rank' field added to each item.
    Falls back to original order if LLM response cannot be parsed.
    """
    if not items:
        return []

    index_lines = "\n".join(
        f"{i}: {item['title']}" for i, item in enumerate(items)
    )
    prompt = (
        "You are an editor ranking AI and robotics news items by importance and interest "
        "for a daily listener. Rank the following items from most to least important. "
        "Consider: breadth of impact, novelty, practical significance for AI practitioners.\n\n"
        "Return a JSON object with key 'ranked' — a list of original indices in order "
        "from most to least important. Include every index exactly once.\n\n"
        f"Items:\n{index_lines}\n\n"
        'Example response: {"ranked": [3, 0, 2, 1]}'
    )
    raw = _chat(prompt, model, json_mode=True)
    try:
        order: list[int] = _parse_json(raw).get("ranked", [])
        order = [int(x) for x in order]
        # Deduplicate (keep first occurrence) and clamp to valid range
        seen: set[int] = set()
        clean: list[int] = []
        for idx in order:
            if 0 <= idx < len(items) and idx not in seen:
                clean.append(idx)
                seen.add(idx)
        # Append any indices the model dropped, preserving original relative order
        missing = [i for i in range(len(items)) if i not in seen]
        if missing:
            print(f"[warn] rank_items() model omitted {len(missing)} indices, appending at end", file=sys.stderr)
        clean.extend(missing)
        ranked = []
        for rank, orig_idx in enumerate(clean, 1):
            item = dict(items[orig_idx])
            item["rank"] = rank
            ranked.append(item)
        return ranked
    except (json.JSONDecodeError, AttributeError, TypeError, ValueError) as e:
        print(f"[warn] rank_items() failed ({e}), using original order", file=sys.stderr)
        return [dict(item, rank=i + 1) for i, item in enumerate(items)]


def _script_target_words(text: str) -> int:
    """Script length for a source: 60% of its words, from 50 to 140."""
    return int(max(50, min(140, round(len(text.split()) * 0.6, -1))))


def generate_audio_script(item: dict, model: str) -> str:
    """Write the spoken script for one podcast segment.

    Works from the article text in item["_article_text"], or the summary when
    there is none. A short source gets a short script: asking for a fixed
    length made models pad with claims the article never made.
    """
    source = item.get("source", "")
    title = item.get("title", "")
    text = (item.get("_article_text") or item.get("summary", ""))[:_ARTICLE_CHAR_LIMIT]
    target = _script_target_words(text)

    prompt = (
        "Write a spoken podcast news segment about the article below.\n\n"
        "Accuracy rules:\n"
        "- Every fact must come from the article. Do not add causes, methods, effects, numbers "
        "or opinions that it does not state.\n"
        "- Keep its names, numbers and concrete examples. Prefer them over general statements.\n"
        "- If the article reports a claim, opinion, joke or prediction, say whose it is. "
        "Do not state it as fact.\n"
        "- If the article says little, write a shorter segment. Never pad or repeat a point.\n\n"
        "Style: factual, third person, plain spoken sentences, one continuous passage. "
        "No 'you' or 'we', no bullet points, no markdown, no URLs, no rhetorical questions.\n\n"
        f"Begin with exactly: From {source}, \"{title}\".\n"
        "Then say what happened, then give the most important details. "
        "End on the last important fact, such as a next step or limit the article states. "
        "Do not add a closing remark about what it means for the industry.\n\n"
        f"Length: about {target} words, and never more than {target + 30}.\n\n"
        f"Article:\n{text}\n\n"
        "Spoken segment:"
    )
    return _chat(prompt, model, num_ctx=_SUMMARIZE_NUM_CTX).strip()


def generate_episode_tagline(items: list[dict], model: str) -> str:
    """Generate a 2-4 word episode tagline from top stories, e.g. 'New Gemini, Faster Learning'."""
    top3 = [item["title"] for item in items[:3]]
    top3_str = "\n".join(f"- {t}" for t in top3)
    prompt = (
        "Write a 2 to 4 word episode tagline that captures the key themes from these top stories. "
        "Use title case. No punctuation at start or end. No quotes. Examples: "
        "'New Gemini, Faster Learning' or 'Robots Learn to Walk' or 'Claude 4, AGI Debate'.\n\n"
        f"Top stories:\n{top3_str}\n\n"
        "Tagline:"
    )
    raw = _chat(prompt, model).strip()
    # Take only the first line in case the model leaks explanation text
    first_line = raw.splitlines()[0].strip().strip('"').strip("'")
    return first_line


def generate_outro_script(items: list[dict], date: "datetime", model: str, topic: Topic) -> str:
    """Generate a short, creative, varied sign-off outro for the podcast episode."""
    date_str = f"{date.strftime('%B')} {date.day}, {date.year}"
    topic_desc = topic.display_name
    top_title = items[0]["title"] if items else ""
    prompt = (
        f"Write a short podcast outro (20 to 40 words) for a daily {topic_desc} news digest. "
        f"Date: {date_str}. "
        "Sign off warmly and thank the listener for tuning in. "
        "Be creative and vary the style — it could be playful, punny, enthusiastic, philosophical, "
        "cheeky, warm, or cleverly reference the day's biggest story. "
        "Do not be generic. No markdown. No 'stay tuned'. Speak naturally as if signing off on air. "
        f"Today's top story was about: {top_title}\n\n"
        "Outro:"
    )
    return _chat(prompt, model).strip()


def generate_intro_script(items: list[dict], date: "datetime", model: str, topic: Topic) -> str:
    """Generate a podcast intro mentioning date, item count, and top-3 topics."""
    date_str = f"{date.strftime('%B')} {date.day}, {date.year}"
    top3 = [item["title"] for item in items[:3]]
    top3_str = "\n".join(f"- {t}" for t in top3)
    topic_desc = topic.display_name
    prompt = (
        f"Write a short podcast intro (under 45 words) for a daily {topic_desc} news digest. "
        f"Date: {date_str}. Total items: {len(items)}. "
        f"Mention up to 3 top stories by topic (not exact title). "
        f"Sound natural and welcoming. No markdown. End naturally, don't say 'let's get started'.\n\n"
        f"Top stories:\n{top3_str}\n\n"
        "Intro:"
    )
    return _chat(prompt, model).strip()
