"""Build the radar HTML digest page.

The LLM produces summaries and tags; this module handles all HTML rendering.
"""

from datetime import datetime
from html import escape
from pathlib import PurePosixPath

from .config import SiteConfig
from .llm import removed_counts

# Tag key → (CSS class, display label)
TAG_META: dict[str, tuple[str, str]] = {
    "policy":   ("t-policy",   "Policy"),
    "model":    ("t-model",    "Models"),
    "agents":   ("t-agents",   "Agents"),
    "safety":   ("t-safety",   "Safety"),
    "robotics": ("t-robotics", "Robotics"),
    "voice":    ("t-voice",    "Voice AI"),
    "health":   ("t-health",   "Healthcare"),
    "research": ("t-research", "Research"),
    "ethics":   ("t-ethics",   "Ethics"),
}

# Subsection assignment: tag → subsection label (first match wins)
_SUBSECTION_ORDER = [
    ("policy",   "Policy &amp; Industry"),
    ("robotics", "Robotics"),
    ("safety",   "Safety, Ethics &amp; Society"),
    ("ethics",   "Safety, Ethics &amp; Society"),
    ("health",   "Safety, Ethics &amp; Society"),
    ("voice",    "Models &amp; Developer Tools"),
    ("model",    "Models &amp; Developer Tools"),
    ("agents",   "Models &amp; Developer Tools"),
    ("research", "Models &amp; Developer Tools"),
]

_SUBSECTION_DISPLAY_ORDER = [
    "Policy &amp; Industry",
    "Models &amp; Developer Tools",
    "Safety, Ethics &amp; Society",
    "Robotics",
]

_CSS = """\
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
    background: #f4f6f9;
    color: #1a1d23;
    line-height: 1.6;
  }
  .page-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #0f3460 100%);
    color: white;
    padding: 52px 24px 44px;
    text-align: center;
  }
  .page-header .eyebrow { font-size: 11px; letter-spacing: 3.5px; text-transform: uppercase; color: #60a5fa; margin-bottom: 14px; font-weight: 600; }
  .page-header h1 { font-size: 34px; font-weight: 800; letter-spacing: -0.5px; margin-bottom: 10px; }
  .page-header .dateline { font-size: 15px; color: #94a3b8; }
  .header-stats { display: flex; justify-content: center; gap: 20px; margin-top: 22px; flex-wrap: wrap; }
  .stat-pill { background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.15); border-radius: 20px; padding: 5px 16px; font-size: 12px; color: #cbd5e1; font-weight: 500; }
  .container { max-width: 880px; margin: 0 auto; padding: 44px 20px 64px; }
  .section-header { display: flex; align-items: center; gap: 10px; margin: 52px 0 18px; padding-bottom: 12px; border-bottom: 2px solid #e2e8f0; }
  .section-header .icon { font-size: 20px; }
  .section-header h2 { font-size: 18px; font-weight: 700; color: #0f172a; letter-spacing: -0.2px; }
  .section-header .badge { margin-left: auto; font-size: 11px; font-weight: 700; background: #f1f5f9; color: #64748b; border-radius: 12px; padding: 3px 11px; }
  .subsection { font-size: 10px; font-weight: 800; letter-spacing: 2px; text-transform: uppercase; color: #94a3b8; margin: 28px 0 10px; }
  .card { background: white; border-radius: 10px; padding: 20px 22px; margin-bottom: 12px; border: 1px solid #e8edf3; box-shadow: 0 1px 3px rgba(0,0,0,0.05); transition: box-shadow 0.15s ease; }
  .card:hover { box-shadow: 0 4px 14px rgba(0,0,0,0.09); }
  .card .via { font-size: 10.5px; font-weight: 700; letter-spacing: 1.2px; text-transform: uppercase; color: #3b82f6; margin-bottom: 6px; }
  .card h3 { font-size: 15.5px; font-weight: 700; line-height: 1.4; margin-bottom: 9px; color: #0f172a; }
  .card h3 a { color: inherit; text-decoration: none; }
  .card h3 a:hover { color: #2563eb; text-decoration: underline; }
  .card p { font-size: 14px; color: #475569; line-height: 1.65; }
  .card.arxiv { border-left: 3px solid #8b5cf6; }
  .card.arxiv .via { color: #8b5cf6; }
  .card.robotics { border-left: 3px solid #10b981; }
  .card.robotics .via { color: #10b981; }
  .tags { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 10px; }
  .tag { font-size: 10.5px; font-weight: 600; padding: 2px 9px; border-radius: 10px; }
  .t-policy   { background:#fee2e2; color:#b91c1c; }
  .t-model    { background:#dbeafe; color:#1d4ed8; }
  .t-agents   { background:#dcfce7; color:#15803d; }
  .t-safety   { background:#fef9c3; color:#a16207; }
  .t-robotics { background:#ede9fe; color:#6d28d9; }
  .t-voice    { background:#ffedd5; color:#c2410c; }
  .t-health   { background:#cffafe; color:#0e7490; }
  .t-research { background:#f1f5f9; color:#475569; }
  .t-ethics   { background:#fce7f3; color:#be185d; }
  .problem-feeds { border: 1px solid #fca5a5; background: #fff7f7; border-radius: 10px; padding: 20px 22px; margin-top: 40px; }
  .problem-feeds h2 { font-size: 15px; font-weight: 700; color: #b91c1c; margin-bottom: 12px; }
  .problem-feeds ul { list-style: none; }
  .problem-feeds li { font-size: 13px; color: #64748b; margin-bottom: 8px; }
  .problem-feeds li a { color: #2563eb; }
  .problem-feeds .error-reason { color: #dc2626; font-style: italic; }
  a.stat-pill { text-decoration: none; }
  a.stat-pill:hover { background: rgba(255,255,255,0.14); }
  .removed-items { border: 1px solid #e2e8f0; background: white; border-radius: 10px; padding: 20px 22px; margin-top: 24px; }
  .removed-items > summary { font-size: 15px; font-weight: 700; color: #475569; cursor: pointer; }
  .removed-items h3 { font-size: 12px; font-weight: 800; letter-spacing: 1.2px; text-transform: uppercase; color: #94a3b8; margin: 18px 0 8px; }
  .removed-items ul { list-style: none; }
  .removed-items li { font-size: 13px; color: #64748b; margin-bottom: 6px; }
  .removed-items li a { color: #2563eb; }
  footer { text-align: center; font-size: 12px; color: #94a3b8; padding: 28px 20px 40px; border-top: 1px solid #e2e8f0; margin-top: 16px; }
  .filter-bar { background: white; border-bottom: 1px solid #e2e8f0; padding: 12px 20px; display: flex; gap: 8px; flex-wrap: wrap; justify-content: center; position: sticky; top: 0; z-index: 100; box-shadow: 0 2px 8px rgba(0,0,0,0.06); }
  .filter-chip { font-size: 11px; font-weight: 700; padding: 4px 12px; border-radius: 12px; cursor: pointer; border: 2px solid transparent; transition: border-color 0.15s, opacity 0.15s; }
  .filter-chip.active { border-color: currentColor; }
  .filter-chip.dimmed { opacity: 0.4; }
  .card.hidden { display: none; }
  .subsection.hidden { display: none; }
  .section-block.hidden { display: none; }
  .podcast-player { margin-top: 22px; display: flex; align-items: center; justify-content: center; gap: 12px; flex-wrap: wrap; }
  .podcast-player audio { max-width: 360px; width: 100%; height: 36px; border-radius: 18px; }
  .podcast-subscribe { font-size: 11px; font-weight: 700; color: #60a5fa; text-decoration: none; letter-spacing: 0.5px; padding: 6px 16px; border: 1px solid rgba(96,165,250,0.4); border-radius: 14px; white-space: nowrap; transition: background 0.15s; }
  .podcast-subscribe:hover { background: rgba(96,165,250,0.1); }
  .read-along { max-width: 680px; margin: 16px auto 0; text-align: left; }
  .read-along > summary { cursor: pointer; text-align: center; font-size: 12px; font-weight: 700; letter-spacing: 0.5px; color: #60a5fa; }
  .ra-body { position: relative; max-height: 360px; overflow-y: auto; margin-top: 12px; padding: 14px 18px; background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.15); border-radius: 10px; font-size: 14px; line-height: 1.7; color: #cbd5e1; }
  .ra-section + .ra-section { margin-top: 16px; padding-top: 14px; border-top: 1px solid rgba(255,255,255,0.15); }
  .ra-via { font-size: 10.5px; font-weight: 700; letter-spacing: 1.2px; text-transform: uppercase; color: #60a5fa; margin-bottom: 4px; }
  .ra-chapter { display: flex; align-items: flex-start; gap: 8px; font-size: 15.5px; font-weight: 700; line-height: 1.4; color: white; margin-bottom: 6px; overflow-wrap: anywhere; }
  .ra-chapter a { color: inherit; text-decoration: none; }
  .ra-chapter a:hover { text-decoration: underline; }
  .ra-seek { flex: none; width: 22px; height: 22px; margin-top: 1px; font-family: inherit; font-size: 9px; line-height: 1; color: #2563eb; background: white; border: 1px solid #2563eb; border-radius: 50%; cursor: pointer; }
  .ra-seek:hover { background: #2563eb; color: white; }
  .ra-line { cursor: pointer; border-radius: 3px; }
  .ra-line:hover { background: rgba(255,255,255,0.1); }
  .ra-line.active { background: #1e3a8a; color: white; }
  .card.now-playing { box-shadow: inset 4px 0 0 #2563eb; }
  .ra-play { float: right; margin-left: 12px; font-family: inherit; font-size: 11px; font-weight: 700; color: #2563eb; background: white; border: 1px solid #2563eb; border-radius: 12px; padding: 2px 10px; cursor: pointer; }
  .ra-play:hover { background: #2563eb; color: white; }
  .card.kb-selected { box-shadow: 0 0 0 2px #2563eb; }
  .card.kb-selected h3 a { color: #2563eb; text-decoration: underline; }
  .card.kb-selected h3 a:focus { outline: none; }
  .card.kb-selected.now-playing { box-shadow: 0 0 0 2px #2563eb, inset 4px 0 0 #2563eb; }
  .ra-keys .ra-body { border-color: #60a5fa; box-shadow: 0 0 0 1px #60a5fa; }
  .ra-keys .read-along > summary { text-decoration: underline; text-underline-offset: 4px; }
  .ra-keys .card.kb-selected:not(.now-playing) { border-color: #e8edf3; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }
  .ra-keys .card.kb-selected h3 a { color: inherit; text-decoration: none; }
  .kb-help { margin-top: 16px; font-size: 11px; color: #94a3b8; }
  .kb-help kbd { font-family: inherit; font-size: 10px; background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.2); border-radius: 4px; padding: 1px 5px; color: #cbd5e1; }
  @media (hover: none) { .kb-help { display: none; } }
  .nav-buttons { display: none; }
  @media (hover: none) { .nav-buttons { display: block; } body { padding-bottom: 84px; } }
  .nav-btn { position: fixed; bottom: calc(16px + env(safe-area-inset-bottom)); z-index: 200; width: 52px; height: 52px; border-radius: 50%; font-family: inherit; font-size: 22px; line-height: 1; color: #2563eb; background: white; border: 1px solid #2563eb; box-shadow: 0 4px 14px rgba(0,0,0,0.2); cursor: pointer; -webkit-tap-highlight-color: transparent; }
  .nav-btn:active { background: #2563eb; color: white; }
  .nav-next { right: 16px; }
  .nav-prev { left: 16px; }"""


# Bar rules for a page that keeps the inline _CSS (home_url set, stylesheet not).
# Added only when the bar is present, so default output is unchanged.
_SITE_BAR_CSS = """\
  .site-bar { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; background: #0f172a; padding: 10px 20px; font-size: 14px; }
  .site-bar-home { color: #f1f5f9; font-weight: 700; text-decoration: none; }
  .site-bar-crumbs { list-style: none; display: flex; flex-wrap: wrap; gap: 6px; color: #94a3b8; }
  .site-bar-crumbs li + li::before { content: "/"; margin-right: 6px; }
  .site-bar-crumbs a { color: #93c5fd; text-decoration: none; }
  .site-bar-crumbs [aria-current="page"] { color: #cbd5e1; }"""


def site_bar_html(home_url: str, home_label: str, crumbs: list[tuple[str, str | None]]) -> str:
    """Bar linking back to the parent site, then a breadcrumb.

    Each crumb is (label, href); href None marks the current page. Returns ""
    when home_url is empty, so callers can pass the result straight through.
    """
    if not home_url:
        return ""
    items = "".join(
        f'    <li><a href="{escape(href)}">{escape(label)}</a></li>\n'
        if href is not None else
        f'    <li aria-current="page">{escape(label)}</li>\n'
        for label, href in crumbs
    )
    return (
        '<nav class="site-bar" aria-label="Site">\n'
        f'  <a class="site-bar-home" href="{escape(home_url)}">{escape(home_label or home_url)}</a>\n'
        '  <ol class="site-bar-crumbs">\n'
        f"{items}"
        "  </ol>\n"
        "</nav>"
    )


def digest_page_chrome(
    site: SiteConfig, topic_output_dir: str, topic_label: str, date: datetime
) -> tuple[str | None, str]:
    """(stylesheet_href, site_bar) for a digest at output_root/<topic_output_dir>/YYYY-MM/.

    Both are off (None, "") unless the [site] config opts in.
    """
    up = "../" * (len(PurePosixPath(topic_output_dir).parts) + 1)
    href = f"{up}{site.stylesheet}" if site.stylesheet else None
    crumbs = [
        (site.section_label or site.title, up),
        (topic_label, "../"),
        (date.strftime("%B %-d, %Y"), None),
    ]
    return href, site_bar_html(site.home_url, site.home_label, crumbs)


def player_script_href(site: SiteConfig, topic_output_dir: str) -> str | None:
    """Relative URL of the [site] player_script from a digest page, or None when unset."""
    if not site.player_script:
        return None
    return "../" * (len(PurePosixPath(topic_output_dir).parts) + 1) + site.player_script


def _card(item: dict, extra_class: str = "") -> str:
    cls = f"card {extra_class}".strip()
    tag_keys = " ".join(t for t in item.get("tags", []) if t in TAG_META)
    title_html = escape(item.get("title", ""))
    link = item.get("link", "")
    via = escape(item.get("source", ""))
    summary = escape(item.get("summary", ""))

    title_block = (
        f'<h3><a href="{escape(link)}" target="_blank" rel="noopener">{title_html}</a></h3>'
        if link else
        f"<h3>{title_html}</h3>"
    )

    tags_html = ""
    tags = item.get("tags", [])
    if tags:
        tag_spans = "".join(
            f'<span class="tag {TAG_META[t][0]}">{TAG_META[t][1]}</span>'
            for t in tags if t in TAG_META
        )
        if tag_spans:
            tags_html = f'\n    <div class="tags">{tag_spans}</div>'

    data_tags = f' data-tags="{tag_keys}"' if tag_keys else ""
    chapter_offset = item.get("chapter_start_seconds")
    data_chapter = f' data-chapter-offset="{chapter_offset}"' if chapter_offset is not None else ""
    return (
        f'  <div class="{cls}"{data_tags}{data_chapter}>\n'
        f'    <div class="via">{via}</div>\n'
        f"    {title_block}\n"
        f"    <p>{summary}</p>{tags_html}\n"
        f"  </div>\n"
    )


def _subsection_for(item: dict) -> str:
    tags = item.get("tags", [])
    for tag, label in _SUBSECTION_ORDER:
        if tag in tags:
            return label
    return "Models &amp; Developer Tools"


def _podcast_player_html(mp3_url: str | None, rss_url: str | None) -> str:
    if not mp3_url:
        return ""
    subscribe = (
        f'\n  <a class="podcast-subscribe" href="{rss_url}">🎙 Subscribe</a>'
        if rss_url else ""
    )
    # The podcast generator writes <name>.transcript.json and
    # <name>.chapters.json next to the audio file.
    base = mp3_url.rsplit(".", 1)[0]
    return (
        f'\n  <div class="podcast-player"'
        f' data-transcript="{escape(base + ".transcript.json")}"'
        f' data-chapters="{escape(base + ".chapters.json")}">\n'
        f'    <audio controls preload="none" src="{mp3_url}">'
        f'Your browser does not support audio.</audio>{subscribe}\n'
        f'  </div>{_READ_ALONG_PANEL_HTML}'
    )


# Starts hidden. _READ_ALONG_JS fills it and shows it once the transcript
# loads, so a page whose transcript is missing shows only the plain player.
_READ_ALONG_PANEL_HTML = (
    '\n  <details class="read-along" hidden><summary>Read along</summary>'
    '<div class="ra-body"></div></details>'
)

# Read-along: loads the transcript (one entry per spoken sentence, with start
# and end in seconds) and the chapters, then
#   - fills the panel with each chapter's title and its sentences,
#   - marks the sentence under the playhead .active and scrolls the panel
#     (not the page) to it, pausing for a few seconds after the reader
#     scrolls the panel by hand,
#   - marks the card of the story being read .now-playing, matching the
#     chapter's url to the card's title link, or else its title text,
#   - adds a Listen button to each such card.
# Clicking a sentence, a chapter title or a Listen button seeks and plays.
#
# The keys (and the touch buttons) that move between cards move between the
# panel's sections instead while the panel has them, shown by .ra-keys on the
# body. It takes them when the audio plays or pauses, when it opens, and on a
# click in the panel. It gives them back when it closes, on Escape, and on a
# click anywhere else outside the player. While the audio plays, a touch button
# takes them back and moves between sections. Its listeners run in the capture phase
# and stop the event, so _KB_NAV_JS never sees a key the panel used.
_READ_ALONG_JS = """\
<script>
(function(){
  const player = document.querySelector('.podcast-player[data-transcript]');
  const panel = document.querySelector('.read-along');
  if (!player || !panel || !window.fetch) return;
  const audio = player.querySelector('audio');
  const body = panel.querySelector('.ra-body');
  const lines = [], sections = [];
  const help = document.querySelector('.kb-help');
  const RESTART_AFTER = 3; // Seconds into a section, after which "previous" restarts it.
  let active = -1, manualAt = 0, hasKeys = false, raHelp = null;

  const getJSON = url => fetch(url).then(r => { if (!r.ok) throw new Error(r.status); return r.json(); });

  function cardFor(chapter, cards) {
    if (!chapter.title) return null;
    return cards.find(c => { const a = c.querySelector('h3 a'); return chapter.url && a && a.getAttribute('href') === chapter.url; })
      || cards.find(c => { const h = c.querySelector('h3'); return h && h.textContent.trim() === chapter.title.trim(); })
      || null;
  }

  function seek(t) {
    audio.currentTime = t;
    if (audio.readyState === 0) audio.addEventListener('loadedmetadata', () => { audio.currentTime = t; }, { once: true });
    manualAt = 0;
    const playing = audio.play();
    if (playing) playing.catch(() => {});
  }

  function build(segments, chapters) {
    chapters = chapters.filter(c => typeof c.startTime === 'number').sort((a, b) => a.startTime - b.startTime);
    if (!chapters.length || chapters[0].startTime > 0) chapters.unshift({ startTime: 0, title: '' });
    const cards = [...document.querySelectorAll('.card')];
    let ci = 0, section = null, para = null, card = null;
    segments.forEach(seg => {
      let next = ci;
      while (next + 1 < chapters.length && seg.startTime >= chapters[next + 1].startTime) next++;
      if (!section || next !== ci) {
        ci = next;
        const chapter = chapters[ci];
        card = cardFor(chapter, cards);
        section = document.createElement('div');
        section.className = 'ra-section';
        sections.push({ start: seg.startTime, el: section, card });
        if (chapter.title) {
          const start = seg.startTime;
          // Show the story as its card does: source line, then headline,
          // linked to the article when the card links it. The ▶ button
          // plays from the story's first sentence.
          const via = card && card.querySelector('.via');
          const cardTitle = card && card.querySelector('h3');
          const link = cardTitle && cardTitle.querySelector('a[href]');
          if (via) {
            const source = document.createElement('div');
            source.className = 'ra-via';
            source.textContent = via.textContent.trim();
            source.style.color = getComputedStyle(via).color;
            section.appendChild(source);
          }
          const heading = document.createElement('h4');
          heading.className = 'ra-chapter';
          const play = document.createElement('button');
          play.type = 'button';
          play.className = 'ra-seek';
          play.textContent = '\\u25B6';
          play.setAttribute('aria-label', 'Play from here');
          play.addEventListener('click', () => seek(start));
          heading.appendChild(play);
          const title = cardTitle ? cardTitle.textContent.trim() : chapter.title;
          if (link) {
            const a = document.createElement('a');
            a.href = link.getAttribute('href');
            a.target = '_blank';
            a.rel = 'noopener';
            a.textContent = title;
            heading.appendChild(a);
          } else {
            heading.appendChild(document.createTextNode(title));
          }
          section.appendChild(heading);
          if (card && !card.querySelector('.ra-play')) {
            const listen = document.createElement('button');
            listen.type = 'button';
            listen.className = 'ra-play';
            listen.textContent = '\\u25B6 Listen';
            listen.setAttribute('aria-label', 'Listen to this story');
            listen.addEventListener('click', () => seek(start));
            card.prepend(listen);
          }
        }
        para = document.createElement('p');
        section.appendChild(para);
        body.appendChild(section);
      }
      const el = document.createElement('span');
      el.className = 'ra-line';
      el.textContent = seg.text;
      el.dataset.i = lines.length;
      para.append(el, ' ');
      lines.push({ start: seg.startTime, end: seg.endTime, el, card });
    });
  }

  // Index of the sentence playing at time t, or -1 between or after them.
  function find(t) {
    let lo = 0, hi = lines.length - 1, idx = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (lines[mid].start <= t) { idx = mid; lo = mid + 1; } else hi = mid - 1;
    }
    return idx >= 0 && t < lines[idx].end ? idx : -1;
  }

  function follow(el, smooth) {
    if (!panel.open || Date.now() - manualAt < 4000) return;
    const top = Math.max(el.offsetTop - body.clientHeight / 3, 0);
    body.scrollTo({ top, behavior: smooth ? 'smooth' : 'auto' });
  }

  function sync() {
    const i = find(audio.currentTime);
    if (i === active) return;
    const before = active >= 0 ? lines[active] : null;
    const now = i >= 0 ? lines[i] : null;
    active = i;
    if (before) before.el.classList.remove('active');
    if (now) { now.el.classList.add('active'); follow(now.el, true); }
    const beforeCard = before && before.card, nowCard = now && now.card;
    if (beforeCard !== nowCard) {
      if (beforeCard) beforeCard.classList.remove('now-playing');
      if (nowCard) nowCard.classList.add('now-playing');
    }
  }

  function setKeys(on) {
    if (on === hasKeys) return;
    hasKeys = on;
    document.body.classList.toggle('ra-keys', on);
    if (help) { help.hidden = on; raHelp.hidden = !on; }
    // Leave nothing focused on the other side for Enter or Space to act on.
    const focused = document.activeElement;
    if (focused && focused.closest(on ? '.card' : '.read-along, .podcast-player')) focused.blur();
  }

  // Index of the section at the playhead. A seek can read back slightly
  // before the time it was given, so allow for that.
  function sectionNow() {
    let i = sections.length - 1;
    while (i > 0 && sections[i].start > audio.currentTime + 0.05) i--;
    return i;
  }

  function moveSection(step) {
    if (document.activeElement) document.activeElement.blur();
    // The tag filter hides cards. Skip the sections of hidden ones.
    const shown = s => !(s.card && s.card.classList.contains('hidden'));
    const i = sectionNow(), t = audio.currentTime;
    let target;
    if (t === 0 && audio.paused) target = sections.find(shown);
    else if (step > 0) target = sections.slice(i + 1).find(shown);
    else if (shown(sections[i]) && t - sections[i].start > RESTART_AFTER) target = sections[i];
    else target = sections.slice(0, i).reverse().find(shown) || sections[i];
    if (target) seek(target.start);
  }

  function onKey(e) {
    if (!hasKeys || e.metaKey || e.ctrlKey || e.altKey) return;
    const on = selector => e.target.closest && e.target.closest(selector);
    if (on('input, textarea, select, [contenteditable]')) return;
    let act = null;
    if (e.key === 'ArrowDown' || e.key === 'n') act = () => moveSection(1);
    else if (e.key === 'ArrowUp' || e.key === 'b') act = () => moveSection(-1);
    else if (e.key === 'Escape') act = () => setKeys(false);
    // A focused button, label or player handles Space and Enter itself.
    else if (e.key === ' ' && !on('button, summary, audio')) act = () => {
      if (audio.paused) audio.play().catch(() => {}); else audio.pause();
    };
    else if (e.key === 'Enter' && !on('a, button, summary, audio')) act = () => {
      const link = sections[sectionNow()].el.querySelector('.ra-chapter a');
      if (link) link.click();
    };
    if (!act) return;
    e.preventDefault();
    e.stopPropagation();
    if (!e.repeat) act();
  }

  function onClick(e) {
    const on = selector => e.target.closest && e.target.closest(selector);
    const step = on('.nav-btn');
    if (step) {
      // While the audio plays, the buttons stay on read-along even after a
      // tap elsewhere gave the keys back.
      if (hasKeys || !audio.paused) {
        e.stopPropagation();
        setKeys(true);
        moveSection(Number(step.dataset.step));
      }
      return;
    }
    if (on('audio')) return; // Playing and pausing decide, see watchKeys.
    setKeys(!!on('.read-along, .ra-play'));
    // After a mouse click, Space should play or pause, not click again.
    const control = e.detail > 0 && on('.ra-seek, .ra-play, .read-along > summary');
    if (control) control.blur();
  }

  // Chrome keeps clicks and key presses inside its player controls, so while
  // the player has focus the page gets no keys. Take focus off it after a
  // mouse action. Someone who tabbed there keeps their place.
  function freePlayer() {
    if (document.activeElement === audio && audio.matches(':hover')) audio.blur();
  }

  function watchKeys() {
    if (help) {
      raHelp = document.createElement('div');
      raHelp.className = 'kb-help';
      raHelp.hidden = true;
      raHelp.innerHTML = '<kbd>\u2193</kbd> or <kbd>n</kbd> next story &middot; '
        + '<kbd>\u2191</kbd> or <kbd>b</kbd> previous &middot; <kbd>Space</kbd> play or pause &middot; '
        + '<kbd>Enter</kbd> open &middot; <kbd>Esc</kbd> back to the list';
      help.after(raHelp);
    }
    document.addEventListener('keydown', onKey, true);
    document.addEventListener('click', onClick, true);
    audio.addEventListener('play', () => setKeys(true));
    // The browser also pauses when the audio runs out.
    audio.addEventListener('pause', () => { if (!audio.ended) setKeys(true); });
    ['play', 'pause', 'seeked', 'volumechange', 'ratechange'].forEach(type => audio.addEventListener(type, freePlayer));
    panel.addEventListener('toggle', () => setKeys(panel.open));
    if (!audio.paused) setKeys(true);
  }

  let ticking = false;
  function tick() {
    sync();
    if (audio.paused || audio.ended) ticking = false;
    else requestAnimationFrame(tick);
  }
  function startTicking() {
    if (!ticking) { ticking = true; requestAnimationFrame(tick); }
  }

  function start() {
    Promise.all([
      getJSON(player.dataset.transcript),
      getJSON(player.dataset.chapters).catch(() => ({ chapters: [] })),
    ]).then(([transcript, chapterDoc]) => {
      const segments = (transcript.segments || []).filter(s => typeof s.startTime === 'number' && s.text);
      if (!segments.length) return;
      build(segments, chapterDoc.chapters || []);
      panel.hidden = false;
      watchKeys();
      // timeupdate fires about 4 times a second of real time, so at 2x speed
      // the highlight would trail by up to half a second of audio. While
      // playing, check on every frame too. Background tabs get no frames,
      // and timeupdate covers them.
      audio.addEventListener('timeupdate', sync);
      audio.addEventListener('seeked', sync);
      audio.addEventListener('play', startTicking);
      if (!audio.paused) startTicking();
      if (audio.currentTime > 0) sync();
    }).catch(() => {});
  }

  body.addEventListener('click', e => {
    const line = e.target.closest && e.target.closest('.ra-line');
    if (line) seek(lines[Number(line.dataset.i)].start);
  });
  ['wheel', 'touchstart', 'pointerdown'].forEach(type => {
    body.addEventListener(type, () => { manualAt = Date.now(); }, { passive: true });
  });
  panel.addEventListener('toggle', () => {
    if (panel.open && active >= 0) { manualAt = 0; follow(lines[active].el, false); }
  });

  if (document.readyState === 'complete') start();
  else window.addEventListener('load', start);
})();
</script>
"""


_KB_HELP_HTML = (
    '\n  <div class="kb-help"><kbd>↓</kbd> or <kbd>n</kbd> next item &middot; '
    '<kbd>↑</kbd> or <kbd>b</kbd> previous &middot; <kbd>Enter</kbd> open &middot; '
    '<kbd>Esc</kbd> clear</div>'
)

# Buttons fixed to the bottom corners for touch screens, where there are no
# arrow keys. CSS shows them only on devices without hover. Next sits on the
# right, where a right thumb rests.
_NAV_BUTTONS_HTML = (
    '<div class="nav-buttons">\n'
    '  <button class="nav-btn nav-prev" data-step="-1" aria-label="Previous item">&uarr;</button>\n'
    '  <button class="nav-btn nav-next" data-step="1" aria-label="Next item">&darr;</button>\n'
    '</div>\n'
)

# Navigation between cards: n, ArrowDown or the next button moves to the next
# visible card; b, ArrowUp or the previous button moves back. The selected
# card gets .kb-selected and its title link takes focus, so Enter opens it.
_KB_NAV_JS = """\
<script>
(function(){
  let current = null;
  const visibleCards = () => [...document.querySelectorAll('.card')].filter(c => c.offsetParent !== null);
  function mark(card) {
    if (current) current.classList.remove('kb-selected');
    current = card;
    if (card) card.classList.add('kb-selected');
  }
  function select(card) {
    mark(card);
    card.scrollIntoView({ behavior: 'smooth', block: 'center' });
    const link = card.querySelector('h3 a');
    if (link) link.focus({ preventScroll: true });
  }
  function firstInView(cards, forward) {
    if (forward) return cards.find(c => c.getBoundingClientRect().bottom > 0) || cards[0];
    return [...cards].reverse().find(c => c.getBoundingClientRect().top < window.innerHeight) || cards[cards.length - 1];
  }
  function move(step) {
    const cards = visibleCards();
    if (!cards.length) return;
    const i = cards.indexOf(current);
    if (i === -1) { select(firstInView(cards, step > 0)); return; }
    select(cards[Math.min(Math.max(i + step, 0), cards.length - 1)]);
  }
  document.addEventListener('keydown', e => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.target.closest && e.target.closest('input, textarea, select, [contenteditable]')) return;
    if (e.key === 'ArrowDown' || e.key === 'n') { e.preventDefault(); move(1); }
    else if (e.key === 'ArrowUp' || e.key === 'b') { e.preventDefault(); move(-1); }
    else if (e.key === 'Escape') { mark(null); if (document.activeElement) document.activeElement.blur(); }
  });
  document.querySelectorAll('.nav-btn').forEach(btn => {
    btn.addEventListener('click', () => move(Number(btn.dataset.step)));
  });
  // Clicking a card makes it the starting point for the keys and buttons.
  document.addEventListener('click', e => {
    const card = e.target.closest && e.target.closest('.card');
    if (card) mark(card);
  });
})();
</script>
"""


def generate_html(
    newsletters: list[dict],
    articles: list[dict],
    papers: list[dict],
    errors: list[dict],
    date: datetime,
    removed: list[dict] | None = None,
    topic_label: str = "AI",
    source_label: str = "techradar-agent",
    mp3_url: str | None = None,
    podcast_rss_url: str | None = None,
    og_image_url: str | None = None,
    stylesheet_href: str | None = None,
    site_bar: str = "",
    player_script_href: str | None = None,
) -> str:
    digest_title = f"{topic_label} Daily Digest"

    day_str = date.strftime("%A, %B %-d, %Y")
    time_str = date.strftime("%-I:%M %p ET")
    dateline = f"{day_str} &mdash; {time_str}"
    date_title = date.strftime("%B %-d, %Y")

    removed = removed or []
    error_count = len(errors)
    removed_count = len(removed)
    removed_label = f'🗑 {removed_count} Removed'
    removed_pill = (
        f'    <a class="stat-pill" href="#removed-items">{removed_label}</a>\n'
        if removed else
        f'    <span class="stat-pill">{removed_label}</span>\n'
    )
    # A papers-only digest has no newsletters or articles, so skip those pills.
    papers_only = bool(papers) and not newsletters and not articles
    stats = (
        ("" if papers_only else
         f'    <span class="stat-pill">📬 {len(newsletters)} Newsletter{"s" if len(newsletters) != 1 else ""}</span>\n'
         f'    <span class="stat-pill">📰 {len(articles)} Article{"s" if len(articles) != 1 else ""}</span>\n')
        + (f'    <span class="stat-pill">🔬 {len(papers)} Paper{"s" if len(papers) != 1 else ""}</span>\n' if papers else "")
        + f'    <span class="stat-pill">{"✅" if error_count == 0 else "⚠️"} {error_count} Feed Error{"s" if error_count != 1 else ""}</span>\n'
        + removed_pill
    )

    # Collect tags that actually appear in this digest, sorted by display label
    all_items = newsletters + articles + papers
    used_tags = sorted(
        {t for item in all_items for t in item.get("tags", []) if t in TAG_META},
        key=lambda t: TAG_META[t][1],
    )

    style_html = (
        f'<link rel="stylesheet" href="{escape(stylesheet_href)}">'
        if stylesheet_href else
        f"<style>\n{_CSS}\n{_SITE_BAR_CSS}\n</style>" if site_bar else
        f"<style>\n{_CSS}\n</style>"
    )
    bar_html = f"{site_bar}\n" if site_bar else ""
    player_script = (
        f'<script src="{escape(player_script_href)}"></script>\n'
        if mp3_url and player_script_href else ""
    )

    parts: list[str] = []
    og_meta = ""
    if og_image_url:
        og_desc = f"{topic_label} news digest — {date_title}"
        og_meta = (
            f'<meta property="og:title" content="{digest_title} — {date_title}"/>\n'
            f'<meta property="og:description" content="{og_desc}"/>\n'
            f'<meta property="og:image" content="{og_image_url}"/>\n'
            f'<meta property="og:image:width" content="1200"/>\n'
            f'<meta property="og:image:height" content="630"/>\n'
            f'<meta property="og:type" content="website"/>\n'
            f'<meta name="twitter:card" content="summary_large_image"/>\n'
            f'<meta name="twitter:image" content="{og_image_url}"/>\n'
        )

    parts.append(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{digest_title} &mdash; {date_title}</title>
{og_meta}{style_html}
</head>
<body>
{bar_html}
<div class="page-header">
  <div class="eyebrow">⚡ Daily Briefing</div>
  <h1>{digest_title}</h1>
  <div class="dateline">{dateline}</div>
  <div class="header-stats">
{stats}  </div>{_podcast_player_html(mp3_url, podcast_rss_url)}{_KB_HELP_HTML}
</div>

""")

    # --- Filter bar ---
    if used_tags:
        chip_html = "\n".join(
            f'  <button class="filter-chip {TAG_META[t][0]}" data-tag="{t}">{TAG_META[t][1]}</button>'
            for t in used_tags
        )
        parts.append(f'<div class="filter-bar">\n{chip_html}\n</div>\n\n')

    parts.append('<div class="container">\n')

    # --- Email Newsletters ---
    if newsletters:
        parts.append('  <div class="section-block">\n')
        parts.append(
            f'  <div class="section-header"><span class="icon">📬</span>'
            f'<h2>Email Newsletters</h2>'
            f'<span class="badge">{len(newsletters)} item{"s" if len(newsletters) != 1 else ""}</span></div>\n\n'
        )
        for item in newsletters:
            parts.append(_card(item))
        parts.append('  </div>\n')

    # --- Blog Posts & Articles ---
    if articles:
        parts.append('\n  <div class="section-block">\n')
        parts.append(
            f'  <div class="section-header"><span class="icon">📰</span>'
            f'<h2>Blog Posts &amp; Articles</h2>'
            f'<span class="badge">{len(articles)} item{"s" if len(articles) != 1 else ""}</span></div>\n'
        )
        subsections: dict[str, list[dict]] = {s: [] for s in _SUBSECTION_DISPLAY_ORDER}
        for item in articles:
            sub = _subsection_for(item)
            if sub not in subsections:
                subsections[sub] = []
            subsections[sub].append(item)

        for sub_label in _SUBSECTION_DISPLAY_ORDER:
            items_in_sub = subsections.get(sub_label, [])
            if not items_in_sub:
                continue
            parts.append(f'\n  <div class="subsection">{sub_label}</div>\n\n')
            for item in items_in_sub:
                extra = "robotics" if "robotics" in item.get("tags", []) else ""
                parts.append(_card(item, extra))
        parts.append('  </div>\n')

    # --- Research Papers ---
    if papers:
        badge = f"{len(papers)} paper{'s' if len(papers) != 1 else ''} · arXiv"
        parts.append('\n  <div class="section-block">\n')
        parts.append(
            f'  <div class="section-header"><span class="icon">🔬</span>'
            f'<h2>Latest Research Papers</h2>'
            f'<span class="badge">{badge}</span></div>\n\n'
        )
        for item in papers:
            parts.append(_card(item, "arxiv"))
        parts.append('  </div>\n')

    # --- Problem Feeds ---
    if errors:
        parts.append('\n  <div class="problem-feeds">\n')
        parts.append('    <h2>⚠️ Problem Feeds</h2>\n    <ul>\n')
        for err in errors:
            src = escape(err.get("source", "Unknown"))
            url = escape(err.get("feed_url", ""))
            reason = escape(err.get("error", "Unknown error"))
            parts.append(
                f'      <li><strong>{src}</strong> — '
                f'<a href="{url}" target="_blank" rel="noopener">{url}</a> — '
                f'<span class="error-reason">{reason}</span></li>\n'
            )
        parts.append('    </ul>\n  </div>\n')

    # --- Removed Items ---
    if removed:
        parts.append(
            f'\n  <details class="removed-items" id="removed-items">\n'
            f'    <summary>🗑 Removed Items ({removed_count})</summary>\n'
        )
        for reason, count in removed_counts(removed):
            parts.append(f'    <h3>{escape(reason.capitalize())} ({count})</h3>\n    <ul>\n')
            for r in removed:
                if r["reason"] != reason:
                    continue
                title = escape(r.get("title") or "(untitled)")
                link = r.get("link", "")
                title_html = (
                    f'<a href="{escape(link)}" target="_blank" rel="noopener">{title}</a>'
                    if link else title
                )
                src = escape(r.get("source", ""))
                parts.append(f'      <li><strong>{src}</strong> — {title_html}</li>\n')
            parts.append('    </ul>\n')
        parts.append('  </details>\n')

    parts.append("\n</div>\n\n")

    # --- Footer ---
    feed_count = len(articles) + len(papers)
    footer_date = date.strftime("%A, %B %-d, %Y — %-I:%M %p ET")
    parts.append(
        f"<footer>\n"
        f"  {digest_title} &bull; {footer_date} &bull; "
        f"Sources: Gmail + {feed_count} RSS items via {source_label}\n"
        f"</footer>\n\n"
        f"<script>\n(function(){{\n"
        f"  const removedLink = document.querySelector('a[href=\"#removed-items\"]');\n"
        f"  if (removedLink) removedLink.addEventListener('click', () => {{ document.getElementById('removed-items').open = true; }});\n"
        f"  const active = new Set();\n"
        f"  document.querySelectorAll('.filter-chip').forEach(chip => {{\n"
        f"    chip.addEventListener('click', () => {{\n"
        f"      active.has(chip.dataset.tag) ? active.delete(chip.dataset.tag) : active.add(chip.dataset.tag);\n"
        f"      applyFilter();\n"
        f"    }});\n"
        f"  }});\n"
        f"  function applyFilter() {{\n"
        f"    document.querySelectorAll('.filter-chip').forEach(c => {{\n"
        f"      c.classList.toggle('active', active.has(c.dataset.tag));\n"
        f"      c.classList.toggle('dimmed', active.size > 0 && !active.has(c.dataset.tag));\n"
        f"    }});\n"
        f"    document.querySelectorAll('.card').forEach(card => {{\n"
        f"      if (active.size === 0) {{ card.classList.remove('hidden'); return; }}\n"
        f"      const tags = (card.dataset.tags || '').split(' ');\n"
        f"      card.classList.toggle('hidden', !tags.some(t => active.has(t)));\n"
        f"    }});\n"
        f"    document.querySelectorAll('.subsection').forEach(sub => {{\n"
        f"      let el = sub.nextElementSibling, any = false;\n"
        f"      while (el && !el.classList.contains('subsection') && !el.classList.contains('section-header')) {{\n"
        f"        if (el.classList.contains('card') && !el.classList.contains('hidden')) any = true;\n"
        f"        el = el.nextElementSibling;\n"
        f"      }}\n"
        f"      sub.classList.toggle('hidden', !any);\n"
        f"    }});\n"
        f"    document.querySelectorAll('.section-block').forEach(block => {{\n"
        f"      const any = [...block.querySelectorAll('.card')].some(c => !c.classList.contains('hidden'));\n"
        f"      block.classList.toggle('hidden', !any);\n"
        f"    }});\n"
        f"  }}\n"
        f"}})();\n</script>\n"
        f"{_NAV_BUTTONS_HTML}{_KB_NAV_JS}"
        f"{_READ_ALONG_JS if mp3_url else ''}"
        f"{player_script}"
        f"</body>\n</html>\n"
    )

    return "".join(parts)
