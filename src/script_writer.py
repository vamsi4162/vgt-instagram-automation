"""Generate timed video segments, kinetic caption copy, voiceover text, and Instagram caption."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import requests

from fetch_news import Article

IST = timezone(timedelta(hours=5, minutes=30))

NOISE_PATTERNS = (
    "newsletter",
    "subscribe",
    "sign up",
    "cookie",
    "privacy policy",
    "image credits",
    "read more",
    "click here",
    "affiliate",
    "copyright",
    "comments",
    "posts from this topic",
    "daily email digest",
    "homepage feed",
    "will be added to your",
    "follow this topic",
    "already a subscriber",
    "create a free account",
)


@dataclass
class ReelScript:
    headline: str
    segments: list[str]
    fact_labels: list[str]
    voiceover: str
    caption: str
    hashtags: list[str]
    published_date_ist: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def format_news_date_ist(published_iso: str) -> str:
    try:
        dt = datetime.fromisoformat(published_iso.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(IST).strftime("%d %b %Y • %H:%M IST").upper()
    except Exception:
        return datetime.now(IST).strftime("%d %b %Y • %H:%M IST").upper()


def _split_clean_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    result: list[str] = []
    seen: set[str] = set()
    for p in parts:
        s = p.strip()
        if len(s) < 28:
            continue
        low = s.lower()
        if any(np in low for np in NOISE_PATTERNS):
            continue
        key = re.sub(r"\W+", "", low)[:45]
        if key in seen:
            continue
        seen.add(key)
        result.append(s)
    return result


def _truncate(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    cut = text[: limit - 1].rsplit(" ", 1)[0].rstrip(",;:-–—")
    return f"{cut}…"


def _sanitize_for_tts(text: str) -> str:
    text = text.replace("@vgt_automation", "VGT Automation")
    text = re.sub(r"https?://\S+", "", text)
    # Normalize curly apostrophes/quotes/dashes so possessives & contractions read naturally
    text = (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u02bc", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2014", " - ")
        .replace("\u2013", " - ")
        .replace("&", " and ")
    )
    text = re.sub(r"[^\w\s.,!?':;()\-–$%+/]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _build_hashtags(article: Article, defaults: list[str]) -> list[str]:
    tags = list(defaults)
    title_l = article.title.lower()
    topic_map = {
        "ai": "#ArtificialIntelligence",
        "openai": "#OpenAI",
        "anthropic": "#Anthropic",
        "apple": "#Apple",
        "iphone": "#iPhone",
        "google": "#Google",
        "android": "#Android",
        "microsoft": "#Microsoft",
        "nvidia": "#NVIDIA",
        "meta": "#Meta",
        "tesla": "#Tesla",
        "robot": "#Robotics",
        "startup": "#Startups",
        "security": "#Cybersecurity",
        "chip": "#Semiconductors",
        "launch": "#ProductLaunch",
    }
    for kw, tag in topic_map.items():
        if kw in title_l and tag not in tags:
            tags.append(tag)
    return tags[:12]


def _try_gemini_script(
    article: Article,
    config: dict[str, Any],
    published_date_ist: str,
) -> ReelScript | None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    display_name = config["brand"]["display_name"]
    handle = config["brand"]["handle"]
    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={api_key}"
    )
    prompt = (
        "You are scripting a fast-paced, punchy 20–25 second vertical Instagram Reel for breaking tech news.\n"
        f"Channel: {display_name} ({handle})\n"
        f"Source: {article.source}\n"
        f"Category: {article.category}\n"
        f"Published Date: {published_date_ist}\n"
        f"Headline: {article.title}\n"
        f"Details: {article.summary[:1200]}\n\n"
        "Return ONLY valid JSON with keys:\n"
        '- "headline": crisp punchy headline (max 78 chars)\n'
        '- "segments": array of 3–4 short spoken lines (10–15 words each, conversational broadcast style, natural pacing, no emojis, NO hashtags):\n'
        "  - segment 0: attention-grabbing hook naming the news immediately\n"
        "  - segments 1–2: key facts / why it matters\n"
        f'  - final segment: quick sign-off ("Follow {display_name} for hourly tech drops.")\n'
        '- "fact_labels": array of short 2–4 word uppercase tags matching each segment (e.g., "BREAKING STORY", "KEY DETAIL", "WHY IT MATTERS", "HOURLY DROPS")\n'
        '- "caption": engaging Instagram caption under 480 chars with source credit & news date\n'
        '- "hashtags": array of 6–10 relevant hashtags starting with #\n'
    )
    try:
        resp = requests.post(
            endpoint,
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json"},
            },
            timeout=25,
        )
        if resp.status_code != 200:
            print(f"[script] Gemini API HTTP {resp.status_code}; using built-in writer.")
            return None
        data = resp.json()
        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(raw_text)
        segments = [_sanitize_for_tts(str(s)) for s in parsed.get("segments", []) if str(s).strip()]
        if len(segments) < 3:
            return None
        labels = [str(l).strip().upper()[:26] for l in parsed.get("fact_labels", [])]
        while len(labels) < len(segments):
            labels.append("KEY DETAIL" if len(labels) < len(segments) - 1 else "HOURLY DROPS")
        hashtags = [str(h).strip() for h in parsed.get("hashtags", []) if str(h).startswith("#")]
        if not hashtags:
            hashtags = _build_hashtags(article, config["instagram"]["default_hashtags"])
        return ReelScript(
            headline=_truncate(str(parsed.get("headline", article.title)), 82),
            segments=segments[:4],
            fact_labels=labels[:4],
            voiceover=" ".join(segments[:4]),
            caption=f"{str(parsed.get('caption', '')).strip()}\n\n{' '.join(hashtags)}".strip(),
            hashtags=hashtags,
            published_date_ist=published_date_ist,
        )
    except (requests.RequestException, KeyError, IndexError, json.JSONDecodeError) as exc:
        print(f"[script] Gemini fallback triggered ({exc}).")
        return None


def build_reel_script(article: Article, config: dict[str, Any]) -> ReelScript:
    """Create a timed ReelScript using Gemini if configured, else clean RSS segments."""
    published_date_ist = format_news_date_ist(article.published_iso)
    ai_script = _try_gemini_script(article, config, published_date_ist)
    if ai_script and ai_script.segments:
        print(f"[script] Built {len(ai_script.segments)} segments via Gemini API.")
        return ai_script

    display_name = config["brand"]["display_name"]
    handle = config["brand"]["handle"]
    sentences = _split_clean_sentences(article.summary)

    headline_norm = re.sub(r"\W+", "", article.title.lower())
    fact_sentences = [
        s for s in sentences if re.sub(r"\W+", "", s.lower())[:40] != headline_norm[:40]
    ]
    if not fact_sentences:
        fact_sentences = sentences

    # Build 3–4 crisp timed voice segments
    segments: list[str] = [_sanitize_for_tts(f"{article.title}.")]
    fact_labels: list[str] = [article.category.upper()]

    if fact_sentences:
        segments.append(_sanitize_for_tts(_truncate(fact_sentences[0], 175)))
        fact_labels.append("KEY DETAIL")
    if len(fact_sentences) > 1:
        segments.append(_sanitize_for_tts(_truncate(fact_sentences[1], 165)))
        fact_labels.append("WHY IT MATTERS")
    elif len(segments) == 1:
        segments.append(
            _sanitize_for_tts(f"Reported by {article.source} in today's {article.category.lower()} news.")
        )
        fact_labels.append("LATEST UPDATE")

    segments.append(f"Follow {display_name} for fresh tech drops every hour.")
    fact_labels.append("HOURLY DROPS")

    voiceover = " ".join(segments)
    hashtags = _build_hashtags(article, config["instagram"]["default_hashtags"])
    clean_caption_summary = " ".join(fact_sentences[:3]) if fact_sentences else article.summary
    caption = (
        f"⚡ {article.title}\n\n"
        f"{_truncate(clean_caption_summary, 400)}\n\n"
        f"📅 {published_date_ist}\n"
        f"📰 Source: {article.source}\n"
        f"{article.url}\n\n"
        f"Follow {handle} for hourly tech news & new launches.\n\n"
        f"{' '.join(hashtags)}"
    )

    print(
        f"[script] Built {len(segments)} timed segments ({len(voiceover.split())} words VO) "
        f"| News date: {published_date_ist}"
    )
    return ReelScript(
        headline=_truncate(article.title, 82),
        segments=segments,
        fact_labels=fact_labels,
        voiceover=voiceover,
        caption=caption,
        hashtags=hashtags,
        published_date_ist=published_date_ist,
    )
