"""Generate Reel storyboard copy, natural TTS voiceover script, and caption."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from typing import Any

import requests

from fetch_news import Article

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
    hook: str
    headline: str
    teaser: str
    bullets: list[str]
    voiceover: str
    caption: str
    hashtags: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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


def _try_gemini_script(article: Article, config: dict[str, Any]) -> ReelScript | None:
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
        "You are writing a punchy 20-second vertical Instagram Reel about breaking tech news.\n"
        f"Channel: {display_name} ({handle})\n"
        f"Source: {article.source}\n"
        f"Category: {article.category}\n"
        f"Headline: {article.title}\n"
        f"Details: {article.summary[:1200]}\n\n"
        "Return ONLY valid JSON with keys:\n"
        '- "hook": 3-5 words, energetic opening tag (no emojis)\n'
        '- "headline": crisp punchy headline under 82 chars\n'
        '- "teaser": 1 short teaser sentence under 105 chars\n'
        '- "bullets": array of exactly 3 real factual takeaways from the article (max 15 words each, no emojis, NO follow CTAs)\n'
        f'- "voiceover": natural 42-60 word spoken broadcast script covering the story and ending with "Follow {display_name} for hourly tech updates."\n'
        '- "caption": engaging Instagram caption (under 480 chars, include source credit)\n'
        '- "hashtags": array of 6-10 relevant hashtags starting with #\n'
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
        bullets = [str(b).strip() for b in parsed.get("bullets", [])][:3]
        if len(bullets) < 3:
            return None
        hashtags = [str(h).strip() for h in parsed.get("hashtags", []) if str(h).startswith("#")]
        if not hashtags:
            hashtags = _build_hashtags(article, config["instagram"]["default_hashtags"])
        return ReelScript(
            hook=str(parsed.get("hook", article.category)).strip(),
            headline=_truncate(str(parsed.get("headline", article.title)), 90),
            teaser=_truncate(str(parsed.get("teaser", "")), 115),
            bullets=bullets,
            voiceover=_sanitize_for_tts(str(parsed.get("voiceover", ""))),
            caption=f"{str(parsed.get('caption', '')).strip()}\n\n{' '.join(hashtags)}".strip(),
            hashtags=hashtags,
        )
    except (requests.RequestException, KeyError, IndexError, json.JSONDecodeError) as exc:
        print(f"[script] Gemini fallback triggered ({exc}).")
        return None


def build_reel_script(article: Article, config: dict[str, Any]) -> ReelScript:
    """Create a ReelScript using Gemini if configured, else rich RSS extraction."""
    ai_script = _try_gemini_script(article, config)
    if ai_script and ai_script.voiceover:
        print("[script] Built script via Gemini API.")
        return ai_script

    display_name = config["brand"]["display_name"]
    handle = config["brand"]["handle"]
    sentences = _split_clean_sentences(article.summary)

    # Filter out sentences that just repeat the headline verbatim
    headline_norm = re.sub(r"\W+", "", article.title.lower())
    fact_sentences = [
        s for s in sentences if re.sub(r"\W+", "", s.lower())[:40] != headline_norm[:40]
    ]
    if not fact_sentences:
        fact_sentences = sentences

    teaser = _truncate(fact_sentences[0], 112) if fact_sentences else _truncate(
        f"Reported by {article.source} — here are the key details.", 112
    )

    bullets = [_truncate(s, 155) for s in fact_sentences[:3]]
    fallback_facts = [
        _truncate(f"First reported by {article.source} under {article.category}.", 130),
        "Full story and official announcement details are linked in the caption.",
        "Part of our hourly radar covering major launches and tech shifts.",
    ]
    for fb in fallback_facts:
        if len(bullets) >= 3:
            break
        bullets.append(fb)

    age_label = "JUST IN" if article.age_hours < 2 else "NEW UPDATE"
    hook = f"{age_label}  •  {article.category}"
    headline = _truncate(article.title, 88)

    vo_parts = [
        f"Here is the latest in tech.",
        f"{article.title}.",
    ]
    for s in fact_sentences[:2]:
        vo_parts.append(_truncate(s, 180))
    vo_parts.append(f"Follow {display_name} for fresh tech drops every hour.")
    voiceover = _sanitize_for_tts(" ".join(vo_parts))

    hashtags = _build_hashtags(article, config["instagram"]["default_hashtags"])
    # Clean summary for caption (deduplicated & noise-free)
    clean_caption_summary = " ".join(fact_sentences[:3]) if fact_sentences else article.summary
    caption = (
        f"⚡ {article.title}\n\n"
        f"{_truncate(clean_caption_summary, 420)}\n\n"
        f"Source: {article.source}\n"
        f"{article.url}\n\n"
        f"Follow {handle} for hourly tech news & new launches.\n\n"
        f"{' '.join(hashtags)}"
    )

    print(f"[script] Built script via built-in writer ({len(voiceover.split())} words VO).")
    return ReelScript(
        hook=hook,
        headline=headline,
        teaser=teaser,
        bullets=bullets,
        voiceover=voiceover,
        caption=caption,
        hashtags=hashtags,
    )
