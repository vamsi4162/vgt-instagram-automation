"""Generate Reel storyboard copy, voiceover script, and Instagram caption."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from typing import Any

import requests

from fetch_news import Article


@dataclass
class ReelScript:
    hook: str
    headline: str
    bullets: list[str]
    voiceover: str
    caption: str
    hashtags: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [p.strip() for p in parts if len(p.strip()) >= 20]


def _truncate(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    cut = text[: limit - 1].rsplit(" ", 1)[0].rstrip(",;:-")
    return f"{cut}…"


def _build_hashtags(article: Article, defaults: list[str]) -> list[str]:
    tags = list(defaults)
    title_l = article.title.lower()
    topic_map = {
        "ai": "#ArtificialIntelligence",
        "openai": "#OpenAI",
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

    handle = config["brand"]["handle"]
    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={api_key}"
    )
    prompt = (
        "You are writing a punchy 20-second vertical Instagram Reel about breaking tech news.\n"
        f"Account handle: {handle}\n"
        f"Source: {article.source}\n"
        f"Category: {article.category}\n"
        f"Headline: {article.title}\n"
        f"Summary: {article.summary[:900]}\n\n"
        "Return ONLY valid JSON with keys:\n"
        '- "hook": 4-7 words, energetic opening line\n'
        '- "headline": short crisp title under 95 chars\n'
        '- "bullets": array of exactly 3 short facts (max 14 words each, no emojis)\n'
        '- "voiceover": natural 35-50 word spoken script summarizing the news and ending with a quick follow CTA\n'
        '- "caption": engaging Instagram caption (under 500 chars, include source credit)\n'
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
        if len(bullets) < 2:
            return None
        hashtags = [str(h).strip() for h in parsed.get("hashtags", []) if str(h).startswith("#")]
        if not hashtags:
            hashtags = _build_hashtags(article, config["instagram"]["default_hashtags"])
        return ReelScript(
            hook=str(parsed.get("hook", "Just in from tech")).strip(),
            headline=_truncate(str(parsed.get("headline", article.title)), 100),
            bullets=bullets,
            voiceover=str(parsed.get("voiceover", "")).strip(),
            caption=f"{str(parsed.get('caption', '')).strip()}\n\n{' '.join(hashtags)}".strip(),
            hashtags=hashtags,
        )
    except (requests.RequestException, KeyError, IndexError, json.JSONDecodeError) as exc:
        print(f"[script] Gemini fallback triggered ({exc}).")
        return None


def build_reel_script(article: Article, config: dict[str, Any]) -> ReelScript:
    """Create a ReelScript using Gemini if configured, else deterministic RSS extraction."""
    ai_script = _try_gemini_script(article, config)
    if ai_script and ai_script.voiceover:
        print("[script] Built script via Gemini API.")
        return ai_script

    handle = config["brand"]["handle"]
    sentences = _split_sentences(article.summary)
    bullets: list[str] = []
    for s in sentences:
        bullets.append(_truncate(s, 110))
        if len(bullets) == 3:
            break

    while len(bullets) < 3:
        if len(bullets) == 0:
            bullets.append(_truncate(article.title, 105))
        elif len(bullets) == 1:
            bullets.append(f"Reported via {article.source} in the latest tech cycle.")
        else:
            bullets.append(f"Follow {handle} for hourly tech news and product launches.")

    age_label = "Breaking now" if article.age_hours < 2 else "Fresh tech update"
    hook = f"{age_label}: {article.category.title()}"
    headline = _truncate(article.title, 100)

    vo_parts = [
        f"{age_label} in tech.",
        f"{article.title}.",
    ]
    if sentences:
        vo_parts.append(_truncate(sentences[0], 180))
    if len(sentences) > 1:
        vo_parts.append(_truncate(sentences[1], 140))
    vo_parts.append(f"Follow {handle} for the latest tech drops every hour.")
    voiceover = " ".join(vo_parts)

    hashtags = _build_hashtags(article, config["instagram"]["default_hashtags"])
    caption = (
        f"🚀 {article.title}\n\n"
        f"{_truncate(article.summary, 380)}\n\n"
        f"Source: {article.source}\n"
        f"Link: {article.url}\n\n"
        f"Follow {handle} for hourly tech news & new launches.\n\n"
        f"{' '.join(hashtags)}"
    )

    print("[script] Built script via built-in RSS writer.")
    return ReelScript(
        hook=hook,
        headline=headline,
        bullets=bullets,
        voiceover=voiceover,
        caption=caption,
        hashtags=hashtags,
    )
