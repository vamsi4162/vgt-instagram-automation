"""Generate creative, interactive Reel scripts, TTS voiceovers, and high-reach hashtags."""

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
    "also read",
    "join our whatsapp",
    "telegram channel",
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
    yt_hashtags: list[str] | None = None
    theme: str = "cyber"
    music_mood: str = "tech"
    tts_segments: list[str] | None = None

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


def _sanitize_for_tts(text: str, handle: str = "@vgtechnews", display_name: str = "VG Tech News") -> str:
    if handle:
        text = text.replace(handle, display_name)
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


def _dedupe_hashtags(raw_tags: list[str], fallback: list[str], brand_tag: str) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for tag in [*raw_tags, *fallback, brand_tag]:
        t = str(tag).strip()
        if not t:
            continue
        if not t.startswith("#"):
            t = f"#{t}"
        t = re.sub(r"[^#\w]", "", t)
        if len(t) < 3:
            continue
        low = t.lower()
        if low in seen:
            continue
        seen.add(low)
        cleaned.append(t)
        if len(cleaned) >= 28:
            break
    return cleaned


def _build_hashtags(article: Article, config: dict[str, Any]) -> list[str]:
    defaults = config["instagram"]["default_hashtags"]
    brand_tag = config["instagram"].get("brand_hashtag", "")
    blob = f" {article.title.lower()} {article.summary[:500].lower()} "

    topic_map = {
        "benchmark": ["#AIBenchmarks", "#LLMs", "#AIModels"],
        "mmlu": ["#AIBenchmarks", "#GenerativeAI"],
        "swe-bench": ["#AIBenchmarks", "#AICoding"],
        "open-weight": ["#OpenSourceAI", "#AIModels"],
        "open source": ["#OpenSourceAI", "#DevCommunity"],
        "openai": ["#OpenAI", "#ChatGPT", "#GenerativeAI"],
        "anthropic": ["#Anthropic", "#ClaudeAI"],
        "claude": ["#ClaudeAI", "#Anthropic"],
        "gemini": ["#GoogleGemini", "#GoogleAI"],
        "deepseek": ["#DeepSeek", "#ChinaTech", "#OpenSourceAI"],
        "qwen": ["#Qwen", "#AlibabaAI", "#ChinaTech"],
        "llama": ["#LlamaAI", "#MetaAI"],
        "grok": ["#Grok", "#xAI"],
        "nvidia": ["#NVIDIA", "#AIChips", "#Semiconductors"],
        "apple": ["#Apple", "#AppleNews"],
        "google": ["#Google", "#GoogleAI"],
        "microsoft": ["#Microsoft", "#CopilotAI"],
        "meta": ["#MetaAI", "#Meta"],
        "tesla": ["#Tesla", "#Robotics"],
        "layoff": ["#TechLayoffs", "#AILayoffs", "#JobCuts", "#FutureOfWork", "#TechCareers"],
        "laid off": ["#TechLayoffs", "#AILayoffs", "#FutureOfWork"],
        "voluntary exit": ["#TechLayoffs", "#WorkforceShift", "#FutureOfWork", "#TechCareers"],
        "job cut": ["#TechLayoffs", "#JobCuts", "#FutureOfWork"],
        "restructuring": ["#TechLayoffs", "#TechIndustry", "#FutureOfWork"],
        "india": ["#IndiaTech", "#IndianStartups", "#StartupIndia", "#Bengaluru"],
        "bengaluru": ["#IndiaTech", "#StartupIndia", "#Bengaluru"],
        "infosys": ["#IndiaTech", "#ITIndustry", "#IndianTech"],
        "tcs": ["#IndiaTech", "#ITIndustry"],
        "china": ["#ChinaTech", "#GlobalAI", "#TechAsia"],
        "bytedance": ["#ByteDance", "#ChinaTech"],
        "huawei": ["#Huawei", "#ChinaTech"],
        "xiaomi": ["#Xiaomi", "#ChinaTech"],
        "funding": ["#TechStartups", "#VentureCapital", "#SiliconValley"],
        "ipo": ["#TechIPO", "#SiliconValley", "#TechBusiness"],
        "acquisition": ["#TechDeals", "#SiliconValley", "#BigTech"],
        "launch": ["#ProductLaunch", "#NewTech"],
    }

    dynamic: list[str] = []
    for kw, tags in topic_map.items():
        if kw in blob:
            dynamic.extend(tags)

    if article.region == "INDIA":
        dynamic.extend(["#IndiaTech", "#StartupIndia", "#IndianStartups"])
    elif article.region == "CHINA":
        dynamic.extend(["#ChinaTech", "#AsiaTech"])

    return _dedupe_hashtags([*dynamic, *defaults], defaults, brand_tag)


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
    brand_tag = config["instagram"].get("brand_hashtag", "")
    model = os.getenv("GEMINI_MODEL", "").strip() or config.get("ai", {}).get(
        "gemini_model", "gemini-3.5-flash-lite"
    )

    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    prompt = (
        "You are scripting a complete, high-retention 35–48 second vertical Instagram Reel for a global tech & AI news channel "
        "(US, India, China, AI models, benchmarks, launches, and AI layoffs / voluntary exit plans).\n"
        f"Channel: {display_name} ({handle})\n"
        f"Region: {article.region} | Source: {article.source} | Category: {article.category}\n"
        f"Published Date: {published_date_ist}\n"
        f"Headline: {article.title}\n"
        f"Full Article Details: {article.summary[:3500]}\n\n"
        "Rules:\n"
        "- Give the COMPLETE story with real substance—do NOT leave viewers hanging or stop mid-explanation.\n"
        "- Every segment must be a complete, natural spoken thought (no half-finished points, no vague filler).\n"
        "- Include concrete numbers, model specs, benchmark scores, funding/layoff counts, company names, and what happens next if present in the article.\n"
        "- NEVER invent facts not in the details above.\n"
        "- End with ONE specific interactive question about this exact story + quick follow CTA.\n"
        "- No emojis or hashtags inside \"segments\".\n\n"
        "Return ONLY valid JSON with keys:\n"
        '- "headline": ultra-catchy, curiosity-driven scroll-stopping title for IG Reels & YT Shorts (5–9 punchy words, max 60 chars, bold impact angle like "OpenAI Just Shocked Everyone With This" or "Why Engineers Are Leaving Big Tech Now" — NO dry press-release phrasing)\n'
        '- "segments": array of 5 to 6 complete display segments for ON-SCREEN CAPTIONS (15–24 words each; may use symbols like $, %, ₹, and acronyms like AI, GPU, API, MIMO)\n'
        '- "tts_segments": array of the EXACT same length as "segments", rewritten strictly for TEXT-TO-SPEECH voiceover: ZERO special characters or symbols (NO $, ₹, %, +, &, /), spell out ALL numbers/currencies in natural spoken order (e.g. "$14.5M" -> "fourteen point five million dollars", "₹135 Cr" -> "one hundred thirty five crore rupees", "40%" -> "forty percent"), and expand technical abbreviations clearly so TTS reads them naturally (e.g. "MIMO" -> "my-mo", "vs" -> "versus", "CEO" -> "C E O" or "chief executive").\n'
        "  - 0: Hook — what happened, who is involved, and why it's big\n"
        "  - 1: Core details — exact announcement, numbers, model/product specs, or headcount impact\n"
        "  - 2: Deeper context — how it works, benchmark/competitor comparison, or rollout timeline\n"
        "  - 3: Impact — what this changes for engineers, startups, users, or the market\n"
        f'  - 4 (or 5): Specific comment question about this story + "Follow {display_name} for more."\n'
        '- "fact_labels": array of 2–4 word uppercase tags matching each segment (e.g., "BREAKING", "THE NUMBERS", "HOW IT WORKS", "THE IMPACT", "YOUR TAKE?")\n'
        '- "caption": complete, well-formatted Instagram caption (450–700 chars, full summary with zero mid-sentence "..." cutoffs, interactive question, source credit, and news date)\n'
        '- "hashtags": array of 16–22 high-reach Instagram Reels hashtags starting with # (mix Reels discovery tags like #Reels #InstagramReels #TechReels #ExplorePage #ViralReels with broad AI/tech tags and exact company/model/region/topic tags; no duplicates)\n'
        '- "yt_hashtags": array of 8–12 high-reach YouTube Shorts hashtags starting with # (NO Instagram/Reels tags; start with #Shorts #YouTubeShorts #TechShorts #AIShorts plus popular trending topic/company/region tags; no duplicates)\n'
        '- "theme": pick the single best visual color theme matching the story mood — one of: "cyber" (AI/models/software), "crimson" (layoffs/alerts/security/drama), "emerald" (funding/startups/India tech/growth), "amber" (hardware/chips/robotics/China tech), "violet" (benchmarks/science/future tech)\n'
        '- "music_mood": pick the matching background music mood — one of: "tech", "tense", "upbeat", "cinematic", "chill"\n'
    )
    try:
        resp = requests.post(
            endpoint,
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json"},
            },
            timeout=30,
        )
        if resp.status_code != 200:
            print(f"[script] Gemini ({model}) HTTP {resp.status_code}: {resp.text[:220]}; using built-in writer.")
            return None
        data = resp.json()
        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(raw_text)
        segments = [
            _sanitize_for_tts(str(s), handle=handle, display_name=display_name)
            for s in parsed.get("segments", [])
            if str(s).strip()
        ]
        if len(segments) < 3:
            return None
        raw_tts_segs = parsed.get("tts_segments", [])
        tts_segments: list[str] | None = None
        if isinstance(raw_tts_segs, list) and len(raw_tts_segs) == len(segments):
            tts_segments = [
                _sanitize_for_tts(str(s), handle=handle, display_name=display_name)
                for s in raw_tts_segs
            ][:6]
        labels = [str(l).strip().upper()[:26] for l in parsed.get("fact_labels", [])]
        while len(labels) < len(segments):
            labels.append("KEY DETAIL" if len(labels) < len(segments) - 1 else "YOUR TAKE?")

        ai_tags = parsed.get("hashtags", [])
        hashtags = _dedupe_hashtags(
            [str(h) for h in ai_tags],
            _build_hashtags(article, config),
            brand_tag,
        )
        ai_yt_tags = parsed.get("yt_hashtags", [])
        yt_hashtags = _dedupe_hashtags(
            [str(h) for h in ai_yt_tags],
            ["#Shorts", "#YouTubeShorts", "#TechShorts", "#AIShorts", "#TechNews"],
            brand_tag,
        ) if isinstance(ai_yt_tags, list) and ai_yt_tags else None
        base_caption = str(parsed.get("caption", "")).strip()
        if article.url and article.url not in base_caption:
            base_caption = f"{base_caption}\n\n🔗 {article.url}"
        caption = f"{base_caption}\n\n{' '.join(hashtags)}".strip()

        raw_theme = str(parsed.get("theme", "cyber")).strip().lower()
        theme = raw_theme if raw_theme in ("cyber", "crimson", "emerald", "amber", "violet") else "cyber"
        theme_to_mood = {"cyber": "tech", "crimson": "tense", "emerald": "upbeat", "amber": "cinematic", "violet": "chill"}
        raw_mood = str(parsed.get("music_mood", "")).strip().lower()
        music_mood = raw_mood if raw_mood in ("tech", "tense", "upbeat", "cinematic", "chill") else theme_to_mood.get(theme, "tech")

        return ReelScript(
            headline=_truncate(str(parsed.get("headline", article.title)), 82),
            segments=segments[:6],
            fact_labels=labels[:6],
            voiceover=" ".join(segments[:6]),
            caption=caption[:2200],
            hashtags=hashtags,
            published_date_ist=published_date_ist,
            yt_hashtags=yt_hashtags,
            theme=theme,
            music_mood=music_mood,
            tts_segments=tts_segments,
        )
    except (requests.RequestException, KeyError, IndexError, json.JSONDecodeError) as exc:
        print(f"[script] Gemini fallback triggered ({exc}).")
        return None


def build_reel_script(article: Article, config: dict[str, Any]) -> ReelScript:
    """Create a timed ReelScript using Gemini if configured, else clean RSS segments."""
    published_date_ist = format_news_date_ist(article.published_iso)
    ai_script = _try_gemini_script(article, config, published_date_ist)
    if ai_script and ai_script.segments:
        print(
            f"[script] Built {len(ai_script.segments)} interactive segments via Gemini "
            f"({len(ai_script.hashtags)} hashtags) | News date: {published_date_ist}"
        )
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

    segments: list[str] = [_sanitize_for_tts(f"{article.title}.", handle=handle, display_name=display_name)]
    fact_labels: list[str] = [article.category.upper()]

    if fact_sentences:
        segments.append(_sanitize_for_tts(_truncate(fact_sentences[0], 175), handle=handle, display_name=display_name))
        fact_labels.append("KEY DETAIL")
    if len(fact_sentences) > 1:
        segments.append(_sanitize_for_tts(_truncate(fact_sentences[1], 165), handle=handle, display_name=display_name))
        fact_labels.append("WHY IT MATTERS")
    elif len(segments) == 1:
        segments.append(
            _sanitize_for_tts(
                f"Reported by {article.source} in global {article.category.lower()} news.",
                handle=handle,
                display_name=display_name,
            )
        )
        fact_labels.append("LATEST UPDATE")

    segments.append(f"What is your take on this? Comment below and follow {display_name}!")
    fact_labels.append("YOUR TAKE?")

    voiceover = " ".join(segments)
    hashtags = _build_hashtags(article, config)
    clean_caption_summary = " ".join(fact_sentences[:3]) if fact_sentences else article.summary
    caption = (
        f"⚡ {article.title}\n\n"
        f"{_truncate(clean_caption_summary, 420)}\n\n"
        f"💬 What's your take? Drop a comment below!\n\n"
        f"📅 {published_date_ist}\n"
        f"📰 Source: {article.source}\n"
        f"{article.url}\n\n"
        f"Follow {handle} for global AI, tech launches & industry updates.\n\n"
        f"{' '.join(hashtags)}"
    )

    print(
        f"[script] Built {len(segments)} timed segments via built-in writer "
        f"({len(voiceover.split())} words VO, {len(hashtags)} hashtags) | News date: {published_date_ist}"
    )
    return ReelScript(
        headline=_truncate(article.title, 82),
        segments=segments,
        fact_labels=fact_labels,
        voiceover=voiceover,
        caption=caption[:2200],
        hashtags=hashtags,
        published_date_ist=published_date_ist,
    )
