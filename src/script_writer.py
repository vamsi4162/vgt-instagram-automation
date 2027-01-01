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
    dialogue: list[dict[str, Any]] | None = None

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


def _dedupe_hashtags(
    raw_tags: list[str],
    fallback: list[str],
    brand_tag: str,
    max_tags: int = 5,
) -> list[str]:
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
        if len(cleaned) >= max_tags:
            break
    return cleaned


def _build_hashtags(article: Article, config: dict[str, Any], max_tags: int = 5) -> list[str]:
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

    return _dedupe_hashtags([*dynamic, *defaults], defaults, brand_tag, max_tags=max_tags)


def _infer_card_sequence(count: int) -> list[str]:
    """Assign the 5 floating macOS overlay card types across dialogue turns."""
    base = ["hero", "grid", "checklist", "verify", "cta"]
    if count <= 1:
        return ["hero"]
    if count == 2:
        return ["hero", "cta"]
    if count == 3:
        return ["hero", "checklist", "cta"]
    if count == 4:
        return ["hero", "grid", "checklist", "cta"]
    if count == 5:
        return base
    # 6+ turns: keep hero at start, verify before cta, cta at end
    middle = ["grid", "checklist", "verify", "grid", "checklist"]
    return ["hero", *middle[: count - 2], "cta"]


def _infer_camera_sequence(speakers: list[str]) -> list[str]:
    """Alternate smoothly between wide, Dev close-up, and Orb close-up."""
    cams: list[str] = []
    for i, sp in enumerate(speakers):
        if i == 0 or i == len(speakers) - 1:
            cams.append("wide")
        elif i == 1:
            cams.append("orb" if sp == "orb" else "dev")
        elif i % 3 == 0:
            cams.append("wide")
        else:
            cams.append("orb" if sp == "orb" else "dev")
    return cams


def _extract_short_items(text: str, max_items: int = 3) -> list[str]:
    """Extract concise punchy bullet phrases from a sentence."""
    clauses = [c.strip(" .,-:;") for c in re.split(r"[,;—–]|\band\b|\bplus\b", text) if c.strip()]
    items = [_truncate(c, 42) for c in clauses if len(c) >= 10][:max_items]
    if not items:
        items = [_truncate(text, 44)]
    return items


def build_default_dialogue_from_segments(
    headline: str,
    segments: list[str],
    fact_labels: list[str],
    source: str,
    category: str,
    region: str,
    published_date_ist: str,
    handle: str = "@vgtechnews",
    display_name: str = "VG Tech News",
    tts_segments: list[str] | None = None,
    speakers: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Convert flat segments into a structured two-speaker Dev + Bujji orb dialogue."""
    if not segments:
        return []
    n = len(segments)
    spk_list = speakers if speakers and len(speakers) == n else [
        "dev" if i % 2 == 0 else "orb" for i in range(n)
    ]
    cards = _infer_card_sequence(n)
    cams = _infer_camera_sequence(spk_list)
    short_date = published_date_ist.split("•")[0].strip() if "•" in published_date_ist else published_date_ist

    dialogue: list[dict[str, Any]] = []
    for i, seg_text in enumerate(segments):
        sp = "orb" if str(spk_list[i]).lower().startswith("orb") else "dev"
        tts_txt = (
            tts_segments[i]
            if tts_segments and i < len(tts_segments) and tts_segments[i]
            else seg_text
        )
        label = (fact_labels[i] if i < len(fact_labels) else category).upper()[:24]
        ctype = cards[i]
        if ctype == "hero":
            card_data = {
                "eyebrow": label,
                "title": _truncate(headline, 62),
                "metric": category.upper(),
                "subtitle": f"{source} • {region.upper()}",
                "progress": 0.78,
            }
        elif ctype == "grid":
            card_data = {
                "eyebrow": label,
                "title": "Story Snapshot",
                "tiles": [
                    {"label": "TOPIC", "value": _truncate(category.upper(), 18), "color": "#2dd4bf"},
                    {"label": "REGION", "value": _truncate(region.upper(), 18), "color": "#f59e0b"},
                    {"label": "REPORTED BY", "value": _truncate(source, 18), "color": "#818cf8"},
                    {"label": "DATE", "value": _truncate(short_date, 18), "color": "#22c55e"},
                ],
            }
        elif ctype == "checklist":
            card_data = {
                "eyebrow": label,
                "title": "Key Highlights",
                "items": _extract_short_items(seg_text, max_items=3),
            }
        elif ctype == "verify":
            card_data = {
                "eyebrow": label,
                "title": "Key Facts",
                "badges": [
                    {"label": "SOURCE", "status": _truncate(source.upper(), 16), "color": "#2dd4bf"},
                    {"label": "PUBLISHED", "status": _truncate(short_date, 16), "color": "#22c55e"},
                    {"label": "TOPIC", "status": _truncate(category.upper(), 16), "color": "#f59e0b"},
                    {"label": "REGION", "status": _truncate(region.upper(), 16), "color": "#818cf8"},
                ],
            }
        else:  # cta
            card_data = {
                "eyebrow": "KEY TAKEAWAY",
                "title": _truncate(display_name, 30),
                "subtitle": _truncate(seg_text, 120),
                "cta_label": f"Follow {handle}",
            }
        dialogue.append(
            {
                "speaker": sp,
                "text": seg_text,
                "tts_text": tts_txt,
                "label": label,
                "camera": cams[i],
                "card_type": ctype,
                "card_data": card_data,
            }
        )
    return dialogue


def _normalize_gemini_dialogue(
    raw_dialogue: Any,
    headline: str,
    source: str,
    category: str,
    region: str,
    published_date_ist: str,
    handle: str,
    display_name: str,
) -> list[dict[str, Any]]:
    if not isinstance(raw_dialogue, list) or len(raw_dialogue) < 3:
        return []
    valid_cards = {"hero", "grid", "checklist", "verify", "cta"}
    valid_cams = {"wide", "dev", "orb"}
    items: list[dict[str, Any]] = []
    for i, entry in enumerate(raw_dialogue[:8]):
        if not isinstance(entry, dict):
            continue
        text = _sanitize_for_tts(str(entry.get("text", "")), handle=handle, display_name=display_name)
        if not text:
            continue
        # Always keep canonical "Bujji" in on-screen transcript/subtitles
        text = re.sub(r"\b(?:booji|boojee|boodji|buhji|bujji)\b", "Bujji", text, flags=re.IGNORECASE)
        raw_tts = str(entry.get("tts_text", "")).strip()
        tts_text = _sanitize_for_tts(raw_tts or text, handle=handle, display_name=display_name)
        # Always use phonetic "Booji" (/bˈuːdʒi/, BOO-jee) strictly for background TTS audio
        tts_text = re.sub(r"\b(?:bujji|boojee|boodji|buhji)\b", "Booji", tts_text, flags=re.IGNORECASE)
        sp_raw = str(entry.get("speaker", "dev" if i % 2 == 0 else "orb")).strip().lower()
        speaker = "orb" if sp_raw in ("orb", "bujji", "ai", "jarvis", "bot") else "dev"
        label = str(entry.get("label", category)).strip().upper()[:24] or "TECH UPDATE"
        cam_raw = str(entry.get("camera", "")).strip().lower()
        camera = cam_raw if cam_raw in valid_cams else ("wide" if i == 0 else speaker)
        ctype_raw = str(entry.get("card_type", "")).strip().lower()
        card_type = ctype_raw if ctype_raw in valid_cards else ""
        card_data = entry.get("card_data") if isinstance(entry.get("card_data"), dict) else {}
        items.append(
            {
                "speaker": speaker,
                "text": text,
                "tts_text": tts_text,
                "label": label,
                "camera": camera,
                "card_type": card_type,
                "card_data": card_data,
            }
        )
    if len(items) < 3:
        return []
    fallback_cards = _infer_card_sequence(len(items))
    fallback_cams = _infer_camera_sequence([it["speaker"] for it in items])
    fallback_full = build_default_dialogue_from_segments(
        headline=headline,
        segments=[it["text"] for it in items],
        fact_labels=[it["label"] for it in items],
        source=source,
        category=category,
        region=region,
        published_date_ist=published_date_ist,
        handle=handle,
        display_name=display_name,
        tts_segments=[it["tts_text"] for it in items],
        speakers=[it["speaker"] for it in items],
    )
    for i, it in enumerate(items):
        if not it["card_type"]:
            it["card_type"] = fallback_cards[i]
        if not it["card_data"]:
            it["card_data"] = fallback_full[i]["card_data"]
        if it["camera"] not in valid_cams:
            it["camera"] = fallback_cams[i]
    # Ensure final turn uses cta card if missing
    if items[-1]["card_type"] != "cta":
        items[-1]["card_type"] = "cta"
        items[-1]["card_data"] = fallback_full[-1]["card_data"]
    return items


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
        "You are scripting an upbeat, high-retention 30–40 second vertical Reel / YouTube Short "
        "styled as a friendly low-poly 3D studio chat between two characters:\n"
        "- \"dev\": a curious, energetic young software developer in a mustard hoodie.\n"
        "- \"orb\": Bujji, a sleek futuristic AI companion orb who answers crisply with facts, numbers, and takeaways.\n\n"
        f"Channel: {display_name} ({handle})\n"
        f"Region: {article.region} | Source: {article.source} | Category: {article.category}\n"
        f"Published Date: {published_date_ist}\n"
        f"Headline: {article.title}\n"
        f"Full Article Details: {article.summary[:3500]}\n\n"
        "Rules:\n"
        "- Write 6 short, natural back-and-forth turns (10–20 words per turn) alternating dev and orb.\n"
        "- Turn 0 (dev) MUST open with a natural, dynamic, story-specific question addressing Bujji — for example:\n"
        "  \"Hey Bujji, I heard Zepto has a new IPO update — what's happening?\" or\n"
        "  \"Hey Bujji, did OpenAI really just drop a new model? Tell me the numbers!\"\n"
        "  Vary the phrasing naturally to match THIS exact story (never sound robotic or read the press release headline word-for-word).\n"
        "- Turn 1 (orb) answers directly and energetically with the core facts/numbers.\n"
        "- Total spoken length should land around 30–40 seconds.\n"
        "- Include real numbers, model names, benchmarks, counts, or company names from the details above. NEVER invent facts.\n"
        "- Zero emojis or hashtags inside spoken text.\n"
        "- Final turn ends with a quick comment question + follow CTA.\n"
        "- On-screen cards: ONLY put information directly related to this tech story! NEVER write \"BUJJI AI\", \"DEV\", \"LIVE BRIEF\", \"DAILY OK\", \"FEED\", or generic placeholder fields on any card.\n\n"
        "Return ONLY valid JSON with keys:\n"
        '- "headline": ultra-catchy scroll-stopping title (5–9 punchy words, max 60 chars)\n'
        '- "dialogue": array of 6 objects, each with:\n'
        '    - "speaker": "dev" or "orb"\n'
        '    - "text": ON-SCREEN transcript/subtitle text (keep spelling "Bujji"; symbols like $, %, ₹, AI, API allowed)\n'
        '    - "tts_text": SPOKEN audio version ONLY with ZERO special symbols (spell out dollars, percent, crores, acronyms naturally; write "Booji" instead of "Bujji" for phonetic BOO-jee sound)\n'
        '    - "label": 2–3 word uppercase story badge (e.g. "ZEPTO IPO", "THE INVESTORS", "IPO MATH", "KEY NUMBERS", "YOUR TAKE")\n'
        '    - "camera": "wide", "dev", or "orb" (start and end with "wide"; zoom on the active speaker in between)\n'
        '    - "card_type": one of "hero" (turn 0), "grid" (turn 1), "checklist" (turn 2), "verify" (turn 3), "checklist" (turn 4), "cta" (turn 5)\n'
        '    - "card_data": matching object (ONLY real story-specific facts — no filler):\n'
        '        - hero: {"eyebrow":"...","title":"...","metric":"short bold stat","subtitle":"...","progress":0.8}\n'
        '        - grid: {"eyebrow":"...","title":"...","tiles":[{"label":"...","value":"...","color":"#2dd4bf"} (4 story-specific tiles)]}\n'
        '        - checklist: {"eyebrow":"...","title":"...","items":["short story point 1","short story point 2","short story point 3"]}\n'
        '        - verify: {"eyebrow":"...","title":"...","badges":[{"label":"...","status":"...","color":"#22c55e"} (4 story-specific stat/fact badges)]}\n'
        '        - cta: {"eyebrow":"YOUR TAKE","title":"...","subtitle":"short story question","cta_label":"Follow ' + handle + '"}\n'
        '- "caption": complete formatted Instagram caption (450–700 chars, full summary, interactive question, source credit, date — DO NOT include hashtags inside caption)\n'
        '- "hashtags": array of EXACTLY 5 Instagram hashtags starting with # that are MOST directly relevant to this specific video/story (company, product/model, topic, industry/region — NO generic filler like #Reels #ExplorePage #ViralReels #InstaGrowth #PostMore)\n'
        '- "yt_hashtags": array of 8–12 YouTube Shorts hashtags starting with # (start with #Shorts #YouTubeShorts #TechShorts #AIShorts)\n'
        '- "theme": one of "cyber", "crimson", "emerald", "amber", "violet"\n'
        '- "music_mood": one of "tech", "tense", "upbeat", "cinematic", "chill"\n'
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
        headline = _truncate(str(parsed.get("headline", article.title)), 82)

        dialogue = _normalize_gemini_dialogue(
            parsed.get("dialogue"),
            headline=headline,
            source=article.source,
            category=article.category,
            region=article.region,
            published_date_ist=published_date_ist,
            handle=handle,
            display_name=display_name,
        )

        if dialogue:
            segments = [d["text"] for d in dialogue]
            tts_segments = [d["tts_text"] for d in dialogue]
            labels = [d["label"] for d in dialogue]
        else:
            segments = [
                _sanitize_for_tts(str(s), handle=handle, display_name=display_name)
                for s in parsed.get("segments", [])
                if str(s).strip()
            ][:6]
            if len(segments) < 3:
                return None
            raw_tts_segs = parsed.get("tts_segments", [])
            tts_segments = (
                [
                    _sanitize_for_tts(str(s), handle=handle, display_name=display_name)
                    for s in raw_tts_segs
                ][: len(segments)]
                if isinstance(raw_tts_segs, list) and len(raw_tts_segs) == len(segments)
                else segments
            )
            labels = [str(l).strip().upper()[:26] for l in parsed.get("fact_labels", [])]
            while len(labels) < len(segments):
                labels.append("KEY DETAIL" if len(labels) < len(segments) - 1 else "YOUR TAKE?")
            dialogue = build_default_dialogue_from_segments(
                headline=headline,
                segments=segments,
                fact_labels=labels[: len(segments)],
                source=article.source,
                category=article.category,
                region=article.region,
                published_date_ist=published_date_ist,
                handle=handle,
                display_name=display_name,
                tts_segments=tts_segments,
            )

        generic_ig_filler = {
            "#reels", "#instagramreels", "#techreels", "#explorepage",
            "#viralreels", "#viralcontent", "#trendingnow", "#instagrowth",
            "#growoninstagram", "#instaboost", "#socialmediagrowth", "#igdaily",
            "#iggrowthtips", "#contentcreators", "#instagramtips", "#reelsgrowth",
            "#postmore", "#engagementboost", "#smallcreator", "#viral", "#fyp",
        }
        raw_ai_tags = [str(h).strip() for h in (parsed.get("hashtags") or [])]
        focused_ai_tags = [
            h for h in raw_ai_tags
            if (h if h.startswith("#") else f"#{h}").lower() not in generic_ig_filler
        ]
        hashtags = _dedupe_hashtags(
            focused_ai_tags,
            _build_hashtags(article, config, max_tags=5),
            brand_tag,
            max_tags=5,
        )
        ai_yt_tags = parsed.get("yt_hashtags", [])
        yt_hashtags = _dedupe_hashtags(
            [str(h) for h in ai_yt_tags],
            ["#Shorts", "#YouTubeShorts", "#TechShorts", "#AIShorts", "#TechNews"],
            brand_tag,
            max_tags=12,
        ) if isinstance(ai_yt_tags, list) and ai_yt_tags else None
        raw_caption = str(parsed.get("caption", "")).strip()
        # Strip any hashtag-only lines or trailing hashtag blocks Gemini may have embedded
        cleaned_lines: list[str] = []
        for ln in raw_caption.splitlines():
            if re.match(r"^\s*(?:#[A-Za-z]\w*\s*)+$", ln):
                continue
            cleaned_ln = re.sub(r"(?:\s+#[A-Za-z]\w*)+\s*$", "", ln).rstrip()
            cleaned_lines.append(cleaned_ln)
        base_caption = re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned_lines)).strip()
        if article.url and article.url not in base_caption:
            base_caption = f"{base_caption}\n\n🔗 {article.url}"
        caption = f"{base_caption}\n\n{' '.join(hashtags)}".strip()

        raw_theme = str(parsed.get("theme", "cyber")).strip().lower()
        theme = raw_theme if raw_theme in ("cyber", "crimson", "emerald", "amber", "violet") else "cyber"
        theme_to_mood = {"cyber": "tech", "crimson": "tense", "emerald": "upbeat", "amber": "cinematic", "violet": "chill"}
        raw_mood = str(parsed.get("music_mood", "")).strip().lower()
        music_mood = raw_mood if raw_mood in ("tech", "tense", "upbeat", "cinematic", "chill") else theme_to_mood.get(theme, "tech")

        return ReelScript(
            headline=headline,
            segments=segments,
            fact_labels=labels,
            voiceover=" ".join(segments),
            caption=caption[:2200],
            hashtags=hashtags,
            published_date_ist=published_date_ist,
            yt_hashtags=yt_hashtags,
            theme=theme,
            music_mood=music_mood,
            tts_segments=tts_segments,
            dialogue=dialogue,
        )
    except (requests.RequestException, KeyError, IndexError, json.JSONDecodeError) as exc:
        print(f"[script] Gemini fallback triggered ({exc}).")
        return None


def build_reel_script(article: Article, config: dict[str, Any]) -> ReelScript:
    """Create a timed ReelScript (with two-speaker dialogue) using Gemini or RSS fallback."""
    published_date_ist = format_news_date_ist(article.published_iso)
    ai_script = _try_gemini_script(article, config, published_date_ist)
    if ai_script and ai_script.segments:
        print(
            f"[script] Built {len(ai_script.segments)} dialogue turns via Gemini "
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

    # Build a crisp upbeat 5-turn Dev + orb fallback dialogue opening with a question to Bujji
    clean_title_q = article.title.rstrip(".!? ")
    hook_dev = _sanitize_for_tts(
        f"Hey Bujji, I heard {clean_title_q}. What's the full story?",
        handle=handle,
        display_name=display_name,
    )
    segments: list[str] = [hook_dev]
    fact_labels: list[str] = [article.category.upper()]
    speakers: list[str] = ["dev"]

    if fact_sentences:
        segments.append(_sanitize_for_tts(f"Yes! {_truncate(fact_sentences[0], 130)}", handle=handle, display_name=display_name))
        fact_labels.append("THE STATS")
        speakers.append("orb")
    else:
        segments.append(
            _sanitize_for_tts(
                f"Yes! {article.source} just reported this major {article.category.lower()} update.",
                handle=handle,
                display_name=display_name,
            )
        )
        fact_labels.append("THE STATS")
        speakers.append("orb")

    if len(fact_sentences) > 1:
        segments.append(_sanitize_for_tts(f"What stands out? {_truncate(fact_sentences[1], 125)}", handle=handle, display_name=display_name))
        fact_labels.append("KEY DETAILS")
        speakers.append("dev")

    if len(fact_sentences) > 2:
        segments.append(_sanitize_for_tts(_truncate(fact_sentences[2], 125), handle=handle, display_name=display_name))
        fact_labels.append("VERIFIED")
        speakers.append("orb")
    else:
        segments.append(
            _sanitize_for_tts(
                f"Verified from {article.source} for today's {article.region.title()} tech brief.",
                handle=handle,
                display_name=display_name,
            )
        )
        fact_labels.append("VERIFIED")
        speakers.append("orb")

    segments.append(f"What is your take on this? Save this brief and follow {display_name}!")
    fact_labels.append("BOOKMARK THIS")
    speakers.append("dev")

    headline = _truncate(article.title, 82)
    dialogue = build_default_dialogue_from_segments(
        headline=headline,
        segments=segments,
        fact_labels=fact_labels,
        source=article.source,
        category=article.category,
        region=article.region,
        published_date_ist=published_date_ist,
        handle=handle,
        display_name=display_name,
        tts_segments=segments,
        speakers=speakers,
    )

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
        f"[script] Built {len(segments)} dialogue turns via built-in writer "
        f"({len(voiceover.split())} words VO, {len(hashtags)} hashtags) | News date: {published_date_ist}"
    )
    return ReelScript(
        headline=headline,
        segments=segments,
        fact_labels=fact_labels,
        voiceover=voiceover,
        caption=caption[:2200],
        hashtags=hashtags,
        published_date_ist=published_date_ist,
        dialogue=dialogue,
    )
