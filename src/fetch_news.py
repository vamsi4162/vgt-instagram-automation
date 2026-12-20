"""Fetch, deduplicate (URL + fuzzy + Gemini), and enrich global tech news."""

from __future__ import annotations

import calendar
import html
import json
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import feedparser
import requests
from bs4 import BeautifulSoup

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)
REQUEST_TIMEOUT = 15

AI_MODEL_BENCHMARK_KEYWORDS = (
    "benchmark",
    "benchmarks",
    "mmlu",
    "swe-bench",
    "arena",
    "gpqa",
    "reasoning",
    "open-weight",
    "open source",
    "open-source",
    "parameters",
    "llm",
    "foundation model",
    "model release",
    "new model",
    "openai",
    "anthropic",
    "claude",
    "gemini",
    "chatgpt",
    "llama",
    "mistral",
    "deepseek",
    "qwen",
    "grok",
    "xai",
    "nvidia",
    "blackwell",
    "ai agent",
    "agents",
    "ai",
)

LAYOFF_WORKFORCE_KEYWORDS = (
    "layoff",
    "layoffs",
    "laid off",
    "job cut",
    "job cuts",
    "cuts jobs",
    "restructuring",
    "voluntary exit",
    "voluntary separation",
    "buyout",
    "buyouts",
    "severance",
    "hiring freeze",
    "workforce reduction",
    "headcount",
    "downsizing",
    "replaced by ai",
    "automation cuts",
    "vsp",
    "pink slip",
)

LAUNCH_BUSINESS_KEYWORDS = (
    "launch",
    "launches",
    "launched",
    "announces",
    "announced",
    "release",
    "releases",
    "released",
    "unveils",
    "unveiled",
    "introduces",
    "introduced",
    "debuts",
    "rollout",
    "rolls out",
    "funding",
    "raises",
    "raised",
    "series a",
    "series b",
    "series c",
    "valuation",
    "unicorn",
    "acquires",
    "acquisition",
    "ipo",
    "billion",
    "silicon valley",
    "y combinator",
    "breakthrough",
    "chip",
    "gpu",
)

INDIA_KEYWORDS = (
    "india",
    "indian",
    "bengaluru",
    "bangalore",
    "hyderabad",
    "mumbai",
    "delhi",
    "infosys",
    "tcs",
    "wipro",
    "hcl",
    "flipkart",
    "zomato",
    "swiggy",
    "paytm",
    "phonepe",
    "razorpay",
    "sarvam",
    "krutrim",
    "jio",
    "reliance",
    "tata",
    "meity",
    "upi",
)

CHINA_KEYWORDS = (
    "china",
    "chinese",
    "beijing",
    "shanghai",
    "shenzhen",
    "hangzhou",
    "deepseek",
    "qwen",
    "alibaba",
    "tencent",
    "bytedance",
    "baidu",
    "huawei",
    "xiaomi",
    "moonshot",
    "kimi",
    "zhipu",
    "minimax",
    "unitree",
    "smic",
)

LOW_SIGNAL_PATTERNS = (
    "you can easily",
    "how to ",
    "step-by-step",
    "best deals",
    "save $",
    "percent off",
    "% off",
    "discount",
    "coupon",
    "black friday",
    "cyber monday",
    "gift guide",
    "buying guide",
    "deal:",
    "deals:",
    "on sale",
    "review:",
    "hands-on:",
    "weekend reads",
    "weekly digest",
    "roundup",
    "crossword",
    "wordle",
    "sponsored",
    "podcast:",
    "horoscope",
    "best laptops",
    "best phones",
)

LISTICLE_RE = re.compile(
    r"\b(\d+\s+(big|top|best|key|major|things|ways|reasons|developments|updates|tools)|top\s+\d+)\b",
    re.IGNORECASE,
)

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "as", "is", "are", "was", "were", "be", "been", "has",
    "have", "had", "its", "it", "this", "that", "new", "how", "why", "what",
    "after", "over", "into", "amid", "more", "says", "said", "claims", "reports",
}

BOILERPLATE_SENTENCES = (
    "newsletter",
    "subscribe",
    "sign up",
    "cookie",
    "privacy policy",
    "image credits",
    "all rights reserved",
    "affiliate",
    "commission",
    "follow us",
    "follow this topic",
    "read more",
    "click here",
    "copyright",
    "posts from this topic",
    "daily email digest",
    "homepage feed",
    "will be added to your",
    "manage your preferences",
    "already a subscriber",
    "log in to read",
    "create a free account",
    "also read",
    "download the app",
    "join our whatsapp",
    "telegram channel",
)


@dataclass
class Article:
    title: str
    url: str
    source: str
    category: str
    summary: str
    published_iso: str
    age_hours: float
    image_url: str | None = None
    region: str = "GLOBAL"
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_posted_history(history_path: Path) -> tuple[set[str], list[str]]:
    if not history_path.exists():
        return set(), []
    try:
        data = json.loads(history_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            urls: set[str] = set()
            titles: list[str] = []
            for item in data:
                if isinstance(item, dict):
                    if item.get("url"):
                        urls.add(str(item["url"]))
                    if item.get("title"):
                        titles.append(str(item["title"]))
                else:
                    urls.add(str(item))
            return urls, titles
    except (json.JSONDecodeError, OSError):
        pass
    return set(), []


def save_posted_article(
    history_path: Path,
    article: Article,
    media_id: str | None = None,
    carousel_media_id: str | None = None,
    max_entries: int = 500,
) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    if history_path.exists():
        try:
            loaded = json.loads(history_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                records = [
                    r if isinstance(r, dict) else {"url": str(r)} for r in loaded
                ]
        except (json.JSONDecodeError, OSError):
            records = []

    record: dict[str, Any] = {
        "url": article.url,
        "title": article.title,
        "source": article.source,
        "category": article.category,
        "posted_at": datetime.now(timezone.utc).isoformat(),
        "media_id": media_id,
    }
    if carousel_media_id:
        record["carousel_media_id"] = carousel_media_id
    records.append(record)
    records = records[-max_entries:]
    history_path.write_text(json.dumps(records, indent=2), encoding="utf-8")


def _title_tokens(title: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", title.lower())
    return {w for w in words if len(w) >= 3 and w not in STOPWORDS}


def _is_fuzzy_duplicate(candidate_title: str, recent_titles: list[str], threshold: float = 0.56) -> bool:
    c_toks = _title_tokens(candidate_title)
    if len(c_toks) < 3:
        return False
    for old in recent_titles[-40:]:
        o_toks = _title_tokens(old)
        if not o_toks:
            continue
        inter = len(c_toks & o_toks)
        union = len(c_toks | o_toks)
        if union > 0 and (inter / union) >= threshold:
            return True
    return False


def _pick_non_duplicate_with_gemini(
    pool: list[Article],
    recent_titles: list[str],
    config: dict[str, Any],
) -> Article:
    """Use Gemini to pick the best candidate that doesn't repeat a recent event."""
    top_candidates = pool[:5]
    if len(top_candidates) <= 1 or not recent_titles:
        return top_candidates[0]

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return top_candidates[0]

    model = os.getenv("GEMINI_MODEL", "").strip() or config.get("ai", {}).get(
        "gemini_model", "gemini-3.5-flash-lite"
    )
    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    cand_block = "\n".join(
        f"{i}: [{a.source} | {a.category} | score={a.score}] {a.title}"
        for i, a in enumerate(top_candidates)
    )
    hist_block = "\n".join(f"- {t}" for t in recent_titles[-20:])
    prompt = (
        "You are selecting the single best tech-news story for an Instagram Reel.\n"
        "Previously posted Reels (DO NOT pick a story covering the same event/announcement):\n"
        f"{hist_block}\n\n"
        "New candidate stories (ranked by freshness & score):\n"
        f"{cand_block}\n\n"
        "Pick the lowest-index candidate that covers a GENUINELY NEW event (not already covered above) "
        "and is a concrete single-event story (avoid vague roundups).\n"
        'Return ONLY valid JSON: {"selected_index": <int>, "reason": "<short reason>"}'
    )
    try:
        resp = requests.post(
            endpoint,
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json"},
            },
            timeout=15,
        )
        if resp.status_code == 200:
            raw = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(raw)
            idx = int(parsed.get("selected_index", 0))
            if 0 <= idx < len(top_candidates):
                print(f"[dedup] Gemini picked #{idx}: {parsed.get('reason', '')}")
                return top_candidates[idx]
    except Exception as exc:
        print(f"[dedup] Gemini selector skipped ({exc}); using top score.")
    return top_candidates[0]


def _clean_text(raw: str) -> str:
    if not raw:
        return ""
    text = BeautifulSoup(html.unescape(raw), "html.parser").get_text(" ")
    return re.sub(r"\s+", " ", text).strip()


def _detect_category(title: str, fallback: str, region: str) -> str:
    t = f" {title.lower()} "
    if any(k in t for k in LAYOFF_WORKFORCE_KEYWORDS):
        return "AI LAYOFFS" if "ai" in t or "automation" in t else "TECH LAYOFFS"
    if any(k in t for k in ("benchmark", "mmlu", "swe-bench", "arena", "gpqa", "eval")):
        return "BENCHMARKS"
    if any(k in t for k in ("india", "bengaluru", "indian startup", "infosys", "tcs", "wipro", "flipkart", "sarvam", "krutrim")):
        return "INDIA TECH"
    if any(k in t for k in ("deepseek", "qwen", "bytedance", "huawei", "xiaomi", "alibaba", "tencent", "china")):
        return "CHINA TECH"
    if any(k in t for k in ("openai", "anthropic", "gemini", "chatgpt", "claude", "llm", "foundation model", "open-weight")):
        return "AI & MODELS"
    if any(k in t for k in ("launch", "launched", "launches", "unveil", "introduces", "announces", "debuts", "release")):
        return "NEW LAUNCH"
    if any(k in t for k in ("funding", "raises", "raised", "acquires", "acquisition", "billion", "ipo", "valuation")):
        return "SILICON VALLEY" if region == "GLOBAL" else fallback
    if any(k in t for k in ("hack", "breach", "vulnerab", "security", "ransomware", "zero-day")):
        return "CYBERSECURITY"
    return fallback


def _extract_entry_image(entry: Any) -> str | None:
    for key in ("media_content", "media_thumbnail"):
        for item in entry.get(key) or []:
            url = item.get("url")
            if url and url.startswith(("http://", "https://")):
                return url

    for enc in entry.get("enclosures") or []:
        mime = enc.get("type", "")
        href = enc.get("href") or enc.get("url")
        if href and href.startswith(("http://", "https://")) and "image" in mime:
            return href

    html_blobs = []
    if entry.get("content"):
        html_blobs.extend(c.get("value", "") for c in entry.content)
    if entry.get("summary"):
        html_blobs.append(entry.summary)

    for blob in html_blobs:
        soup = BeautifulSoup(blob, "html.parser")
        img = soup.find("img")
        if img and img.get("src", "").startswith(("http://", "https://")):
            return img["src"]
    return None


def _parse_published_dt(entry: Any) -> datetime:
    for field in ("published_parsed", "updated_parsed"):
        parsed = entry.get(field)
        if parsed:
            return datetime.fromtimestamp(calendar.timegm(parsed), tz=timezone.utc)
    return datetime.now(timezone.utc)


def _extract_body_paragraphs(soup: BeautifulSoup) -> str:
    """Pull up to 15 clean substantive paragraphs (~3500 chars) for full detailed scripts."""
    container = soup.find("article") or soup.find("main") or soup.body
    if not container:
        return ""
    chunks: list[str] = []
    seen: set[str] = set()
    total_len = 0
    for p in container.find_all("p"):
        text = _clean_text(str(p))
        if len(text) < 45:
            continue
        low = text.lower()
        if any(bp in low for bp in BOILERPLATE_SENTENCES):
            continue
        norm = re.sub(r"\W+", "", low)[:60]
        if norm in seen:
            continue
        seen.add(norm)
        chunks.append(text)
        total_len += len(text)
        if len(chunks) >= 15 or total_len >= 3500:
            break
    return " ".join(chunks)


def _enrich_from_page(
    url: str,
    existing_image: str | None,
    existing_summary: str,
) -> tuple[str | None, str]:
    """Fetch og:image and full article paragraphs so scripts cover complete details."""
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT,
            allow_redirects=True,
        )
        if resp.status_code != 200 or "text/html" not in resp.headers.get("content-type", ""):
            return existing_image, existing_summary

        soup = BeautifulSoup(resp.text, "html.parser")
        image_url = existing_image
        if not image_url:
            for attr, value in (
                ("property", "og:image"),
                ("name", "twitter:image"),
                ("property", "og:image:url"),
            ):
                tag = soup.find("meta", attrs={attr: value})
                if tag and tag.get("content", "").startswith(("http://", "https://")):
                    image_url = tag["content"]
                    break

        body_text = _extract_body_paragraphs(soup)
        meta_desc = ""
        for attr, value in (
            ("property", "og:description"),
            ("name", "description"),
        ):
            tag = soup.find("meta", attrs={attr: value})
            if tag and tag.get("content"):
                meta_desc = _clean_text(tag["content"])
                break

        clean_existing = existing_summary
        if any(bp in clean_existing.lower() for bp in BOILERPLATE_SENTENCES):
            clean_existing = ""

        best_summary = clean_existing
        if len(body_text) >= 80 and len(body_text) >= len(best_summary):
            best_summary = body_text
        elif len(meta_desc) > len(best_summary) and not any(
            bp in meta_desc.lower() for bp in BOILERPLATE_SENTENCES
        ):
            best_summary = meta_desc

        return image_url, best_summary
    except requests.RequestException:
        return existing_image, existing_summary


def _normalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")


def _score_article(article: Article, priority: int) -> float:
    title_l = f" {article.title.lower()} "
    summary_l = f" {article.summary.lower()} "
    score = 0.0

    # Freshness (0..46 points)
    score += max(0.0, 46.0 - article.age_hours * 3.2)

    # Feed priority bonus
    score += max(0, 4 - priority) * 5.0

    # Strong boost: AI models & benchmarks
    ai_hits = sum(1 for kw in AI_MODEL_BENCHMARK_KEYWORDS if kw in title_l)
    score += min(32.0, ai_hits * 9.0)

    # Strong boost: AI layoffs & voluntary exit plans
    layoff_hits = sum(1 for kw in LAYOFF_WORKFORCE_KEYWORDS if kw in title_l)
    if layoff_hits:
        score += min(34.0, 20.0 + (layoff_hits - 1) * 7.0)

    # Boost: Launches, funding, acquisitions, Silicon Valley
    launch_hits = sum(1 for kw in LAUNCH_BUSINESS_KEYWORDS if kw in title_l)
    score += min(24.0, launch_hits * 6.0)

    # Regional relevance boost (India / China / global)
    if article.region in ("INDIA", "CHINA"):
        score += 8.0
    if any(kw in title_l for kw in INDIA_KEYWORDS) or any(kw in title_l for kw in CHINA_KEYWORDS):
        score += 8.0

    if any(kw in summary_l for kw in ("benchmark", "voluntary exit", "layoff", "released", "announced")):
        score += 5.0

    # Penalize tutorials, deals, guides, reviews, and vague listicles
    if any(pat in title_l for pat in LOW_SIGNAL_PATTERNS):
        score -= 45.0
    if LISTICLE_RE.search(article.title):
        score -= 38.0

    if article.image_url:
        score += 10.0
    if len(article.summary) >= 160:
        score += 8.0

    return round(score, 2)


def fetch_latest_article(
    config: dict[str, Any],
    history_path: Path,
    enrich_html: bool = True,
) -> Article:
    """Fetch configured RSS feeds, deduplicate (URL + fuzzy + Gemini), and enrich full text."""
    now = datetime.now(timezone.utc)
    posted_raw, recent_titles = load_posted_history(history_path)
    posted_norm = {_normalize_url(u) for u in posted_raw if u}

    news_cfg = config.get("news", {})
    max_age = float(news_cfg.get("max_article_age_hours", 14))
    candidates: list[Article] = []

    for feed_cfg in news_cfg.get("feeds", []):
        feed_url = feed_cfg["url"]
        source_name = feed_cfg["name"]
        fallback_cat = feed_cfg.get("category", "TECH NEWS")
        region = feed_cfg.get("region", "GLOBAL").upper()
        priority = int(feed_cfg.get("priority", 2))

        try:
            resp = requests.get(
                feed_url,
                headers={"User-Agent": USER_AGENT},
                timeout=REQUEST_TIMEOUT,
            )
            if resp.status_code != 200:
                print(f"[fetch] {source_name}: HTTP {resp.status_code}, skipping")
                continue
            parsed = feedparser.parse(resp.content)
        except requests.RequestException as exc:
            print(f"[fetch] {source_name}: failed ({exc}), skipping")
            continue

        for entry in parsed.entries[:12]:
            raw_url = (entry.get("link") or "").strip()
            title = _clean_text(entry.get("title") or "")
            if not raw_url or not title:
                continue

            norm_url = _normalize_url(raw_url)
            if raw_url in posted_raw or norm_url in posted_norm:
                continue
            if _is_fuzzy_duplicate(title, recent_titles):
                continue

            pub_dt = _parse_published_dt(entry)
            age_hours = max(0.0, (now - pub_dt).total_seconds() / 3600.0)
            summary = _clean_text(entry.get("summary") or entry.get("description") or "")
            if summary.lower() in {"comments", "comment"}:
                summary = ""

            image_url = _extract_entry_image(entry)
            category = _detect_category(title, fallback_cat, region)
            article = Article(
                title=title,
                url=raw_url,
                source=source_name,
                category=category,
                summary=summary,
                published_iso=pub_dt.isoformat(),
                age_hours=round(age_hours, 2),
                image_url=image_url,
                region=region,
            )
            article.score = _score_article(article, priority)
            candidates.append(article)

    if not candidates:
        raise RuntimeError("No unposted articles found across configured RSS feeds.")

    fresh = [a for a in candidates if a.age_hours <= max_age]
    pool = fresh if fresh else candidates
    pool.sort(key=lambda a: a.score, reverse=True)
    chosen = _pick_non_duplicate_with_gemini(pool, recent_titles, config)

    if enrich_html:
        chosen.image_url, chosen.summary = _enrich_from_page(
            chosen.url, chosen.image_url, chosen.summary
        )

    if not chosen.summary:
        chosen.summary = f"Major update reported by {chosen.source}: {chosen.title}."

    print(
        f"[fetch] Selected ({chosen.age_hours:.1f}h old, score={chosen.score}, "
        f"cat={chosen.category}, region={chosen.region}, summary={len(chosen.summary)} chars): "
        f"{chosen.title} [{chosen.source}]"
    )
    return chosen
