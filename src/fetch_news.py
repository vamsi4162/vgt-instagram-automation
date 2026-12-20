"""Fetch and select the freshest unposted tech news article or product launch."""

from __future__ import annotations

import calendar
import html
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import feedparser
import requests
from bs4 import BeautifulSoup

USER_AGENT = "VGTAutomationBot/1.0 (+https://instagram.com/vgt_automation)"
REQUEST_TIMEOUT = 15

LAUNCH_KEYWORDS = (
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
    "ships",
    "rollout",
    "rolls out",
    "model",
    "ai",
    "chip",
    "iphone",
    "android",
    "apple",
    "google",
    "microsoft",
    "openai",
    "meta",
    "nvidia",
    "tesla",
    "samsung",
    "update",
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
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_posted_urls(history_path: Path) -> set[str]:
    if not history_path.exists():
        return set()
    try:
        data = json.loads(history_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return {
                item.get("url", item) if isinstance(item, dict) else str(item)
                for item in data
            }
    except (json.JSONDecodeError, OSError):
        pass
    return set()


def save_posted_article(
    history_path: Path,
    article: Article,
    media_id: str | None = None,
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

    records.append(
        {
            "url": article.url,
            "title": article.title,
            "source": article.source,
            "posted_at": datetime.now(timezone.utc).isoformat(),
            "media_id": media_id,
        }
    )
    records = records[-max_entries:]
    history_path.write_text(json.dumps(records, indent=2), encoding="utf-8")


def _clean_text(raw: str) -> str:
    if not raw:
        return ""
    text = BeautifulSoup(html.unescape(raw), "html.parser").get_text(" ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_entry_image(entry: Any) -> str | None:
    # media:content or media:thumbnail
    for key in ("media_content", "media_thumbnail"):
        items = entry.get(key) or []
        for item in items:
            url = item.get("url")
            if url and url.startswith(("http://", "https://")):
                return url

    # enclosures
    for enc in entry.get("enclosures") or []:
        mime = enc.get("type", "")
        href = enc.get("href") or enc.get("url")
        if href and href.startswith(("http://", "https://")) and "image" in mime:
            return href

    # inline <img> inside summary/content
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


def _enrich_from_page(url: str, existing_image: str | None, existing_summary: str) -> tuple[str | None, str]:
    """Best-effort fetch of og:image and meta description from the article page."""
    if existing_image and len(existing_summary) >= 160:
        return existing_image, existing_summary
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

        summary = existing_summary
        if len(summary) < 160:
            for attr, value in (
                ("property", "og:description"),
                ("name", "description"),
                ("name", "twitter:description"),
            ):
                tag = soup.find("meta", attrs={attr: value})
                if tag and tag.get("content"):
                    candidate = _clean_text(tag["content"])
                    if len(candidate) > len(summary):
                        summary = candidate
                        break

        return image_url, summary
    except requests.RequestException:
        return existing_image, existing_summary


def _normalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")


def _score_article(article: Article, priority: int) -> float:
    title_l = article.title.lower()
    summary_l = article.summary.lower()
    score = 0.0

    # Freshness dominates (0..60 points)
    score += max(0.0, 60.0 - article.age_hours * 4.5)

    # Feed priority bonus
    score += max(0, 4 - priority) * 6.0

    # Product launch / major tech keyword bonus
    keyword_hits = sum(1 for kw in LAUNCH_KEYWORDS if kw in title_l)
    score += min(24.0, keyword_hits * 6.0)
    if any(kw in summary_l for kw in ("launch", "announced", "released", "ai model")):
        score += 5.0

    # Visual bonus for articles with an image
    if article.image_url:
        score += 8.0

    # Summary quality bonus
    if len(article.summary) >= 120:
        score += 6.0

    return round(score, 2)


def fetch_latest_article(
    config: dict[str, Any],
    history_path: Path,
    enrich_html: bool = True,
) -> Article:
    """Fetch configured RSS feeds and return the best unposted article."""
    now = datetime.now(timezone.utc)
    posted_raw = load_posted_urls(history_path)
    posted_norm = {_normalize_url(u) for u in posted_raw if u}

    news_cfg = config.get("news", {})
    max_age = float(news_cfg.get("max_article_age_hours", 12))
    candidates: list[Article] = []

    for feed_cfg in news_cfg.get("feeds", []):
        feed_url = feed_cfg["url"]
        source_name = feed_cfg["name"]
        category = feed_cfg.get("category", "TECH NEWS")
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

            pub_dt = _parse_published_dt(entry)
            age_hours = max(0.0, (now - pub_dt).total_seconds() / 3600.0)
            summary = _clean_text(entry.get("summary") or entry.get("description") or "")
            # Filter out bare Hacker News metadata summaries like "Comments"
            if summary.lower() in {"comments", "comment"}:
                summary = ""

            image_url = _extract_entry_image(entry)
            article = Article(
                title=title,
                url=raw_url,
                source=source_name,
                category=category,
                summary=summary,
                published_iso=pub_dt.isoformat(),
                age_hours=round(age_hours, 2),
                image_url=image_url,
            )
            article.score = _score_article(article, priority)
            candidates.append(article)

    if not candidates:
        raise RuntimeError("No unposted articles found across configured RSS feeds.")

    fresh = [a for a in candidates if a.age_hours <= max_age]
    pool = fresh if fresh else candidates
    pool.sort(key=lambda a: a.score, reverse=True)
    chosen = pool[0]

    if enrich_html:
        chosen.image_url, chosen.summary = _enrich_from_page(
            chosen.url, chosen.image_url, chosen.summary
        )

    if not chosen.summary:
        chosen.summary = (
            f"Breaking update from {chosen.source}: {chosen.title}. "
            "Follow for the latest tech news and launches every hour."
        )

    print(
        f"[fetch] Selected ({chosen.age_hours:.1f}h old, score={chosen.score}): "
        f"{chosen.title} [{chosen.source}]"
    )
    return chosen
