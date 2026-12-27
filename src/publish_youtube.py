"""Upload rendered vertical MP4 directly to YouTube Shorts via YouTube Data API v3."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from fetch_news import Article
from script_writer import ReelScript

TOKEN_URL = "https://oauth2.googleapis.com/token"
UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos"


def _get_access_token() -> str:
    client_id = os.getenv("YT_CLIENT_ID", "").strip()
    client_secret = os.getenv("YT_CLIENT_SECRET", "").strip()
    refresh_token = os.getenv("YT_REFRESH_TOKEN", "").strip()
    if not (client_id and client_secret and refresh_token):
        raise RuntimeError(
            "YT_CLIENT_ID, YT_CLIENT_SECRET, and YT_REFRESH_TOKEN are required for YouTube Shorts."
        )

    resp = requests.post(
        TOKEN_URL,
        data={
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        },
        timeout=30,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"YouTube OAuth token refresh failed ({resp.status_code}): {resp.text}")
    return resp.json()["access_token"]


def _build_title(article: Article, script: ReelScript) -> str:
    base = (script.headline or article.title).strip()
    suffix = " #Shorts"
    max_len = 100 - len(suffix)
    if len(base) > max_len:
        base = base[: max_len - 1].rsplit(" ", 1)[0].rstrip(",;:-–—") + "…"
    return f"{base}{suffix}"


def _build_youtube_hashtags(article: Article, script: ReelScript) -> tuple[list[str], list[str]]:
    """Build YouTube Shorts-specific hashtags (stripping Instagram-only tags)."""
    ig_only_substrings = (
        "insta",
        "reel",
        "igdaily",
        "iggrowth",
        "explorepage",
        "smallcreator",
        "postmore",
        "engagementboost",
        "socialmediagrowth",
        "contentcreators",
    )
    topic_tags: list[str] = []
    seen: set[str] = set()
    source_tags = list(script.yt_hashtags) if getattr(script, "yt_hashtags", None) else list(script.hashtags or [])
    for raw in source_tags:
        t = raw.strip()
        if not t:
            continue
        low = t.lower().lstrip("#")
        if any(bad in low for bad in ig_only_substrings):
            continue
        if low in seen:
            continue
        seen.add(low)
        topic_tags.append(t if t.startswith("#") else f"#{t}")

    yt_base = [
        "#Shorts",
        "#YouTubeShorts",
        "#TechShorts",
        "#AIShorts",
        "#TechNews",
        "#TrendingTech",
        "#ViralShorts",
    ]
    cat_tag = "#" + "".join(w.capitalize() for w in article.category.replace("&", " ").split())
    combined_desc: list[str] = []
    desc_seen: set[str] = set()
    for tag in ["#Shorts", cat_tag, *topic_tags[:5], "#TechShorts", "#AIShorts", "#TechNews"]:
        low = tag.lower()
        if len(tag) < 3 or low in desc_seen:
            continue
        desc_seen.add(low)
        combined_desc.append(tag)
        if len(combined_desc) >= 8:
            break

    api_tags: list[str] = []
    api_seen: set[str] = set()
    for tag in [*yt_base, cat_tag, *topic_tags]:
        clean = tag.lstrip("#")
        low = clean.lower()
        if len(clean) < 2 or low in api_seen:
            continue
        api_seen.add(low)
        api_tags.append(clean)
        if len(api_tags) >= 15:
            break
    return combined_desc, api_tags


def _build_description(
    article: Article,
    script: ReelScript,
    config: dict[str, Any],
    desc_hashtags: list[str],
) -> str:
    handle = config.get("brand", {}).get("handle", "@vgtechnews")
    # Strip any trailing Instagram hashtag block from the caption before reusing it on YouTube
    caption_lines = [ln for ln in script.caption.strip().splitlines() if not ln.strip().startswith("#")]
    body = "\n".join(caption_lines).strip()
    lines = [
        body,
        "",
        f"Source: {article.source} ({article.url})",
        f"Automated tech & AI brief by {handle}",
        "",
        " ".join(desc_hashtags),
    ]
    return "\n".join(lines)[:4900]


def publish_youtube_short(
    video_path: Path,
    article: Article,
    script: ReelScript,
    config: dict[str, Any],
) -> str:
    """Upload MP4 to YouTube Shorts using resumable upload and return the video ID."""
    yt_cfg = config.get("youtube", {})
    privacy = yt_cfg.get("privacy_status", "public")
    category_id = str(yt_cfg.get("category_id", "28"))  # 28 = Science & Technology

    access_token = _get_access_token()
    title = _build_title(article, script)
    desc_hashtags, clean_tags = _build_youtube_hashtags(article, script)
    description = _build_description(article, script, config, desc_hashtags)

    metadata = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": clean_tags,
            "categoryId": category_id,
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": False,
        },
    }

    video_size = video_path.stat().st_size
    init_resp = requests.post(
        UPLOAD_URL,
        params={"uploadType": "resumable", "part": "snippet,status"},
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Length": str(video_size),
            "X-Upload-Content-Type": "video/mp4",
        },
        json=metadata,
        timeout=30,
    )
    if init_resp.status_code not in (200, 201):
        raise RuntimeError(
            f"YouTube upload init failed ({init_resp.status_code}): {init_resp.text}"
        )

    upload_uri = init_resp.headers.get("Location")
    if not upload_uri:
        raise RuntimeError("YouTube upload init did not return a Location header.")

    with video_path.open("rb") as f:
        up_resp = requests.put(
            upload_uri,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": "video/mp4",
                "Content-Length": str(video_size),
            },
            data=f,
            timeout=180,
        )
    if up_resp.status_code not in (200, 201):
        raise RuntimeError(
            f"YouTube video upload failed ({up_resp.status_code}): {up_resp.text}"
        )

    video_id = up_resp.json()["id"]
    print(f"[youtube] Published Short successfully! https://youtube.com/shorts/{video_id}")
    return str(video_id)
