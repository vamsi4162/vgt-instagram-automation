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


def _build_description(article: Article, script: ReelScript, config: dict[str, Any]) -> str:
    handle = config.get("brand", {}).get("handle", "@vgtechnews")
    tags = [t for t in (script.hashtags or []) if t.lower() != "#reels"]
    if "#Shorts" not in tags and "#shorts" not in [t.lower() for t in tags]:
        tags.insert(0, "#Shorts")
    body = script.caption.strip()
    lines = [
        body,
        "",
        f"Source: {article.source} ({article.url})",
        f"Automated tech & AI brief by {handle}",
        "",
        " ".join(tags[:15]),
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
    description = _build_description(article, script, config)
    clean_tags = [t.lstrip("#") for t in (script.hashtags or [])][:15]
    if "Shorts" not in clean_tags:
        clean_tags.insert(0, "Shorts")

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
