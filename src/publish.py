"""Upload rendered Reel MP4 to a public HTTPS host and publish to Instagram."""

from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

from fetch_news import Article


def _upload_to_github_release(video_path: Path) -> str:
    """Upload MP4 as a public GitHub Release asset and prune releases older than 7 days."""
    token = os.getenv("GITHUB_TOKEN", "").strip()
    repo = os.getenv("GITHUB_REPOSITORY", "").strip()
    if not token or not repo:
        raise RuntimeError(
            "GITHUB_TOKEN and GITHUB_REPOSITORY are required for GitHub Release hosting."
        )

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    now = datetime.now(timezone.utc)
    tag = now.strftime("reel-%Y%m%d-%H%M%S")
    asset_name = f"{tag}.mp4"

    # Create release
    rel_resp = requests.post(
        f"https://api.github.com/repos/{repo}/releases",
        headers=headers,
        json={
            "tag_name": tag,
            "name": f"Reel {now.strftime('%Y-%m-%d %H:%M UTC')}",
            "body": "Automated Reel asset hosted for Instagram publishing (auto-pruned after 7 days).",
            "draft": False,
            "prerelease": False,
        },
        timeout=30,
    )
    if rel_resp.status_code not in (200, 201):
        raise RuntimeError(f"GitHub Release creation failed ({rel_resp.status_code}): {rel_resp.text}")

    upload_url = rel_resp.json()["upload_url"].split("{", 1)[0]
    video_bytes = video_path.read_bytes()

    asset_resp = requests.post(
        f"{upload_url}?name={asset_name}",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "video/mp4",
        },
        data=video_bytes,
        timeout=120,
    )
    if asset_resp.status_code not in (200, 201):
        raise RuntimeError(f"GitHub asset upload failed ({asset_resp.status_code}): {asset_resp.text}")

    public_url = asset_resp.json()["browser_download_url"]
    print(f"[host] Uploaded Reel to GitHub Release: {public_url}")

    # Best-effort cleanup of old automated reel-* releases (> 7 days)
    try:
        cutoff = now - timedelta(days=7)
        list_resp = requests.get(
            f"https://api.github.com/repos/{repo}/releases?per_page=50",
            headers=headers,
            timeout=20,
        )
        if list_resp.status_code == 200:
            for rel in list_resp.json():
                r_tag = rel.get("tag_name", "")
                if not r_tag.startswith("reel-") or r_tag == tag:
                    continue
                created = datetime.fromisoformat(rel["created_at"].replace("Z", "+00:00"))
                if created < cutoff:
                    requests.delete(
                        f"https://api.github.com/repos/{repo}/releases/{rel['id']}",
                        headers=headers,
                        timeout=15,
                    )
                    requests.delete(
                        f"https://api.github.com/repos/{repo}/git/refs/tags/{r_tag}",
                        headers=headers,
                        timeout=15,
                    )
    except requests.RequestException:
        pass

    return public_url


def _upload_to_cloudinary(video_path: Path) -> str:
    """Optional alternative host via Cloudinary unsigned upload preset."""
    cloud_name = os.getenv("CLOUDINARY_CLOUD_NAME", "").strip()
    preset = os.getenv("CLOUDINARY_UPLOAD_PRESET", "").strip()
    if not cloud_name or not preset:
        raise RuntimeError(
            "CLOUDINARY_CLOUD_NAME and CLOUDINARY_UPLOAD_PRESET are required for Cloudinary hosting."
        )

    url = f"https://api.cloudinary.com/v1_1/{cloud_name}/video/upload"
    with video_path.open("rb") as f:
        resp = requests.post(
            url,
            data={"upload_preset": preset, "folder": "vgt_automation_reels"},
            files={"file": (video_path.name, f, "video/mp4")},
            timeout=120,
        )
    if resp.status_code != 200:
        raise RuntimeError(f"Cloudinary upload failed ({resp.status_code}): {resp.text}")
    secure_url = resp.json()["secure_url"]
    print(f"[host] Uploaded Reel to Cloudinary: {secure_url}")
    return secure_url


def host_video_publicly(video_path: Path) -> str:
    """Upload MP4 to Cloudinary if configured, otherwise GitHub Releases."""
    if os.getenv("CLOUDINARY_CLOUD_NAME") and os.getenv("CLOUDINARY_UPLOAD_PRESET"):
        return _upload_to_cloudinary(video_path)
    return _upload_to_github_release(video_path)


def publish_via_meta_graph(
    video_url: str,
    caption: str,
    config: dict[str, Any],
) -> str:
    """Create and publish an Instagram Reel via Meta Graph API."""
    ig_user_id = os.getenv("IG_USER_ID", "").strip() or config["instagram"]["ig_user_id"]
    token = os.getenv("META_ACCESS_TOKEN", "").strip()
    api_ver = config["instagram"].get("graph_api_version", "v21.0")
    if not token:
        raise RuntimeError("META_ACCESS_TOKEN is not set. Add it to .env or GitHub Secrets.")

    base = f"https://graph.facebook.com/{api_ver}"

    # Step 1: Create REELS media container
    create_resp = requests.post(
        f"{base}/{ig_user_id}/media",
        data={
            "media_type": "REELS",
            "video_url": video_url,
            "caption": caption[:2200],
            "share_to_feed": "true",
            "access_token": token,
        },
        timeout=45,
    )
    if create_resp.status_code != 200:
        raise RuntimeError(
            f"Meta container creation failed ({create_resp.status_code}): {create_resp.text}"
        )

    creation_id = create_resp.json()["id"]
    print(f"[meta] Created Reel container {creation_id}; waiting for processing…")

    # Step 2: Poll processing status
    for attempt in range(1, 37):  # up to ~6 minutes
        status_resp = requests.get(
            f"{base}/{creation_id}",
            params={"fields": "status_code,status", "access_token": token},
            timeout=25,
        )
        if status_resp.status_code != 200:
            raise RuntimeError(
                f"Meta status check failed ({status_resp.status_code}): {status_resp.text}"
            )
        body = status_resp.json()
        code = body.get("status_code", "")
        print(f"[meta] Attempt {attempt}: status_code={code}")
        if code == "FINISHED":
            break
        if code in ("ERROR", "EXPIRED"):
            raise RuntimeError(f"Meta video processing failed: {body}")
        time.sleep(10)
    else:
        raise RuntimeError(f"Timed out waiting for Reel container {creation_id} to finish.")

    # Step 3: Publish container
    pub_resp = requests.post(
        f"{base}/{ig_user_id}/media_publish",
        data={"creation_id": creation_id, "access_token": token},
        timeout=45,
    )
    if pub_resp.status_code != 200:
        raise RuntimeError(
            f"Meta media_publish failed ({pub_resp.status_code}): {pub_resp.text}"
        )

    media_id = pub_resp.json()["id"]
    print(f"[meta] Published Reel successfully! media_id={media_id}")
    return str(media_id)


def publish_via_zapier_webhook(
    video_url: str,
    caption: str,
    article: Article,
) -> str:
    """Optional webhook bridge for Zapier (requires paid Zapier plan for hourly cadence)."""
    webhook_url = os.getenv("ZAPIER_WEBHOOK_URL", "").strip()
    if not webhook_url:
        raise RuntimeError("ZAPIER_WEBHOOK_URL is not set.")

    resp = requests.post(
        webhook_url,
        json={
            "video_url": video_url,
            "caption": caption[:2200],
            "title": article.title,
            "source": article.source,
            "source_url": article.url,
            "category": article.category,
        },
        timeout=30,
    )
    if resp.status_code not in (200, 201, 202):
        raise RuntimeError(f"Zapier webhook failed ({resp.status_code}): {resp.text}")
    print(f"[zapier] Sent Reel payload to webhook (HTTP {resp.status_code}).")
    return f"zapier-{int(time.time())}"
