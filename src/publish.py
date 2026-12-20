"""Upload rendered Reel MP4 and Carousel PNGs to a public HTTPS host and publish to Instagram."""

from __future__ import annotations

import mimetypes
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

from fetch_news import Article


def _content_type_for(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".mp4":
        return "video/mp4"
    if ext == ".png":
        return "image/png"
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _upload_assets_to_github_release(file_paths: list[Path]) -> list[str]:
    """Upload MP4 + Carousel PNGs to one public GitHub Release and prune releases > 7 days."""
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

    # Create release
    rel_resp = requests.post(
        f"https://api.github.com/repos/{repo}/releases",
        headers=headers,
        json={
            "tag_name": tag,
            "name": f"Brief {now.strftime('%Y-%m-%d %H:%M UTC')}",
            "body": "Automated Reel & Carousel assets hosted for Instagram publishing (auto-pruned after 7 days).",
            "draft": False,
            "prerelease": False,
        },
        timeout=30,
    )
    if rel_resp.status_code not in (200, 201):
        raise RuntimeError(f"GitHub Release creation failed ({rel_resp.status_code}): {rel_resp.text}")

    upload_url = rel_resp.json()["upload_url"].split("{", 1)[0]
    public_urls: list[str] = []

    for path in file_paths:
        ext = path.suffix.lower()
        asset_name = f"{tag}.mp4" if ext == ".mp4" else f"{tag}-{path.name}"
        asset_resp = requests.post(
            f"{upload_url}?name={asset_name}",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": _content_type_for(path),
            },
            data=path.read_bytes(),
            timeout=120,
        )
        if asset_resp.status_code not in (200, 201):
            raise RuntimeError(
                f"GitHub asset upload failed for {path.name} ({asset_resp.status_code}): {asset_resp.text}"
            )
        url = asset_resp.json()["browser_download_url"]
        print(f"[host] Uploaded {path.name} to GitHub Release: {url}")
        public_urls.append(url)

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

    return public_urls


def _upload_to_github_release(video_path: Path) -> str:
    return _upload_assets_to_github_release([video_path])[0]


def _upload_to_cloudinary(file_path: Path) -> str:
    """Optional alternative host via Cloudinary unsigned upload preset."""
    cloud_name = os.getenv("CLOUDINARY_CLOUD_NAME", "").strip()
    preset = os.getenv("CLOUDINARY_UPLOAD_PRESET", "").strip()
    if not cloud_name or not preset:
        raise RuntimeError(
            "CLOUDINARY_CLOUD_NAME and CLOUDINARY_UPLOAD_PRESET are required for Cloudinary hosting."
        )

    is_video = file_path.suffix.lower() == ".mp4"
    resource_type = "video" if is_video else "image"
    url = f"https://api.cloudinary.com/v1_1/{cloud_name}/{resource_type}/upload"
    with file_path.open("rb") as f:
        resp = requests.post(
            url,
            data={"upload_preset": preset, "folder": "vgt_automation_reels"},
            files={"file": (file_path.name, f, _content_type_for(file_path))},
            timeout=120,
        )
    if resp.status_code != 200:
        raise RuntimeError(f"Cloudinary upload failed ({resp.status_code}): {resp.text}")
    secure_url = resp.json()["secure_url"]
    print(f"[host] Uploaded {file_path.name} to Cloudinary: {secure_url}")
    return secure_url


def host_assets_publicly(file_paths: list[Path]) -> list[str]:
    """Upload MP4 and image assets to Cloudinary if configured, otherwise one GitHub Release."""
    if os.getenv("CLOUDINARY_CLOUD_NAME") and os.getenv("CLOUDINARY_UPLOAD_PRESET"):
        return [_upload_to_cloudinary(p) for p in file_paths]
    return _upload_assets_to_github_release(file_paths)


def host_video_publicly(video_path: Path) -> str:
    """Upload MP4 to Cloudinary if configured, otherwise GitHub Releases."""
    return host_assets_publicly([video_path])[0]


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


def _poll_container(base: str, creation_id: str, token: str, label: str, max_attempts: int = 36) -> None:
    for attempt in range(1, max_attempts + 1):
        status_resp = requests.get(
            f"{base}/{creation_id}",
            params={"fields": "status_code,status", "access_token": token},
            timeout=25,
        )
        if status_resp.status_code != 200:
            raise RuntimeError(
                f"Meta status check failed for {label} ({status_resp.status_code}): {status_resp.text}"
            )
        body = status_resp.json()
        code = body.get("status_code", "")
        print(f"[meta] {label} attempt {attempt}: status_code={code}")
        if code == "FINISHED":
            return
        if code in ("ERROR", "EXPIRED"):
            raise RuntimeError(f"Meta processing failed for {label}: {body}")
        time.sleep(8)
    raise RuntimeError(f"Timed out waiting for {label} container {creation_id} to finish.")


def publish_carousel_via_meta_graph(
    image_urls: list[str],
    caption: str,
    config: dict[str, Any],
) -> str:
    """Create and publish an Instagram Carousel post via Meta Graph API."""
    if len(image_urls) < 2:
        raise RuntimeError("Instagram Carousel requires at least 2 images.")
    ig_user_id = os.getenv("IG_USER_ID", "").strip() or config["instagram"]["ig_user_id"]
    token = os.getenv("META_ACCESS_TOKEN", "").strip()
    api_ver = config["instagram"].get("graph_api_version", "v21.0")
    if not token:
        raise RuntimeError("META_ACCESS_TOKEN is not set. Add it to .env or GitHub Secrets.")

    base = f"https://graph.facebook.com/{api_ver}"
    child_ids: list[str] = []

    # Step 1: Create child image item containers
    for idx, url in enumerate(image_urls[:10], start=1):
        resp = requests.post(
            f"{base}/{ig_user_id}/media",
            data={
                "image_url": url,
                "is_carousel_item": "true",
                "access_token": token,
            },
            timeout=45,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"Meta carousel item {idx} creation failed ({resp.status_code}): {resp.text}"
            )
        cid = resp.json()["id"]
        print(f"[meta] Created carousel item {idx}/{len(image_urls)}: {cid}")
        child_ids.append(cid)

    # Ensure each child container is ready before building the parent carousel
    for idx, cid in enumerate(child_ids, start=1):
        _poll_container(base, cid, token, f"carousel-item-{idx}", max_attempts=12)

    # Step 2: Create parent CAROUSEL container
    parent_resp = requests.post(
        f"{base}/{ig_user_id}/media",
        data={
            "media_type": "CAROUSEL",
            "children": ",".join(child_ids),
            "caption": caption[:2200],
            "access_token": token,
        },
        timeout=45,
    )
    if parent_resp.status_code != 200:
        raise RuntimeError(
            f"Meta carousel parent creation failed ({parent_resp.status_code}): {parent_resp.text}"
        )
    parent_id = parent_resp.json()["id"]
    print(f"[meta] Created carousel parent container {parent_id}; waiting for processing…")
    _poll_container(base, parent_id, token, "carousel-parent", max_attempts=15)

    # Step 3: Publish carousel
    pub_resp = requests.post(
        f"{base}/{ig_user_id}/media_publish",
        data={"creation_id": parent_id, "access_token": token},
        timeout=45,
    )
    if pub_resp.status_code != 200:
        raise RuntimeError(
            f"Meta carousel media_publish failed ({pub_resp.status_code}): {pub_resp.text}"
        )
    media_id = pub_resp.json()["id"]
    print(f"[meta] Published Carousel successfully! media_id={media_id}")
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
