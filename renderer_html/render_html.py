"""Render hybrid HTML/CSS/SVG + real-news-image vertical Reel via headless Chromium (Playwright)."""

from __future__ import annotations

import base64
import json
import subprocess
import time
import urllib.parse
from io import BytesIO
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from fetch_news import Article
from make_reel import _build_timed_audio, _fetch_article_image, _find_ffmpeg
from script_writer import ReelScript

ROOT_DIR = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "scene.html"


def _fetch_ai_scene_image(prompt: str, seed: int) -> str | None:
    """Generate a free custom scene illustration via Pollinations.ai (no API key required)."""
    encoded = urllib.parse.quote(prompt[:220])
    url = f"https://image.pollinations.ai/prompt/{encoded}?width=940&height=600&nologo=true&seed={seed}"
    try:
        resp = requests.get(url, timeout=22, headers={"User-Agent": "VGTechNewsBot/1.0"})
        if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image/"):
            img = Image.open(BytesIO(resp.content)).convert("RGB")
            return _img_to_data_url(img, "JPEG", 84)
    except Exception as exc:
        print(f"[html] Scene image fetch skipped (seed={seed}): {exc}")
    return None


def _img_to_data_url(img: Image.Image | None, fmt: str = "JPEG", quality: int = 86) -> str | None:
    if img is None:
        return None
    buf = BytesIO()
    rgb = img.convert("RGB")
    rgb.save(buf, format=fmt, quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    return f"data:{mime};base64,{b64}"


def render_html_reel(
    article: Article,
    script: ReelScript,
    config: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Synthesize Kokoro audio, capture HTML/SVG scenes with Playwright, mux MP4 via ffmpeg."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _find_ffmpeg()
    w = int(config["video"].get("width", 1080))
    h = int(config["video"].get("height", 1920))
    fps = int(config["video"].get("html_fps", 20))

    master_wav, timed_segments, total_dur, smooth_rms = _build_timed_audio(
        script=script,
        config=config,
        out_dir=out_dir,
        ffmpeg_exe=ffmpeg_exe,
        fps=fps,
    )

    hero_img = _fetch_article_image(article.image_url)
    logo_path = ROOT_DIR / config["brand"].get("logo_path", "assets/logo.jpg")
    logo_img = Image.open(logo_path) if logo_path.exists() else None
    avatar_path = ROOT_DIR / "assets" / "avatar.jpg"
    avatar_img = Image.open(avatar_path) if avatar_path.exists() else None
    avatar_open_path = ROOT_DIR / "assets" / "avatar_open.jpg"
    avatar_open_img = Image.open(avatar_open_path) if avatar_open_path.exists() else None

    # Fetch one unique free AI illustration per body segment (capped at 4 to keep runs fast)
    segments_payload: list[dict[str, Any]] = []
    for s in timed_segments:
        scene_img_url: str | None = None
        if 1 <= s.index <= 4:
            headline_ctx = (script.headline or article.title).strip()[:70]
            seg_ctx = " ".join(s.text.split()[:18])
            ai_prompt = (
                f"realistic editorial photo illustrating {headline_ctx}, "
                f"specifically showing {seg_ctx}, "
                f"{article.category.lower()} news scene, dark navy cinematic studio lighting, "
                "high detail, no text, no letters, no watermark"
            )
            scene_img_url = _fetch_ai_scene_image(ai_prompt, seed=100 + s.index * 17)
            if scene_img_url:
                print(f"[html] Generated custom AI scene image for segment {s.index} ({s.label})")
        segments_payload.append(
            {
                "index": s.index,
                "label": s.label,
                "text": s.text,
                "start": round(s.start, 3),
                "end": round(s.end, 3),
                "sceneImageDataUrl": scene_img_url,
                "words": [[w_txt, round(ws, 3), round(we, 3)] for (w_txt, ws, we) in s.words],
            }
        )

    payload = {
        "handle": config["brand"].get("handle", "@vgtechnews"),
        "displayName": config["brand"].get("display_name", "VG Tech News"),
        "tagline": config["brand"].get("tagline", "latest tech & AI briefs."),
        "category": article.category.upper(),
        "source": article.source,
        "headline": script.headline or article.title,
        "newsDate": script.published_date_ist,
        "totalDuration": round(total_dur, 3),
        "outroSeconds": float(config["video"].get("outro_seconds", 2.9)),
        "heroDataUrl": _img_to_data_url(hero_img, "JPEG", 85),
        "logoDataUrl": _img_to_data_url(logo_img, "JPEG", 90),
        "avatarDataUrl": _img_to_data_url(avatar_img, "JPEG", 90),
        "avatarOpenDataUrl": _img_to_data_url(avatar_open_img, "JPEG", 90),
        "segments": segments_payload,
    }

    html_src = TEMPLATE_PATH.read_text(encoding="utf-8")
    injected = f"<script>window.__REEL_DATA__ = {json.dumps(payload)};</script>\n"
    html_out = out_dir / "reel_scene.html"
    html_out.write_text(html_src.replace("<script>", injected + "<script>", 1), encoding="utf-8")

    mp4_path = out_dir / "reel.mp4"
    total_frames = max(1, int(round(total_dur * fps)))
    print(f"[html] Capturing {total_frames} frames @ {fps}fps ({total_dur:.2f}s) with Playwright Chromium…")

    from playwright.sync_api import sync_playwright  # type: ignore

    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-r", str(fps),
        "-i", "-",
        "-i", str(master_wav),
        "-filter_complex", "[1:a]aresample=44100,loudnorm=I=-14:TP=-1.5:LRA=9[aout]",
        "-map", "0:v:0",
        "-map", "[aout]",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "22",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        str(mp4_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": w, "height": h})
        page.goto(html_out.as_uri(), wait_until="load")
        for fi in range(total_frames):
            t = fi / float(fps)
            energy = float(smooth_rms[fi]) if fi < len(smooth_rms) else 0.0
            page.evaluate(f"window.renderAt({t:.4f}, {energy:.4f})")
            frame_bytes = page.screenshot(type="jpeg", quality=88)
            if fi == min(total_frames - 1, int(fps * 0.6)):
                (out_dir / "thumb.jpg").write_bytes(frame_bytes)
            proc.stdin.write(frame_bytes)
        browser.close()

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}): {stderr_out[-600:]}")

    elapsed = time.time() - t0
    size_mb = mp4_path.stat().st_size / (1024 * 1024)
    print(f"[html] Rendered {mp4_path} ({size_mb:.2f} MB, {total_frames} frames) in {elapsed:.1f}s")
    return mp4_path
