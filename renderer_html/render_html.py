"""Render hybrid HTML/CSS/SVG + real-news-image vertical Reel via headless Chromium (Playwright)."""

from __future__ import annotations

import base64
import json
import os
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


def _build_visual_prompts_with_gemini(
    article: Article,
    script: ReelScript,
    target_segments: list[Any],
    config: dict[str, Any],
) -> list[str]:
    """Ask Gemini for hyper-specific, concrete visual prompts matching each segment."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or not target_segments:
        return []

    model = os.getenv("GEMINI_MODEL", "").strip() or config.get("ai", {}).get(
        "gemini_model", "gemini-3.5-flash-lite"
    )
    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    segs_block = "\n".join(
        f"{i}: [{s.label}] {s.text}" for i, s in enumerate(target_segments)
    )
    prompt = (
        "You are a photo editor for a top global tech newsroom (like The Verge / Bloomberg / TechCrunch).\n"
        "Write one highly relevant, photorealistic image-generation prompt for EACH news segment below.\n"
        f"Main Story Headline: {script.headline or article.title}\n"
        f"Category: {article.category} | Region: {article.region} | Source: {article.source}\n\n"
        f"Segments:\n{segs_block}\n\n"
        "Strict quality & relevance guardrails:\n"
        "- EVERY image must clearly depict the exact industry, product, object, or real-world situation in THAT segment.\n"
        "- Vary camera angles across the 4 shots like a real documentary: (1) tight close-up of the key object/device, (2) over-the-shoulder workspace shot, (3) wide environmental/office/city shot, (4) expressive candid human/impact shot.\n"
        "- Match the story's real region & setting accurately (e.g. India, China, US, Europe).\n"
        "- NO generic sci-fi clichés (no glowing blue brains, floating holograms, matrix code rain, or cyberpunk robots unless the story is literally about robots).\n"
        "- NO text, NO words, NO numbers, NO letters, NO fake logos, NO watermarks, NO distorted hands or extra fingers.\n"
        "- Keep each prompt 20 to 32 concise, concrete visual words describing only what the camera sees.\n"
        'Return ONLY valid JSON: {"prompts": ["prompt 0", "prompt 1", ...]}'
    )
    try:
        resp = requests.post(
            endpoint,
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json"},
            },
            timeout=20,
        )
        if resp.status_code == 200:
            raw = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(raw)
            prompts = parsed.get("prompts", [])
            if isinstance(prompts, list) and len(prompts) == len(target_segments):
                return [str(p).strip() for p in prompts]
    except Exception as exc:
        print(f"[html] Gemini visual prompt generation skipped ({exc}); using fallback.")
    return []


def _fetch_ai_scene_image(prompt: str, seed: int, save_path: Path | None = None) -> str | None:
    """Generate a custom scene image via Cloudflare Workers AI (FLUX.1-schnell), falling back to Pollinations."""
    cf_account = os.getenv("CF_ACCOUNT_ID", "").strip()
    cf_token = os.getenv("CF_API_TOKEN", "").strip()
    if cf_account and cf_token:
        cf_url = f"https://api.cloudflare.com/client/v4/accounts/{cf_account}/ai/run/@cf/black-forest-labs/flux-1-schnell"
        try:
            resp = requests.post(
                cf_url,
                headers={
                    "Authorization": f"Bearer {cf_token}",
                    "Content-Type": "application/json",
                },
                json={"prompt": prompt[:500], "steps": 4},
                timeout=45,
            )
            if resp.status_code == 200:
                body = resp.json()
                b64_img = (body.get("result") or {}).get("image")
                if b64_img:
                    raw_bytes = base64.b64decode(b64_img)
                    img = Image.open(BytesIO(raw_bytes)).convert("RGB")
                    if save_path is not None:
                        img.save(save_path, format="JPEG", quality=88)
                    print(f"[html] Generated FLUX image via Cloudflare Workers AI (seed={seed})")
                    return _img_to_data_url(img, "JPEG", 84)
            print(f"[html] Cloudflare Workers AI HTTP {resp.status_code} (seed={seed}): {resp.text[:160]}")
        except Exception as exc:
            print(f"[html] Cloudflare Workers AI error (seed={seed}): {exc}")

    # Fallback: Pollinations.ai (no API key)
    encoded = urllib.parse.quote(prompt[:320])
    url = (
        f"https://image.pollinations.ai/prompt/{encoded}"
        f"?width=940&height=600&model=flux&nologo=true&seed={seed}"
    )
    try:
        resp = requests.get(url, timeout=35, headers={"User-Agent": "VGTechNewsBot/1.0"})
        if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image/"):
            img = Image.open(BytesIO(resp.content)).convert("RGB")
            if save_path is not None:
                img.save(save_path, format="JPEG", quality=88)
            return _img_to_data_url(img, "JPEG", 84)
        print(f"[html] Pollinations HTTP {resp.status_code} (seed={seed}): {resp.text[:120]}")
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
    target_segments = [s for s in timed_segments if 1 <= s.index <= 4]
    gemini_prompts = _build_visual_prompts_with_gemini(article, script, target_segments, config)
    prompt_by_idx: dict[int, str] = {}
    for seg_obj, g_prompt in zip(target_segments, gemini_prompts):
        prompt_by_idx[seg_obj.index] = f"{g_prompt}, cinematic dark lighting, photorealistic, no text, no watermark"

    segments_payload: list[dict[str, Any]] = []
    for s in timed_segments:
        scene_img_url: str | None = None
        if 1 <= s.index <= 4:
            if s.index in prompt_by_idx:
                ai_prompt = prompt_by_idx[s.index]
            else:
                headline_ctx = (script.headline or article.title).strip()[:70]
                seg_ctx = " ".join(s.text.split()[:18])
                ai_prompt = (
                    f"photorealistic editorial photo depicting {headline_ctx}, "
                    f"specifically {seg_ctx}, dark navy studio lighting, no text, no watermark"
                )
            print(f"[html] Prompt for segment {s.index} ({s.label}): {ai_prompt}")
            save_file = out_dir / f"scene_{s.index}.jpg"
            scene_img_url = _fetch_ai_scene_image(ai_prompt, seed=100 + s.index * 17, save_path=save_file)
            if scene_img_url:
                print(f"[html] Saved custom AI scene image -> {save_file}")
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
        "theme": getattr(script, "theme", "cyber") or "cyber",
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
