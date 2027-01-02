"""Render hyperrealistic 9:16 Dev + Bujji orb Reels via HeyGen's open-source HyperFrames CLI."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from fetch_news import Article
from make_lowpoly_reel import (
    _build_dialogue_audio,
    _clear_baked_orb_waveform,
    _make_combined_eye_mask,
    _make_ellipse_mask,
    _resolve_dialogue,
)
from make_reel import _find_ffmpeg
from script_writer import ReelScript

ROOT_DIR = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = Path(__file__).resolve().parent / "template.html"


def _save_feathered_patch(
    src_arr: np.ndarray,
    mask: np.ndarray,
    out_path: Path,
) -> dict[str, int]:
    """Crop a tight RGBA PNG patch using the precomputed feathered mask."""
    ys, xs = np.where(mask[:, :, 0] > 0.004)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    rgb = np.clip(src_arr[y0:y1, x0:x1], 0, 255).astype(np.uint8)
    alpha = np.clip(mask[y0:y1, x0:x1, 0] * 255.0, 0, 255).astype(np.uint8)
    rgba = np.dstack([rgb, alpha])
    Image.fromarray(rgba, mode="RGBA").save(out_path, format="PNG")
    return {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0}


def _find_hyperframes_cmd() -> list[str]:
    """Use locally installed hyperframes binary if present, else pinned npx."""
    local_bin = shutil.which("hyperframes")
    if local_bin:
        return [local_bin]
    return ["npx", "-y", "hyperframes@0.10.87"]


def render_hyperframes_reel(
    article: Article,
    script: ReelScript,
    config: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Build a HyperFrames HTML project from audio + hyperrealistic 3D patches, render MP4, mux normalized AAC."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _find_ffmpeg()

    vcfg = config.get("video", {})
    w = int(vcfg.get("width", 1080))
    h = int(vcfg.get("height", 1920))
    fps = int(vcfg.get("hyperframes_fps", 30))
    quality = str(vcfg.get("hyperframes_quality", "looks"))
    asset_dir = ROOT_DIR / vcfg.get("hyperframes_dir", "assets/hyperrealistic")
    meta_path = asset_dir / "scene_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"HyperFrames scene metadata missing: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # Prepare HyperFrames project folder
    proj_dir = out_dir / "hf_project"
    if proj_dir.exists():
        shutil.rmtree(proj_dir)
    proj_dir.mkdir(parents=True, exist_ok=True)

    # Load 4 pixel-locked hyperrealistic frames
    ff = meta["frames"]
    arr_closed = np.asarray(Image.open(asset_dir / ff["closed"]).convert("RGB"), dtype=np.float32)
    arr_half = np.asarray(Image.open(asset_dir / ff["half"]).convert("RGB"), dtype=np.float32)
    arr_open = np.asarray(Image.open(asset_dir / ff["open"]).convert("RGB"), dtype=np.float32)
    arr_blink = np.asarray(Image.open(asset_dir / ff["blink"]).convert("RGB"), dtype=np.float32)

    # Clear baked-in horizontal orb light bar cleanly using sampled dark visor RGB
    arr_clean = _clear_baked_orb_waveform(arr_closed, meta["orb"])
    Image.fromarray(np.clip(arr_clean, 0, 255).astype(np.uint8), mode="RGB").save(
        proj_dir / "base_clean.png", format="PNG"
    )

    # Export tight feathered RGBA patches for crisp GPU-composited lip sync & eye blinks
    mm = meta["dev_mouth_mask"]
    mouth_mask = _make_ellipse_mask((w, h), float(mm["cx"]), float(mm["cy"]), float(mm["rx"]), float(mm["ry"]), float(mm.get("blur", 5.0)))
    eye_mask = _make_combined_eye_mask((w, h), list(meta["dev_eye_masks"]))

    mouth_box = _save_feathered_patch(arr_half, mouth_mask, proj_dir / "mouth_half.png")
    _save_feathered_patch(arr_open, mouth_mask, proj_dir / "mouth_open.png")
    eye_box = _save_feathered_patch(arr_blink, eye_mask, proj_dir / "eyes_blink.png")

    # Synthesize dual-voice Kokoro audio + 60fps-style smoothed RMS envelopes at target fps
    dialogue = _resolve_dialogue(article, script, config)
    master_wav, timed_turns, total_dur, dev_env, orb_env = _build_dialogue_audio(
        dialogue, script, config, ffmpeg_exe, out_dir, fps
    )

    payload = {
        "handle": config.get("brand", {}).get("handle", "@vgtechnews"),
        "displayName": config.get("brand", {}).get("display_name", "VG Tech News"),
        "source": article.source,
        "newsDate": script.published_date_ist,
        "fps": fps,
        "totalDuration": round(float(total_dur), 3),
        "meta": meta,
        "patches": {"mouth": mouth_box, "eyes": eye_box},
        "devEnv": [round(float(x), 3) for x in dev_env],
        "orbEnv": [round(float(x), 3) for x in orb_env],
        "turns": [
            {
                "index": tr.index,
                "speaker": tr.speaker,
                "text": tr.text,
                "label": tr.label,
                "camera": tr.camera,
                "card_type": tr.card_type,
                "card_data": tr.card_data,
                "start": round(tr.start, 3),
                "end": round(tr.end, 3),
                "words": [[wt, round(ws, 3), round(we, 3)] for (wt, ws, we) in tr.words],
            }
            for tr in timed_turns
        ],
    }

    html_text = TEMPLATE_PATH.read_text(encoding="utf-8")
    html_text = html_text.replace(
        'data-duration="10" data-fps="30"',
        f'data-duration="{round(float(total_dur), 3)}" data-fps="{fps}"',
    )
    fonts_src = ROOT_DIR / "fonts"
    font_weights = [
        ("PlusJakartaSans-Regular.ttf", 400),
        ("PlusJakartaSans-Medium.ttf", 500),
        ("PlusJakartaSans-Bold.ttf", 700),
        ("PlusJakartaSans-ExtraBold.ttf", 800),
    ]
    font_faces: list[str] = []
    for fname, weight in font_weights:
        fpath = fonts_src / fname
        if fpath.exists():
            fdest_dir = proj_dir / "fonts"
            fdest_dir.mkdir(exist_ok=True)
            shutil.copyfile(fpath, fdest_dir / fname)
            font_faces.append(
                f'@font-face {{ font-family: "Plus Jakarta Sans"; src: url("fonts/{fname}") format("truetype"); font-weight: {weight}; font-style: normal; font-display: block; }}'
            )
    if font_faces:
        html_text = html_text.replace(
            "<style>",
            "<style>\n  " + "\n  ".join(font_faces),
            1,
        )
        html_text = html_text.replace(
            '/*FONT_FAMILY*/ "Liberation Sans"',
            '"Plus Jakarta Sans", "Liberation Sans"',
        )
    (proj_dir / "index.html").write_text(html_text, encoding="utf-8")
    (proj_dir / "data.js").write_text(
        f"window.__HF_DATA__ = {json.dumps(payload)};\n", encoding="utf-8"
    )

    raw_video = out_dir / "hf_video_silent.mp4"
    hf_cmd = [
        *_find_hyperframes_cmd(),
        "render",
        "--composition", str(proj_dir / "index.html"),
        "--output", str(raw_video),
        "--fps", str(fps),
        "--quality", quality,
        "--no-browser-gpu",
    ]
    print(f"[hyperframes] Running: {' '.join(hf_cmd)}")
    proc = subprocess.run(hf_cmd, cwd=str(proj_dir), capture_output=True, text=True)
    if proc.returncode != 0 or not raw_video.exists():
        raise RuntimeError(
            f"HyperFrames render failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-1200:]}\nSTDERR:\n{proc.stderr[-1200:]}"
        )

    # Mux master audio with broadcast loudness normalization (-14 LUFS, 44.1kHz stereo AAC)
    out_mp4 = out_dir / "reel.mp4"
    mux_cmd = [
        ffmpeg_exe,
        "-y",
        "-i", str(raw_video),
        "-i", str(master_wav),
        "-filter_complex", "[1:a]aresample=44100,loudnorm=I=-14:TP=-1.5:LRA=9[aout]",
        "-map", "0:v:0",
        "-map", "[aout]",
        "-c:v", "copy",
        "-c:a", "aac",
        "-ar", "44100",
        "-b:a", "192k",
        "-ac", "2",
        "-movflags", "+faststart",
        "-shortest",
        str(out_mp4),
    ]
    mux = subprocess.run(mux_cmd, capture_output=True, text=True)
    if mux.returncode != 0 or not out_mp4.exists():
        raise RuntimeError(f"Audio mux failed ({mux.returncode}): {mux.stderr[-1200:]}")

    # Extract standard preview frames for CI artifact inspection
    for fname, ts in [
        ("frame_hook.png", min(total_dur * 0.1, 1.2)),
        ("frame_body.png", total_dur * 0.48),
        ("frame_outro.png", max(0.2, total_dur - 1.8)),
    ]:
        subprocess.run(
            [ffmpeg_exe, "-y", "-ss", f"{ts:.2f}", "-i", str(out_mp4), "-frames:v", "1", str(out_dir / fname)],
            capture_output=True,
        )
    if (out_dir / "frame_hook.png").exists():
        Image.open(out_dir / "frame_hook.png").convert("RGB").save(out_dir / "thumb.jpg", "JPEG", quality=90)

    elapsed = time.time() - t0
    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"[hyperframes] Rendered {out_mp4} ({size_mb:.2f} MB, {total_dur:.2f}s @ {fps}fps) in {elapsed:.1f}s")
    return out_mp4
