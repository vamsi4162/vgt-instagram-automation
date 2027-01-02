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
TEMPLATE_VIDEO_PATH = Path(__file__).resolve().parent / "template_video.html"


def _render_subclip(
    ffmpeg_exe: str,
    src_video: Path,
    t_start: float,
    src_dur: float,
    out_dur: float,
    out_path: Path,
    w: int,
    h: int,
    fps: int,
    add_headroom_px: int = 0,
) -> None:
    """Extract a single clean forward-only 1080x1920 silent subclip at exact out_dur."""
    speed_factor = out_dur / max(0.2, src_dur)
    speed_factor = max(0.68, min(1.0, speed_factor)) if out_dur > src_dur else 1.0
    vf_parts = []
    if abs(speed_factor - 1.0) > 0.01:
        vf_parts.append(f"setpts={speed_factor:.5f}*PTS")
    if add_headroom_px > 0:
        # Seamless blurred headroom extension so the glass card sits cleanly above the dev's beanie
        inner_h = h - add_headroom_px
        inner_w = int(round(w * (inner_h / h)))
        x_pad = (w - inner_w) // 2
        speed_f = f"setpts={speed_factor:.5f}*PTS," if abs(speed_factor - 1.0) > 0.01 else ""
        fc = (
            f"[0:v]{speed_f}split=2[bg][fg];"
            f"[bg]scale={w}:{h}:force_original_aspect_ratio=increase:flags=bilinear,crop={w}:{h},gblur=sigma=32,eq=brightness=-0.16[bgb];"
            f"[fg]scale={inner_w}:{inner_h}:flags=lanczos,unsharp=3:3:0.35:3:3:0.0[fgc];"
            f"[bgb][fgc]overlay={x_pad}:{add_headroom_px},fps={fps},format=yuv420p[vout]"
        )
        cmd = [
            ffmpeg_exe,
            "-y",
            "-ss", f"{t_start:.3f}",
            "-t", f"{src_dur:.3f}",
            "-i", str(src_video),
            "-an",
            "-t", f"{out_dur:.3f}",
            "-filter_complex", fc,
            "-map", "[vout]",
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "16",
            "-g", str(fps),
            "-keyint_min", str(fps),
            "-sc_threshold", "0",
            str(out_path),
        ]
    else:
        vf_parts.append(f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}")
        vf_parts.append("unsharp=3:3:0.35:3:3:0.0")
        vf_parts.append(f"fps={fps},format=yuv420p")
        cmd = [
            ffmpeg_exe,
            "-y",
            "-ss", f"{t_start:.3f}",
            "-t", f"{src_dur:.3f}",
            "-i", str(src_video),
            "-an",
            "-t", f"{out_dur:.3f}",
            "-vf", ",".join(vf_parts),
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "16",
            "-g", str(fps),
            "-keyint_min", str(fps),
            "-sc_threshold", "0",
            str(out_path),
        ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not out_path.exists():
        raise RuntimeError(f"Subclip extraction failed ({res.returncode}): {res.stderr[-800:]}")


def _build_dynamic_bg_video(
    ffmpeg_exe: str,
    src_video: Path,
    shots: dict[str, list[float]],
    timed_turns: list[Any],
    total_dur: float,
    out_mp4: Path,
    work_dir: Path,
    w: int,
    h: int,
    fps: int,
) -> Path:
    """Edit the uploaded multi-shot animated clip into a speaker-matched background MP4."""
    seg_dir = work_dir / "_bg_segs"
    if seg_dir.exists():
        shutil.rmtree(seg_dir)
    seg_dir.mkdir(parents=True, exist_ok=True)

    shot_bounds: dict[str, tuple[float, float]] = {
        k: (float(v[0]), float(v[1])) for k, v in shots.items()
    }
    clips: list[Path] = []
    cur_t = 0.0
    prev_shot = ""

    for idx, tr in enumerate(timed_turns):
        seg_end = total_dur if idx == len(timed_turns) - 1 else float(timed_turns[idx + 1].start)
        turn_dur = max(0.3, seg_end - cur_t)
        is_cta = (tr.card_type == "cta") or (idx == len(timed_turns) - 1)
        is_hook = (idx == 0)

        if is_cta and "outro" in shot_bounds:
            primary = "outro"
        elif is_hook and "wide" in shot_bounds:
            primary = "wide"
        elif tr.speaker == "orb" and "orb" in shot_bounds:
            primary = "orb"
        else:
            primary = "dev" if prev_shot == "wide" else "wide"
        if primary not in shot_bounds:
            primary = next(iter(shot_bounds.keys()))

        # Build forward-only sequence of sub-shots covering turn_dur cleanly
        remaining = turn_dur
        sub_idx = 0
        seq_order = [primary]
        for alt in ("wide", "orb", "dev", "outro"):
            if alt != primary and alt in shot_bounds:
                seq_order.append(alt)

        while remaining > 0.05:
            sname = seq_order[sub_idx % len(seq_order)]
            s0, s1 = shot_bounds[sname]
            s_avail = max(0.5, s1 - s0)
            # For CTA outro, slow gently up to ~0.7x so thumbs-up lands cleanly near end
            if is_cta and sname == "outro" and remaining <= s_avail / 0.68:
                take_out = remaining
                take_src = min(s_avail, remaining)
                # Start closer to end of outro if shorter so thumbs-up always appears
                start_offset = max(0.0, s_avail - max(take_src, s_avail * 0.72)) if remaining < s_avail else 0.0
                actual_src = s_avail - start_offset
                actual_start = s0 + start_offset
            else:
                take_out = min(remaining, s_avail)
                actual_src = take_out
                actual_start = s0

            sub_path = seg_dir / f"seg_{idx:02d}_{sub_idx:02d}_{sname}.mp4"
            _render_subclip(
                ffmpeg_exe,
                src_video,
                actual_start,
                actual_src,
                take_out,
                sub_path,
                w,
                h,
                fps,
                add_headroom_px=0,
            )
            clips.append(sub_path)
            prev_shot = sname
            remaining -= take_out
            sub_idx += 1

        cur_t = seg_end

    concat_list = seg_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in clips) + "\n",
        encoding="utf-8",
    )
    res = subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_list),
            "-c", "copy",
            str(out_mp4),
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not out_mp4.exists():
        raise RuntimeError(f"Base video concat failed ({res.returncode}): {res.stderr[-800:]}")
    return out_mp4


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


def _save_feathered_rect_patch(
    src_arr: np.ndarray,
    box: list[int],
    feather: float,
    out_path: Path,
) -> dict[str, int]:
    """Crop a rectangular RGBA patch with softly feathered interior edges (no hard border seam)."""
    h_img, w_img = src_arr.shape[:2]
    x0, y0, x1, y1 = max(0, int(box[0])), max(0, int(box[1])), min(w_img, int(box[2])), min(h_img, int(box[3]))
    pw, ph = x1 - x0, y1 - y0
    f = max(2.0, float(feather))
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    # Only feather edges that lie inside the canvas (edges flush with canvas border stay opaque)
    alpha = np.ones((ph, pw), dtype=np.float32)
    if x0 > 0:
        alpha *= np.clip(xx / f, 0.0, 1.0)
    if x1 < w_img:
        alpha *= np.clip((pw - 1 - xx) / f, 0.0, 1.0)
    if y0 > 0:
        alpha *= np.clip(yy / f, 0.0, 1.0)
    if y1 < h_img:
        alpha *= np.clip((ph - 1 - yy) / f, 0.0, 1.0)
    # Smoothstep falloff for imperceptible blending
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    rgb = np.clip(src_arr[y0:y1, x0:x1], 0, 255).astype(np.uint8)
    a_u8 = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(np.dstack([rgb, a_u8]), mode="RGBA").save(out_path, format="PNG")
    return {"x": x0, "y": y0, "w": pw, "h": ph}


# 17-state dense linear-light + real-AI viseme mouth rig indices:
# Open track (0..7): 0=closed, 1=open_25, 2=open_50, 3=open_75, 4=half, 5=half_open_33, 6=half_open_67, 7=open
# Round track (8..13): 8=round_35, 9=round_70, 10=round_o, 11=half_round_50, 12=round_open_33, 13=round_open_67
# Real AI consonant/vowel specials (14..16): 14=mbp_closed, 15=fv_bite, 16=ee_wide
_VISEME_STATE_NAMES = [
    "closed",
    "open_25",
    "open_50",
    "open_75",
    "half",
    "half_open_33",
    "half_open_67",
    "open",
    "round_35",
    "round_70",
    "round_o",
    "half_round_50",
    "round_open_33",
    "round_open_67",
    "mbp_closed",
    "fv_bite",
    "ee_wide",
]


def _linear_blend(arr_a: np.ndarray, arr_b: np.ndarray, t: float) -> np.ndarray:
    """Blend two sRGB float32 images in linear light so lips/teeth never darken mid-morph."""
    t = max(0.0, min(1.0, float(t)))
    la = np.power(np.clip(arr_a / 255.0, 0.0, 1.0), 2.2)
    lb = np.power(np.clip(arr_b / 255.0, 0.0, 1.0), 2.2)
    out = np.power(np.clip((1.0 - t) * la + t * lb, 0.0, 1.0), 1.0 / 2.2) * 255.0
    return out.astype(np.float32)


def _text_to_viseme_timeline(text: str) -> list[tuple[str, float]]:
    """Convert spoken text into (viseme_class, rel_dur) using espeak-ng IPA with grapheme fallback."""
    ipa = ""
    if shutil.which("espeak-ng") and text.strip():
        try:
            proc = subprocess.run(
                ["espeak-ng", "-v", "en-us", "-q", "--ipa", text],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if proc.returncode == 0:
                ipa = " ".join(proc.stdout.split())
        except Exception:
            ipa = ""

    seq: list[tuple[str, float]] = []
    if ipa:
        i = 0
        n = len(ipa)
        while i < n:
            ch = ipa[i]
            nxt = ipa[i + 1] if i + 1 < n else ""
            pair = ch + nxt
            if ch in ("ˈ", "ˌ", "ː", ".", "'", "-"):
                i += 1
                continue
            if ch == " ":
                seq.append(("half_soft", 0.24))
                i += 1
                continue
            if pair in ("aʊ", "oʊ"):
                seq.append(("open" if pair == "aʊ" else "round_o", 0.95))
                seq.append(("round_o", 0.85))
                i += 2
                continue
            if pair in ("aɪ", "eɪ", "ɔɪ"):
                seq.append(("round_o" if pair == "ɔɪ" else "open", 0.90))
                seq.append(("half", 0.72))
                i += 2
                continue
            if pair in ("tʃ", "dʒ"):
                seq.append(("half", 0.65))
                i += 2
                continue
            if ch in ("p", "b", "m"):
                seq.append(("closed", 0.72))
            elif ch in ("u", "ʊ", "o", "ɔ", "w"):
                seq.append(("round_o", 1.25))
            elif ch in ("ɑ", "a", "æ", "ʌ", "ɛ", "ɜ"):
                seq.append(("open", 1.30))
            elif ch in ("f", "v"):
                seq.append(("fv_bite", 0.76))
            elif ch in ("i", "ɪ", "e"):
                seq.append(("ee_wide", 1.05))
            elif ch in ("ə", "j"):
                seq.append(("half", 0.90))
            elif ch in ("θ", "ð", "s", "z", "ʃ", "ʒ"):
                seq.append(("half", 0.72))
            else:
                seq.append(("half", 0.56))
            i += 1
    else:
        for ch in text.lower():
            if ch in ("p", "b", "m"):
                seq.append(("closed", 0.70))
            elif ch in ("f", "v"):
                seq.append(("fv_bite", 0.72))
            elif ch in ("o", "u", "w"):
                seq.append(("round_o", 1.20))
            elif ch == "i":
                seq.append(("ee_wide", 1.05))
            elif ch in ("a", "e"):
                seq.append(("open", 1.25))
            elif ch == " ":
                seq.append(("half_soft", 0.22))
            elif ch.isalpha():
                seq.append(("half", 0.72))
    return seq or [("half", 1.0)]


def _build_viseme_sequence(
    timed_turns: list[Any],
    dev_env: np.ndarray,
    total_dur: float,
    fps: int,
    has_round_o: bool,
    has_mbp: bool = False,
    has_fv: bool = False,
    has_ee: bool = False,
) -> list[int]:
    """Generate smooth, zero-drift 17-state visemes by warping IPA phonemes onto real voiced energy."""
    num_frames = len(dev_env)
    target_open = np.zeros(num_frames, dtype=np.float32)
    target_round = np.zeros(num_frames, dtype=np.float32)
    bilabial_mask = np.zeros(num_frames, dtype=np.float32)
    fv_mask = np.zeros(num_frames, dtype=np.float32)
    ee_mask = np.zeros(num_frames, dtype=np.float32)

    for tr in timed_turns:
        if tr.speaker != "dev":
            continue
        tts = getattr(tr, "tts_text", None) or tr.text
        seq = _text_to_viseme_timeline(tts)
        tot_rel = sum(d for _, d in seq) or 1.0
        f0 = max(0, int(math.floor(float(tr.start) * fps)))
        f1 = min(num_frames, int(math.ceil(float(tr.end) * fps)))
        span = f1 - f0
        if span <= 1:
            continue

        # Cumulative voiced-energy warp so intra-sentence pauses freeze phoneme clock (no drift!)
        turn_env = dev_env[f0:f1].astype(np.float32)
        activity = np.maximum(0.0, turn_env - 0.065)
        activity = np.where(turn_env > 0.045, activity + 0.025, 0.0)
        cum = np.cumsum(activity)
        total_act = float(cum[-1]) if len(cum) else 0.0
        if total_act > 1e-4:
            norm_cum = cum / total_act
        else:
            norm_cum = np.linspace(0.0, 1.0, span, dtype=np.float32)

        rel_pos = 0.0
        for vcls, rel in seq:
            p0 = rel_pos / tot_rel
            rel_pos += rel
            p1 = rel_pos / tot_rel
            i0 = int(np.searchsorted(norm_cum, p0, side="left"))
            i1 = int(np.searchsorted(norm_cum, p1, side="right"))
            i0 = max(0, min(span - 1, i0))
            i1 = max(i0 + 1, min(span, i1))
            if vcls == "closed":
                target_open[f0 + i0 : f0 + i1] = 0.0
                target_round[f0 + i0 : f0 + i1] = 0.0
                bilabial_mask[f0 + i0 : f0 + i1] = 1.0
            elif vcls == "fv_bite":
                target_open[f0 + i0 : f0 + i1] = 0.36
                target_round[f0 + i0 : f0 + i1] = 0.0
                fv_mask[f0 + i0 : f0 + i1] = 1.0
            elif vcls == "ee_wide":
                target_open[f0 + i0 : f0 + i1] = 0.62
                target_round[f0 + i0 : f0 + i1] = 0.0
                ee_mask[f0 + i0 : f0 + i1] = 1.0
            elif vcls == "round_o" and has_round_o:
                target_open[f0 + i0 : f0 + i1] = 0.56
                target_round[f0 + i0 : f0 + i1] = 1.0
            elif vcls == "open":
                target_open[f0 + i0 : f0 + i1] = 1.0
                target_round[f0 + i0 : f0 + i1] = 0.0
            elif vcls == "half_soft":
                target_open[f0 + i0 : f0 + i1] = 0.28
                target_round[f0 + i0 : f0 + i1] = 0.0
            else:
                target_open[f0 + i0 : f0 + i1] = 0.56
                target_round[f0 + i0 : f0 + i1] = 0.0

    # Combine energy-warped phoneme target with real RMS loudness so silence & dips close naturally
    raw_open = np.zeros(num_frames, dtype=np.float32)
    raw_round = np.zeros(num_frames, dtype=np.float32)
    for fi in range(num_frames):
        e = float(dev_env[fi])
        if e < 0.08:
            raw_open[fi] = 0.0
            raw_round[fi] = 0.0
            continue
        loud = min(1.0, max(0.0, (e - 0.08) / 0.60))
        if bilabial_mask[fi] > 0.5:
            raw_open[fi] = 0.05 * loud
            raw_round[fi] = 0.0
        else:
            raw_open[fi] = loud * (0.42 + 0.58 * float(target_open[fi]))
            raw_round[fi] = float(target_round[fi]) * min(1.0, loud * 1.15)

    # Human-paced 60 fps exponential smoothing (time constants: open ~65ms, close ~85ms, round ~80ms)
    dt = 1.0 / max(1.0, float(fps))
    a_open = 1.0 - math.exp(-dt / 0.065)
    a_close = 1.0 - math.exp(-dt / 0.085)
    a_round = 1.0 - math.exp(-dt / 0.080)

    sm_open = np.zeros(num_frames, dtype=np.float32)
    sm_round = np.zeros(num_frames, dtype=np.float32)
    po = 0.0
    pr = 0.0
    for fi in range(num_frames):
        to = float(raw_open[fi])
        po = po + (a_open if to > po else a_close) * (to - po)
        tr_v = float(raw_round[fi])
        pr = pr + a_round * (tr_v - pr)
        if float(dev_env[fi]) < 0.045:
            po *= 0.72
            pr *= 0.72
        sm_open[fi] = po
        sm_round[fi] = pr

    if num_frames >= 3:
        k = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        sm_open = np.convolve(sm_open, k, mode="same")
        sm_round = np.convolve(sm_round, k, mode="same")

    # Map continuous (open, round) + real AI consonant/vowel specials -> 17 crisp states
    states: list[int] = []
    prev_state = 0
    for fi in range(num_frames):
        e = float(dev_env[fi])
        o = float(sm_open[fi])
        r = float(sm_round[fi])
        if o < 0.055 and e < 0.06:
            st = 0
        elif has_mbp and bilabial_mask[fi] > 0.5 and o < 0.26:
            st = 14  # real M/B/P pressed lips
        elif has_fv and fv_mask[fi] > 0.5 and 0.10 <= o <= 0.58:
            st = 15  # real F/V lower-lip tuck
        elif has_round_o and (r > 0.44 or (prev_state in (8, 9, 10, 11, 12, 13) and r > 0.34)):
            if o < 0.14:
                st = 14 if has_mbp and bilabial_mask[fi] > 0.5 else 0
            elif o < 0.32:
                st = 8
            elif o < 0.48:
                st = 11 if r < 0.62 else 9
            elif o < 0.68:
                st = 10
            elif o < 0.84:
                st = 12
            else:
                st = 13
        elif has_ee and ee_mask[fi] > 0.5 and 0.34 <= o <= 0.74:
            st = 16  # real EE wide vowel
        else:
            if o < 0.09:
                st = 0
            elif o < 0.21:
                st = 1
            elif o < 0.33:
                st = 2
            elif o < 0.46:
                st = 3
            elif o < 0.59:
                st = 4
            elif o < 0.72:
                st = 5
            elif o < 0.85:
                st = 6
            else:
                st = 7
        states.append(st)
        prev_state = st

    # Suppress single-frame micro-flicker (replace isolated A-B-A blips with A)
    for fi in range(1, num_frames - 1):
        if states[fi] != states[fi - 1] and states[fi - 1] == states[fi + 1]:
            states[fi] = states[fi - 1]
    return states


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
    """Build a HyperFrames HTML project (animated base video OR still-patch mode), render MP4, mux normalized AAC."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _find_ffmpeg()

    vcfg = config.get("video", {})
    w = int(vcfg.get("width", 1080))
    h = int(vcfg.get("height", 1920))
    fps = int(vcfg.get("hyperframes_fps", 30))
    quality = str(vcfg.get("hyperframes_quality", "looks"))

    # Prepare HyperFrames project folder
    proj_dir = out_dir / "hf_project"
    if proj_dir.exists():
        shutil.rmtree(proj_dir)
    proj_dir.mkdir(parents=True, exist_ok=True)

    # Synthesize dual-voice Kokoro audio + smoothed RMS envelopes
    dialogue = _resolve_dialogue(article, script, config)
    master_wav, timed_turns, total_dur, dev_env, orb_env = _build_dialogue_audio(
        dialogue, script, config, ffmpeg_exe, out_dir, fps
    )

    base_video_cfg = str(vcfg.get("hyperframes_base_video", "")).strip()
    base_video_path = (ROOT_DIR / base_video_cfg) if base_video_cfg else None
    video_mode = bool(base_video_path and base_video_path.exists())

    if video_mode and base_video_path is not None:
        shots = vcfg.get("hyperframes_shots") or {
            "dev": [0.0, 3.85],
            "orb": [5.0, 9.95],
            "wide": [11.2, 19.85],
            "outro": [23.3, 29.85],
        }
        print(f"[hyperframes] Video mode using {base_video_path.name} ({len(shots)} shots)")
        _build_dynamic_bg_video(
            ffmpeg_exe=ffmpeg_exe,
            src_video=base_video_path,
            shots=shots,
            timed_turns=timed_turns,
            total_dur=float(total_dur),
            out_mp4=proj_dir / "base_reel_bg.mp4",
            work_dir=out_dir,
            w=w,
            h=h,
            fps=fps,
        )
        payload: dict[str, Any] = {
            "handle": config.get("brand", {}).get("handle", "@vgtechnews"),
            "displayName": config.get("brand", {}).get("display_name", "VG Tech News"),
            "source": article.source,
            "newsDate": script.published_date_ist,
            "fps": fps,
            "totalDuration": round(float(total_dur), 3),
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
        chosen_template = TEMPLATE_VIDEO_PATH
    else:
        asset_dir = ROOT_DIR / vcfg.get("hyperframes_dir", "assets/hyperrealistic")
        meta_path = asset_dir / "scene_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"HyperFrames scene metadata missing: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        ff = meta["frames"]
        arr_closed = np.asarray(Image.open(asset_dir / ff["closed"]).convert("RGB"), dtype=np.float32)
        arr_half = np.asarray(Image.open(asset_dir / ff["half"]).convert("RGB"), dtype=np.float32)
        arr_open = np.asarray(Image.open(asset_dir / ff["open"]).convert("RGB"), dtype=np.float32)
        arr_blink = np.asarray(Image.open(asset_dir / ff["blink"]).convert("RGB"), dtype=np.float32)

        arr_clean = _clear_baked_orb_waveform(arr_closed, meta["orb"])
        Image.fromarray(np.clip(arr_clean, 0, 255).astype(np.uint8), mode="RGB").save(
            proj_dir / "base_clean.png", format="PNG"
        )

        mm = meta["dev_mouth_mask"]
        mouth_mask = _make_ellipse_mask((w, h), float(mm["cx"]), float(mm["cy"]), float(mm["rx"]), float(mm["ry"]), float(mm.get("blur", 5.0)))
        eye_mask = _make_combined_eye_mask((w, h), list(meta["dev_eye_masks"]))

        mouth_box = _save_feathered_patch(arr_half, mouth_mask, proj_dir / "mouth_half.png")
        _save_feathered_patch(_linear_blend(arr_closed, arr_half, 0.25), mouth_mask, proj_dir / "mouth_open_25.png")
        _save_feathered_patch(_linear_blend(arr_closed, arr_half, 0.50), mouth_mask, proj_dir / "mouth_open_50.png")
        _save_feathered_patch(_linear_blend(arr_closed, arr_half, 0.75), mouth_mask, proj_dir / "mouth_open_75.png")
        _save_feathered_patch(_linear_blend(arr_half, arr_open, 0.33), mouth_mask, proj_dir / "mouth_half_open_33.png")
        _save_feathered_patch(_linear_blend(arr_half, arr_open, 0.67), mouth_mask, proj_dir / "mouth_half_open_67.png")
        _save_feathered_patch(arr_open, mouth_mask, proj_dir / "mouth_open.png")
        has_round_o = "round_o" in ff and (asset_dir / ff["round_o"]).exists()
        mouth_states: dict[str, str] = {
            "1": "mouth_open_25.png",
            "2": "mouth_open_50.png",
            "3": "mouth_open_75.png",
            "4": "mouth_half.png",
            "5": "mouth_half_open_33.png",
            "6": "mouth_half_open_67.png",
            "7": "mouth_open.png",
        }
        if has_round_o:
            arr_round_o = np.asarray(Image.open(asset_dir / ff["round_o"]).convert("RGB"), dtype=np.float32)
            _save_feathered_patch(_linear_blend(arr_closed, arr_round_o, 0.35), mouth_mask, proj_dir / "mouth_round_35.png")
            _save_feathered_patch(_linear_blend(arr_closed, arr_round_o, 0.70), mouth_mask, proj_dir / "mouth_round_70.png")
            _save_feathered_patch(arr_round_o, mouth_mask, proj_dir / "mouth_round_o.png")
            _save_feathered_patch(_linear_blend(arr_half, arr_round_o, 0.50), mouth_mask, proj_dir / "mouth_half_round_50.png")
            _save_feathered_patch(_linear_blend(arr_round_o, arr_open, 0.33), mouth_mask, proj_dir / "mouth_round_open_33.png")
            _save_feathered_patch(_linear_blend(arr_round_o, arr_open, 0.67), mouth_mask, proj_dir / "mouth_round_open_67.png")
            mouth_states["8"] = "mouth_round_35.png"
            mouth_states["9"] = "mouth_round_70.png"
            mouth_states["10"] = "mouth_round_o.png"
            mouth_states["11"] = "mouth_half_round_50.png"
            mouth_states["12"] = "mouth_round_open_33.png"
            mouth_states["13"] = "mouth_round_open_67.png"
        has_mbp = "mbp_closed" in ff and (asset_dir / ff["mbp_closed"]).exists()
        if has_mbp:
            arr_mbp = np.asarray(Image.open(asset_dir / ff["mbp_closed"]).convert("RGB"), dtype=np.float32)
            _save_feathered_patch(arr_mbp, mouth_mask, proj_dir / "mouth_mbp_closed.png")
            mouth_states["14"] = "mouth_mbp_closed.png"
        has_fv = "fv_bite" in ff and (asset_dir / ff["fv_bite"]).exists()
        if has_fv:
            arr_fv = np.asarray(Image.open(asset_dir / ff["fv_bite"]).convert("RGB"), dtype=np.float32)
            _save_feathered_patch(arr_fv, mouth_mask, proj_dir / "mouth_fv_bite.png")
            mouth_states["15"] = "mouth_fv_bite.png"
        has_ee = "ee_wide" in ff and (asset_dir / ff["ee_wide"]).exists()
        if has_ee:
            arr_ee = np.asarray(Image.open(asset_dir / ff["ee_wide"]).convert("RGB"), dtype=np.float32)
            _save_feathered_patch(arr_ee, mouth_mask, proj_dir / "mouth_ee_wide.png")
            mouth_states["16"] = "mouth_ee_wide.png"

        visemes = _build_viseme_sequence(
            timed_turns,
            dev_env,
            float(total_dur),
            fps,
            has_round_o,
            has_mbp=has_mbp,
            has_fv=has_fv,
            has_ee=has_ee,
        )
        eye_box = _save_feathered_patch(arr_blink, eye_mask, proj_dir / "eyes_blink.png")

        brow_box: dict[str, Any] | None = None
        if "brow_ask" in ff and (asset_dir / ff["brow_ask"]).exists() and meta.get("dev_brow_mask"):
            bm = meta["dev_brow_mask"]
            brow_mask = _make_ellipse_mask((w, h), float(bm["cx"]), float(bm["cy"]), float(bm["rx"]), float(bm["ry"]), float(bm.get("blur", 10.0)))
            arr_brow = np.asarray(Image.open(asset_dir / ff["brow_ask"]).convert("RGB"), dtype=np.float32)
            b_rect = _save_feathered_patch(arr_brow, brow_mask, proj_dir / "eyes_brow_ask.png")
            brow_box = {**b_rect, "src": "eyes_brow_ask.png"}

        # Export independent feathered Dev hand/body pose patches
        dev_pose_boxes: dict[str, dict[str, Any]] = {}
        for pname, pspec in (meta.get("dev_poses") or {}).items():
            fname = ff.get(pname)
            if fname and (asset_dir / fname).exists():
                p_arr = np.asarray(Image.open(asset_dir / fname).convert("RGB"), dtype=np.float32)
                p_out = proj_dir / f"dev_pose_{pname}.png"
                p_box = _save_feathered_rect_patch(p_arr, pspec["box"], float(pspec.get("feather", 22.0)), p_out)
                dev_pose_boxes[pname] = {**p_box, "src": p_out.name}

        # Export independent feathered Orb expression/pose patches (baked mouth bars pre-cleared!)
        orb_pose_boxes: dict[str, dict[str, Any]] = {}
        for pname, pspec in ((meta.get("orb") or {}).get("poses") or {}).items():
            frame_key = f"orb_{pname}"
            fname = ff.get(frame_key)
            if fname and (asset_dir / fname).exists():
                o_arr = np.asarray(Image.open(asset_dir / fname).convert("RGB"), dtype=np.float32)
                o_clean = _clear_baked_orb_waveform(o_arr, pspec)
                o_out = proj_dir / f"orb_pose_{pname}.png"
                o_box = _save_feathered_rect_patch(o_clean, pspec["box"], float(pspec.get("feather", 22.0)), o_out)
                orb_pose_boxes[pname] = {
                    **o_box,
                    "src": o_out.name,
                    "waveform_center": pspec.get("waveform_center", meta["orb"]["waveform_center"]),
                }

        payload = {
            "handle": config.get("brand", {}).get("handle", "@vgtechnews"),
            "displayName": config.get("brand", {}).get("display_name", "VG Tech News"),
            "source": article.source,
            "newsDate": script.published_date_ist,
            "fps": fps,
            "totalDuration": round(float(total_dur), 3),
            "meta": meta,
            "patches": {
                "mouth": mouth_box,
                "mouthStates": mouth_states,
                "eyes": eye_box,
                "browAsk": brow_box,
                "hasRoundO": has_round_o,
                "devPoses": dev_pose_boxes,
                "orbPoses": orb_pose_boxes,
            },
            "devEnv": [round(float(x), 3) for x in dev_env],
            "orbEnv": [round(float(x), 3) for x in orb_env],
            "visemes": visemes,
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
        chosen_template = TEMPLATE_PATH

    html_text = chosen_template.read_text(encoding="utf-8")
    html_text = html_text.replace(
        'data-duration="10" data-fps="30"',
        f'data-duration="{round(float(total_dur), 3)}" data-fps="{fps}"',
    )
    html_text = html_text.replace(
        'data-start="0" data-duration="10"',
        f'data-start="0" data-duration="{round(float(total_dur), 3)}"',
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
