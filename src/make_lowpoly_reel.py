"""60 fps Low-Poly 3D Dev + Bujji/Jarvis Orb vertical Reel renderer.

Implements:
- Pixel-locked 4-frame compositing (CLOSED / HALF / OPEN mouth + BLINK eyes)
  via tight feathered masks (zero smear/blur, zero skin stretching).
- Per-speaker RMS voice envelopes at 60 fps with asymmetric smoothing
  (attack=0.20, release=0.11) + 5-tap moving average.
- Independent smoothstep Dev eye blinks (~0.28s every ~3.8s) behind glasses.
- Orb baked-in static waveform erasure with sampled dark visor glass RGB,
  live centered 9-bar glowing cyan audio-reactive waveform (settling to a calm
  flat cyan line when quiet), and smooth eased oval-eye blinks every ~3.5s.
- Zero audio-driven camera bob; sub-pixel floating-point bicubic EXTENT zooms
  only (wide 1.00->1.025, dev 1.48->1.52, orb 1.56->1.60).
- Floating dark macOS-style cards in the upper third (hero, grid, checklist,
  verify, cta + Bookmarked badge) using the exact dark slate/teal/cyan palette.
- Centered crisp serif subtitles (~41 px) with soft black drop shadow.
"""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from fetch_news import Article
from make_reel import (
    _allocate_word_timings,
    _build_ambient_bed,
    _decode_to_float_mono,
    _find_ffmpeg,
    _hex_to_rgb,
    _init_kokoro,
    _write_wav_int16,
)
from script_writer import ReelScript, build_default_dialogue_from_segments

ROOT_DIR = Path(__file__).resolve().parent.parent
FONTS_DIR = ROOT_DIR / "fonts"

DEFAULT_PALETTE = {
    "card": "#12161c",
    "inset": "#0c0f15",
    "border": "#3a4852",
    "teal": "#2dd4bf",
    "cyan": "#98f5fa",
    "amber": "#f59e0b",
    "green": "#22c55e",
    "purple": "#818cf8",
    "text": "#f8f5ee",
    "muted": "#b6bec6",
}


@dataclass
class TimedTurn:
    index: int
    speaker: str  # "dev" | "orb"
    text: str
    tts_text: str
    label: str
    camera: str  # "wide" | "dev" | "orb"
    card_type: str  # "hero" | "grid" | "checklist" | "verify" | "cta"
    card_data: dict[str, Any]
    start: float
    end: float
    words: list[tuple[str, float, float]]


# ---------------------------------------------------------------------------
# Typography helpers (crisp sans for macOS cards, crisp serif for subtitles)
# ---------------------------------------------------------------------------

def _load_sans(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = {
        "extrabold": [
            str(FONTS_DIR / "PlusJakartaSans-ExtraBold.ttf"),
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ],
        "bold": [
            str(FONTS_DIR / "PlusJakartaSans-Bold.ttf"),
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ],
        "medium": [
            str(FONTS_DIR / "PlusJakartaSans-Medium.ttf"),
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ],
        "regular": [
            str(FONTS_DIR / "PlusJakartaSans-Regular.ttf"),
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ],
    }
    for path in candidates.get(weight, candidates["regular"]):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _load_serif(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
            "C:/Windows/Fonts/georgia.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return _load_sans(size, weight="bold" if bold else "regular")


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
    max_lines: int | None = None,
) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        bbox = draw.textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
            if max_lines and len(lines) >= max_lines:
                break
    if current and (not max_lines or len(lines) < max_lines):
        lines.append(current)
    elif current and max_lines and len(lines) == max_lines:
        last = lines[-1]
        while last and draw.textbbox((0, 0), last + "…", font=font)[2] > max_width:
            last = last.rsplit(" ", 1)[0] if " " in last else last[:-1]
        lines[-1] = (last.rstrip(".,;:- ") + "…") if last else "…"
    return lines


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


# ---------------------------------------------------------------------------
# Two-speaker TTS & 60 fps asymmetric RMS envelope
# ---------------------------------------------------------------------------

async def _edge_save_voice(text: str, voice: str, rate: str, out_mp3: Path) -> None:
    import edge_tts  # type: ignore

    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    await communicate.save(str(out_mp3))


def _apply_tts_pronunciations(text: str) -> str:
    """Replace names/terms that English TTS phonemizers mispronounce."""
    import re

    # Kokoro/espeak-ng pronounces "Bujji" as /bˈʌdʒi/ ("BUDG-ee"); "Booji" -> /bˈuːdʒi/ ("BOO-jee")
    return re.sub(r"\bbujji\b", "Booji", text, flags=re.IGNORECASE)


def _synthesize_speaker_turn(
    text: str,
    idx: int,
    speaker: str,
    config: dict[str, Any],
    kokoro: Any | None,
    ffmpeg_exe: str,
    out_dir: Path,
    sr: int = 24000,
) -> np.ndarray:
    text = _apply_tts_pronunciations(text)
    vcfg = config.get("video", {})
    if speaker == "orb":
        k_voice = vcfg.get("orb_voice", "af_heart")
        k_speed = float(vcfg.get("orb_speed", 1.16))
        e_voice = vcfg.get("orb_edge_voice", "en-US-AriaNeural")
        e_rate = "+8%"
    else:
        k_voice = vcfg.get("dev_voice", "am_puck")
        k_speed = float(vcfg.get("dev_speed", 1.15))
        e_voice = vcfg.get("dev_edge_voice", "en-US-BrianNeural")
        e_rate = "+8%"

    if kokoro is not None:
        try:
            samples, k_sr = kokoro.create(text, voice=k_voice, speed=k_speed, lang="en-us")
            arr = np.asarray(samples, dtype=np.float32).reshape(-1)
            if k_sr != sr and len(arr) > 0:
                import soundfile as sf  # type: ignore

                tmp_in = out_dir / f"lp_seg_{idx}_{speaker}_raw.wav"
                sf.write(str(tmp_in), arr, k_sr)
                arr = _decode_to_float_mono(ffmpeg_exe, tmp_in, sr=sr)
            if len(arr) > int(sr * 0.2):
                return arr
        except Exception as exc:
            print(f"[lowpoly-tts] Kokoro ({k_voice}) failed on turn {idx} ({exc}); trying edge-tts.")

    # Backup 1: edge-tts (distinct neural voices for Dev vs Orb)
    try:
        mp3_path = out_dir / f"lp_seg_{idx}_{speaker}_edge.mp3"
        asyncio.run(_edge_save_voice(text, e_voice, e_rate, mp3_path))
        arr = _decode_to_float_mono(ffmpeg_exe, mp3_path, sr=sr)
        if len(arr) > int(sr * 0.2):
            return arr
    except Exception as exc:
        print(f"[lowpoly-tts] edge-tts ({e_voice}) failed on turn {idx} ({exc}); trying gTTS.")

    # Backup 2: gTTS (slight pitch distinction via tld)
    try:
        from gtts import gTTS  # type: ignore

        mp3_path = out_dir / f"lp_seg_{idx}_{speaker}.mp3"
        tld = "co.uk" if speaker == "orb" else "com"
        gTTS(text=text, lang="en", tld=tld, slow=False).save(str(mp3_path))
        arr = _decode_to_float_mono(ffmpeg_exe, mp3_path, sr=sr)
        if len(arr) > int(sr * 0.2):
            return arr
    except Exception as exc:
        print(f"[lowpoly-tts] gTTS failed on turn {idx} ({exc}).")

    raise RuntimeError(f"All TTS engines failed on turn {idx} ({speaker}): {text[:60]}")


def _apply_pitch_shift(
    samples: np.ndarray,
    semitones: float,
    ffmpeg_exe: str,
    out_dir: Path,
    tag: str,
    sr: int = 24000,
) -> np.ndarray:
    """Shift pitch slightly (duration-preserving via asetrate + aresample + atempo)."""
    if abs(semitones) < 0.05 or len(samples) < int(sr * 0.15):
        return samples
    ratio = float(2.0 ** (semitones / 12.0))
    # Clamp atempo chain cleanly (ratio is ~0.5..2.0 for normal voice adjustments)
    in_wav = out_dir / f"lp_pitch_in_{tag}.wav"
    out_wav = out_dir / f"lp_pitch_out_{tag}.wav"
    _write_wav_int16(in_wav, samples, sr)
    af = f"asetrate={int(round(sr * ratio))},aresample={sr},atempo={1.0 / ratio:.6f}"
    res = subprocess.run(
        [ffmpeg_exe, "-y", "-i", str(in_wav), "-af", af, "-ar", str(sr), "-ac", "1", str(out_wav)],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not out_wav.exists():
        print(f"[lowpoly-tts] pitch shift skipped ({res.returncode}): {res.stderr[-200:]}")
        return samples
    shifted = _decode_to_float_mono(ffmpeg_exe, out_wav, sr=sr)
    return shifted if len(shifted) > int(sr * 0.15) else samples


def _compute_smooth_envelope(
    track: np.ndarray,
    sr: int,
    fps: int,
    num_frames: int,
    attack: float = 0.20,
    release: float = 0.11,
) -> np.ndarray:
    """Compute normalized RMS envelope with asymmetric smoothing + 5-tap moving average."""
    hop = max(1, sr // fps)
    rms = np.zeros(num_frames, dtype=np.float32)
    for fi in range(num_frames):
        s0 = fi * hop
        s1 = min(len(track), s0 + hop)
        if s1 > s0:
            rms[fi] = float(np.sqrt(np.mean(track[s0:s1] ** 2)))

    nonzero = rms[rms > 1e-4]
    ref = float(np.percentile(nonzero, 94)) if len(nonzero) > 10 else float(np.max(rms) or 1.0)
    if ref > 1e-6:
        rms = np.clip(rms / ref, 0.0, 1.0)

    # Asymmetric exponential smoothing (fast attack, gentle release)
    env = np.zeros_like(rms)
    prev = 0.0
    for fi in range(num_frames):
        x = float(rms[fi])
        coeff = attack if x > prev else release
        prev = prev + coeff * (x - prev)
        env[fi] = prev

    # 5-tap moving average for natural speaking cadence
    if num_frames >= 5:
        kernel = np.ones(5, dtype=np.float32) / 5.0
        env = np.convolve(env, kernel, mode="same")
    return np.clip(env, 0.0, 1.0)


def _resolve_dialogue(article: Article, script: ReelScript, config: dict[str, Any]) -> list[dict[str, Any]]:
    if getattr(script, "dialogue", None) and isinstance(script.dialogue, list) and len(script.dialogue) > 0:
        return script.dialogue
    return build_default_dialogue_from_segments(
        headline=script.headline or article.title,
        segments=script.segments,
        fact_labels=script.fact_labels,
        source=article.source,
        category=article.category,
        region=article.region,
        published_date_ist=script.published_date_ist,
        handle=config.get("brand", {}).get("handle", "@vgtechnews"),
        display_name=config.get("brand", {}).get("display_name", "VG Tech News"),
        tts_segments=getattr(script, "tts_segments", None),
    )


def _build_dialogue_audio(
    dialogue: list[dict[str, Any]],
    script: ReelScript,
    config: dict[str, Any],
    ffmpeg_exe: str,
    out_dir: Path,
    fps: int,
) -> tuple[Path, list[TimedTurn], float, np.ndarray, np.ndarray]:
    """Synthesize two-speaker audio tracks and compute independent 60 fps RMS envelopes."""
    sr = 24000
    kokoro = _init_kokoro()
    lead_pad = int(sr * 0.35)
    inter_pause = int(sr * 0.38)
    outro_tail = int(sr * 1.45)
    dev_pitch = float(config.get("video", {}).get("dev_pitch_semitones", 0.0))

    dev_chunks: list[np.ndarray] = [np.zeros(lead_pad, dtype=np.float32)]
    orb_chunks: list[np.ndarray] = [np.zeros(lead_pad, dtype=np.float32)]
    cursor = lead_pad
    timed_turns: list[TimedTurn] = []

    for i, turn in enumerate(dialogue):
        speaker = "orb" if str(turn.get("speaker", "dev")).lower() == "orb" else "dev"
        text = str(turn.get("text", "")).strip()
        tts_text = str(turn.get("tts_text", "") or text).strip()
        seg_samples = _synthesize_speaker_turn(
            tts_text, i, speaker, config, kokoro, ffmpeg_exe, out_dir, sr=sr
        )
        if speaker == "dev" and abs(dev_pitch) >= 0.05:
            seg_samples = _apply_pitch_shift(
                seg_samples, dev_pitch, ffmpeg_exe, out_dir, f"{i}_dev", sr=sr
            )
        peak = float(np.max(np.abs(seg_samples))) or 1.0
        seg_samples = (seg_samples / peak) * 0.88
        silence = np.zeros(len(seg_samples), dtype=np.float32)

        start_s = cursor / float(sr)
        if speaker == "dev":
            dev_chunks.append(seg_samples)
            orb_chunks.append(silence)
        else:
            dev_chunks.append(silence)
            orb_chunks.append(seg_samples)
        cursor += len(seg_samples)
        end_s = cursor / float(sr)

        timed_turns.append(
            TimedTurn(
                index=i,
                speaker=speaker,
                text=text,
                tts_text=tts_text,
                label=str(turn.get("label", "UPDATE")).upper()[:24],
                camera=str(turn.get("camera", "wide")).lower(),
                card_type=str(turn.get("card_type", "hero")).lower(),
                card_data=dict(turn.get("card_data") or {}),
                start=start_s,
                end=end_s,
                words=_allocate_word_timings(text, start_s, end_s),
            )
        )
        if i < len(dialogue) - 1:
            gap = np.zeros(inter_pause, dtype=np.float32)
            dev_chunks.append(gap)
            orb_chunks.append(gap)
            cursor += inter_pause

    tail = np.zeros(outro_tail, dtype=np.float32)
    dev_chunks.append(tail)
    orb_chunks.append(tail)

    dev_track = np.concatenate(dev_chunks)
    orb_track = np.concatenate(orb_chunks)
    voice_track = np.clip(dev_track + orb_track, -1.0, 1.0)
    total_dur = len(voice_track) / float(sr)
    num_frames = int(math.ceil(total_dur * fps))

    _write_wav_int16(out_dir / "voiceover.wav", voice_track, sr)
    ambient = _build_ambient_bed(
        len(voice_track),
        sr,
        ffmpeg_exe=ffmpeg_exe,
        mood=getattr(script, "music_mood", "tech") or "tech",
    )
    # Keep ambient bed gentle under crisp two-speaker dialogue
    master = voice_track + ambient * 0.55
    master_wav = out_dir / "master_audio.wav"
    _write_wav_int16(master_wav, master, sr)

    dev_env = _compute_smooth_envelope(dev_track, sr, fps, num_frames, attack=0.20, release=0.11)
    orb_env = _compute_smooth_envelope(orb_track, sr, fps, num_frames, attack=0.20, release=0.11)
    # Strictly gate each speaker's envelope so moving-average smoothing never bleeds across turns
    dev_gate = np.zeros(num_frames, dtype=np.float32)
    orb_gate = np.zeros(num_frames, dtype=np.float32)
    for tr in timed_turns:
        f0 = max(0, int(math.floor(tr.start * fps)))
        f1 = min(num_frames, int(math.ceil(tr.end * fps)))
        if tr.speaker == "dev":
            dev_gate[f0:f1] = 1.0
        else:
            orb_gate[f0:f1] = 1.0
    dev_env = dev_env * dev_gate
    orb_env = orb_env * orb_gate
    print(
        f"[lowpoly-tts] Built {len(timed_turns)} dialogue turns "
        f"({'Kokoro' if kokoro else 'backup TTS'}, dev_pitch={dev_pitch:+.1f}st) | "
        f"total={total_dur:.2f}s | frames={num_frames} @ {fps}fps"
    )
    return master_wav, timed_turns, total_dur, dev_env, orb_env


# ---------------------------------------------------------------------------
# Masking & Orb visor pre-processing
# ---------------------------------------------------------------------------

def _make_ellipse_mask(
    size: tuple[int, int],
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    blur: float,
) -> np.ndarray:
    mask = Image.new("L", size, 0)
    d = ImageDraw.Draw(mask)
    d.ellipse([(cx - rx, cy - ry), (cx + rx, cy + ry)], fill=255)
    if blur > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=blur))
    return (np.asarray(mask, dtype=np.float32) / 255.0)[..., None]


def _make_combined_eye_mask(
    size: tuple[int, int],
    eye_specs: list[dict[str, Any]],
) -> np.ndarray:
    acc = np.zeros((size[1], size[0], 1), dtype=np.float32)
    for spec in eye_specs:
        m = _make_ellipse_mask(
            size,
            float(spec["cx"]),
            float(spec["cy"]),
            float(spec["rx"]),
            float(spec["ry"]),
            float(spec.get("blur", 3.0)),
        )
        acc = np.maximum(acc, m)
    return np.clip(acc, 0.0, 1.0)


def _clear_baked_orb_waveform(base_arr: np.ndarray, orb_meta: dict[str, Any]) -> np.ndarray:
    """Erase baked-in static waveform using sampled dark visor glass RGB blended smoothly."""
    arr = base_arr.copy()
    x0, y0, x1, y1 = [int(v) for v in orb_meta["waveform_clear_box"]]
    glass_rgb = np.asarray(orb_meta.get("visor_glass_rgb", [22, 31, 34]), dtype=np.float32)

    h, w, _ = arr.shape
    x0 = max(2, x0)
    y0 = max(2, y0)
    x1 = min(w - 3, x1)
    y1 = min(h - 3, y1)

    # Row-wise linear interpolation between left and right adjacent dark visor columns
    left_edge = arr[y0:y1, x0 - 4 : x0].mean(axis=1, keepdims=True)
    right_edge = arr[y0:y1, x1 : x1 + 4].mean(axis=1, keepdims=True)
    span_w = max(1, x1 - x0)
    t = np.linspace(0.0, 1.0, span_w, dtype=np.float32)[None, :, None]
    interp_patch = left_edge * (1.0 - t) + right_edge * t
    # Anchor subtly toward sampled dark visor glass RGB so cyan bloom never leaks in
    patch = 0.65 * interp_patch + 0.35 * glass_rgb[None, None, :]

    # Feathered patch edge so clearing is invisible on the curved glass
    feather = Image.new("L", (span_w, y1 - y0), 0)
    ImageDraw.Draw(feather).rounded_rectangle(
        [(2, 2), (span_w - 3, (y1 - y0) - 3)], radius=8, fill=255
    )
    feather = feather.filter(ImageFilter.GaussianBlur(radius=3.5))
    alpha = (np.asarray(feather, dtype=np.float32) / 255.0)[..., None]

    arr[y0:y1, x0:x1] = arr[y0:y1, x0:x1] * (1.0 - alpha) + patch * alpha
    return arr


def _draw_orb_live_features(
    canvas: Image.Image,
    orb_meta: dict[str, Any],
    orb_env: float,
    t: float,
    cyan_rgb: tuple[int, int, int],
    teal_rgb: tuple[int, int, int],
) -> None:
    """Draw centered 9-bar glowing cyan audio-reactive waveform + smooth oval-eye blinks (ROI-only)."""
    w, h = canvas.size
    vx0, vy0, vx1, vy1 = max(0, 620), max(0, 900), min(w, 830), min(h, 1060)
    patch = canvas.crop((vx0, vy0, vx1, vy1)).convert("RGBA")
    glass_rgb = tuple(int(c) for c in orb_meta.get("visor_glass_rgb", [22, 31, 34]))

    # 1) Smooth eased oval-eye blinks every ~3.5 s (duration ~0.26 s)
    blink_period = 3.5
    blink_dur = 0.26
    bp = (t + 1.1) % blink_period
    blink_amt = 0.0
    if bp < blink_dur:
        u = bp / blink_dur
        if u < 0.40:
            blink_amt = _smoothstep(u / 0.40)
        elif u < 0.56:
            blink_amt = 1.0
        else:
            blink_amt = 1.0 - _smoothstep((u - 0.56) / 0.44)

    if blink_amt > 0.01:
        erase_layer = Image.new("RGBA", patch.size, (0, 0, 0, 0))
        ed = ImageDraw.Draw(erase_layer, "RGBA")
        eye_layer = Image.new("RGBA", patch.size, (0, 0, 0, 0))
        ld = ImageDraw.Draw(eye_layer, "RGBA")
        for eye in orb_meta.get("eyes", []):
            ex = float(eye["cx"]) - vx0
            ey = float(eye["cy"]) - vy0
            rx = float(eye["rx"])
            ry = float(eye["ry"])
            ed.ellipse([(ex - rx - 7, ey - ry - 7), (ex + rx + 7, ey + ry + 7)], fill=(*glass_rgb, 255))
            squish = max(0.08, 1.0 - blink_amt * 0.92)
            cur_ry = max(2.2, (ry - 3.5) * squish)
            cur_rx = rx - 3.5 + blink_amt * 2.5
            ld.ellipse(
                [(ex - cur_rx - 3, ey - cur_ry - 2), (ex + cur_rx + 3, ey + cur_ry + 2)],
                fill=(*teal_rgb, int(115 * (1.0 - 0.3 * blink_amt))),
            )
            ld.ellipse(
                [(ex - cur_rx, ey - cur_ry), (ex + cur_rx, ey + cur_ry)],
                fill=(*cyan_rgb, 252),
            )
        erase_layer = erase_layer.filter(ImageFilter.GaussianBlur(radius=4.5))
        patch.alpha_composite(erase_layer)
        patch.alpha_composite(eye_layer)

    # 2) Centered 9-bar glowing cyan audio-reactive waveform (flat calm cyan line when quiet)
    wcx, wcy = orb_meta.get("waveform_center", [721.5, 1012.0])
    wcx_l = float(wcx) - vx0
    wcy_l = float(wcy) - vy0
    total_w = float(orb_meta.get("waveform_width", 66))
    max_h = float(orb_meta.get("waveform_max_height", 26))

    glow_layer = Image.new("RGBA", patch.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow_layer, "RGBA")
    core_layer = Image.new("RGBA", patch.size, (0, 0, 0, 0))
    cd = ImageDraw.Draw(core_layer, "RGBA")

    if orb_env < 0.04:
        x_l = wcx_l - total_w * 0.42
        x_r = wcx_l + total_w * 0.42
        gd.rounded_rectangle([(x_l - 2, wcy_l - 3.5), (x_r + 2, wcy_l + 3.5)], radius=4, fill=(*teal_rgb, 145))
        cd.rounded_rectangle([(x_l, wcy_l - 1.6), (x_r, wcy_l + 1.6)], radius=2, fill=(*cyan_rgb, 245))
    else:
        num_bars = 9
        step = total_w / float(num_bars)
        bar_w = max(3.0, step * 0.50)
        start_x = wcx_l - (num_bars - 1) * step * 0.5
        taper_weights = [0.42, 0.65, 0.86, 0.96, 1.0, 0.96, 0.86, 0.65, 0.42]
        for bi in range(num_bars):
            bx = start_x + bi * step
            osc = 0.52 + 0.48 * abs(math.sin(t * 17.5 + bi * 0.95))
            amp = max(2.2, (max_h * 0.5) * orb_env * taper_weights[bi] * osc)
            gd.rounded_rectangle(
                [(bx - bar_w * 0.5 - 2.0, wcy_l - amp - 2.0), (bx + bar_w * 0.5 + 2.0, wcy_l + amp + 2.0)],
                radius=4,
                fill=(*teal_rgb, int(120 + 60 * orb_env)),
            )
            cd.rounded_rectangle(
                [(bx - bar_w * 0.5, wcy_l - amp), (bx + bar_w * 0.5, wcy_l + amp)],
                radius=2,
                fill=(*cyan_rgb, 255),
            )

    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=2.8))
    patch.alpha_composite(glow_layer)
    patch.alpha_composite(core_layer)
    canvas.paste(patch.convert("RGB"), (vx0, vy0))


# ---------------------------------------------------------------------------
# Sub-pixel floating-point bicubic camera transforms (ZERO audio-driven bob)
# ---------------------------------------------------------------------------

def _apply_subpixel_camera(
    frame_rgb: Image.Image,
    cam_spec: dict[str, Any],
    progress: float,
) -> Image.Image:
    w, h = frame_rgb.size
    p = max(0.0, min(1.0, progress))
    # Gentle smooth zoom only — zero jitter, zero bob
    z0 = float(cam_spec.get("zoom_start", 1.0))
    z1 = float(cam_spec.get("zoom_end", z0))
    zoom = z0 + (z1 - z0) * p
    if abs(zoom - 1.0) < 1e-4:
        return frame_rgb

    crop_w = w / zoom
    crop_h = h / zoom
    cx = float(cam_spec.get("cx", 0.5)) * w
    cy = float(cam_spec.get("cy", 0.5)) * h
    x0 = max(0.0, min(w - crop_w, cx - crop_w * 0.5))
    y0 = max(0.0, min(h - crop_h, cy - crop_h * 0.5))
    return frame_rgb.transform(
        (w, h),
        Image.Transform.EXTENT,
        (x0, y0, x0 + crop_w, y0 + crop_h),
        resample=Image.Resampling.BICUBIC,
    )


# ---------------------------------------------------------------------------
# Floating dark macOS-style cards in upper third (exact palette)
# ---------------------------------------------------------------------------

def _render_macos_card(
    turn: TimedTurn,
    palette: dict[str, tuple[int, int, int]],
    canvas_w: int,
    handle: str,
    news_date: str,
    source: str,
) -> Image.Image:
    """Pre-render a crisp floating dark macOS-style card for the upper third."""
    card_w = canvas_w - 116  # 964 px wide on 1080 canvas
    card_x = (canvas_w - card_w) // 2
    card_y = 108
    pad = 32
    header_h = 54
    ctype = turn.card_type
    data = turn.card_data

    # Determine card height cleanly per archetype
    if ctype == "hero":
        card_h = 330
    elif ctype == "grid":
        card_h = 372
    elif ctype == "checklist":
        items = list(data.get("items") or [])[:4]
        card_h = 152 + max(2, len(items)) * 62
    elif ctype == "verify":
        card_h = 320
    else:  # cta
        has_badge = bool(str(data.get("badge_label") or "").strip())
        card_h = 344 if has_badge else 296

    layer = Image.new("RGBA", (canvas_w, card_y + card_h + 70), (0, 0, 0, 0))

    # Soft ambient drop shadow
    shadow = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow, "RGBA")
    sd.rounded_rectangle(
        [(card_x + 4, card_y + 18), (card_x + card_w - 4, card_y + card_h + 22)],
        radius=28,
        fill=(0, 0, 0, 145),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=22))
    layer.alpha_composite(shadow)

    d = ImageDraw.Draw(layer, "RGBA")
    card_rgb = palette["card"]
    inset_rgb = palette["inset"]
    border_rgb = palette["border"]
    teal_rgb = palette["teal"]
    cyan_rgb = palette["cyan"]
    amber_rgb = palette["amber"]
    green_rgb = palette["green"]
    purple_rgb = palette["purple"]
    text_rgb = palette["text"]
    muted_rgb = palette["muted"]

    # Main dark frosted macOS card frame
    d.rounded_rectangle(
        [(card_x, card_y), (card_x + card_w, card_y + card_h)],
        radius=26,
        fill=(*card_rgb, 236),
        outline=(*border_rgb, 225),
        width=2,
    )
    # Subtle top rim sheen
    d.line([(card_x + 26, card_y + 1), (card_x + card_w - 26, card_y + 1)], fill=(255, 255, 255, 42), width=1)

    # macOS traffic lights + eyebrow divider
    dot_y = card_y + header_h // 2
    for di, dc in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        dx = card_x + 28 + di * 24
        d.ellipse([(dx - 6, dot_y - 6), (dx + 6, dot_y + 6)], fill=(*dc, 235))

    f_eyebrow = _load_sans(21, "bold")
    f_title = _load_sans(36, "extrabold")
    f_med = _load_sans(25, "bold")
    f_body = _load_sans(24, "medium")
    f_small = _load_sans(20, "bold")

    # Center window eyebrow label (story-focused only — no BUJJI AI / DEV badge clutter)
    eyebrow = str(data.get("eyebrow") or turn.label or "TECH UPDATE").upper()
    eb = d.textbbox((0, 0), eyebrow, font=f_eyebrow)
    d.text((card_x + (card_w - (eb[2] - eb[0])) // 2, card_y + 16), eyebrow, font=f_eyebrow, fill=(*muted_rgb, 235))

    # Hairline separator under window bar
    d.line([(card_x + 1, card_y + header_h), (card_x + card_w - 1, card_y + header_h)], fill=(*border_rgb, 145), width=1)

    bx = card_x + pad
    by = card_y + header_h + 24
    inner_w = card_w - pad * 2

    if ctype == "hero":
        metric = str(data.get("metric") or "").upper()
        title_y = by
        if metric:
            mb = d.textbbox((0, 0), metric, font=f_small)
            mw = mb[2] - mb[0] + 28
            d.rounded_rectangle([(bx, by), (bx + mw, by + 34)], radius=10, fill=(*teal_rgb, 36), outline=(*teal_rgb, 200), width=1)
            d.text((bx + 14, by + 6), metric, font=f_small, fill=(*cyan_rgb, 255))
            title_y = by + 50

        title = str(data.get("title") or turn.label)
        t_lines = _wrap_text(d, title, f_title, inner_w, max_lines=2)
        ty = title_y
        for ln in t_lines:
            d.text((bx, ty), ln, font=f_title, fill=(*text_rgb, 255))
            ty += 46

        subtitle = str(data.get("subtitle") or f"{source} • {handle}")
        d.text((bx, card_y + card_h - 86), subtitle, font=f_body, fill=(*muted_rgb, 235))

        # Inset track for animated progress bar (filled dynamically per frame)
        px0, py0, px1, py1 = bx, card_y + card_h - 42, bx + inner_w, card_y + card_h - 24
        d.rounded_rectangle([(px0, py0), (px1, py1)], radius=9, fill=(*inset_rgb, 255), outline=(*border_rgb, 130), width=1)

    elif ctype == "grid":
        title = str(data.get("title") or "Key Stats")
        d.text((bx, by - 4), title, font=_load_sans(32, "extrabold"), fill=(*text_rgb, 255))
        tiles = list(data.get("tiles") or [])[:4]
        gap = 18
        tw = (inner_w - gap) // 2
        th = 104
        gy0 = by + 48
        accent_cycle = [teal_rgb, amber_rgb, purple_rgb, green_rgb]
        for ti, tile in enumerate(tiles):
            col = ti % 2
            row = ti // 2
            tx = bx + col * (tw + gap)
            ty = gy0 + row * (th + gap)
            tc = _hex_to_rgb(tile.get("color", "")) if str(tile.get("color", "")).startswith("#") else accent_cycle[ti % 4]
            d.rounded_rectangle([(tx, ty), (tx + tw, ty + th)], radius=16, fill=(*inset_rgb, 245), outline=(*border_rgb, 175), width=1)
            d.rounded_rectangle([(tx, ty + 18), (tx + 5, ty + th - 18)], radius=3, fill=(*tc, 255))
            d.text((tx + 22, ty + 18), str(tile.get("label", "")).upper()[:20], font=f_small, fill=(*muted_rgb, 225))
            val_lines = _wrap_text(d, str(tile.get("value", "")), _load_sans(28, "extrabold"), tw - 36, max_lines=1)
            d.text((tx + 22, ty + 50), val_lines[0] if val_lines else "", font=_load_sans(28, "extrabold"), fill=(*text_rgb, 255))

    elif ctype == "checklist":
        title = str(data.get("title") or "Key Highlights")
        d.text((bx, by - 4), title, font=_load_sans(32, "extrabold"), fill=(*text_rgb, 255))
        items = list(data.get("items") or [])[:4]
        if not items:
            items = [turn.text[:48]]
        iy = by + 52
        for item_txt in items:
            d.rounded_rectangle([(bx, iy), (bx + inner_w, iy + 50)], radius=12, fill=(*inset_rgb, 235), outline=(*border_rgb, 120), width=1)
            cx_i, cy_i = bx + 28, iy + 25
            d.ellipse([(cx_i - 14, cy_i - 14), (cx_i + 14, cy_i + 14)], fill=(*green_rgb, 42), outline=(*green_rgb, 240), width=2)
            d.line([(cx_i - 6, cy_i), (cx_i - 1, cy_i + 5), (cx_i + 7, cy_i - 5)], fill=(*green_rgb, 255), width=3)
            txt_ln = _wrap_text(d, str(item_txt), f_body, inner_w - 72, max_lines=1)
            d.text((bx + 56, iy + 11), txt_ln[0] if txt_ln else "", font=f_body, fill=(*text_rgb, 245))
            iy += 62

    elif ctype == "verify":
        title = str(data.get("title") or "Key Facts")
        d.text((bx, by - 4), title, font=_load_sans(32, "extrabold"), fill=(*text_rgb, 255))
        badges = list(data.get("badges") or [])[:4]
        gap = 14
        tw = (inner_w - gap) // 2
        th = 78
        gy0 = by + 48
        accent_cycle = [teal_rgb, green_rgb, amber_rgb, purple_rgb]
        for bi, b in enumerate(badges):
            col = bi % 2
            row = bi // 2
            tx = bx + col * (tw + gap)
            ty = gy0 + row * (th + gap)
            bc = _hex_to_rgb(b["color"]) if str(b.get("color", "")).startswith("#") else accent_cycle[bi % 4]
            d.rounded_rectangle([(tx, ty), (tx + tw, ty + th)], radius=14, fill=(*inset_rgb, 245), outline=(*border_rgb, 165), width=1)
            d.ellipse([(tx + 18, ty + 30), (tx + 34, ty + 46)], fill=(*bc, 255))
            d.text((tx + 46, ty + 14), str(b.get("label", "")).upper()[:18], font=_load_sans(17, "bold"), fill=(*muted_rgb, 225))
            d.text((tx + 46, ty + 39), str(b.get("status", ""))[:20], font=_load_sans(22, "extrabold"), fill=(*text_rgb, 255))

    else:  # clean story CTA card (optional badge only when explicitly requested)
        badge_txt = str(data.get("badge_label") or "").strip()
        content_y = by
        if badge_txt:
            bb = d.textbbox((0, 0), badge_txt, font=f_small)
            bw = bb[2] - bb[0] + 54
            d.rounded_rectangle([(bx, by), (bx + bw, by + 38)], radius=19, fill=(*green_rgb, 38), outline=(*green_rgb, 225), width=2)
            d.polygon([(bx + 18, by + 10), (bx + 32, by + 10), (bx + 32, by + 29), (bx + 25, by + 23), (bx + 18, by + 29)], fill=(*green_rgb, 255))
            d.text((bx + 42, by + 7), badge_txt, font=f_small, fill=(*text_rgb, 255))
            content_y = by + 54

        title = str(data.get("title") or handle)
        d.text((bx, content_y), title, font=_load_sans(40, "extrabold"), fill=(*text_rgb, 255))

        sub = str(data.get("subtitle") or "Drop your take below.")
        s_lines = _wrap_text(d, sub, f_body, inner_w, max_lines=2)
        sy = content_y + 54
        for ln in s_lines:
            d.text((bx, sy), ln, font=f_body, fill=(*muted_rgb, 240))
            sy += 32

        # CTA pill button
        cta_lbl = str(data.get("cta_label") or f"Follow {handle}")
        cb = d.textbbox((0, 0), cta_lbl, font=f_med)
        cw = cb[2] - cb[0] + 72
        cy_btn = card_y + card_h - 84
        d.rounded_rectangle([(bx, cy_btn), (bx + cw, cy_btn + 56)], radius=28, fill=(*teal_rgb, 255))
        d.text((bx + 36, cy_btn + 13), cta_lbl, font=f_med, fill=(*inset_rgb, 255))

        # Source & IST date tag at right
        meta_lbl = f"{source.upper()} • {news_date.split('•')[0].strip()}"
        mb = d.textbbox((0, 0), meta_lbl, font=_load_sans(18, "bold"))
        d.text((bx + inner_w - (mb[2] - mb[0]), cy_btn + 18), meta_lbl, font=_load_sans(18, "bold"), fill=(*muted_rgb, 215))

    return layer


def _draw_hero_progress_overlay(
    canvas: Image.Image,
    card_y: int,
    progress_frac: float,
    palette: dict[str, tuple[int, int, int]],
) -> None:
    card_w = canvas.width - 116
    card_x = (canvas.width - card_w) // 2
    pad = 32
    card_h = 330
    px0 = card_x + pad + 2
    px1 = card_x + card_w - pad - 2
    py0 = card_y + card_h - 40
    py1 = card_y + card_h - 26
    fill_w = max(14, int((px1 - px0) * max(0.0, min(1.0, progress_frac))))
    d = ImageDraw.Draw(canvas, "RGBA")
    d.rounded_rectangle([(px0, py0), (px0 + fill_w, py1)], radius=7, fill=(*palette["teal"], 255))
    # Bright cyan LED tip
    tip_x0 = max(px0, px0 + fill_w - 22)
    d.rounded_rectangle([(tip_x0, py0), (px0 + fill_w, py1)], radius=7, fill=(*palette["cyan"], 255))


# ---------------------------------------------------------------------------
# Centered crisp serif subtitles (~41 px with soft black drop shadow)
# ---------------------------------------------------------------------------

def _render_subtitle_strip(
    phrase: str,
    canvas_w: int,
    font_serif: ImageFont.ImageFont,
    palette: dict[str, tuple[int, int, int]],
) -> Image.Image:
    """Pre-render crisp ~41 px centered serif phrase strip with blurred black drop shadow."""
    tmp_d = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    max_w = canvas_w - 136
    lines = _wrap_text(tmp_d, phrase, font_serif, max_w, max_lines=2)
    line_h = 54
    total_h = len(lines) * line_h
    pad_y = 24
    strip_h = total_h + pad_y * 2

    shadow = Image.new("RGBA", (canvas_w, strip_h), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow, "RGBA")
    for li, line in enumerate(lines):
        lb = sd.textbbox((0, 0), line, font=font_serif)
        lw = lb[2] - lb[0]
        lx = (canvas_w - lw) // 2
        ly = pad_y + li * line_h
        sd.text((lx, ly + 4), line, font=font_serif, fill=(0, 0, 0, 235))
        sd.text((lx + 2, ly + 2), line, font=font_serif, fill=(0, 0, 0, 185))
    strip = shadow.filter(ImageFilter.GaussianBlur(radius=5.5))

    d = ImageDraw.Draw(strip, "RGBA")
    text_rgb = palette["text"]
    for li, line in enumerate(lines):
        lb = d.textbbox((0, 0), line, font=font_serif)
        lw = lb[2] - lb[0]
        lx = (canvas_w - lw) // 2
        ly = pad_y + li * line_h
        d.text((lx, ly + 2), line, font=font_serif, fill=(0, 0, 0, 200))
        d.text((lx, ly), line, font=font_serif, fill=(*text_rgb, 255))
    return strip


def _draw_serif_subtitle(
    canvas: Image.Image,
    turn: TimedTurn,
    t: float,
    font_serif: ImageFont.ImageFont,
    palette: dict[str, tuple[int, int, int]],
    cache: dict[str, Image.Image],
    y_bottom: int = 1790,
) -> None:
    """Paste cached centered ~41 px crisp serif phrase subtitle near the bottom."""
    words = turn.words
    if not words:
        return
    chunk_size = 7
    active_idx = 0
    for wi, (_, ws, _) in enumerate(words):
        if t >= ws:
            active_idx = wi
    c_start = (active_idx // chunk_size) * chunk_size
    chunk = words[c_start : c_start + chunk_size]
    phrase = " ".join(w for w, _, _ in chunk).strip()
    if not phrase:
        return

    strip = cache.get(phrase)
    if strip is None:
        strip = _render_subtitle_strip(phrase, canvas.width, font_serif, palette)
        cache[phrase] = strip
    dest_y = max(0, y_bottom - strip.height + 24)
    canvas.paste(strip, (0, dest_y), strip)


# ---------------------------------------------------------------------------
# Main 60 fps renderer entry point
# ---------------------------------------------------------------------------

def render_lowpoly_reel(
    article: Article,
    script: ReelScript,
    config: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Render a 1080x1920 60fps H.264/AAC low-poly Dev + Bujji orb Reel."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _find_ffmpeg()

    vcfg = config.get("video", {})
    w = int(vcfg.get("width", 1080))
    h = int(vcfg.get("height", 1920))
    fps = int(vcfg.get("fps", 60))
    handle = config.get("brand", {}).get("handle", "@vgtechnews")

    raw_pal = {**DEFAULT_PALETTE, **(vcfg.get("ui_palette") or {})}
    palette = {k: _hex_to_rgb(v) for k, v in raw_pal.items()}

    lowpoly_dir = ROOT_DIR / vcfg.get("lowpoly_dir", "assets/lowpoly")
    meta_path = lowpoly_dir / "scene_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Low-poly scene metadata missing: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # Load 4 pixel-locked 1080x1920 frames as float32 RGB arrays
    frame_files = meta["frames"]
    arr_closed = np.asarray(Image.open(lowpoly_dir / frame_files["closed"]).convert("RGB"), dtype=np.float32)
    arr_half = np.asarray(Image.open(lowpoly_dir / frame_files["half"]).convert("RGB"), dtype=np.float32)
    arr_open = np.asarray(Image.open(lowpoly_dir / frame_files["open"]).convert("RGB"), dtype=np.float32)
    arr_blink = np.asarray(Image.open(lowpoly_dir / frame_files["blink"]).convert("RGB"), dtype=np.float32)

    # Clear baked-in static waveform on base frame once
    arr_closed = _clear_baked_orb_waveform(arr_closed, meta["orb"])

    # Pre-compute tight feathered mouth & eye masks
    mm = meta["dev_mouth_mask"]
    mouth_mask = _make_ellipse_mask((w, h), float(mm["cx"]), float(mm["cy"]), float(mm["rx"]), float(mm["ry"]), float(mm.get("blur", 4.5)))
    eye_mask = _make_combined_eye_mask((w, h), list(meta["dev_eye_masks"]))

    # Pre-extract ROI slices for ultra-fast 60 fps per-frame compositing
    my_idx, mx_idx = np.where(mouth_mask[:, :, 0] > 0.004)
    my0, my1 = int(my_idx.min()), int(my_idx.max()) + 1
    mx0, mx1 = int(mx_idx.min()), int(mx_idx.max()) + 1
    m_mask_roi = mouth_mask[my0:my1, mx0:mx1]
    m_closed_roi = arr_closed[my0:my1, mx0:mx1]
    m_half_roi = arr_half[my0:my1, mx0:mx1]
    m_open_roi = arr_open[my0:my1, mx0:mx1]

    ey_idx, ex_idx = np.where(eye_mask[:, :, 0] > 0.004)
    ey0, ey1 = int(ey_idx.min()), int(ey_idx.max()) + 1
    ex0, ex1 = int(ex_idx.min()), int(ex_idx.max()) + 1
    e_mask_roi = eye_mask[ey0:ey1, ex0:ex1]
    e_closed_roi = arr_closed[ey0:ey1, ex0:ex1]
    e_blink_roi = arr_blink[ey0:ey1, ex0:ex1]

    base_uint8 = np.clip(arr_closed, 0, 255).astype(np.uint8)
    dialogue = _resolve_dialogue(article, script, config)
    master_wav, timed_turns, total_dur, dev_env, orb_env = _build_dialogue_audio(
        dialogue, script, config, ffmpeg_exe, out_dir, fps
    )
    num_frames = int(math.ceil(total_dur * fps))

    # Pre-render static macOS cards once per turn for crisp fast 60 fps compositing
    turn_cards: list[Image.Image] = [
        _render_macos_card(turn, palette, w, handle, script.published_date_ist, article.source)
        for turn in timed_turns
    ]
    font_serif = _load_serif(41, bold=False)
    subtitle_cache: dict[str, Image.Image] = {}

    cameras = meta.get("cameras", {
        "wide": {"zoom_start": 1.0, "zoom_end": 1.025, "cx": 0.5, "cy": 0.5},
        "dev": {"zoom_start": 1.48, "zoom_end": 1.52, "cx": 0.36, "cy": 0.54},
        "orb": {"zoom_start": 1.56, "zoom_end": 1.60, "cx": 0.68, "cy": 0.49},
    })

    # Precompute bottom dark gradient scrim strip (only bottom 28% of frame)
    scrim_y0 = int(h * 0.72)
    scrim_h = h - scrim_y0
    y_norm = np.linspace(0.0, 1.0, scrim_h, dtype=np.float32)
    scrim_alpha = ((y_norm ** 1.35) * 145.0).astype(np.uint8)
    scrim_arr = np.zeros((scrim_h, w, 4), dtype=np.uint8)
    scrim_arr[:, :, 3] = scrim_alpha[:, None]
    scrim_strip = Image.fromarray(scrim_arr, mode="RGBA")

    out_mp4 = out_dir / "reel.mp4"
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{w}x{h}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "pipe:0",
        "-i", str(master_wav),
        "-filter_complex", "[1:a]aresample=44100,loudnorm=I=-14:TP=-1.5:LRA=9[aout]",
        "-map", "0:v:0",
        "-map", "[aout]",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-ar", "44100",
        "-b:a", "192k",
        "-ac", "2",
        "-movflags", "+faststart",
        "-shortest",
        str(out_mp4),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    snap_hook = min(num_frames - 1, int(fps * 1.1))
    snap_body = min(num_frames - 1, int(num_frames * 0.45))
    snap_outro = max(0, num_frames - int(fps * 0.8))

    try:
        for fi in range(num_frames):
            t = fi / float(fps)
            d_e = float(dev_env[fi]) if fi < len(dev_env) else 0.0
            o_e = float(orb_env[fi]) if fi < len(orb_env) else 0.0

            # Active turn lookup
            active_turn = timed_turns[0]
            for tr in timed_turns:
                if t >= tr.start - 0.14:
                    active_turn = tr
            turn_dur = max(0.2, active_turn.end - active_turn.start)
            turn_prog = max(0.0, min(1.0, (t - active_turn.start) / turn_dur))
            turn_age = max(0.0, t - active_turn.start)

            # 1) Compose Dev mouth (CLOSED -> HALF -> OPEN) strictly inside tight ellipse ROI
            buf = base_uint8.copy()
            if d_e <= 0.12:
                mouth_roi = m_closed_roi
            elif d_e <= 0.42:
                u = (d_e - 0.12) / 0.30
                mouth_roi = m_closed_roi * (1.0 - u) + m_half_roi * u
            elif d_e <= 0.78:
                u = (d_e - 0.42) / 0.36
                mouth_roi = m_half_roi * (1.0 - u) + m_open_roi * u
            else:
                mouth_roi = m_open_roi
            comp_mouth = m_closed_roi * (1.0 - m_mask_roi) + mouth_roi * m_mask_roi
            buf[my0:my1, mx0:mx1] = np.clip(comp_mouth, 0, 255).astype(np.uint8)

            # 2) Compose Dev eye blink strictly inside feathered eye mask behind glasses
            # Smoothstep blink lasting ~0.28s every ~3.8s, independent of mouth state
            b_period = 3.8
            b_dur = 0.28
            bp = (t + 0.65) % b_period
            blink_w = 0.0
            if bp < b_dur:
                u = bp / b_dur
                if u < 0.38:
                    blink_w = _smoothstep(u / 0.38)
                elif u < 0.58:
                    blink_w = 1.0
                else:
                    blink_w = 1.0 - _smoothstep((u - 0.58) / 0.42)
            if blink_w > 0.01:
                eye_src = e_closed_roi * (1.0 - blink_w) + e_blink_roi * blink_w
                comp_eye = e_closed_roi * (1.0 - e_mask_roi) + eye_src * e_mask_roi
                buf[ey0:ey1, ex0:ex1] = np.clip(comp_eye, 0, 255).astype(np.uint8)

            # 3) Draw live Orb waveform + oval eye blinks on ROI patch (stays in RGB)
            world = Image.fromarray(buf, mode="RGB")
            _draw_orb_live_features(
                world,
                meta["orb"],
                o_e,
                t,
                cyan_rgb=palette["cyan"],
                teal_rgb=palette["teal"],
            )

            # 4) Sub-pixel floating-point bicubic zoom (ZERO audio-driven bob)
            cam_key = active_turn.camera if active_turn.camera in cameras else "wide"
            frame = _apply_subpixel_camera(world, cameras[cam_key], turn_prog)

            # Subtle bottom scrim strip for serif readability
            frame.paste(scrim_strip, (0, scrim_y0), scrim_strip)

            # 5) Floating dark macOS-style card in upper third with gentle slide/fade entrance
            enter = _ease_out_cubic(turn_age / 0.34)
            y_off = int((1.0 - enter) * -28)
            card_layer = turn_cards[active_turn.index]
            if enter < 0.995:
                ca = np.asarray(card_layer, dtype=np.float32)
                ca[..., 3] *= enter
                card_img = Image.fromarray(ca.astype(np.uint8), mode="RGBA")
            else:
                card_img = card_layer
            frame.paste(card_img, (0, y_off), card_img)

            if active_turn.card_type == "hero":
                target_p = float(active_turn.card_data.get("progress", 0.78))
                cur_p = target_p * _ease_out_cubic(min(1.0, turn_age / max(0.8, turn_dur * 0.65)))
                _draw_hero_progress_overlay(frame, 108 + y_off, cur_p, palette)

            # 6) Cached centered crisp serif subtitles (~41 px with soft black drop shadow)
            _draw_serif_subtitle(frame, active_turn, t, font_serif, palette, subtitle_cache, y_bottom=1790)

            if fi == snap_hook:
                frame.save(out_dir / "frame_hook.png", "PNG")
                frame.save(out_dir / "thumb.jpg", "JPEG", quality=90)
            elif fi == snap_body:
                frame.save(out_dir / "frame_body.png", "PNG")
            elif fi == snap_outro:
                frame.save(out_dir / "frame_outro.png", "PNG")

            proc.stdin.write(frame.tobytes())

        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0 or not out_mp4.exists():
            raise RuntimeError(f"ffmpeg encode failed (code {ret}):\n{stderr[-1500:]}")
    except BrokenPipeError:
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        raise RuntimeError(f"ffmpeg pipe closed early:\n{stderr[-1500:]}")

    elapsed = time.time() - t0
    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(
        f"[lowpoly] Rendered 60fps Reel {out_mp4} "
        f"({size_mb:.2f} MB, {total_dur:.2f}s, {num_frames} frames) in {elapsed:.1f}s"
    )
    return out_mp4
