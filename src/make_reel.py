"""True 30fps sub-pixel smooth vertical Instagram Reel renderer (no static PPT slides)."""

from __future__ import annotations

import asyncio
import math
import shutil
import subprocess
import wave
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from fetch_news import Article
from script_writer import ReelScript

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
FONTS_DIR = ROOT_DIR / "fonts"
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)


@dataclass
class TimedSegment:
    index: int
    text: str
    label: str
    start: float
    end: float
    words: list[tuple[str, float, float]]  # (word, start, end)


def _find_ffmpeg() -> str:
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "ffmpeg not found. Install system ffmpeg or `pip install imageio-ffmpeg`."
        ) from exc


def _load_font(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_map = {
        "extrabold": [
            str(FONTS_DIR / "PlusJakartaSans-ExtraBold.ttf"),
            "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Black.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
        ],
        "bold": [
            str(FONTS_DIR / "PlusJakartaSans-Bold.ttf"),
            "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
        ],
        "medium": [
            str(FONTS_DIR / "PlusJakartaSans-Medium.ttf"),
            "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Medium.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
        ],
        "regular": [
            str(FONTS_DIR / "PlusJakartaSans-Regular.ttf"),
            "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
        ],
    }
    for path in font_map.get(weight, font_map["regular"]):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def _ease_in_out(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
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
    if current:
        lines.append(current)
    return lines


def _fetch_article_image(url: str | None) -> Image.Image | None:
    if not url:
        return None
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=15)
        if resp.status_code != 200:
            return None
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        if img.width < 320 or img.height < 200:
            return None
        return img
    except Exception:
        return None


def _age_badge(hours: float) -> str:
    if hours < 1:
        mins = max(1, int(round(hours * 60)))
        return f"{mins}m ago"
    if hours < 24:
        return f"{int(round(hours))}h ago"
    return "TODAY"


def _vertical_gradient_rgba(
    width: int,
    height: int,
    stops: list[tuple[float, tuple[int, int, int, int]]],
) -> Image.Image:
    strip = Image.new("RGBA", (1, height))
    pixels = strip.load()
    for y in range(height):
        t = y / max(1, height - 1)
        color = stops[-1][1]
        for i in range(len(stops) - 1):
            t0, c0 = stops[i]
            t1, c1 = stops[i + 1]
            if t0 <= t <= t1:
                u = (t - t0) / max(1e-6, t1 - t0)
                color = tuple(int(c0[k] + (c1[k] - c0[k]) * u) for k in range(4))
                break
        pixels[0, y] = color
    return strip.resize((width, height), resample=Image.Resampling.BILINEAR)


# ---------------------------------------------------------------------------
# Timed neural TTS synthesis (per-segment for frame-accurate kinetic captions)
# ---------------------------------------------------------------------------

def _decode_to_float_mono(ffmpeg_exe: str, audio_file: Path, sr: int = 24000) -> np.ndarray:
    """Decode any audio file to normalized float32 mono PCM at `sr` Hz."""
    proc = subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-i",
            str(audio_file),
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"Failed decoding audio {audio_file}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _init_kokoro() -> Any | None:
    model_path = MODELS_DIR / "kokoro-v1.0.int8.onnx"
    voices_path = MODELS_DIR / "voices-v1.0.bin"
    if not (model_path.exists() and voices_path.exists()):
        return None
    try:
        from kokoro_onnx import Kokoro  # type: ignore

        return Kokoro(str(model_path), str(voices_path))
    except Exception as exc:
        print(f"[tts] Kokoro init failed ({exc}); will try backups.")
        return None


async def _edge_save(text: str, voice: str, out_mp3: Path) -> None:
    import edge_tts  # type: ignore

    communicate = edge_tts.Communicate(text=text, voice=voice, rate="+6%")
    await communicate.save(str(out_mp3))


def _synthesize_segment(
    text: str,
    idx: int,
    config: dict[str, Any],
    kokoro: Any | None,
    ffmpeg_exe: str,
    out_dir: Path,
    sr: int = 24000,
) -> np.ndarray:
    """Synthesize one segment into float32 mono samples at `sr` Hz."""
    if kokoro is not None:
        try:
            voice = config["video"].get("kokoro_voice", "am_michael")
            speed = float(config["video"].get("kokoro_speed", 1.06))
            samples, k_sr = kokoro.create(text, voice=voice, speed=speed, lang="en-us")
            arr = np.asarray(samples, dtype=np.float32).reshape(-1)
            if k_sr != sr and len(arr) > 0:
                tmp_in = out_dir / f"seg_{idx}_raw.wav"
                import soundfile as sf  # type: ignore

                sf.write(str(tmp_in), arr, k_sr)
                arr = _decode_to_float_mono(ffmpeg_exe, tmp_in, sr=sr)
            if len(arr) > int(sr * 0.2):
                return arr
        except Exception as exc:
            print(f"[tts] Kokoro segment {idx} failed ({exc}); trying gTTS.")

    # Backup 1: gTTS
    try:
        from gtts import gTTS  # type: ignore

        mp3_path = out_dir / f"seg_{idx}.mp3"
        gTTS(text=text, lang="en", tld="com", slow=False).save(str(mp3_path))
        arr = _decode_to_float_mono(ffmpeg_exe, mp3_path, sr=sr)
        if len(arr) > int(sr * 0.2):
            return arr
    except Exception as exc:
        print(f"[tts] gTTS segment {idx} failed ({exc}); trying edge-tts.")

    # Backup 2: edge-tts
    try:
        mp3_path = out_dir / f"seg_{idx}_edge.mp3"
        asyncio.run(_edge_save(text, config["video"].get("edge_voice", "en-US-AndrewNeural"), mp3_path))
        arr = _decode_to_float_mono(ffmpeg_exe, mp3_path, sr=sr)
        if len(arr) > int(sr * 0.2):
            return arr
    except Exception as exc:
        print(f"[tts] edge-tts segment {idx} failed ({exc}).")

    raise RuntimeError(f"All TTS engines failed on segment {idx}: {text[:60]}")


def _allocate_word_timings(text: str, start: float, end: float) -> list[tuple[str, float, float]]:
    """Weight word durations slightly by character length for natural sync."""
    words = text.split()
    if not words:
        return []
    weights = [max(2.0, float(len(w.strip(".,!?;:"))) + (1.8 if w.endswith((",", ";")) else 0.0)) for w in words]
    total_w = sum(weights)
    dur = max(0.2, end - start)
    t = start
    timed: list[tuple[str, float, float]] = []
    for w, wt in zip(words, weights):
        wd = dur * (wt / total_w)
        timed.append((w, t, t + wd))
        t += wd
    return timed


def _build_ambient_bed(
    total_samples: int,
    sr: int,
    ffmpeg_exe: str | None = None,
    mood: str = "tech",
) -> np.ndarray:
    """Mood-matched royalty-free background music bed (uses assets/bgm/<mood>.mp3 or assets/bgm.mp3 if present)."""
    for candidate in (ROOT_DIR / "assets" / "bgm" / f"{mood}.mp3", ROOT_DIR / "assets" / "bgm.mp3"):
        if candidate.exists() and ffmpeg_exe:
            try:
                bgm = _decode_to_float_mono(ffmpeg_exe, candidate, sr=sr)
                if len(bgm) > sr:
                    reps = (total_samples + len(bgm) - 1) // len(bgm)
                    bed = np.tile(bgm, reps)[:total_samples].astype(np.float32)
                    fade_len = min(total_samples // 4, int(sr * 1.4))
                    if fade_len > 0:
                        bed[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
                        bed[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
                    peak = float(np.max(np.abs(bed))) or 1.0
                    print(f"[bgm] Using custom track {candidate.name} (mood={mood})")
                    return (bed / peak) * 0.24
            except Exception as exc:
                print(f"[bgm] Custom {candidate.name} failed ({exc}); using procedural track.")

    mood_presets = {
        "tense": (98.0, 52.0, np.array([
            [130.81, 155.56, 196.00, 233.08],
            [116.54, 146.83, 174.61, 233.08],
            [103.83, 130.81, 155.56, 196.00],
            [98.00,  123.47, 146.83, 196.00],
        ], dtype=np.float32)),
        "upbeat": (122.0, 65.0, np.array([
            [196.00, 246.94, 293.66, 392.00],
            [164.81, 196.00, 246.94, 329.63],
            [130.81, 164.81, 196.00, 261.63],
            [146.83, 185.00, 220.00, 293.66],
        ], dtype=np.float32)),
        "cinematic": (106.0, 55.0, np.array([
            [146.83, 174.61, 220.00, 261.63],
            [116.54, 146.83, 174.61, 220.00],
            [174.61, 220.00, 261.63, 349.23],
            [130.81, 164.81, 196.00, 261.63],
        ], dtype=np.float32)),
        "chill": (90.0, 50.0, np.array([
            [174.61, 220.00, 261.63, 329.63],
            [164.81, 196.00, 246.94, 293.66],
            [146.83, 174.61, 220.00, 261.63],
            [130.81, 164.81, 196.00, 246.94],
        ], dtype=np.float32)),
        "tech": (112.0, 58.0, np.array([
            [110.00, 164.81, 220.00, 261.63],
            [87.31,  130.81, 174.61, 220.00],
            [130.81, 196.00, 261.63, 329.63],
            [98.00,  146.83, 196.00, 246.94],
        ], dtype=np.float32)),
    }
    bpm, bass_freq, chords = mood_presets.get(mood, mood_presets["tech"])
    t = np.arange(total_samples, dtype=np.float32) / float(sr)
    bar_idx = ((t / 4.0).astype(np.int32)) % len(chords)
    pad = (
        0.38 * np.sin(2.0 * np.pi * chords[bar_idx, 0] * t)
        + 0.25 * np.sin(2.0 * np.pi * chords[bar_idx, 1] * t)
        + 0.20 * np.sin(2.0 * np.pi * chords[bar_idx, 2] * t)
        + 0.17 * np.sin(2.0 * np.pi * chords[bar_idx, 3] * t)
    )
    beat_phase = (t * (bpm / 60.0)) % 1.0
    kick_env = np.exp(-beat_phase * 14.0)
    sub_bass = 0.28 * np.sin(2.0 * np.pi * bass_freq * t) * kick_env

    arp_freqs = chords[bar_idx] * 3.0  # Phone-speaker friendly midrange (330–980 Hz)
    arp_rate = (bpm / 60.0) * 2.0
    arp_step = (t * arp_rate).astype(np.int32) % 4
    arp_env = np.exp(-((t * arp_rate) % 1.0) * 6.0)
    arp = (
        0.34 * np.sin(2.0 * np.pi * arp_freqs[np.arange(total_samples), arp_step] * t)
        + 0.14 * np.sin(4.0 * np.pi * arp_freqs[np.arange(total_samples), arp_step] * t)
    ) * arp_env

    # Crisp light percussion tick on every off-beat so rhythm is audible on small speakers
    hat_phase = (t * (bpm / 60.0) * 2.0) % 1.0
    hat_env = np.exp(-hat_phase * 38.0)
    rng = np.random.default_rng(42)
    hat = 0.06 * rng.standard_normal(total_samples).astype(np.float32) * hat_env

    lfo = 0.80 + 0.20 * np.sin(2.0 * np.pi * 0.25 * t)
    bed = (pad * lfo) + sub_bass + arp + hat

    fade_len = min(total_samples // 4, int(sr * 1.4))
    if fade_len > 0:
        bed[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        bed[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

    peak = float(np.max(np.abs(bed))) or 1.0
    print(f"[bgm] Synthesized audible midrange '{mood}' track ({bpm:.0f} BPM)")
    return (bed / peak) * 0.34


def _write_wav_int16(path: Path, samples: np.ndarray, sr: int) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _build_timed_audio(
    script: ReelScript,
    config: dict[str, Any],
    ffmpeg_exe: str,
    out_dir: Path,
    fps: int,
) -> tuple[Path, list[TimedSegment], float, np.ndarray]:
    """Synthesize segments, build master audio mix, and compute per-frame RMS envelope."""
    sr = 24000
    kokoro = _init_kokoro()
    lead_pad = int(sr * 0.32)
    inter_pause = int(sr * 0.22)
    outro_tail = int(sr * 1.35)

    voice_chunks: list[np.ndarray] = [np.zeros(lead_pad, dtype=np.float32)]
    cursor = lead_pad
    timed_segments: list[TimedSegment] = []

    for i, seg_text in enumerate(script.segments):
        tts_text = (
            script.tts_segments[i]
            if getattr(script, "tts_segments", None) and i < len(script.tts_segments)
            else seg_text
        )
        seg_samples = _synthesize_segment(tts_text, i, config, kokoro, ffmpeg_exe, out_dir, sr=sr)
        # Trim tiny dead silence edges gently
        abs_s = np.abs(seg_samples)
        peak = float(np.max(abs_s)) or 1.0
        seg_samples = (seg_samples / peak) * 0.88
        start_s = cursor / sr
        voice_chunks.append(seg_samples)
        cursor += len(seg_samples)
        end_s = cursor / sr
        label = script.fact_labels[i] if i < len(script.fact_labels) else "TECH UPDATE"
        timed_segments.append(
            TimedSegment(
                index=i,
                text=seg_text,
                label=label,
                start=start_s,
                end=end_s,
                words=_allocate_word_timings(seg_text, start_s, end_s),
            )
        )
        if i < len(script.segments) - 1:
            voice_chunks.append(np.zeros(inter_pause, dtype=np.float32))
            cursor += inter_pause

    voice_chunks.append(np.zeros(outro_tail, dtype=np.float32))
    voice_track = np.concatenate(voice_chunks)
    total_dur = len(voice_track) / float(sr)

    # Save raw voice-only track for inspection & mix subtle ambient pad underneath
    voice_wav = out_dir / "voiceover.wav"
    _write_wav_int16(voice_wav, voice_track, sr)

    ambient = _build_ambient_bed(
        len(voice_track),
        sr,
        ffmpeg_exe=ffmpeg_exe,
        mood=getattr(script, "music_mood", "tech") or "tech",
    )
    master = voice_track + ambient
    master_wav = out_dir / "master_audio.wav"
    _write_wav_int16(master_wav, master, sr)

    # Compute smooth per-frame RMS energy strictly from voice_track (for live waveform)
    num_frames = int(math.ceil(total_dur * fps))
    hop = max(1, sr // fps)
    rms = np.zeros(num_frames, dtype=np.float32)
    for fi in range(num_frames):
        s0 = fi * hop
        s1 = min(len(voice_track), s0 + hop)
        if s1 > s0:
            rms[fi] = float(np.sqrt(np.mean(voice_track[s0:s1] ** 2)))
    max_rms = float(np.percentile(rms, 96)) if len(rms) > 0 else 1.0
    if max_rms > 1e-6:
        rms = np.clip(rms / max_rms, 0.0, 1.0)
    # Mild temporal smoothing so equalizer bars glide gracefully
    smooth_rms = np.copy(rms)
    for fi in range(1, len(rms)):
        smooth_rms[fi] = 0.52 * smooth_rms[fi - 1] + 0.48 * rms[fi]

    voice_name = config["video"].get("kokoro_voice", "af_bella")
    print(
        f"[tts] Built {len(timed_segments)} timed segments via "
        f"{f'Kokoro ({voice_name})' if kokoro else 'backup TTS'} | total={total_dur:.2f}s"
    )
    return master_wav, timed_segments, total_dur, smooth_rms


# ---------------------------------------------------------------------------
# Sub-pixel smooth 30fps compositor (zero zoompan shake, zero static PPT look)
# ---------------------------------------------------------------------------

def _build_master_hero_canvas(hero_img: Image.Image | None, w: int, h: int, config: dict[str, Any]) -> Image.Image:
    """Create a large oversampled hero canvas for silky sub-pixel zoom/pan."""
    ow, oh = int(w * 1.28), int(h * 1.28)
    accent = _hex_to_rgb(config["brand"]["accent_color"])
    secondary = _hex_to_rgb(config["brand"]["secondary_accent"])

    if hero_img:
        canvas = ImageOps.fit(hero_img, (ow, oh), method=Image.Resampling.LANCZOS).convert("RGB")
        # Gentle richness grade so typography pops cleanly
        arr = np.asarray(canvas, dtype=np.float32)
        arr *= 0.86
        canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
        return canvas

    # Stylized atmospheric dark backdrop when article has no photo
    base = Image.new("RGBA", (ow, oh), (7, 10, 18, 255))
    glow = Image.new("RGBA", (ow, oh), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow, "RGBA")
    gd.ellipse([(-100, 120), (880, 1080)], fill=(*secondary, 110))
    gd.ellipse([(540, 1120), (1560, 2240)], fill=(*accent, 95))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=170))
    base.alpha_composite(glow)
    return base.convert("RGB")


def _sample_subpixel_camera(
    master_hero: Image.Image,
    w: int,
    h: int,
    zoom: float,
    pan_x: float,
    pan_y: float,
) -> Image.Image:
    """Floating-point sub-pixel crop/zoom via EXTENT transform (zero pixel-snapping shake)."""
    mw, mh = master_hero.size
    crop_w = mw / zoom
    crop_h = mh / zoom
    max_dx = max(0.0, mw - crop_w)
    max_dy = max(0.0, mh - crop_h)
    x0 = max(0.0, min(max_dx, (max_dx * 0.5) + pan_x * (max_dx * 0.45)))
    y0 = max(0.0, min(max_dy, (max_dy * 0.5) + pan_y * (max_dy * 0.45)))
    return master_hero.transform(
        (w, h),
        Image.Transform.EXTENT,
        (x0, y0, x0 + crop_w, y0 + crop_h),
        resample=Image.Resampling.BICUBIC,
    )


def _draw_minimal_header(
    canvas: Image.Image,
    category: str,
    handle: str,
    accent: tuple[int, int, int],
    pulse: float,
    font_pill: ImageFont.ImageFont,
) -> None:
    """Minimal floating top bar — NO top slide-segment bar."""
    d = ImageDraw.Draw(canvas, "RGBA")
    margin = 58
    y = 92
    ph = 54

    cat_txt = category.upper()
    tb = d.textbbox((0, 0), cat_txt, font=font_pill)
    pw = tb[2] - tb[0] + 74
    d.rounded_rectangle(
        [(margin, y), (margin + pw, y + ph)],
        radius=27,
        fill=(8, 12, 22, 195),
        outline=(255, 255, 255, 48),
        width=2,
    )
    dot_r = 7.0 + 1.8 * pulse
    cx, cy = margin + 28, y + ph // 2
    d.ellipse([(cx - dot_r - 3, cy - dot_r - 3), (cx + dot_r + 3, cy + dot_r + 3)], fill=(*accent, int(90 * pulse)))
    d.ellipse([(cx - 7, cy - 7), (cx + 7, cy + 7)], fill=(*accent, 255))
    d.text((margin + 50, y + 12), cat_txt, font=font_pill, fill=(255, 255, 255, 248))

    hb = d.textbbox((0, 0), handle, font=font_pill)
    hw = hb[2] - hb[0] + 40
    d.rounded_rectangle(
        [(canvas.width - margin - hw, y), (canvas.width - margin, y + ph)],
        radius=27,
        fill=(8, 12, 22, 185),
        outline=(255, 255, 255, 42),
        width=2,
    )
    d.text((canvas.width - margin - hw + 20, y + 12), handle, font=font_pill, fill=(230, 238, 255, 245))


def _draw_waveform_pill(
    canvas: Image.Image,
    energy: float,
    t: float,
    accent: tuple[int, int, int],
    brand_label: str,
    font_small: ImageFont.ImageFont,
) -> None:
    """Compact live audio equalizer synced directly to voiceover RMS amplitude."""
    d = ImageDraw.Draw(canvas, "RGBA")
    x0 = 58
    y0 = 1795
    pill_w = 340
    pill_h = 56
    d.rounded_rectangle(
        [(x0, y0), (x0 + pill_w, y0 + pill_h)],
        radius=28,
        fill=(8, 12, 22, 190),
        outline=(255, 255, 255, 40),
        width=2,
    )
    bars = 10
    bx = x0 + 24
    mid_y = y0 + pill_h // 2
    for i in range(bars):
        wave_mod = 0.55 + 0.45 * abs(math.sin(t * 11.5 + i * 0.72))
        amp = 4.0 + 18.0 * energy * wave_mod
        d.rounded_rectangle(
            [(bx + i * 9, mid_y - amp), (bx + i * 9 + 5, mid_y + amp)],
            radius=3,
            fill=(*accent, 235),
        )
    d.text((x0 + 128, y0 + 14), brand_label, font=font_small, fill=(224, 235, 255, 235))


def _draw_lipsync_avatar(
    canvas: Image.Image,
    energy: float,
    t: float,
    accent: tuple[int, int, int],
    center: tuple[int, int] = (935, 1735),
    radius: int = 86,
) -> None:
    """Stylized 2D tech-news presenter badge with real-time RMS lip sync, blink & head bob."""
    cx, base_cy = center
    bob = int(math.sin(t * 5.2) * (1.8 + 4.2 * energy))
    cy = base_cy + bob

    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer, "RGBA")

    # Pulsing outer ring synced to voice energy
    pulse_r = radius + 6 + int(10 * energy)
    d.ellipse(
        [(cx - pulse_r, cy - pulse_r), (cx + pulse_r, cy + pulse_r)],
        fill=(*accent, int(35 + 55 * energy)),
        outline=(*accent, int(175 + 75 * energy)),
        width=4,
    )

    # Inner dark studio backdrop circle
    d.ellipse(
        [(cx - radius, cy - radius), (cx + radius, cy + radius)],
        fill=(10, 16, 32, 245),
    )

    # Clip avatar parts inside a local square then paste with circular mask
    sz = radius * 2
    av = Image.new("RGBA", (sz, sz), (10, 16, 32, 255))
    ad = ImageDraw.Draw(av, "RGBA")
    ac = radius

    # Shoulders / sleek blazer
    ad.ellipse([(ac - 64, ac + 30), (ac + 64, ac + 115)], fill=(28, 38, 68, 255))
    ad.polygon([(ac - 16, ac + 36), (ac + 16, ac + 36), (ac, ac + 68)], fill=(*accent, 235))

    # Hair back (stylized modern bob)
    ad.ellipse([(ac - 46, ac - 58), (ac + 46, ac + 28)], fill=(22, 28, 48, 255))

    # Neck
    ad.rectangle([(ac - 11, ac + 16), (ac + 11, ac + 42)], fill=(238, 198, 174, 255))

    # Face
    ad.ellipse([(ac - 34, ac - 44), (ac + 34, ac + 24)], fill=(246, 208, 184, 255))

    # Hair bangs / top arc
    ad.chord([(ac - 40, ac - 56), (ac + 40, ac - 4)], start=180, end=360, fill=(28, 35, 58, 255))
    ad.polygon([(ac - 34, ac - 26), (ac - 8, ac - 42), (ac + 18, ac - 34), (ac + 34, ac - 20), (ac + 32, ac - 40), (ac - 32, ac - 40)], fill=(28, 35, 58, 255))

    # Eyes (blink naturally every ~3.4s)
    blink_phase = t % 3.4
    is_blinking = 3.24 < blink_phase < 3.36
    eye_y = ac - 12
    for ex in (ac - 13, ac + 13):
        if is_blinking:
            ad.line([(ex - 6, eye_y), (ex + 6, eye_y)], fill=(24, 30, 48, 255), width=3)
        else:
            ad.ellipse([(ex - 5, eye_y - 5), (ex + 5, eye_y + 5)], fill=(24, 30, 48, 255))
            ad.ellipse([(ex - 2, eye_y - 3), (ex + 1, eye_y)], fill=(255, 255, 255, 240))

    # Subtle rosy blush (drawn via alpha overlay so it blends softly over skin)
    blush = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    bd = ImageDraw.Draw(blush, "RGBA")
    bd.ellipse([(ac - 26, ac - 2), (ac - 14, ac + 6)], fill=(244, 143, 143, 65))
    bd.ellipse([(ac + 14, ac - 2), (ac + 26, ac + 6)], fill=(244, 143, 143, 65))
    av.alpha_composite(blush)
    ad = ImageDraw.Draw(av, "RGBA")

    # Real-time lip-synced mouth driven by RMS energy
    my = ac + 8
    mouth_open = max(0.0, min(1.0, (energy - 0.08) * 1.45))
    if mouth_open < 0.14:
        # Closed neutral speaking smile
        ad.arc([(ac - 10, my - 5), (ac + 10, my + 5)], start=10, end=170, fill=(138, 62, 68, 255), width=3)
    elif mouth_open < 0.45:
        # Small open syllable
        ad.ellipse([(ac - 8, my - 4), (ac + 8, my + 5)], fill=(120, 38, 48, 255), outline=(170, 72, 82, 255), width=2)
    else:
        # Wide open vowel
        h_open = int(6 + 9 * mouth_open)
        w_open = int(9 + 5 * mouth_open)
        ad.ellipse([(ac - w_open, my - 4), (ac + w_open, my + h_open)], fill=(110, 32, 42, 255), outline=(180, 74, 86, 255), width=2)
        ad.rectangle([(ac - w_open + 4, my - 2), (ac + w_open - 4, my + 1)], fill=(250, 248, 248, 230))

    # Sleek cyan glowing studio headset mic
    ad.arc([(ac - 38, ac - 44), (ac + 38, ac + 16)], start=190, end=350, fill=(*accent, 230), width=4)
    ad.ellipse([(ac - 41, ac - 16), (ac - 31, ac - 2)], fill=(*accent, 255))
    ad.line([(ac - 36, ac - 6), (ac - 16, ac + 12)], fill=(200, 220, 240, 235), width=3)
    ad.ellipse([(ac - 19, ac + 9), (ac - 12, ac + 16)], fill=(*accent, 255))

    mask = Image.new("L", (sz, sz), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, sz, sz), fill=255)
    layer.paste(av, (cx - radius, cy - radius), mask)
    canvas.alpha_composite(layer)


def _draw_kinetic_caption(
    canvas: Image.Image,
    seg: TimedSegment,
    t: float,
    accent: tuple[int, int, int],
    font_cap: ImageFont.ImageFont,
    y_center: int = 1495,
) -> None:
    """Animated 3–4 word bold kinetic captions with glowing active spoken word."""
    words = seg.words
    if not words:
        return
    chunk_size = 3
    active_idx = 0
    for idx, (_, ws, we) in enumerate(words):
        if t >= ws:
            active_idx = idx
    c_start = (active_idx // chunk_size) * chunk_size
    chunk = words[c_start : c_start + chunk_size]
    if not chunk:
        return

    # Subtle pop-in scale offset at start of each chunk
    chunk_age = max(0.0, t - chunk[0][1])
    y_pop = int((1.0 - _ease_out_cubic(chunk_age / 0.14)) * 22)

    d = ImageDraw.Draw(canvas, "RGBA")
    space_w = 18
    widths = [d.textbbox((0, 0), w, font=font_cap)[2] - d.textbbox((0, 0), w, font=font_cap)[0] for w, _, _ in chunk]
    total_w = sum(widths) + space_w * (len(chunk) - 1)

    # Split into 2 lines automatically if chunk is wider than safe area
    max_w = canvas.width - 140
    lines: list[list[tuple[int, str, int]]] = []
    if total_w <= max_w or len(chunk) <= 2:
        lines.append([(c_start + i, chunk[i][0], widths[i]) for i in range(len(chunk))])
    else:
        mid = len(chunk) // 2
        lines.append([(c_start + i, chunk[i][0], widths[i]) for i in range(mid)])
        lines.append([(c_start + i, chunk[i][0], widths[i]) for i in range(mid, len(chunk))])

    line_h = 74
    block_h = len(lines) * line_h
    start_y = y_center - block_h // 2 + y_pop

    for li, line in enumerate(lines):
        lw = sum(item[2] for item in line) + space_w * (len(line) - 1)
        x = (canvas.width - lw) // 2
        ly = start_y + li * line_h
        for global_i, word_txt, ww in line:
            is_active = global_i == active_idx
            # Figma/creator-style selection box around active spoken word (muted grey inactive)
            if is_active:
                bx0, by0, bx1, by1 = x - 12, ly - 4, x + ww + 12, ly + 62
                d.rounded_rectangle(
                    [(bx0, by0), (bx1, by1)],
                    radius=6,
                    fill=(*accent, 28),
                    outline=(*accent, 235),
                    width=3,
                )
                for cx_dot, cy_dot in ((bx0, by0), (bx1, by0), (bx0, by1), (bx1, by1)):
                    d.ellipse([(cx_dot - 5, cy_dot - 5), (cx_dot + 5, cy_dot + 5)], fill=(255, 255, 255, 255), outline=(*accent, 255), width=2)
                d.text((x + 2, ly + 3), word_txt, font=font_cap, fill=(0, 0, 0, 160))
                d.text((x, ly), word_txt, font=font_cap, fill=(255, 255, 255, 255))
            else:
                d.text((x + 2, ly + 3), word_txt, font=font_cap, fill=(0, 0, 0, 165))
                d.text((x, ly), word_txt, font=font_cap, fill=(162, 174, 194, 225))
            x += ww + space_w


def _build_outro_overlay(
    w: int,
    h: int,
    article: Article,
    script: ReelScript,
    config: dict[str, Any],
) -> Image.Image:
    """Pre-render crisp branded outro overlay including the exact news date in IST."""
    accent = _hex_to_rgb(config["brand"]["accent_color"])
    monogram = config["brand"].get("monogram", "VGT")
    display_name = config["brand"]["display_name"]
    handle = config["brand"]["handle"]
    cx = w // 2

    layer = Image.new("RGBA", (w, h), (6, 9, 18, 215))
    d = ImageDraw.Draw(layer, "RGBA")

    def _center(y: int, text: str, font: ImageFont.ImageFont, fill: tuple[int, ...]) -> None:
        tb = d.textbbox((0, 0), text, font=font)
        d.text((cx - (tb[2] - tb[0]) // 2, y), text, font=font, fill=fill)

    # Central circular emblem (embeds brand logo image if configured, else monogram text)
    d.ellipse([(cx - 128, 540), (cx + 128, 796)], fill=(7, 10, 18, 255), outline=(*accent, 230), width=4)
    logo_rel = config["brand"].get("logo_path", "")
    logo_file = ROOT_DIR / logo_rel if logo_rel else None
    if logo_file and logo_file.exists():
        try:
            logo_img = ImageOps.fit(Image.open(logo_file).convert("RGBA"), (248, 248), method=Image.Resampling.LANCZOS)
            mask = Image.new("L", (248, 248), 0)
            ImageDraw.Draw(mask).ellipse([(0, 0), (248, 248)], fill=255)
            layer.paste(logo_img, (cx - 124, 544), mask)
            d.ellipse([(cx - 128, 540), (cx + 128, 796)], outline=(*accent, 230), width=4)
        except Exception:
            _center(626, monogram, _load_font(76, weight="extrabold"), (255, 255, 255, 255))
    else:
        _center(626, monogram, _load_font(76, weight="extrabold"), (255, 255, 255, 255))

    tagline = config["brand"].get("tagline", "delivered every 2 hours.")
    _center(860, display_name, _load_font(74, weight="extrabold"), (255, 255, 255, 255))
    _center(956, handle, _load_font(42, weight="bold"), (*accent, 255))
    _center(1046, "Global AI, tech launches & industry news", _load_font(35, weight="medium"), (208, 218, 236, 245))
    _center(1098, tagline, _load_font(35, weight="medium"), (208, 218, 236, 245))

    # CTA pill
    cta = "FOLLOW FOR TECH DROPS"
    cta_font = _load_font(30, weight="extrabold")
    cb = d.textbbox((0, 0), cta, font=cta_font)
    cw = cb[2] - cb[0] + 96
    d.rounded_rectangle([(cx - cw // 2, 1205), (cx + cw // 2, 1291)], radius=43, fill=(*accent, 255))
    d.text((cx - (cb[2] - cb[0]) // 2, 1230), cta, font=cta_font, fill=(6, 10, 20, 255))

    # Prominent news date + source badge on the last slide (as explicitly requested)
    date_label = f"NEWS DATE  •  {script.published_date_ist}"
    date_font = _load_font(28, weight="bold")
    db = d.textbbox((0, 0), date_label, font=date_font)
    dw = db[2] - db[0] + 68
    d.rounded_rectangle(
        [(cx - dw // 2, 1465), (cx + dw // 2, 1532)],
        radius=33,
        fill=(14, 22, 40, 230),
        outline=(*accent, 140),
        width=2,
    )
    d.text((cx - (db[2] - db[0]) // 2, 1482), date_label, font=date_font, fill=(240, 246, 255, 255))
    _center(1568, f"SOURCE: {article.source.upper()}", _load_font(25, weight="bold"), (154, 170, 200, 230))
    return layer


def render_reel(
    article: Article,
    script: ReelScript,
    config: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Render a smooth 30fps dynamic video Reel piped directly into ffmpeg."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _find_ffmpeg()
    w = int(config["video"]["width"])
    h = int(config["video"]["height"])
    fps = int(config["video"].get("fps", 30))
    accent = _hex_to_rgb(config["brand"]["accent_color"])
    handle = config["brand"]["handle"]
    margin = 58

    master_wav, timed_segments, total_dur, smooth_rms = _build_timed_audio(
        script, config, ffmpeg_exe, out_dir, fps
    )
    num_frames = int(math.ceil(total_dur * fps))

    hero_img = _fetch_article_image(article.image_url)
    master_hero = _build_master_hero_canvas(hero_img, w, h, config)
    blurred_hero = master_hero.resize((w, h), Image.Resampling.BILINEAR).filter(
        ImageFilter.GaussianBlur(radius=34)
    ).convert("RGBA")

    scrim = _vertical_gradient_rgba(
        w,
        h,
        [
            (0.0, (5, 8, 16, 175)),
            (0.18, (5, 8, 16, 45)),
            (0.45, (5, 8, 16, 65)),
            (0.62, (5, 8, 16, 190)),
            (0.80, (5, 8, 16, 235)),
            (1.0, (5, 8, 16, 250)),
        ],
    )
    outro_overlay = _build_outro_overlay(w, h, article, script, config)

    font_pill = _load_font(24, weight="bold")
    font_small = _load_font(24, weight="bold")
    font_meta = _load_font(28, weight="bold")
    font_head = _load_font(62 if len(script.headline) > 58 else 68, weight="extrabold")
    font_label = _load_font(26, weight="extrabold")
    font_cap = _load_font(54, weight="extrabold")

    # Pre-wrap headline lines once
    tmp_draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    head_lines = _wrap_text(tmp_draw, script.headline, font_head, w - margin * 2)[:4]
    meta_text = f"{article.source.upper()}  •  {_age_badge(article.age_hours).upper()}"

    # Timing boundaries
    hook_end = timed_segments[0].end + 0.15 if timed_segments else 3.5
    outro_seg_start = timed_segments[-1].start if len(timed_segments) >= 2 else max(4.0, total_dur - 3.2)
    outro_fade_start = max(hook_end + 1.0, outro_seg_start - 0.35)

    out_mp4 = out_dir / "reel.mp4"
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{w}x{h}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-i",
        str(master_wav),
        "-filter_complex",
        "[1:a]aresample=44100,loudnorm=I=-14:TP=-1.5:LRA=9[aout]",
        "-map",
        "0:v",
        "-map",
        "[aout]",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "21",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        "-shortest",
        str(out_mp4),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    snap_hook = int(min(num_frames - 1, max(10, fps * 1.4)))
    snap_body = int(min(num_frames - 1, max(snap_hook + 10, int((hook_end + outro_fade_start) * 0.5 * fps))))
    snap_outro = max(0, num_frames - int(fps * 0.9))

    try:
        for fi in range(num_frames):
            t = fi / float(fps)
            progress = min(1.0, t / max(0.1, total_dur))
            energy = float(smooth_rms[min(fi, len(smooth_rms) - 1)])
            pulse = 0.5 + 0.5 * math.sin(t * 4.5)

            # Butter-smooth continuous sub-pixel zoom + gentle figure-8 camera drift
            zoom = 1.02 + 0.14 * _ease_in_out(progress)
            pan_x = 0.42 * math.sin(progress * math.pi * 1.35)
            pan_y = -0.25 * math.cos(progress * math.pi * 1.1)

            bg_rgb = _sample_subpixel_camera(master_hero, w, h, zoom, pan_x, pan_y)
            frame = bg_rgb.convert("RGBA")
            frame.alpha_composite(scrim)

            # Active segment lookup
            active_seg = timed_segments[0]
            for seg in timed_segments:
                if t >= seg.start - 0.12:
                    active_seg = seg

            # Blend into smooth blurred outro card on final segment
            outro_alpha = _ease_in_out((t - outro_fade_start) / 0.55) if t >= outro_fade_start else 0.0

            if outro_alpha < 0.99:
                d = ImageDraw.Draw(frame, "RGBA")

                # Hook animated headline lower-third (slides up smoothly, fades out gently after hook)
                if t < hook_end + 0.45:
                    enter = _ease_out_cubic(t / 0.48)
                    exit_a = 1.0 - _ease_in_out((t - hook_end) / 0.42) if t > hook_end else 1.0
                    h_alpha = int(255 * exit_a)
                    y_base = 860 + int((1.0 - enter) * 68)

                    # Growing cyan rule
                    bar_w = int(96 * enter)
                    d.rounded_rectangle([(margin, y_base), (margin + bar_w, y_base + 7)], radius=4, fill=(*accent, h_alpha))
                    d.text((margin + 114, y_base - 14), meta_text, font=font_meta, fill=(*accent, h_alpha))

                    hy = y_base + 48
                    step = int(font_head.size * 1.14)
                    for line in head_lines:
                        d.text((margin + 3, hy + 4), line, font=font_head, fill=(0, 0, 0, int(170 * exit_a)))
                        d.text((margin, hy), line, font=font_head, fill=(255, 255, 255, h_alpha))
                        hy += step
                else:
                    # Story body: subtle floating context tag chip + dimmed hero for crisp captions
                    dim = Image.new("RGBA", (w, h), (6, 9, 18, 95))
                    frame.alpha_composite(dim)
                    d = ImageDraw.Draw(frame, "RGBA")
                    seg_age = max(0.0, t - active_seg.start)
                    tag_in = _ease_out_cubic(seg_age / 0.30)
                    tag_txt = active_seg.label
                    tb = d.textbbox((0, 0), tag_txt, font=font_label)
                    tw = tb[2] - tb[0] + 64
                    tx = (w - tw) // 2
                    ty = 1315 + int((1.0 - tag_in) * 20)
                    ta = int(235 * tag_in * (1.0 - outro_alpha))
                    d.rounded_rectangle(
                        [(tx, ty), (tx + tw, ty + 48)],
                        radius=24,
                        fill=(10, 16, 30, ta),
                        outline=(*accent, int(180 * tag_in * (1.0 - outro_alpha))),
                        width=2,
                    )
                    d.text((tx + 32, ty + 10), tag_txt, font=font_label, fill=(*accent, ta))

                # Kinetic word-highlighted captions synced precisely to spoken words
                if outro_alpha < 0.25:
                    _draw_kinetic_caption(frame, active_seg, t, accent, font_cap, y_center=1520)

                # Live RMS voiceover waveform pill & 2D lip-synced presenter avatar
                if outro_alpha < 0.65:
                    _draw_waveform_pill(frame, energy, t, accent, "VG TECH LIVE", font_small)
                    _draw_lipsync_avatar(frame, energy, t, accent)

            # Smooth outro transition with breathing concentric halo
            if outro_alpha > 0.0:
                outro_frame = Image.blend(frame, blurred_hero, min(1.0, outro_alpha))
                outro_layer = outro_overlay.copy()
                # Subtle breathing ring animation
                od = ImageDraw.Draw(outro_layer, "RGBA")
                ring_r = 166 + int(16 * math.sin(t * 2.8))
                od.ellipse(
                    [(w // 2 - ring_r, 668 - ring_r), (w // 2 + ring_r, 668 + ring_r)],
                    outline=(*accent, int(90 + 40 * math.sin(t * 2.8))),
                    width=3,
                )
                if outro_alpha < 1.0:
                    arr_o = np.asarray(outro_layer, dtype=np.float32)
                    arr_o[..., 3] *= outro_alpha
                    outro_layer = Image.fromarray(arr_o.astype(np.uint8), "RGBA")
                outro_frame.alpha_composite(outro_layer)
                frame = outro_frame

            # Minimal top header always cleanly visible (NO slide segments!)
            _draw_minimal_header(frame, article.category, handle, accent, pulse, font_pill)

            # Pixel-smooth continuous bottom progress bar
            pd = ImageDraw.Draw(frame, "RGBA")
            pd.rectangle([(0, h - 10), (w, h)], fill=(255, 255, 255, 45))
            pd.rectangle([(0, h - 10), (int(w * progress), h)], fill=(*accent, 245))

            rgb_out = frame.convert("RGB")
            if fi == snap_hook:
                rgb_out.save(out_dir / "frame_hook.png", "PNG")
            elif fi == snap_body:
                rgb_out.save(out_dir / "frame_body.png", "PNG")
            elif fi == snap_outro:
                rgb_out.save(out_dir / "frame_outro.png", "PNG")

            proc.stdin.write(rgb_out.tobytes())

        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0 or not out_mp4.exists():
            raise RuntimeError(f"ffmpeg encode failed (code {ret}):\n{stderr[-1500:]}")
    except BrokenPipeError:
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        raise RuntimeError(f"ffmpeg pipe closed early:\n{stderr[-1500:]}")

    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"[reel] Rendered smooth 30fps Reel {out_mp4} ({size_mb:.2f} MB, {total_dur:.2f}s, {num_frames} frames).")
    return out_mp4
