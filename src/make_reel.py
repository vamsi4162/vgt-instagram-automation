"""Render a modern, editorial 1080x1920 vertical Instagram Reel with real neural TTS."""

from __future__ import annotations

import asyncio
import math
import os
import shutil
import subprocess
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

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
    """Load modern geometric sans fonts first, falling back cleanly across OSes."""
    font_map = {
        "extrabold": [
            str(FONTS_DIR / "PlusJakartaSans-ExtraBold.ttf"),
            str(FONTS_DIR / "Inter-ExtraBold.ttf"),
            str(FONTS_DIR / "Inter-Bold.ttf"),
            "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Black.ttf",
            "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
        ],
        "bold": [
            str(FONTS_DIR / "PlusJakartaSans-Bold.ttf"),
            str(FONTS_DIR / "Inter-Bold.ttf"),
            "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
        ],
        "medium": [
            str(FONTS_DIR / "PlusJakartaSans-Medium.ttf"),
            str(FONTS_DIR / "Inter-Medium.ttf"),
            "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Medium.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
        ],
        "regular": [
            str(FONTS_DIR / "PlusJakartaSans-Regular.ttf"),
            str(FONTS_DIR / "Inter-Regular.ttf"),
            "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Regular.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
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


def _vertical_gradient_rgba(
    width: int,
    height: int,
    stops: list[tuple[float, tuple[int, int, int, int]]],
) -> Image.Image:
    """Fast 1px-wide vertical gradient scaled across canvas."""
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


def _add_subtle_grid(canvas: Image.Image, step: int = 72, alpha: int = 14) -> None:
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay, "RGBA")
    w, h = canvas.size
    for x in range(0, w, step):
        od.line([(x, 0), (x, h)], fill=(255, 255, 255, alpha), width=1)
    for y in range(0, h, step):
        od.line([(0, y), (w, y)], fill=(255, 255, 255, alpha), width=1)
    canvas.alpha_composite(overlay)


def _add_glow_orb(
    canvas: Image.Image,
    cx: int,
    cy: int,
    radius: int,
    rgb: tuple[int, int, int],
    alpha: int = 85,
) -> None:
    glow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow, "RGBA")
    gd.ellipse([(cx - radius, cy - radius), (cx + radius, cy + radius)], fill=(*rgb, alpha))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=int(radius * 0.48)))
    canvas.alpha_composite(glow)


def _age_badge(hours: float) -> str:
    if hours < 1:
        mins = max(1, int(round(hours * 60)))
        return f"{mins}m ago"
    if hours < 24:
        return f"{int(round(hours))}h ago"
    return datetime.now(timezone.utc).strftime("%d %b")


def _draw_top_bar(
    canvas: Image.Image,
    config: dict[str, Any],
    badge_text: str,
    step_index: int,
    total_steps: int,
) -> None:
    w = canvas.width
    margin = 68
    accent = _hex_to_rgb(config["brand"]["accent_color"])
    handle = config["brand"]["handle"]
    d = ImageDraw.Draw(canvas, "RGBA")

    # Top story segments (kept cleanly below Instagram Reels top UI)
    gap = 12
    seg_w = (w - margin * 2 - gap * (total_steps - 1)) // total_steps
    for i in range(total_steps):
        x0 = margin + i * (seg_w + gap)
        x1 = x0 + seg_w
        fill = (*accent, 255) if i <= step_index else (255, 255, 255, 85)
        d.rounded_rectangle([(x0, 96), (x1, 104)], radius=4, fill=fill)

    # Glass badge with glowing live dot
    pill_font = _load_font(26, weight="bold")
    tb = d.textbbox((0, 0), badge_text.upper(), font=pill_font)
    pw = tb[2] - tb[0] + 78
    ph = 58
    d.rounded_rectangle(
        [(margin, 134), (margin + pw, 134 + ph)],
        radius=29,
        fill=(10, 14, 26, 200),
        outline=(255, 255, 255, 55),
        width=2,
    )
    d.ellipse([(margin + 22, 154), (margin + 38, 170)], fill=(*accent, 255))
    d.text((margin + 52, 146), badge_text.upper(), font=pill_font, fill=(255, 255, 255, 255))

    # Sleek handle chip on right
    hf = _load_font(26, weight="bold")
    hb = d.textbbox((0, 0), handle, font=hf)
    hw = hb[2] - hb[0] + 44
    d.rounded_rectangle(
        [(w - margin - hw, 134), (w - margin, 134 + ph)],
        radius=29,
        fill=(10, 14, 26, 190),
        outline=(255, 255, 255, 45),
        width=2,
    )
    d.text((w - margin - hw + 22, 146), handle, font=hf, fill=(226, 236, 255, 255))


def _render_slide_1(
    article: Article,
    script: ReelScript,
    config: dict[str, Any],
    hero_img: Image.Image | None,
    out_path: Path,
) -> None:
    """Full-bleed editorial cover with dramatic gradient scrim & Reels-safe typography."""
    w, h = int(config["video"]["width"]), int(config["video"]["height"])
    accent = _hex_to_rgb(config["brand"]["accent_color"])
    secondary = _hex_to_rgb(config["brand"]["secondary_accent"])
    margin = 68

    canvas = Image.new("RGBA", (w, h), (7, 10, 18, 255))
    if hero_img:
        hero_h = int(h * 0.64)
        top_photo = ImageOps.fit(hero_img, (w, hero_h), method=Image.Resampling.LANCZOS).convert("RGBA")
        # Subtle blurred ambient continuation behind lower half
        low_blur = ImageOps.fit(hero_img, (w, h), method=Image.Resampling.LANCZOS).filter(
            ImageFilter.GaussianBlur(radius=60)
        ).convert("RGBA")
        canvas.alpha_composite(low_blur)
        canvas.alpha_composite(_vertical_gradient_rgba(w, h, [(0.0, (7, 10, 18, 190)), (1.0, (6, 8, 15, 245))]))
        canvas.alpha_composite(top_photo, (0, 0))
        # Multi-stop cinematic scrim fading photo seamlessly into deep obsidian
        scrim = _vertical_gradient_rgba(
            w,
            h,
            [
                (0.0, (6, 9, 18, 175)),
                (0.16, (6, 9, 18, 45)),
                (0.36, (6, 9, 18, 30)),
                (0.50, (6, 9, 18, 195)),
                (0.62, (6, 9, 18, 245)),
                (1.0, (6, 8, 15, 255)),
            ],
        )
        canvas.alpha_composite(scrim)
        _add_glow_orb(canvas, 180, 1180, 320, accent, alpha=38)
        _add_glow_orb(canvas, 920, 1460, 300, secondary, alpha=42)
    else:
        _add_glow_orb(canvas, 220, 420, 420, secondary, alpha=70)
        _add_glow_orb(canvas, 860, 1340, 420, accent, alpha=60)
        _add_subtle_grid(canvas, step=72, alpha=16)

    _draw_top_bar(canvas, config, article.category, 0, 3)
    d = ImageDraw.Draw(canvas, "RGBA")

    # Source + recency meta line directly above headline
    y = 920 if hero_img else 660
    meta_font = _load_font(30, weight="bold")
    meta_text = f"{article.source.upper()}  •  {_age_badge(article.age_hours).upper()}"
    d.rounded_rectangle([(margin, y), (margin + 56, y + 6)], radius=3, fill=(*accent, 255))
    d.text((margin + 74, y - 16), meta_text, font=meta_font, fill=(*accent, 255))
    y += 52

    # Punchy display headline
    head_font = _load_font(74 if len(script.headline) < 62 else 64, weight="extrabold")
    head_lines = _wrap_text(d, script.headline, head_font, w - margin * 2)[:4]
    line_step = int(head_font.size * 1.15)
    for line in head_lines:
        # Subtle shadow for crisp legibility
        d.text((margin + 2, y + 4), line, font=head_font, fill=(0, 0, 0, 160))
        d.text((margin, y), line, font=head_font, fill=(255, 255, 255, 255))
        y += line_step

    y += 30
    # Teaser deck
    teaser_font = _load_font(38, weight="medium")
    teaser_lines = _wrap_text(d, script.teaser, teaser_font, w - margin * 2)[:3]
    for line in teaser_lines:
        d.text((margin, y), line, font=teaser_font, fill=(203, 213, 232, 245))
        y += 54

    # Sleek divider + cue anchored near bottom safe zone (above Reels overlay)
    cue_y = 1650
    d.line([(margin, cue_y), (w - margin, cue_y)], fill=(255, 255, 255, 42), width=2)
    cue_font = _load_font(30, weight="bold")
    d.text((margin, cue_y + 28), "KEY TAKEAWAYS NEXT", font=cue_font, fill=(*accent, 240))
    d.text((w - margin - 38, cue_y + 26), "→", font=_load_font(36, weight="bold"), fill=(255, 255, 255, 230))

    canvas.convert("RGB").save(out_path, "PNG")


def _render_slide_2(
    article: Article,
    script: ReelScript,
    config: dict[str, Any],
    hero_img: Image.Image | None,
    out_path: Path,
) -> None:
    """Modern glassmorphic 3-point breakdown with mini hero continuity header."""
    w, h = int(config["video"]["width"]), int(config["video"]["height"])
    accent = _hex_to_rgb(config["brand"]["accent_color"])
    secondary = _hex_to_rgb(config["brand"]["secondary_accent"])
    margin = 68

    canvas = Image.new("RGBA", (w, h), (7, 10, 18, 255))
    if hero_img:
        bg = ImageOps.fit(hero_img, (w, h), method=Image.Resampling.LANCZOS).filter(
            ImageFilter.GaussianBlur(radius=65)
        ).convert("RGBA")
        canvas.alpha_composite(bg)
        canvas.alpha_composite(_vertical_gradient_rgba(w, h, [(0.0, (7, 10, 18, 215)), (1.0, (6, 8, 15, 245))]))
    _add_glow_orb(canvas, 900, 320, 380, secondary, alpha=52)
    _add_glow_orb(canvas, 160, 1480, 380, accent, alpha=42)
    _add_subtle_grid(canvas, step=72, alpha=12)

    _draw_top_bar(canvas, config, "KEY TAKEAWAYS", 1, 3)
    d = ImageDraw.Draw(canvas, "RGBA")

    # Compact editorial header recap with mini thumbnail
    header_y = 248
    if hero_img:
        thumb_sz = 132
        thumb = ImageOps.fit(hero_img, (thumb_sz, thumb_sz), method=Image.Resampling.LANCZOS).convert("RGBA")
        mask = Image.new("L", (thumb_sz, thumb_sz), 0)
        ImageDraw.Draw(mask).rounded_rectangle([(0, 0), (thumb_sz, thumb_sz)], radius=24, fill=255)
        canvas.paste(thumb, (margin, header_y), mask)
        d.rounded_rectangle(
            [(margin, header_y), (margin + thumb_sz, header_y + thumb_sz)],
            radius=24,
            outline=(255, 255, 255, 65),
            width=2,
        )
        tx = margin + thumb_sz + 32
    else:
        tx = margin

    d.text((tx, header_y + 2), "THE BREAKDOWN", font=_load_font(26, weight="bold"), fill=(*accent, 255))
    mini_font = _load_font(31, weight="bold")
    mini_lines = _wrap_text(d, script.headline, mini_font, w - margin - tx)
    if len(mini_lines) > 2:
        mini_lines = mini_lines[:2]
        mini_lines[1] = mini_lines[1].rstrip(" .,;:-") + "…"
    my = header_y + 42
    for line in mini_lines:
        d.text((tx, my), line, font=mini_font, fill=(245, 248, 255, 255))
        my += 42

    # 3 spacious glass cards filling the vertical sweet spot cleanly
    card_top = 456
    card_bottom_limit = 1560
    available = card_bottom_limit - card_top
    gap = 40
    card_h = (available - gap * 2) // 3  # ~341px per card for bold balanced rhythm

    num_font = _load_font(32, weight="extrabold")
    bullet_font = _load_font(42, weight="medium")

    for idx, bullet in enumerate(script.bullets[:3]):
        y0 = card_top + idx * (card_h + gap)
        y1 = y0 + card_h

        # Glass card surface
        d.rounded_rectangle(
            [(margin, y0), (w - margin, y1)],
            radius=32,
            fill=(16, 22, 38, 212),
            outline=(255, 255, 255, 38),
            width=2,
        )
        # Sleek glowing left accent bar (inset cleanly inside card)
        d.rounded_rectangle(
            [(margin + 28, y0 + 38), (margin + 36, y1 - 38)],
            radius=4,
            fill=(*accent, 245) if idx % 2 == 0 else (*secondary, 245),
        )
        # Number label + text with generous right padding (60px inside card)
        d.text(
            (margin + 68, y0 + 40),
            f"0{idx + 1}",
            font=num_font,
            fill=(*accent, 255) if idx % 2 == 0 else (165, 180, 252, 255),
        )
        text_max_w = w - margin - 60 - (margin + 68)
        lines = _wrap_text(d, bullet, bullet_font, text_max_w)[:4]
        text_y = y0 + 96
        for line in lines:
            d.text((margin + 68, text_y), line, font=bullet_font, fill=(241, 245, 255, 255))
            text_y += 54

    # Attribution bar near bottom safe zone
    attr_y = 1650
    d.line([(margin, attr_y), (w - margin, attr_y)], fill=(255, 255, 255, 42), width=2)
    d.text(
        (margin, attr_y + 28),
        f"SOURCE: {article.source.upper()}",
        font=_load_font(28, weight="bold"),
        fill=(195, 210, 235, 240),
    )
    right_label = "FULL LINK IN CAPTION"
    right_font = _load_font(24, weight="medium")
    rb = d.textbbox((0, 0), right_label, font=right_font)
    d.text(
        (w - margin - (rb[2] - rb[0]), attr_y + 30),
        right_label,
        font=right_font,
        fill=(148, 163, 194, 220),
    )

    canvas.convert("RGB").save(out_path, "PNG")


def _render_slide_3(
    article: Article,
    config: dict[str, Any],
    hero_img: Image.Image | None,
    out_path: Path,
) -> None:
    """Minimalist high-contrast branded outro card."""
    w, h = int(config["video"]["width"]), int(config["video"]["height"])
    accent = _hex_to_rgb(config["brand"]["accent_color"])
    secondary = _hex_to_rgb(config["brand"]["secondary_accent"])
    monogram = config["brand"].get("monogram", "VGT")
    display_name = config["brand"]["display_name"]
    handle = config["brand"]["handle"]
    cx = w // 2

    canvas = Image.new("RGBA", (w, h), (7, 10, 18, 255))
    if hero_img:
        bg = ImageOps.fit(hero_img, (w, h), method=Image.Resampling.LANCZOS).filter(
            ImageFilter.GaussianBlur(radius=75)
        ).convert("RGBA")
        canvas.alpha_composite(bg)
        canvas.alpha_composite(_vertical_gradient_rgba(w, h, [(0.0, (7, 10, 18, 225)), (1.0, (5, 7, 14, 248))]))

    _add_glow_orb(canvas, cx, 780, 340, accent, alpha=68)
    _add_glow_orb(canvas, cx, 880, 380, secondary, alpha=50)
    _add_subtle_grid(canvas, step=72, alpha=14)

    _draw_top_bar(canvas, config, "HOURLY DROPS", 2, 3)
    d = ImageDraw.Draw(canvas, "RGBA")

    def _center(y: int, text: str, font: ImageFont.ImageFont, fill: tuple[int, ...]) -> None:
        tb = d.textbbox((0, 0), text, font=font)
        d.text((cx - (tb[2] - tb[0]) // 2, y), text, font=font, fill=fill)

    # Geometric concentric emblem
    d.ellipse([(cx - 170, 560), (cx + 170, 900)], outline=(*accent, 55), width=2)
    d.ellipse([(cx - 126, 604), (cx + 126, 856)], fill=(12, 18, 34, 240), outline=(*accent, 210), width=4)
    _center(688, monogram, _load_font(78, weight="extrabold"), (255, 255, 255, 255))

    _center(965, display_name, _load_font(76, weight="extrabold"), (255, 255, 255, 255))
    _center(1062, handle, _load_font(44, weight="bold"), (*accent, 255))
    _center(1152, "Breaking tech news & new launches", _load_font(38, weight="medium"), (203, 213, 232, 245))
    _center(1206, "delivered every single hour.", _load_font(38, weight="medium"), (203, 213, 232, 245))

    # Solid high-contrast CTA pill
    cta_text = "FOLLOW FOR HOURLY DROPS"
    cta_font = _load_font(32, weight="extrabold")
    cb = d.textbbox((0, 0), cta_text, font=cta_font)
    cw = cb[2] - cb[0] + 104
    ch = 92
    d.rounded_rectangle([(cx - cw // 2, 1320), (cx + cw // 2, 1320 + ch)], radius=46, fill=(*accent, 255))
    d.text((cx - (cb[2] - cb[0]) // 2, 1347), cta_text, font=cta_font, fill=(6, 10, 20, 255))

    _center(1640, f"NEXT UPDATE IN 1 HOUR  •  SOURCE: {article.source.upper()}", _load_font(26, weight="bold"), (148, 163, 194, 220))

    canvas.convert("RGB").save(out_path, "PNG")


def _get_media_duration(ffmpeg_exe: str, media_path: Path) -> float | None:
    proc = subprocess.run([ffmpeg_exe, "-i", str(media_path)], capture_output=True, text=True)
    output = proc.stderr + "\n" + proc.stdout
    for line in output.splitlines():
        if "Duration:" in line:
            part = line.split("Duration:")[1].split(",")[0].strip()
            hms = part.split(":")
            if len(hms) == 3:
                return float(hms[0]) * 3600 + float(hms[1]) * 60 + float(hms[2])
    return None


def _try_kokoro(text: str, config: dict[str, Any], out_wav: Path) -> bool:
    model_path = MODELS_DIR / "kokoro-v1.0.int8.onnx"
    voices_path = MODELS_DIR / "voices-v1.0.bin"
    if not (model_path.exists() and voices_path.exists()):
        print("[tts] Kokoro model files not found in models/, skipping Kokoro.")
        return False
    try:
        import soundfile as sf  # type: ignore
        from kokoro_onnx import Kokoro  # type: ignore

        kokoro = Kokoro(str(model_path), str(voices_path))
        voice = config["video"].get("kokoro_voice", "am_michael")
        speed = float(config["video"].get("kokoro_speed", 1.06))
        samples, sample_rate = kokoro.create(text, voice=voice, speed=speed, lang="en-us")
        sf.write(str(out_wav), samples, sample_rate)
        if out_wav.exists() and out_wav.stat().st_size > 8000:
            print(f"[tts] Generated Kokoro neural voiceover ({voice}, {out_wav.stat().st_size // 1024} KB).")
            return True
    except Exception as exc:
        print(f"[tts] Kokoro failed ({exc}); falling back.")
    return False


def _try_gtts(text: str, out_mp3: Path) -> bool:
    try:
        from gtts import gTTS  # type: ignore

        tts = gTTS(text=text, lang="en", tld="com", slow=False)
        tts.save(str(out_mp3))
        if out_mp3.exists() and out_mp3.stat().st_size > 4000:
            print(f"[tts] Generated gTTS backup voiceover ({out_mp3.stat().st_size // 1024} KB).")
            return True
    except Exception as exc:
        print(f"[tts] gTTS failed ({exc}); falling back.")
    return False


async def _edge_save(text: str, voice: str, out_mp3: Path) -> None:
    import edge_tts  # type: ignore

    communicate = edge_tts.Communicate(text=text, voice=voice, rate="+6%")
    await communicate.save(str(out_mp3))


def _try_edge_tts(text: str, config: dict[str, Any], out_mp3: Path) -> bool:
    voice = config["video"].get("edge_voice", "en-US-AndrewNeural")
    try:
        asyncio.run(_edge_save(text, voice, out_mp3))
        if out_mp3.exists() and out_mp3.stat().st_size > 4000:
            print(f"[tts] Generated edge-tts voiceover ({voice}).")
            return True
    except Exception as exc:
        print(f"[tts] edge-tts failed ({exc}).")
    return False


def _generate_voiceover(
    text: str,
    config: dict[str, Any],
    out_dir: Path,
    ffmpeg_exe: str,
) -> tuple[Path, float]:
    """Guaranteed non-silent voiceover cascade: Kokoro (local) -> gTTS -> edge-tts."""
    wav_path = out_dir / "voiceover.wav"
    mp3_path = out_dir / "voiceover.mp3"

    preferred = config["video"].get("tts_engine", "kokoro")
    order = ["kokoro", "gtts", "edge"] if preferred == "kokoro" else ["edge", "kokoro", "gtts"]

    chosen: Path | None = None
    for engine in order:
        if engine == "kokoro" and _try_kokoro(text, config, wav_path):
            chosen = wav_path
            break
        if engine == "gtts" and _try_gtts(text, mp3_path):
            chosen = mp3_path
            break
        if engine == "edge" and _try_edge_tts(text, config, mp3_path):
            chosen = mp3_path
            break

    if not chosen:
        raise RuntimeError(
            "All TTS engines (Kokoro, gTTS, edge-tts) failed. Refusing to render a silent Reel."
        )

    dur = _get_media_duration(ffmpeg_exe, chosen)
    if not dur or dur < 2.0:
        raise RuntimeError(f"Generated voiceover looks invalid (duration={dur}).")
    print(f"[tts] Final voiceover duration: {dur:.2f}s ({chosen.name})")
    return chosen, dur


def render_reel(
    article: Article,
    script: ReelScript,
    config: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Build redesigned slides, synthesize real neural voiceover, and render MP4 with motion."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _find_ffmpeg()
    hero_img = _fetch_article_image(article.image_url)

    p1 = out_dir / "slide_1.png"
    p2 = out_dir / "slide_2.png"
    p3 = out_dir / "slide_3.png"
    _render_slide_1(article, script, config, hero_img, p1)
    _render_slide_2(article, script, config, hero_img, p2)
    _render_slide_3(article, config, hero_img, p3)

    audio_path, audio_dur = _generate_voiceover(script.voiceover, config, out_dir, ffmpeg_exe)

    w = int(config["video"]["width"])
    h = int(config["video"]["height"])
    fps = int(config["video"].get("fps", 30))
    min_slide = float(config["video"].get("min_slide_seconds", 3.8))
    outro_sec = float(config["video"].get("outro_seconds", 2.9))
    max_dur = float(config["video"].get("max_duration_seconds", 55))
    accent_hex = config["brand"]["accent_color"].lstrip("#")

    fade = 0.40
    total_dur = min(max_dur, max(13.0, audio_dur + 1.4))
    d1 = max(min_slide, round(total_dur * 0.36, 2))
    d3 = max(outro_sec, 3.0)
    d2 = max(min_slide, round(total_dur - d1 - d3 + 2 * fade, 2))
    total_video_dur = round(d1 + d2 + d3 - 2 * fade, 2)

    out_mp4 = out_dir / "reel.mp4"
    frames_s1 = max(30, int(round(d1 * fps)))
    offsets = [round(d1 - fade, 2), round(d1 + d2 - 2 * fade, 2)]

    # Gentle cinematic push-in on Slide 1 + smooth fades + continuous bottom progress bar + loudnorm voice
    filter_complex = (
        f"[0:v]zoompan=z='min(zoom+0.00055,1.08)':d={frames_s1}:"
        f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={w}x{h}:fps={fps},format=yuv420p,setsar=1[v0];"
        f"[1:v]fps={fps},format=yuv420p,setsar=1[v1];"
        f"[2:v]fps={fps},format=yuv420p,setsar=1[v2];"
        f"[v0][v1]xfade=transition=slideleft:duration={fade}:offset={offsets[0]:.2f}[v01];"
        f"[v01][v2]xfade=transition=fade:duration={fade}:offset={offsets[1]:.2f}[vx];"
        f"color=c=0x{accent_hex}@0.95:s={w}x12:r={fps}:d={total_video_dur:.2f}[bar];"
        f"[vx]drawbox=x=0:y={h-12}:w={w}:h=12:color=white@0.20:t=fill[vbg];"
        f"[vbg][bar]overlay=x='-w+(w*t/{total_video_dur:.2f})':y={h-12}:shortest=1[vout];"
        f"[3:a]aresample=44100,loudnorm=I=-16:TP=-1.5:LRA=11,apad=whole_dur={total_video_dur:.2f}[aout]"
    )

    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(p1),
        "-loop",
        "1",
        "-t",
        f"{d2:.2f}",
        "-i",
        str(p2),
        "-loop",
        "1",
        "-t",
        f"{d3:.2f}",
        "-i",
        str(p3),
        "-i",
        str(audio_path),
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-t",
        f"{math.ceil(total_video_dur * 10) / 10:.2f}",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "22",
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
        str(out_mp4),
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out_mp4.exists():
        raise RuntimeError(f"ffmpeg failed:\n{proc.stderr[-2000:]}")

    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"[reel] Rendered {out_mp4} ({size_mb:.2f} MB, ~{total_video_dur:.1f}s) with voiceover.")
    return out_mp4
