"""Render a 1080x1920 vertical Instagram Reel MP4 using Pillow, edge-tts, and ffmpeg."""

from __future__ import annotations

import asyncio
import math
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

USER_AGENT = "VGTAutomationBot/1.0 (+https://instagram.com/vgt_automation)"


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


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _create_gradient(width: int, height: int, top_hex: str, bottom_hex: str) -> Image.Image:
    top = _hex_to_rgb(top_hex)
    bot = _hex_to_rgb(bottom_hex)
    base = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(base)
    for y in range(height):
        t = y / max(1, height - 1)
        color = tuple(int(top[i] + (bot[i] - top[i]) * t) for i in range(3))
        draw.line([(0, y), (width, y)], fill=color)
    return base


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
        if img.width < 200 or img.height < 120:
            return None
        return img
    except Exception:
        return None


def _draw_header(
    draw: ImageDraw.ImageDraw,
    width: int,
    config: dict[str, Any],
    category: str,
    step_index: int,
    total_steps: int,
) -> None:
    accent = _hex_to_rgb(config["brand"]["accent_color"])
    secondary = _hex_to_rgb(config["brand"]["secondary_accent"])
    handle = config["brand"]["handle"]

    # Story-style top progress segments
    margin = 64
    gap = 14
    seg_w = (width - margin * 2 - gap * (total_steps - 1)) // total_steps
    for i in range(total_steps):
        x0 = margin + i * (seg_w + gap)
        x1 = x0 + seg_w
        fill = accent if i <= step_index else (255, 255, 255, 70)
        draw.rounded_rectangle([(x0, 72), (x1, 82)], radius=5, fill=fill)

    # Category pill
    pill_font = _load_font(28, bold=True)
    pill_text = category.upper()
    bbox = draw.textbbox((0, 0), pill_text, font=pill_font)
    pw = bbox[2] - bbox[0] + 44
    draw.rounded_rectangle([(margin, 120), (margin + pw, 178)], radius=29, fill=secondary)
    draw.text((margin + 22, 132), pill_text, font=pill_font, fill=(255, 255, 255))

    # Handle on right
    handle_font = _load_font(30, bold=True)
    hb = draw.textbbox((0, 0), handle, font=handle_font)
    draw.text((width - margin - (hb[2] - hb[0]), 132), handle, font=handle_font, fill=(210, 224, 255))


def _draw_footer(draw: ImageDraw.ImageDraw, width: int, height: int, source: str, timestamp: str) -> None:
    margin = 64
    footer_font = _load_font(26, bold=False)
    draw.line([(margin, height - 150), (width - margin, height - 150)], fill=(255, 255, 255, 55), width=2)
    draw.text((margin, height - 120), f"Source: {source}", font=footer_font, fill=(195, 210, 235))
    tb = draw.textbbox((0, 0), timestamp, font=footer_font)
    draw.text(
        (width - margin - (tb[2] - tb[0]), height - 120),
        timestamp,
        font=footer_font,
        fill=(150, 175, 215),
    )


def _make_base_canvas(
    width: int,
    height: int,
    config: dict[str, Any],
    hero_img: Image.Image | None,
) -> Image.Image:
    if hero_img:
        bg = ImageOps.fit(hero_img, (width, height), method=Image.Resampling.LANCZOS)
        bg = bg.filter(ImageFilter.GaussianBlur(radius=38))
        overlay = Image.new("RGBA", (width, height), (8, 12, 24, 200))
        canvas = bg.convert("RGBA")
        canvas.alpha_composite(overlay)
    else:
        canvas = _create_gradient(
            width,
            height,
            config["brand"]["background_top"],
            config["brand"]["background_bottom"],
        ).convert("RGBA")
        glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        accent = _hex_to_rgb(config["brand"]["accent_color"])
        secondary = _hex_to_rgb(config["brand"]["secondary_accent"])
        gd.ellipse([(-180, -140), (620, 660)], fill=(*secondary, 65))
        gd.ellipse([(520, 1180), (1320, 1980)], fill=(*accent, 55))
        glow = glow.filter(ImageFilter.GaussianBlur(radius=110))
        canvas.alpha_composite(glow)
    return canvas


def _paste_rounded_image(canvas: Image.Image, img: Image.Image, box: tuple[int, int, int, int], radius: int = 34) -> None:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    fitted = ImageOps.fit(img, (w, h), method=Image.Resampling.LANCZOS).convert("RGBA")
    mask = Image.new("L", (w, h), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle([(0, 0), (w, h)], radius=radius, fill=255)
    canvas.paste(fitted, (x0, y0), mask)
    border = ImageDraw.Draw(canvas, "RGBA")
    border.rounded_rectangle(box, radius=radius, outline=(255, 255, 255, 70), width=3)


def _render_slides(
    article: Article,
    script: ReelScript,
    config: dict[str, Any],
    hero_img: Image.Image | None,
    work_dir: Path,
) -> list[Path]:
    width = int(config["video"]["width"])
    height = int(config["video"]["height"])
    accent = _hex_to_rgb(config["brand"]["accent_color"])
    margin = 64
    ts_label = datetime.now(timezone.utc).strftime("%d %b • %H:%M UTC")
    total_slides = 3
    slide_paths: list[Path] = []

    # --- Slide 1: Hook + Hero image + Headline ---
    c1 = _make_base_canvas(width, height, config, hero_img)
    d1 = ImageDraw.Draw(c1, "RGBA")
    _draw_header(d1, width, config, article.category, 0, total_slides)

    y_cursor = 235
    if hero_img:
        _paste_rounded_image(c1, hero_img, (margin, y_cursor, width - margin, y_cursor + 600), radius=36)
        y_cursor += 655
    else:
        y_cursor += 150

    hook_font = _load_font(40, bold=True)
    d1.text((margin, y_cursor), script.hook.upper(), font=hook_font, fill=accent)
    y_cursor += 70

    head_font = _load_font(74 if not hero_img else 64, bold=True)
    head_lines = _wrap_text(d1, script.headline, head_font, width - margin * 2)[:6]
    for line in head_lines:
        d1.text((margin, y_cursor), line, font=head_font, fill=(255, 255, 255))
        y_cursor += int(head_font.size * 1.2)

    _draw_footer(d1, width, height, article.source, ts_label)
    p1 = work_dir / "slide_1.png"
    c1.convert("RGB").save(p1, "PNG")
    slide_paths.append(p1)

    # --- Slide 2: Key Takeaways ---
    c2 = _make_base_canvas(width, height, config, hero_img)
    d2 = ImageDraw.Draw(c2, "RGBA")
    _draw_header(d2, width, config, "KEY TAKEAWAYS", 1, total_slides)

    title_font = _load_font(56, bold=True)
    d2.text((margin, 250), "What you need to know", font=title_font, fill=(255, 255, 255))
    d2.rounded_rectangle([(margin, 336), (margin + 180, 346)], radius=5, fill=accent)

    bullet_font = _load_font(46, bold=False)
    num_font = _load_font(42, bold=True)
    card_y = 420
    for idx, bullet in enumerate(script.bullets[:3], start=1):
        lines = _wrap_text(d2, bullet, bullet_font, width - margin * 2 - 140)[:4]
        card_h = max(195, 76 + len(lines) * 60)
        d2.rounded_rectangle(
            [(margin, card_y), (width - margin, card_y + card_h)],
            radius=30,
            fill=(18, 28, 52, 215),
            outline=(255, 255, 255, 45),
            width=2,
        )
        d2.rounded_rectangle(
            [(margin + 32, card_y + 42), (margin + 104, card_y + 114)],
            radius=20,
            fill=accent,
        )
        num_str = str(idx)
        nb = d2.textbbox((0, 0), num_str, font=num_font)
        d2.text(
            (margin + 68 - (nb[2] - nb[0]) // 2, card_y + 52),
            num_str,
            font=num_font,
            fill=(8, 12, 24),
        )
        ty = card_y + 38
        for line in lines:
            d2.text((margin + 132, ty), line, font=bullet_font, fill=(242, 246, 255))
            ty += 58
        card_y += card_h + 44

    _draw_footer(d2, width, height, article.source, ts_label)
    p2 = work_dir / "slide_2.png"
    c2.convert("RGB").save(p2, "PNG")
    slide_paths.append(p2)

    # --- Slide 3: Branded Outro / Follow CTA ---
    c3 = _make_base_canvas(width, height, config, hero_img)
    d3 = ImageDraw.Draw(c3, "RGBA")
    _draw_header(d3, width, config, "HOURLY TECH DROPS", 2, total_slides)

    badge_font = _load_font(44, bold=True)
    big_font = _load_font(78, bold=True)
    sub_font = _load_font(42, bold=False)

    d3.rounded_rectangle(
        [(margin, 540), (width - margin, 1260)],
        radius=44,
        fill=(14, 22, 42, 225),
        outline=(*accent, 140),
        width=4,
    )
    center_x = width // 2

    def _draw_centered(y: int, text: str, font: ImageFont.ImageFont, fill: tuple[int, ...]) -> None:
        tb = d3.textbbox((0, 0), text, font=font)
        d3.text((center_x - (tb[2] - tb[0]) // 2, y), text, font=font, fill=fill)

    _draw_centered(655, "STAY AHEAD OF TECH", badge_font, accent)
    _draw_centered(760, config["brand"]["display_name"], big_font, (255, 255, 255))
    _draw_centered(890, config["brand"]["handle"], _load_font(54, bold=True), (210, 228, 255))
    _draw_centered(995, "Fresh tech news & launches", sub_font, (195, 210, 235))
    _draw_centered(1055, "every single hour.", sub_font, (195, 210, 235))

    _draw_footer(d3, width, height, article.source, ts_label)
    p3 = work_dir / "slide_3.png"
    c3.convert("RGB").save(p3, "PNG")
    slide_paths.append(p3)

    return slide_paths


async def _synthesize_tts(text: str, voice: str, out_path: Path) -> bool:
    import edge_tts  # imported lazily

    communicate = edge_tts.Communicate(text=text, voice=voice, rate="+6%")
    await communicate.save(str(out_path))
    return out_path.exists() and out_path.stat().st_size > 1000


def _get_media_duration(ffmpeg_exe: str, media_path: Path) -> float | None:
    proc = subprocess.run(
        [ffmpeg_exe, "-i", str(media_path)],
        capture_output=True,
        text=True,
    )
    output = proc.stderr + "\n" + proc.stdout
    for line in output.splitlines():
        if "Duration:" in line:
            part = line.split("Duration:")[1].split(",")[0].strip()
            hms = part.split(":")
            if len(hms) == 3:
                return float(hms[0]) * 3600 + float(hms[1]) * 60 + float(hms[2])
    return None


def _generate_voiceover(
    text: str, voice: str, out_path: Path, ffmpeg_exe: str
) -> tuple[Path | None, float | None]:
    try:
        ok = asyncio.run(_synthesize_tts(text, voice, out_path))
        if ok:
            dur = _get_media_duration(ffmpeg_exe, out_path)
            print(f"[reel] Generated edge-tts voiceover ({dur:.1f}s)." if dur else "[reel] Generated voiceover.")
            return out_path, dur
    except Exception as exc:
        print(f"[reel] edge-tts unavailable ({exc}); using silent AAC track.")
    return None, None


def render_reel(
    article: Article,
    script: ReelScript,
    config: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Build slides, synthesize voiceover, and render an Instagram-ready MP4 Reel."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _find_ffmpeg()
    hero_img = _fetch_article_image(article.image_url)
    slides = _render_slides(article, script, config, hero_img, out_dir)

    audio_path = out_dir / "voiceover.mp3"
    voice = config["video"].get("voice", "en-US-AndrewNeural")
    actual_audio, audio_dur = _generate_voiceover(script.voiceover, voice, audio_path, ffmpeg_exe)

    min_slide = float(config["video"].get("min_slide_seconds", 3.5))
    outro_sec = float(config["video"].get("outro_seconds", 2.8))
    max_dur = float(config["video"].get("max_duration_seconds", 55))
    fps = int(config["video"].get("fps", 30))

    total_dur = min(max_dur, max(12.0, (audio_dur or 14.0) + 0.8))
    fade = 0.45
    d1 = max(min_slide, round(total_dur * 0.42, 2))
    d2 = max(min_slide, round(total_dur * 0.42, 2))
    d3 = max(outro_sec, round(total_dur - d1 - d2 + 2 * fade, 2))
    total_video_dur = round(d1 + d2 + d3 - 2 * fade, 2)

    out_mp4 = out_dir / "reel.mp4"
    offsets = [d1 - fade, d1 + d2 - 2 * fade]

    cmd = [
        ffmpeg_exe,
        "-y",
        "-loop",
        "1",
        "-t",
        f"{d1:.2f}",
        "-i",
        str(slides[0]),
        "-loop",
        "1",
        "-t",
        f"{d2:.2f}",
        "-i",
        str(slides[1]),
        "-loop",
        "1",
        "-t",
        f"{d3:.2f}",
        "-i",
        str(slides[2]),
    ]

    if actual_audio:
        cmd.extend(["-i", str(actual_audio)])
    else:
        cmd.extend(["-f", "lavfi", "-t", f"{total_video_dur:.2f}", "-i", "anullsrc=r=44100:cl=stereo"])

    filter_complex = (
        f"[0:v]fps={fps},format=yuv420p,setsar=1[v0];"
        f"[1:v]fps={fps},format=yuv420p,setsar=1[v1];"
        f"[2:v]fps={fps},format=yuv420p,setsar=1[v2];"
        f"[v0][v1]xfade=transition=fade:duration={fade}:offset={offsets[0]:.2f}[v01];"
        f"[v01][v2]xfade=transition=fade:duration={fade}:offset={offsets[1]:.2f}[vout];"
        f"[3:a]aresample=44100,apad=whole_dur={total_video_dur:.2f}[aout]"
    )

    cmd.extend(
        [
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
            "23",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
    )

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out_mp4.exists():
        raise RuntimeError(f"ffmpeg failed:\n{proc.stderr[-1500:]}")

    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"[reel] Rendered {out_mp4} ({size_mb:.2f} MB, ~{total_video_dur:.1f}s).")
    return out_mp4
