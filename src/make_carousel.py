"""Render a distinct multi-slide 1080x1350 Instagram Carousel from Canva PNG frames."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageOps

from fetch_news import Article
from make_reel import _fetch_article_image, _hex_to_rgb, _load_font, _wrap_text
from script_writer import ReelScript

ROOT_DIR = Path(__file__).resolve().parent.parent
CAROUSEL_WIDTH = 1080
CAROUSEL_HEIGHT = 1350


def _load_template_frame(carousel_dir: Path, filename: str, fallback_bg: tuple[int, int, int]) -> Image.Image:
    path = carousel_dir / filename
    if path.exists():
        img = Image.open(path).convert("RGBA")
        if img.size != (CAROUSEL_WIDTH, CAROUSEL_HEIGHT):
            img = img.resize((CAROUSEL_WIDTH, CAROUSEL_HEIGHT), Image.Resampling.LANCZOS)
        return img
    # Fallback solid canvas if Canva frame is missing
    return Image.new("RGBA", (CAROUSEL_WIDTH, CAROUSEL_HEIGHT), (*fallback_bg, 255))


def _fit_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    weight: str,
    max_width: int,
    max_lines: int,
    start_size: int,
    min_size: int,
) -> tuple[Any, list[str]]:
    for size in range(start_size, min_size - 1, -2):
        font = _load_font(size, weight)
        lines = _wrap_text(draw, text, font, max_width)
        if len(lines) <= max_lines:
            return font, lines
    font = _load_font(min_size, weight)
    lines = _wrap_text(draw, text, font, max_width)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip(" ,.;:-") + "…"
    return font, lines


def _extract_slide_heading(label: str, text: str, fallback: str) -> str:
    """Create a punchy short heading for a breakdown slide distinct from the full body."""
    cleaned_label = (label or "").strip().upper()
    if cleaned_label and cleaned_label not in ("KEY POINT", "DETAILS", "BREAKDOWN"):
        return cleaned_label.title()
    # Otherwise take first short clause
    first = re.split(r"[:.;?!—–]", text.strip())[0].strip()
    words = first.split()
    if 3 <= len(words) <= 8:
        return first
    if len(words) > 8:
        return " ".join(words[:7]).rstrip(",") + "…"
    return fallback


def _extract_discussion_question(segments: list[str], fallback_category: str) -> str:
    for seg in reversed(segments):
        match = re.search(r"([^.!?]*\?)", seg)
        if match:
            q = match.group(1).strip()
            if 12 <= len(q) <= 130:
                return q
    cat = fallback_category.lower()
    if "layoff" in cat:
        return "How should tech teams adapt as AI reshapes hiring? Tell us below."
    if "benchmark" in cat or "model" in cat:
        return "Would you switch to this model for your workflow? Tell us below."
    return "What's your take on this shift in tech? Drop your thoughts below."


def _draw_rounded_image(
    canvas: Image.Image,
    img: Image.Image,
    box: tuple[int, int, int, int],
    radius: int = 22,
    border_color: tuple[int, int, int, int] | None = None,
    border_width: int = 2,
) -> None:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    fitted = ImageOps.fit(img.convert("RGB"), (w, h), method=Image.Resampling.LANCZOS).convert("RGBA")

    # Subtle dark bottom gradient vignette inside the photo
    vignette = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    vd = ImageDraw.Draw(vignette, "RGBA")
    for y in range(int(h * 0.55), h):
        ratio = max(0.0, (y - h * 0.55) / (h * 0.45))
        alpha = int(155 * (ratio ** 1.5))
        vd.line((0, y, w, y), fill=(4, 9, 22, alpha))
    fitted = Image.alpha_composite(fitted, vignette)

    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w, h), radius=radius, fill=255)
    canvas.paste(fitted, (x0, y0), mask)

    if border_color:
        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        ImageDraw.Draw(overlay, "RGBA").rounded_rectangle(
            box, radius=radius, outline=border_color, width=border_width
        )
        canvas.alpha_composite(overlay)


def _draw_circular_logo(
    canvas: Image.Image,
    logo_path: Path,
    center: tuple[int, int],
    diameter: int,
    accent_rgb: tuple[int, int, int],
    secondary_rgb: tuple[int, int, int],
    monogram: str = "VGT",
) -> None:
    cx, cy = center
    r = diameter // 2

    # Soft outer glow ring
    glow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow, "RGBA")
    gd.ellipse((cx - r - 18, cy - r - 18, cx + r + 18, cy + r + 18), fill=(*accent_rgb, 48))
    gd.ellipse((cx - r - 10, cy - r - 10, cx + r + 10, cy + r + 10), fill=(*secondary_rgb, 55))
    glow = glow.filter(ImageFilter.GaussianBlur(14))
    canvas.alpha_composite(glow)

    ring_overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    rd = ImageDraw.Draw(ring_overlay, "RGBA")
    rd.ellipse(
        (cx - r - 6, cy - r - 6, cx + r + 6, cy + r + 6),
        outline=(*accent_rgb, 210),
        width=4,
    )
    canvas.alpha_composite(ring_overlay)

    if logo_path.exists():
        logo = Image.open(logo_path).convert("RGB")
        logo = ImageOps.fit(logo, (diameter, diameter), method=Image.Resampling.LANCZOS).convert("RGBA")
        mask = Image.new("L", (diameter, diameter), 0)
        ImageDraw.Draw(mask).ellipse((0, 0, diameter, diameter), fill=255)
        canvas.paste(logo, (cx - r, cy - r), mask)
    else:
        badge = Image.new("RGBA", (diameter, diameter), (*secondary_rgb, 255))
        bd = ImageDraw.Draw(badge, "RGBA")
        font = _load_font(int(diameter * 0.3), "extrabold")
        tb = bd.textbbox((0, 0), monogram, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        bd.text(((diameter - tw) // 2, (diameter - th) // 2 - 4), monogram, font=font, fill=(255, 255, 255, 255))
        mask = Image.new("L", (diameter, diameter), 0)
        ImageDraw.Draw(mask).ellipse((0, 0, diameter, diameter), fill=255)
        canvas.paste(badge, (cx - r, cy - r), mask)


def _draw_top_left_handle(
    draw: ImageDraw.ImageDraw,
    handle: str,
    bg_rgb: tuple[int, int, int] = (11, 16, 32),
) -> None:
    """Mask the baked-in Canva handle on the top-left header and draw the configured handle."""
    draw.rectangle((56, 34, 420, 88), fill=(*bg_rgb, 255))
    font = _load_font(26, "extrabold")
    draw.text((73, 46), handle, font=font, fill=(248, 250, 252, 255))


def _draw_top_right_tag(
    draw: ImageDraw.ImageDraw,
    text: str,
    accent_rgb: tuple[int, int, int],
    bg_rgb: tuple[int, int, int],
) -> None:
    draw.rectangle((690, 34, 1024, 88), fill=(*bg_rgb, 255))
    font = _load_font(20, "bold")
    tb = draw.textbbox((0, 0), text, font=font)
    tw = tb[2] - tb[0]
    draw.text((1007 - tw, 52), text, font=font, fill=(*accent_rgb, 255))


def _render_cover_slide(
    carousel_dir: Path,
    article: Article,
    script: ReelScript,
    hero_img: Image.Image | None,
    total_slides: int,
    handle: str,
    accent_rgb: tuple[int, int, int],
    secondary_rgb: tuple[int, int, int],
) -> Image.Image:
    canvas = _load_template_frame(carousel_dir, "page_1.png", (7, 10, 18))
    draw = ImageDraw.Draw(canvas, "RGBA")

    # Top-left handle & top-right tag (clean category only, no slide numbers)
    _draw_top_left_handle(draw, handle, (11, 16, 32))
    _draw_top_right_tag(draw, article.category.upper(), accent_rgb, (11, 16, 32))

    # Mask placeholder eyebrow "GLOBAL TECH & AI BRIEF" cleanly (no redundant category/source line)
    draw.rectangle((56, 186, 540, 240), fill=(4, 10, 26, 255))

    # Hero image framed neatly inside the Canva L-brackets
    hero_box = (88, 286, 992, 834)
    if hero_img is not None:
        _draw_rounded_image(
            canvas,
            hero_img,
            hero_box,
            radius=22,
            border_color=(*accent_rgb, 110),
            border_width=2,
        )
    else:
        placeholder = Image.new("RGB", (hero_box[2] - hero_box[0], hero_box[3] - hero_box[1]), (14, 22, 42))
        pd = ImageDraw.Draw(placeholder)
        pd.text((48, 220), article.category.upper(), font=_load_font(42, "extrabold"), fill=accent_rgb)
        pd.text((48, 280), article.source, font=_load_font(30, "medium"), fill=(203, 213, 225))
        _draw_rounded_image(canvas, placeholder, hero_box, radius=22, border_color=(*accent_rgb, 90), border_width=2)

    # Small floating badge on hero image
    draw = ImageDraw.Draw(canvas, "RGBA")
    badge_text = "LATEST BRIEF"
    bfont = _load_font(19, "extrabold")
    bb = draw.textbbox((0, 0), badge_text, font=bfont)
    bw = bb[2] - bb[0]
    draw.rounded_rectangle((116, 316, 116 + bw + 32, 358), radius=10, fill=(7, 10, 18, 210), outline=(*accent_rgb, 180), width=2)
    draw.text((132, 326), badge_text, font=bfont, fill=(*accent_rgb, 255))

    # Mask placeholder "Headline goes here" & subtitle with a crisp opaque dark card
    # so zero ghost text shows while keeping all outer Canva circuit borders intact.
    card_box = (60, 886, 960, 1222)
    card_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(card_layer, "RGBA").rounded_rectangle(
        card_box, radius=20, fill=(3, 9, 24, 255), outline=(*secondary_rgb, 85), width=2
    )
    canvas.alpha_composite(card_layer)
    draw = ImageDraw.Draw(canvas, "RGBA")

    headline = (script.headline or article.title).strip()
    h_font, h_lines = _fit_font(draw, headline, "extrabold", max_width=840, max_lines=3, start_size=56, min_size=38)
    y = 910
    line_h = int(getattr(h_font, "size", 48) * 1.16)
    for line in h_lines:
        draw.text((88, y), line, font=h_font, fill=(248, 250, 252, 255))
        y += line_h

    teaser = (script.segments[0] if script.segments else article.summary).strip()
    t_font, t_lines = _fit_font(draw, teaser, "regular", max_width=840, max_lines=2, start_size=27, min_size=22)
    y = min(y + 18, 1118)
    for line in t_lines:
        draw.text((88, y), line, font=t_font, fill=(186, 200, 224, 255))
        y += int(getattr(t_font, "size", 24) * 1.32)

    # Date stamp bottom-left inside footer zone (clear of Swipe ->)
    meta_font = _load_font(20, "medium")
    draw.text((73, 1258), f"{script.published_date_ist}  •  {handle}", font=meta_font, fill=(148, 163, 184, 255))
    return canvas


def _render_breakdown_slide(
    carousel_dir: Path,
    slide_index: int,
    total_slides: int,
    label: str,
    body_text: str,
    article: Article,
    script: ReelScript,
    handle: str,
    accent_rgb: tuple[int, int, int],
    secondary_rgb: tuple[int, int, int],
) -> Image.Image:
    canvas = _load_template_frame(carousel_dir, "page_2.png", (11, 16, 32))
    bg_rgb = (11, 16, 32)
    draw = ImageDraw.Draw(canvas, "RGBA")

    # Top-left handle & top-right tag (clean category only, no slide numbers)
    _draw_top_left_handle(draw, handle, bg_rgb)
    _draw_top_right_tag(draw, article.category.upper(), accent_rgb, bg_rgb)

    # Mask placeholder eyebrow & headline
    draw.rectangle((56, 162, 1020, 396), fill=(*bg_rgb, 255))

    eyebrow = (label or "KEY TAKEAWAY").upper()
    e_font = _load_font(23, "extrabold")
    draw.text((73, 182), eyebrow, font=e_font, fill=(*accent_rgb, 255))

    heading = _extract_slide_heading(label, body_text, article.category.title())
    if slide_index == 2 and len(script.headline) <= 58:
        heading = script.headline
    h_font, h_lines = _fit_font(draw, heading, "extrabold", max_width=920, max_lines=2, start_size=54, min_size=36)
    hy = 228
    for line in h_lines:
        draw.text((73, hy), line, font=h_font, fill=(248, 250, 252, 255))
        hy += int(getattr(h_font, "size", 46) * 1.18)

    # Body editorial panel composited cleanly with RGBA overlay
    panel_box = (92, 444, 1004, 1094)
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay, "RGBA")
    od.rounded_rectangle(
        panel_box,
        radius=24,
        fill=(18, 25, 48, 235),
        outline=(*secondary_rgb, 95),
        width=2,
    )
    # Minimal glowing accent bar inside card (replaces numbered slide/point pill)
    od.rounded_rectangle((134, 498, 214, 505), radius=4, fill=(*accent_rgb, 235))
    canvas.alpha_composite(overlay)
    draw = ImageDraw.Draw(canvas, "RGBA")

    # Main body copy
    b_font, b_lines = _fit_font(
        draw,
        body_text.strip(),
        "medium",
        max_width=815,
        max_lines=8,
        start_size=44,
        min_size=30,
    )
    by = 548
    line_step = int(getattr(b_font, "size", 40) * 1.38)
    for line in b_lines:
        draw.text((134, by), line, font=b_font, fill=(238, 244, 255, 255))
        by += line_step

    # Subtle metadata strip at bottom of card
    meta_y = 1018
    draw.line((134, meta_y - 18, 960, meta_y - 18), fill=(71, 85, 105, 120), width=1)
    m_font = _load_font(21, "medium")
    draw.text(
        (134, meta_y),
        f"{article.source.upper()}  •  {script.published_date_ist}",
        font=m_font,
        fill=(148, 163, 184, 255),
    )

    # Replace 3 placeholder progress dashes with dynamic count matching total_slides
    draw.rectangle((60, 1244, 460, 1288), fill=(*bg_rgb, 255))
    dash_x = 73
    dash_w = max(26, min(58, int(290 / max(total_slides, 1))))
    dash_gap = 12
    for i in range(1, total_slides + 1):
        color = (*accent_rgb, 255) if i == slide_index else (*secondary_rgb, 155)
        draw.rounded_rectangle((dash_x, 1262, dash_x + dash_w, 1270), radius=4, fill=color)
        dash_x += dash_w + dash_gap

    return canvas


def _render_outro_slide(
    carousel_dir: Path,
    total_slides: int,
    article: Article,
    script: ReelScript,
    config: dict[str, Any],
    accent_rgb: tuple[int, int, int],
    secondary_rgb: tuple[int, int, int],
) -> Image.Image:
    canvas = _load_template_frame(carousel_dir, "page_3.png", (11, 16, 32))
    bg_rgb = (11, 16, 32)
    brand = config.get("brand", {})
    handle = brand.get("handle", "@vgtechnews")
    monogram = brand.get("monogram", "VGT")
    logo_rel = brand.get("logo_path", "assets/logo.jpg")
    logo_path = ROOT_DIR / logo_rel

    draw = ImageDraw.Draw(canvas, "RGBA")

    # Top-left handle & top-right tag (clean category only, no slide numbers)
    _draw_top_left_handle(draw, handle, bg_rgb)
    _draw_top_right_tag(draw, article.category.upper(), accent_rgb, bg_rgb)

    # Mask purple placeholder VGT square cleanly
    draw.rectangle((350, 486, 730, 850), fill=(*bg_rgb, 255))
    _draw_circular_logo(
        canvas,
        logo_path=logo_path,
        center=(540, 668),
        diameter=268,
        accent_rgb=accent_rgb,
        secondary_rgb=secondary_rgb,
        monogram=monogram,
    )

    draw = ImageDraw.Draw(canvas, "RGBA")
    # Mask placeholder question & follow text
    draw.rectangle((60, 882, 1020, 1110), fill=(*bg_rgb, 255))

    question = _extract_discussion_question(script.segments, article.category)
    q_font, q_lines = _fit_font(draw, question, "bold", max_width=880, max_lines=2, start_size=40, min_size=28)
    qy = 892
    for line in q_lines:
        tb = draw.textbbox((0, 0), line, font=q_font)
        tw = tb[2] - tb[0]
        draw.text(((CAROUSEL_WIDTH - tw) // 2, qy), line, font=q_font, fill=(248, 250, 252, 255))
        qy += int(getattr(q_font, "size", 34) * 1.25)

    follow_text = f"Save & share  •  Follow {handle} for latest tech & AI briefs"
    f_font = _load_font(25, "medium")
    fb = draw.textbbox((0, 0), follow_text, font=f_font)
    draw.text(
        ((CAROUSEL_WIDTH - (fb[2] - fb[0])) // 2, max(qy + 18, 992)),
        follow_text,
        font=f_font,
        fill=(148, 163, 184, 255),
    )

    # News date pill (composited via overlay so alpha blends properly into RGB)
    date_text = f"NEWS DATE  •  {script.published_date_ist}"
    d_font = _load_font(21, "bold")
    db = draw.textbbox((0, 0), date_text, font=d_font)
    dw = db[2] - db[0]
    px0 = (CAROUSEL_WIDTH - dw) // 2 - 26
    py0 = max(qy + 70, 1044)
    pill_overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    pod = ImageDraw.Draw(pill_overlay, "RGBA")
    pod.rounded_rectangle(
        (px0, py0, px0 + dw + 52, py0 + 46),
        radius=23,
        fill=(*accent_rgb, 30),
        outline=(*accent_rgb, 170),
        width=2,
    )
    pod.text((px0 + 26, py0 + 10), date_text, font=d_font, fill=(*accent_rgb, 255))
    canvas.alpha_composite(pill_overlay)
    draw = ImageDraw.Draw(canvas, "RGBA")

    # Mask placeholder "Sources and credits: add here" (strictly BELOW the cyan divider line at y=1179..1183)
    draw.rectangle((56, 1200, 980, 1255), fill=(*bg_rgb, 255))
    s_font = _load_font(22, "regular")
    draw.text(
        (73, 1208),
        f"Source: {article.source}  •  {article.category.title()}  •  {handle}",
        font=s_font,
        fill=(148, 163, 184, 255),
    )
    return canvas


def render_carousel(
    article: Article,
    script: ReelScript,
    config: dict[str, Any],
    out_dir: Path,
) -> list[Path]:
    """Render Cover + Breakdown slides + Outro as 1080x1350 PNG files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    brand = config.get("brand", {})
    handle = brand.get("handle", "@vgtechnews")
    accent_rgb = _hex_to_rgb(brand.get("accent_color", "#22D3EE"))
    secondary_rgb = _hex_to_rgb(brand.get("secondary_accent", "#6366F1"))

    carousel_dir_cfg = config.get("instagram", {}).get("carousel_dir", "assets/carousel")
    carousel_dir = ROOT_DIR / carousel_dir_cfg

    # Prepare breakdown items from script segments (excluding pure question outro if redundant)
    breakdown_items: list[tuple[str, str]] = []
    labels = list(script.fact_labels or [])
    for idx, seg in enumerate(script.segments):
        text = seg.strip()
        if not text:
            continue
        label = labels[idx] if idx < len(labels) else f"KEY POINT {idx + 1}"
        # Skip a segment that is purely a short comment-question CTA since Outro displays it
        if idx == len(script.segments) - 1 and "?" in text and len(text.split()) <= 16:
            continue
        breakdown_items.append((label, text))

    # Instagram carousels support 2-10 slides; keep a crisp 4-7 slide deck
    breakdown_items = breakdown_items[:5]
    if not breakdown_items and article.summary:
        breakdown_items.append((article.category, article.summary))

    total_slides = 1 + len(breakdown_items) + 1
    hero_img = _fetch_article_image(article.image_url)

    paths: list[Path] = []

    # Slide 1: Cover
    cover = _render_cover_slide(
        carousel_dir=carousel_dir,
        article=article,
        script=script,
        hero_img=hero_img,
        total_slides=total_slides,
        handle=handle,
        accent_rgb=accent_rgb,
        secondary_rgb=secondary_rgb,
    )
    cover_path = out_dir / "carousel_1.png"
    cover.convert("RGB").save(cover_path, format="PNG", optimize=True)
    paths.append(cover_path)

    # Slides 2..N-1: Editorial Breakdown
    for i, (label, text) in enumerate(breakdown_items, start=2):
        slide = _render_breakdown_slide(
            carousel_dir=carousel_dir,
            slide_index=i,
            total_slides=total_slides,
            label=label,
            body_text=text,
            article=article,
            script=script,
            handle=handle,
            accent_rgb=accent_rgb,
            secondary_rgb=secondary_rgb,
        )
        p = out_dir / f"carousel_{i}.png"
        slide.convert("RGB").save(p, format="PNG", optimize=True)
        paths.append(p)

    # Last Slide: Outro & Discussion
    outro = _render_outro_slide(
        carousel_dir=carousel_dir,
        total_slides=total_slides,
        article=article,
        script=script,
        config=config,
        accent_rgb=accent_rgb,
        secondary_rgb=secondary_rgb,
    )
    outro_path = out_dir / f"carousel_{total_slides}.png"
    outro.convert("RGB").save(outro_path, format="PNG", optimize=True)
    paths.append(outro_path)

    print(f"[carousel] Rendered {len(paths)} slides (1080x1350) into {out_dir}")
    return paths
