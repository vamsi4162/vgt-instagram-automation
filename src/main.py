"""Entry point for VG Tech News automated Instagram Reel & Carousel pipeline."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fetch_news import Article, fetch_latest_article, save_posted_article  # noqa: E402
from make_carousel import render_carousel  # noqa: E402
from make_reel import render_reel  # noqa: E402
from publish import (  # noqa: E402
    host_assets_publicly,
    publish_carousel_via_meta_graph,
    publish_via_meta_graph,
    publish_via_zapier_webhook,
)
from publish_youtube import publish_youtube_short  # noqa: E402
from script_writer import build_reel_script  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hourly Instagram Tech News Reel pipeline.")
    parser.add_argument(
        "--publisher",
        choices=("meta", "zapier", "host_only", "none"),
        default="meta",
        help="Publishing backend (default: meta). 'host_only' uploads the MP4 to a public GitHub Release URL.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch news, build script, and render MP4 without uploading or publishing.",
    )
    parser.add_argument(
        "--skip-enrich",
        action="store_true",
        help="Skip fetching the full article HTML for og:image/description.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT_DIR / "out",
        help="Directory for rendered frames, audio, metadata, and reel.mp4.",
    )
    return parser.parse_args()


def main() -> int:
    load_dotenv(ROOT_DIR / ".env")
    args = parse_args()

    config = json.loads((ROOT_DIR / "config.json").read_text(encoding="utf-8"))
    history_path = ROOT_DIR / "data" / "posted.json"
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    custom_script = os.getenv("CUSTOM_SCRIPT", "").strip()
    custom_title = os.getenv("CUSTOM_TITLE", "").strip()
    if custom_title and not custom_script:
        # Topic/headline-only mode: search Google News RSS for fresh context, then let Gemini write the full script
        import urllib.parse
        import feedparser

        now_iso = datetime.now(timezone.utc).isoformat()
        query = urllib.parse.quote(custom_title[:120])
        search_url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
        summary_parts = [custom_title]
        src_name = config.get("brand", {}).get("display_name", "VG Tech News")
        art_url = search_url
        try:
            feed = feedparser.parse(search_url)
            for entry in (feed.entries or [])[:3]:
                etitle = str(entry.get("title", "")).strip()
                esumm = str(entry.get("summary", "")).strip()
                if etitle:
                    summary_parts.append(etitle)
                if esumm and len(esumm) > 40:
                    summary_parts.append(esumm[:400])
                if entry.get("link") and art_url == search_url:
                    art_url = str(entry["link"])
                if entry.get("source") and isinstance(entry["source"], dict) and entry["source"].get("title"):
                    src_name = str(entry["source"]["title"])
        except Exception as exc:
            print(f"[main] Google News search skipped ({exc}); using topic directly for Gemini.")

        article = Article(
            title=custom_title[:140],
            url=art_url,
            source=src_name,
            category="AI & MODELS",
            published_iso=now_iso,
            age_hours=0.0,
            summary=" ".join(summary_parts)[:2400],
            image_url=None,
            region="GLOBAL",
            score=100.0,
        )
        print(f"[main] Topic-only mode: searching & expanding via Gemini for '{custom_title[:80]}'")
        script = build_reel_script(article, config)
    elif custom_script:
        import re
        from script_writer import ReelScript, build_default_dialogue_from_segments, format_news_date_ist

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", custom_script) if p.strip()]
        if not paragraphs:
            paragraphs = [custom_script]

        # Support optional "DEV: ..." / "ORB: ..." speaker prefixes for two-speaker scripts
        clean_segs: list[str] = []
        speakers: list[str] = []
        for idx, p in enumerate(paragraphs):
            m = re.match(r"^(DEV|ORB|BUJJI|AI|JARVIS)\s*:\s*(.+)$", p, flags=re.IGNORECASE | re.DOTALL)
            if m:
                raw_sp = m.group(1).lower()
                speakers.append("orb" if raw_sp in ("orb", "bujji", "ai", "jarvis") else "dev")
                clean_segs.append(re.sub(r"\s+", " ", m.group(2)).strip())
            else:
                speakers.append("dev" if idx % 2 == 0 else "orb")
                clean_segs.append(re.sub(r"\s+", " ", p).strip())

        headline = custom_title or clean_segs[0][:90]
        now_iso = datetime.now(timezone.utc).isoformat()
        article = Article(
            title=headline,
            url="https://vgtechnews.local/custom",
            source=config.get("brand", {}).get("display_name", "VG Tech News"),
            category="AI & MODELS",
            published_iso=now_iso,
            age_hours=0.0,
            summary=" ".join(clean_segs),
            image_url=None,
            region="GLOBAL",
            score=100.0,
        )
        from script_writer import _dedupe_hashtags
        brand_tag = config.get("instagram", {}).get("brand_hashtag", "")
        hashtags = _dedupe_hashtags(
            [brand_tag] if brand_tag else [],
            list(config.get("instagram", {}).get("default_hashtags", [])),
            brand_tag,
            max_tags=5,
        )
        caption = f"{headline}\n\n" + "\n\n".join(clean_segs) + "\n\n" + " ".join(hashtags)
        pub_ist = format_news_date_ist(now_iso)
        fact_labels = ["KEY UPDATE"] * len(clean_segs)
        dialogue = build_default_dialogue_from_segments(
            headline=headline,
            segments=clean_segs,
            fact_labels=fact_labels,
            source=article.source,
            category=article.category,
            region=article.region,
            published_date_ist=pub_ist,
            handle=config.get("brand", {}).get("handle", "@vgtechnews"),
            display_name=config.get("brand", {}).get("display_name", "VG Tech News"),
            tts_segments=clean_segs,
            speakers=speakers,
        )
        script = ReelScript(
            headline=headline,
            segments=clean_segs,
            fact_labels=fact_labels,
            voiceover=" ".join(clean_segs),
            caption=caption[:2150],
            hashtags=hashtags,
            published_date_ist=pub_ist,
            dialogue=dialogue,
        )
        print(f"[main] Using one-off custom dialogue: {headline} ({len(clean_segs)} turns)")
    else:
        article = fetch_latest_article(
            config=config,
            history_path=history_path,
            enrich_html=not args.skip_enrich,
        )
        script = build_reel_script(article, config)

    (out_dir / "article.json").write_text(
        json.dumps(article.to_dict(), indent=2), encoding="utf-8"
    )
    (out_dir / "script.json").write_text(
        json.dumps(script.to_dict(), indent=2), encoding="utf-8"
    )
    (out_dir / "caption.txt").write_text(script.caption, encoding="utf-8")

    engine = config.get("video", {}).get("engine", "lowpoly")
    if engine == "lowpoly":
        from make_lowpoly_reel import render_lowpoly_reel

        mp4_path = render_lowpoly_reel(article, script, config, out_dir)
    elif engine == "hyperframes":
        if str(ROOT_DIR) not in sys.path:
            sys.path.insert(0, str(ROOT_DIR))
        from renderer_hyperframes.render_hyperframes import render_hyperframes_reel

        mp4_path = render_hyperframes_reel(article, script, config, out_dir)
    elif engine == "html":
        if str(ROOT_DIR) not in sys.path:
            sys.path.insert(0, str(ROOT_DIR))
        from renderer_html.render_html import render_html_reel

        mp4_path = render_html_reel(article, script, config, out_dir)
    else:
        mp4_path = render_reel(article, script, config, out_dir)
    print(f"[main] Reel ready: {mp4_path}")

    post_carousel = bool(config.get("instagram", {}).get("post_carousel", False))
    carousel_paths: list[Path] = []
    if post_carousel:
        carousel_paths = render_carousel(article, script, config, out_dir)
        print(f"[main] Carousel ready: {len(carousel_paths)} slides")

    if args.dry_run or args.publisher == "none":
        print("[main] Dry run complete — skipping upload and publish.")
        return 0

    assets_to_host = [mp4_path, *carousel_paths]
    hosted_urls = host_assets_publicly(assets_to_host)
    video_url = hosted_urls[0]
    carousel_urls = hosted_urls[1:]

    (out_dir / "video_url.txt").write_text(video_url, encoding="utf-8")
    print(f"[main] Public Reel URL: {video_url}")
    if carousel_urls:
        (out_dir / "carousel_urls.json").write_text(
            json.dumps(carousel_urls, indent=2), encoding="utf-8"
        )
        print(f"[main] Public Carousel URLs: {len(carousel_urls)} uploaded")

    if args.publisher == "host_only":
        print("[main] Host-only complete — ready for external publish.")
        return 0

    media_id: str | None = None
    carousel_media_id: str | None = None
    yt_id: str | None = None

    if args.publisher == "meta":
        try:
            media_id = publish_via_meta_graph(video_url, script.caption, config)
        except Exception as exc:
            print(f"[main] Warning: Instagram Reel publish failed: {exc}")
        if carousel_urls:
            try:
                carousel_media_id = publish_carousel_via_meta_graph(
                    carousel_urls, script.caption, config
                )
            except Exception as exc:
                print(f"[main] Warning: Carousel publish failed: {exc}")
    else:
        media_id = publish_via_zapier_webhook(video_url, script.caption, article)

    if config.get("youtube", {}).get("enabled", False):
        try:
            yt_id = publish_youtube_short(mp4_path, article, script, config)
            (out_dir / "youtube_url.txt").write_text(
                f"https://youtube.com/shorts/{yt_id}", encoding="utf-8"
            )
        except Exception as exc:
            print(f"[main] Warning: YouTube Shorts upload failed: {exc}")

    if not (media_id or carousel_media_id or yt_id):
        print("[main] Error: All publishing targets failed.")
        return 1

    max_entries = int(config.get("news", {}).get("max_history_entries", 500))
    save_posted_article(
        history_path,
        article,
        media_id=media_id,
        carousel_media_id=carousel_media_id,
        max_entries=max_entries,
    )
    print(f"[main] Saved posted record to {history_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
