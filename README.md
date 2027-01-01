# Automated Global Tech & AI Instagram Reels

A **\$0/month, fully remote** Instagram Reels automation powered by **GitHub Actions**, **Gemini AI**, **Kokoro neural TTS**, and the **Meta Graph API**—no server or always-on laptop required.

Fork this repository, customize `config.json` with your brand & feeds, add two secrets, and launch your own automated tech/AI Reels channel in ~10 minutes.

```mermaid
flowchart LR
    A["RSS Feeds (Global, India, China, AI, Layoffs)"] --> B["Score & Deduplicate (data/posted.json)"]
    B --> C["Gemini AI Script + Interactive CTA + Hashtags"]
    C --> D["Dual-Voice Kokoro TTS (Dev + Bujji Orb) + 60fps RMS Envelopes"]
    D --> E["60fps Low-Poly 3D Compositor (Pillow + NumPy + FFmpeg)"]
    E --> F["Public MP4 Host (GitHub Releases / Cloudinary)"]
    F --> G["Instagram Graph API (REELS publish)"]
    G --> H["Commit posted.json history"]
```

## Features
- **Global tech coverage out of the box:** AI model releases, benchmarks, Silicon Valley startups, **India tech** (Inc42, YourStory, ET Tech), **China tech** (SCMP Tech, TechNode), and **AI layoffs / voluntary exit plans**.
- **Duplicate-free:** Tracks every published URL in `data/posted.json` and commits updates automatically after each live post.
- **Upbeat two-speaker AI scripts:** Uses **Gemini (`GEMINI_API_KEY`)** to craft punchy ~30–40 s dialogues between the **Dev** and **Bujji AI orb**, plus structured overlay cards, interactive comment questions, and high-reach hashtags (falls back cleanly to rule-based RSS dialogue if no key is set). Supports `DEV:` / `ORB:` prefixes in `CUSTOM_SCRIPT`.
- **Dual neural voiceovers (never IP-blocked):** Uses **`kokoro-onnx`** offline in GitHub Actions with distinct voices (`dev_voice: am_michael`, `orb_voice: af_heart`), plus `edge-tts` / `gTTS` backups and `loudnorm` mastering (`-14 LUFS`).
- **True 60 fps Low-Poly 3D Dev + Bujji/Jarvis Orb style (`engine: "lowpoly"`):**
  - Pixel-locked 4-frame assets in `assets/lowpoly/` (`frame_closed.png`, `frame_half.png`, `frame_open.png`, `frame_blink.png` + `scene_meta.json`)
  - Zero-blur **Dev lip sync** (`CLOSED → HALF → OPEN`) via tight feathered mouth ellipse driven by 60 fps RMS envelope (attack `0.20`, release `0.11`, 5-tap moving average)
  - Independent smoothstep **Dev eye blinks** (~0.28 s every ~3.8 s) masked strictly behind glasses frames
  - Live **Orb visor synthesis**: clears baked-in static waveform with sampled dark visor RGB, renders centered 9-bar glowing cyan audio-reactive waveform (settling to a calm flat cyan line when quiet), plus smooth oval-eye blinks every ~3.5 s
  - Zero audio-driven camera bob; sub-pixel bicubic `EXTENT` zooms only (`wide 1.00→1.025`, `dev 1.48→1.52`, `orb 1.56→1.60`)
  - Floating dark macOS-style cards in the upper third (`hero`, `grid`, `checklist`, `verify`, `cta + Bookmarked badge`) using the `#12161c / #0c0f15 / #3a4852 / #2dd4bf / #98f5fa` palette
  - Centered ~41 px crisp serif subtitles with soft black drop shadow near the bottom
  - Legacy `engine: "html"` and `engine: "pillow"` modes remain available in `config.json`
- **Auto-pruned public hosting:** Uploads rendered MP4s to **GitHub Releases** and removes releases older than 7 days (or uses **Cloudinary** for private repos).

---

## Quick Start (Fork & Launch)

### 1. Fork & customize `config.json`
Update these sections inside [`config.json`](config.json):
- `brand`: your `handle`, `display_name`, `monogram`, `tagline`, optional `logo_path`, and accent colors (`#2dd4bf`, `#818cf8`, etc.).
- `news.feeds`: add or remove any RSS feeds (each feed supports `name`, `category`, `region`, `url`, `priority`).
- `instagram`: set your `ig_user_id` (or pass via the `IG_USER_ID` secret) and `brand_hashtag`.
- `video`: choose `engine` (`"lowpoly"`, `"html"`, or `"pillow"`), `fps` (`60`), `dev_voice` / `orb_voice`, `lowpoly_dir`, or tweak `ui_palette`.
- `ai.gemini_model`: defaults to `gemini-3.5-flash-lite` (overridable via `GEMINI_MODEL` secret).

> **Keep your repo public** for **unlimited free GitHub Actions minutes** and free public GitHub Release MP4 URLs. All API keys and tokens stay **encrypted in Repository Secrets** (never visible to the public). If you prefer a private repo, configure Cloudinary secrets for MP4 hosting.

### 2. Prerequisites for your Instagram Account
- Your Instagram account must be a **Business account** (not Personal or Creator) linked to a **Facebook Page** where you are an admin.
- Register once at [Meta for Developers](https://developers.facebook.com/), create a **Business** app, add the **Instagram API** use case (*Permissions and features* → `+ Add` `instagram_basic`, `instagram_content_publish`, and page permissions), and generate a **non-expiring Page Access Token**:
  1. In [Graph API Explorer](https://developers.facebook.com/tools/explorer/), select your app and generate a User Token with `pages_show_list`, `pages_read_engagement`, `instagram_basic`, `instagram_content_publish`, and `business_management`.
  2. Extend it to a 60-day User Token in [Access Token Debugger](https://developers.facebook.com/tools/debug/accesstoken/).
  3. Run `GET me/accounts?fields=id,name,access_token` with the 60-day token and copy the `access_token` for your linked Facebook Page.
  4. Find your Instagram Business User ID via `GET {PAGE_ID}?fields=instagram_business_account`.

### 3. Add Repository Secrets
Go to **Settings → Secrets and variables → Actions → New repository secret**:

| Secret | Required? | Description |
| --- | --- | --- |
| `META_ACCESS_TOKEN` | **Yes** | Non-expiring Page Access Token (or System User token) |
| `IG_USER_ID` | Recommended | Your Instagram Business Account numeric ID (overrides `config.json`) |
| `GEMINI_API_KEY` | Recommended (free) | Free key from [Google AI Studio](https://aistudio.google.com/apikey) for AI scripts & hashtags |
| `GEMINI_MODEL` | Optional | Override default Gemini model (e.g., `gemini-3.5-flash-lite`) |
| `CLOUDINARY_CLOUD_NAME` | Optional | Needed only if your repo is **private** |
| `CLOUDINARY_UPLOAD_PRESET` | Optional | Unsigned Cloudinary video upload preset (for private repos) |
| `ZAPIER_WEBHOOK_URL` | Optional | Only when using `--publisher zapier` |

### 4. Test & Go Live
1. Go to **Actions → Automated Tech News Reel → Run workflow**.
2. First run with `dry_run: true` and download the `reel-<N>` artifact to preview `reel.mp4`, `frame_hook.png`, `frame_body.png`, `frame_outro.png`, and `caption.txt`.
3. Once happy, run once with `dry_run: false` and `publisher: meta` to confirm it publishes live to your Instagram account.
4. Leave it running—the default schedule posts **every 2 hours** (`0 */2 * * *`). Adjust the `cron` expression in [`.github/workflows/hourly_reel.yml`](.github/workflows/hourly_reel.yml) anytime.

---

## Local Development (Optional)
```bash
cp .env.example .env
# Fill in your values inside .env
pip install -r requirements.txt
python src/main.py --dry-run
```
Outputs `out/reel.mp4`, `out/voiceover.wav`, `out/caption.txt`, `out/script.json`, and preview frame PNGs.

## Notes
- **Profile picture:** Meta's Instagram Graph API does not expose an endpoint for changing profile pictures—upload your logo once in the Instagram mobile app.
- **Rate limits:** Instagram allows up to **100 API-published posts per 24 hours** per Business account; every 2 hours (12/day) stays well inside limits.
- **Public repo security:** Never commit `.env` or paste tokens into code or Actions *Variables*—always use encrypted **Repository Secrets**.
