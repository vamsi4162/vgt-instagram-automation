# VGT Automation — Hourly Instagram Tech News Reels

Fully remote, **\$0/month** hourly Instagram Reels pipeline for **`@vgt_automation`** — runs on **GitHub Actions** so your laptop never has to stay on.

## Verified Account IDs
- **Instagram Business Handle:** `@vgt_automation`
- **Instagram User ID (`IG_USER_ID`):** `17841454178880383`
- **Linked Facebook Page:** `VGT Automation` (`1456439434226405`)

## What It Does Every Hour
1. Fetches fresh tech news & product launches from TechCrunch, The Verge, Ars Technica, Product Hunt, Engadget, and Hacker News (`src/fetch_news.py`), skipping anything already in `data/posted.json`.
2. Writes a punchy 3-slide storyboard, neural voiceover script, and hashtag caption (`src/script_writer.py`). Uses free RSS extraction by default, or **Gemini 2.5 Flash** automatically if you add `GEMINI_API_KEY`.
3. Renders a **1080×1920 vertical H.264/AAC MP4 Reel** with hero image blur backdrop, branded `@vgt_automation` cards, crossfades, and **`edge-tts`** voiceover (`src/make_reel.py`).
4. Hosts the MP4 at a public HTTPS URL automatically via **GitHub Releases** (auto-pruned after 7 days) — or **Cloudinary** if configured.
5. Publishes directly to `@vgt_automation` via **Meta Graph API `v21.0`** (`src/publish.py`), then commits `data/posted.json` back so articles never repeat.

---

## One-Time Remote Setup (~5 minutes)

### Step 1: Push this folder to a **public** GitHub repo
> A **public** repo gives you **unlimited free GitHub Actions minutes** and allows GitHub Releases to serve public HTTPS MP4 URLs directly to Instagram. *(If you use a private repo, set up free Cloudinary secrets instead so Instagram can download the MP4.)*

```bash
git init
git add .
git commit -m "Initial hourly Instagram Reel automation"
git branch -M main
git remote add origin https://github.com/vamsigoddu/vgt-instagram-automation.git
git push -u origin main
```

### Step 2: Get a never-expiring / long-lived Meta Page Access Token
1. Go to [developers.facebook.com/apps](https://developers.facebook.com/apps/) → **Create App** → choose **Other** → **Business**.
2. Add the **Instagram Graph API** / **Facebook Login** product (standard dev setup—no App Review needed for your own Business account!).
3. Open **Graph API Explorer**:
   - Select your app.
   - Add permissions: `pages_show_list`, `pages_read_engagement`, `instagram_basic`, `instagram_content_publish`, `business_management`.
   - Click **Generate Access Token** (as **Vamsi Goddu**, selecting the **VGT Automation** Page and **@vgt_automation**).
4. Exchange the short-lived token for a **60-day User Token** in the **Access Token Debugger** (*Extend Access Token*), then fetch your **never-expiring Page Token** via:
   ```
   GET https://graph.facebook.com/v21.0/me/accounts?access_token=<LONG_LIVED_USER_TOKEN>
   ```
   Copy the `access_token` inside the `VGT Automation` (`1456439434226405`) entry. *(Alternatively, create a **System User** in Meta Business Settings for an enterprise never-expiring token.)*

### Step 3: Add GitHub Repository Secrets
In your GitHub repo → **Settings → Secrets and variables → Actions → New repository secret**:

| Secret name | Required? | Value |
| --- | --- | --- |
| `META_ACCESS_TOKEN` | **Yes** | Your long-lived / never-expiring Page token for `VGT Automation` |
| `IG_USER_ID` | Optional | `17841454178880383` (already defaulted in `config.json`) |
| `GEMINI_API_KEY` | Optional | Free key from Google AI Studio for smarter AI-rewritten scripts |
| `CLOUDINARY_CLOUD_NAME` / `CLOUDINARY_UPLOAD_PRESET` | Optional | Only if using a **private** GitHub repo |
| `ZAPIER_WEBHOOK_URL` | Optional | Only if using `--publisher zapier` (requires paid Zapier plan for hourly) |

### Step 4: Test once before leaving it running
1. Go to **Actions → Hourly Tech News Reel → Run workflow**.
2. First run with `dry_run: true` and download the `reel-1` artifact to preview `reel.mp4` and `caption.txt`.
3. Once happy, run once with `dry_run: false` and `publisher: meta` to verify it publishes live on **`@vgt_automation`**.
4. Leave it enabled—GitHub Actions runs automatically every hour on `0 * * * *`.

*(Note: To pause anytime, go to **Actions → Hourly Tech News Reel → Disable workflow**.)*

---

## Local Testing (optional)
```bash
pip install -r requirements.txt
python src/main.py --dry-run
```
Outputs `out/reel.mp4`, `out/caption.txt`, `out/slide_1.png`–`slide_3.png`.
