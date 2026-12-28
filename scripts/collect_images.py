"""
Image collection pipeline for Alo Yoga Multimodal AI Strategy project.

Sources:
  1. Alo Yoga product catalog  — direct HTTP scrape (no API needed)
  2. Instagram UGC             — Apify instagram-scraper (hashtag search)
  3. YouTube thumbnails        — YouTube Data API v3 (free, no Apify actor needed)
  4. Benchmark catalog         — Lululemon + Vuori product pages (direct HTTP)

Outputs:
  data/images/{catalog,ugc,thumbnails,benchmark}/
  data/metadata/image_manifest.csv
"""

import os
import re
import time
import json
import hashlib
import logging
import requests
import pandas as pd
from pathlib import Path
from datetime import datetime
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup
from tqdm import tqdm
from dotenv import load_dotenv
from apify_client import ApifyClient
from PIL import Image
from io import BytesIO

load_dotenv()

# ── Configuration ────────────────────────────────────────────────────────────

APIFY_TOKEN     = os.getenv("APIFY_API_TOKEN")
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")

BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"
META_DIR   = DATA_DIR / "metadata"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}

# Targets per source — keep small for demo; increase for fuller dataset
INSTAGRAM_LIMIT  = 50   # posts per hashtag
YOUTUBE_LIMIT    = 30   # videos per search query
CATALOG_LIMIT    = 40   # product images per brand

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

manifest_rows = []


# ── Helpers ──────────────────────────────────────────────────────────────────

def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9_]", "_", text.lower())[:60]


def url_to_filename(url: str, prefix: str = "") -> str:
    digest = hashlib.md5(url.encode()).hexdigest()[:10]
    ext = Path(urlparse(url).path).suffix or ".jpg"
    return f"{prefix}_{digest}{ext}"


def download_image(url: str, dest: Path, timeout: int = 15) -> bool:
    """Download a single image. Returns True on success."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout, stream=True)
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "")
        if "image" not in content_type and "octet-stream" not in content_type:
            log.debug(f"Skipped non-image content-type: {content_type} for {url}")
            return False
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        # Reject very small images (icons, placeholders)
        if img.width < 100 or img.height < 100:
            return False
        img.save(dest, format="JPEG", quality=85)
        return True
    except Exception as e:
        log.debug(f"Download failed for {url}: {e}")
        return False


def add_to_manifest(
    filename: str,
    source_url: str,
    local_path: Path,
    source_type: str,   # catalog | ugc | thumbnail | benchmark
    brand: str,
    product_hint: str = "",
    extra: dict = None,
):
    row = {
        "filename":     filename,
        "source_url":   source_url,
        "local_path":   str(local_path.relative_to(BASE_DIR)),
        "source_type":  source_type,
        "brand":        brand,
        "product_hint": product_hint,
        "scraped_at":   datetime.utcnow().isoformat(),
    }
    if extra:
        row.update(extra)
    manifest_rows.append(row)


# ── 1. Alo Yoga + benchmark catalog scrape ───────────────────────────────────

CATALOG_TARGETS = [
    {
        "brand":      "alo_yoga",
        "url":        "https://www.aloyoga.com/collections/womens-leggings",
        "dest":       IMAGES_DIR / "catalog",
        "img_filter": lambda src: "cdn.shopify" in src or "aloyoga" in src,
    },
    {
        "brand":      "lululemon",
        "url":        "https://shop.lululemon.com/c/womens-leggings/_/N-8r6",
        "dest":       IMAGES_DIR / "benchmark",
        "img_filter": lambda src: "lululemon" in src or "scene7" in src,
    },
    {
        "brand":      "vuori",
        "url":        "https://vuoriclothing.com/collections/womens-bottoms",
        "dest":       IMAGES_DIR / "benchmark",
        "img_filter": lambda src: "vuori" in src or "cdn.shopify" in src,
    },
]


def scrape_catalog(target: dict):
    brand   = target["brand"]
    url     = target["url"]
    dest    = target["dest"]
    filter_ = target["img_filter"]

    log.info(f"[catalog] Scraping {brand} → {url}")
    try:
        resp = requests.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
    except Exception as e:
        log.warning(f"[catalog] Could not reach {url}: {e}")
        return

    soup   = BeautifulSoup(resp.text, "html.parser")
    imgs   = soup.find_all("img")
    count  = 0

    for img_tag in imgs:
        if count >= CATALOG_LIMIT:
            break

        src = img_tag.get("src") or img_tag.get("data-src") or ""
        if not src:
            # Try srcset — take first URL
            srcset = img_tag.get("srcset", "")
            if srcset:
                src = srcset.split(",")[0].split()[0]

        if not src or not filter_(src):
            continue

        # Make absolute URL
        if src.startswith("//"):
            src = "https:" + src
        elif src.startswith("/"):
            src = urljoin(url, src)

        # Strip query params that force small sizes, request large
        src_clean = src.split("?")[0]
        if "cdn.shopify" in src_clean:
            src_clean += "?width=800"

        filename = url_to_filename(src_clean, prefix=brand)
        dest_path = dest / filename

        if dest_path.exists():
            count += 1
            continue

        if download_image(src_clean, dest_path):
            product_hint = img_tag.get("alt", "")
            add_to_manifest(filename, src_clean, dest_path, "catalog", brand, product_hint)
            count += 1
            time.sleep(0.3)

    log.info(f"[catalog] {brand}: {count} images saved")


# ── 2. Instagram UGC via Apify ────────────────────────────────────────────────

INSTAGRAM_HASHTAGS = {
    "alo_yoga": [
        "aloyoga",
        "aloleggings",
        "aloyogaleggings",
        "aloyogafit",
    ],
    "lululemon": [
        "lululemonleggings",
    ],
    "vuori": [
        "vuoriclothing",
    ],
}


def scrape_instagram_ugc():
    if not APIFY_TOKEN:
        log.warning("[instagram] APIFY_API_TOKEN not set — skipping Instagram scrape")
        return

    client = ApifyClient(APIFY_TOKEN)
    dest   = IMAGES_DIR / "ugc"

    for brand, hashtags in INSTAGRAM_HASHTAGS.items():
        for hashtag in hashtags:
            log.info(f"[instagram] Scraping #{hashtag} ({brand})")

            # Pass hashtag as a direct URL — the actor ignores a bare "hashtags" field
            run_input = {
                "directUrls":   [f"https://www.instagram.com/explore/tags/{hashtag}/"],
                "resultsType":  "posts",
                "resultsLimit": INSTAGRAM_LIMIT,
                "addParentData": False,
            }

            try:
                run = client.actor("apify/instagram-scraper").call(run_input=run_input)
            except Exception as e:
                log.warning(f"[instagram] Actor run failed for #{hashtag}: {e}")
                continue

            # apify-client 3.x returns Pydantic objects — use attribute access
            dataset_id = getattr(run, "default_dataset_id", None)
            if not dataset_id:
                log.warning(f"[instagram] No dataset returned for #{hashtag}")
                continue

            items = list(client.dataset(dataset_id).iterate_items())
            log.info(f"[instagram] #{hashtag}: {len(items)} posts returned")

            for item in tqdm(items, desc=f"#{hashtag}", leave=False):
                images = item.get("images") or []
                # Fallback: displayUrl is often the main image
                display_url = item.get("displayUrl", "")
                if display_url and display_url not in images:
                    images.insert(0, display_url)

                # Also check latestIgtvVideo / videoUrl for thumbnail
                thumb = item.get("videoThumbnailUrl", "")
                if thumb:
                    images.append(thumb)

                post_id   = item.get("id", "unknown")
                post_url  = item.get("url", "")
                caption   = item.get("caption", "")[:200]
                likes     = item.get("likesCount", 0)
                timestamp = item.get("timestamp", "")

                for img_url in images[:2]:   # max 2 images per post
                    if not img_url:
                        continue
                    filename  = url_to_filename(img_url, prefix=f"ig_{slugify(hashtag)}")
                    dest_path = dest / filename

                    if dest_path.exists():
                        continue

                    if download_image(img_url, dest_path):
                        add_to_manifest(
                            filename, img_url, dest_path,
                            source_type="ugc", brand=brand,
                            product_hint=hashtag,
                            extra={
                                "post_id":   post_id,
                                "post_url":  post_url,
                                "caption":   caption,
                                "likes":     likes,
                                "timestamp": timestamp,
                                "hashtag":   hashtag,
                            }
                        )
                        time.sleep(0.2)

            log.info(f"[instagram] #{hashtag}: done")


# ── 3. YouTube thumbnails via Data API ────────────────────────────────────────

YOUTUBE_QUERIES = {
    "alo_yoga": [
        "alo yoga leggings try on haul",
        "alo yoga leggings review fit",
        "alo yoga airbrush legging unboxing",
        "alo yoga return experience",
    ],
    "lululemon": [
        "lululemon leggings try on haul",
    ],
    "vuori": [
        "vuori leggings try on review",
    ],
}

YT_SEARCH_URL   = "https://www.googleapis.com/youtube/v3/search"
YT_THUMB_TEMPLATE = "https://img.youtube.com/vi/{video_id}/hqdefault.jpg"


def scrape_youtube_thumbnails():
    if not YOUTUBE_API_KEY:
        log.warning("[youtube] YOUTUBE_API_KEY not set — skipping YouTube thumbnails")
        return

    dest = IMAGES_DIR / "thumbnails"

    for brand, queries in YOUTUBE_QUERIES.items():
        for query in queries:
            log.info(f"[youtube] Searching: '{query}' ({brand})")

            params = {
                "part":       "snippet",
                "q":          query,
                "type":       "video",
                "maxResults": YOUTUBE_LIMIT,
                "key":        YOUTUBE_API_KEY,
            }

            try:
                resp = requests.get(YT_SEARCH_URL, params=params, timeout=15)
                resp.raise_for_status()
                data = resp.json()
            except Exception as e:
                log.warning(f"[youtube] API call failed for '{query}': {e}")
                continue

            items = data.get("items", [])
            log.info(f"[youtube] '{query}': {len(items)} videos found")

            for item in tqdm(items, desc=query[:40], leave=False):
                video_id = item.get("id", {}).get("videoId")
                if not video_id:
                    continue

                snippet   = item.get("snippet", {})
                title     = snippet.get("title", "")
                channel   = snippet.get("channelTitle", "")
                published = snippet.get("publishedAt", "")

                # Try maxresdefault first, fall back to hqdefault
                for quality in ("maxresdefault", "hqdefault", "mqdefault"):
                    thumb_url = f"https://img.youtube.com/vi/{video_id}/{quality}.jpg"
                    filename  = f"yt_{video_id}_{quality}.jpg"
                    dest_path = dest / filename

                    if dest_path.exists():
                        break

                    if download_image(thumb_url, dest_path):
                        add_to_manifest(
                            filename, thumb_url, dest_path,
                            source_type="thumbnail", brand=brand,
                            product_hint=query,
                            extra={
                                "video_id":  video_id,
                                "title":     title,
                                "channel":   channel,
                                "published": published,
                                "query":     query,
                                "yt_url":    f"https://www.youtube.com/watch?v={video_id}",
                            }
                        )
                        time.sleep(0.2)
                        break

            log.info(f"[youtube] '{query}': done")


# ── 4. Save manifest ──────────────────────────────────────────────────────────

def save_manifest():
    if not manifest_rows:
        log.warning("No images collected — manifest is empty")
        return

    df = pd.DataFrame(manifest_rows)
    out_path = META_DIR / "image_manifest.csv"
    df.to_csv(out_path, index=False)
    log.info(f"Manifest saved → {out_path}  ({len(df)} rows)")

    # Summary
    summary = df.groupby(["source_type", "brand"]).size().reset_index(name="count")
    print("\n── Collection Summary ──────────────────────────")
    print(summary.to_string(index=False))
    print(f"Total images: {len(df)}")
    print("────────────────────────────────────────────────\n")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    log.info("Starting image collection pipeline")

    # 1. Catalog (Alo + benchmarks)
    for target in CATALOG_TARGETS:
        scrape_catalog(target)

    # 2. Instagram UGC
    scrape_instagram_ugc()

    # 3. YouTube thumbnails (free via Data API)
    scrape_youtube_thumbnails()

    # 4. Save manifest
    save_manifest()

    log.info("Collection complete.")
