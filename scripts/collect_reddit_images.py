"""
Reddit image scraper — NO API KEY NEEDED.
Uses Reddit's public .json endpoints (read-only, no login required).

Collects image posts from r/aloyoga, r/lululemon, r/femalefashionadvice,
r/Leggings, r/activewear, r/vuori related to fit, sizing, and returns.

Outputs:
  data/images/reddit/           — downloaded images
  data/metadata/reddit_manifest.csv
  data/metadata/image_manifest.csv  — appended with new rows
"""

import time
import hashlib
import logging
import requests
import pandas as pd
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent.parent
IMG_DIR  = BASE_DIR / "data" / "images" / "reddit"
META_DIR = BASE_DIR / "data" / "metadata"
MANIFEST = META_DIR / "image_manifest.csv"
REDDIT_MANIFEST = META_DIR / "reddit_manifest.csv"

IMG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

HEADERS = {"User-Agent": "AloYogaFitResearch/1.0 (academic project, read-only)"}

# ── Scrape targets ─────────────────────────────────────────────────────────────
# (subreddit, search_query or None=hot+new, limit, brand, hint)
TARGETS = [
    ("aloyoga",             None,                  100, "alo_yoga",  "community"),
    ("aloyoga",             "sizing",               50,  "alo_yoga",  "sizing"),
    ("aloyoga",             "fit",                  50,  "alo_yoga",  "fit_review"),
    ("aloyoga",             "return",               30,  "alo_yoga",  "return"),
    ("aloyoga",             "leggings",             50,  "alo_yoga",  "leggings"),
    ("aloyoga",             "too small",            30,  "alo_yoga",  "sizing_issue"),
    ("lululemon",           "alo yoga",             40,  "lululemon", "comparison"),
    ("lululemon",           "sizing",               40,  "lululemon", "sizing"),
    ("femalefashionadvice", "alo yoga",             40,  "alo_yoga",  "community_review"),
    ("femalefashionadvice", "lululemon sizing",     30,  "lululemon", "sizing"),
    ("Leggings",            "alo yoga",             30,  "alo_yoga",  "leggings"),
    ("activewear",          "alo yoga",             30,  "alo_yoga",  "activewear"),
    ("vuori",               None,                   40,  "vuori",     "community"),
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
IMAGE_DOMAINS    = {"i.redd.it", "i.imgur.com", "preview.redd.it"}


def is_image_url(url: str) -> bool:
    if not url:
        return False
    domain = url.split("//")[-1].split("/")[0]
    ext    = "." + url.split("?")[0].rsplit(".", 1)[-1].lower() if "." in url else ""
    return domain in IMAGE_DOMAINS or ext in IMAGE_EXTENSIONS


def resolve_image_url(post: dict) -> str | None:
    url  = post.get("url", "")
    hint = post.get("post_hint", "")

    # Direct image
    if is_image_url(url):
        return url

    # Reddit gallery — grab first image
    media_meta = post.get("media_metadata") or {}
    if media_meta:
        for item in media_meta.values():
            if isinstance(item, dict) and item.get("e") == "Image":
                src = item.get("s", {})
                raw = src.get("u", "")
                return raw.replace("&amp;", "&") if raw else None

    # preview image fallback
    preview = post.get("preview", {})
    images  = preview.get("images", [])
    if images:
        src = images[0].get("source", {})
        raw = src.get("url", "")
        return raw.replace("&amp;", "&") if raw else None

    return None


def reddit_get(url: str, params: dict = None) -> dict | None:
    try:
        resp = requests.get(url, headers=HEADERS, params=params, timeout=15)
        if resp.status_code == 200:
            return resp.json()
        log.warning(f"HTTP {resp.status_code} for {url}")
        return None
    except Exception as e:
        log.warning(f"Request failed {url}: {e}")
        return None


def fetch_posts(subreddit: str, query: str | None, limit: int) -> list[dict]:
    """Return list of raw post data dicts."""
    posts = []
    after = None
    per_page = min(limit, 100)

    if query:
        # Search endpoint
        base = f"https://www.reddit.com/r/{subreddit}/search.json"
        while len(posts) < limit:
            params = {"q": query, "sort": "top", "t": "all",
                      "limit": per_page, "restrict_sr": 1}
            if after:
                params["after"] = after
            data = reddit_get(base, params)
            if not data:
                break
            children = data.get("data", {}).get("children", [])
            if not children:
                break
            posts.extend(c["data"] for c in children)
            after = data["data"].get("after")
            if not after:
                break
            time.sleep(1)
    else:
        # Hot + New mix
        for sort in ["hot", "new"]:
            base  = f"https://www.reddit.com/r/{subreddit}/{sort}.json"
            after = None
            fetched = 0
            while fetched < limit // 2:
                params = {"limit": min(per_page, limit // 2)}
                if after:
                    params["after"] = after
                data = reddit_get(base, params)
                if not data:
                    break
                children = data.get("data", {}).get("children", [])
                if not children:
                    break
                posts.extend(c["data"] for c in children)
                fetched += len(children)
                after = data["data"].get("after")
                if not after:
                    break
                time.sleep(1)

    return posts


def short_hash(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:10]


def download_image(img_url: str, dest: Path) -> bool:
    try:
        resp = requests.get(img_url, headers=HEADERS, timeout=15, stream=True)
        content_length = int(resp.headers.get("content-length", 0))
        if resp.status_code == 200 and content_length != 0 and content_length > 500:
            with open(dest, "wb") as f:
                for chunk in resp.iter_content(8192):
                    f.write(chunk)
            # Reject tiny files (broken images)
            if dest.stat().st_size < 500:
                dest.unlink()
                return False
            return True
        return False
    except Exception as e:
        log.debug(f"Download failed {img_url}: {e}")
        return False


def scrape() -> list[dict]:
    rows     = []
    seen_ids = set()

    for sub, query, limit, brand, hint in TARGETS:
        log.info(f"r/{sub}  query={query!r}  limit={limit}")
        posts = fetch_posts(sub, query, limit)
        log.info(f"  fetched {len(posts)} posts")

        saved = 0
        for post in posts:
            pid = post.get("id", "")
            if pid in seen_ids:
                continue
            seen_ids.add(pid)

            img_url = resolve_image_url(post)
            if not img_url:
                continue

            ext = img_url.split("?")[0].rsplit(".", 1)[-1].lower()
            if ext not in {"jpg", "jpeg", "png", "gif", "webp"}:
                ext = "jpg"

            filename = f"reddit_{sub}_{short_hash(pid)}.{ext}"
            dest = IMG_DIR / filename

            if not dest.exists():
                ok = download_image(img_url, dest)
                if not ok:
                    continue
                time.sleep(0.4)

            rows.append({
                "filename":     filename,
                "source_url":   img_url,
                "local_path":   str(dest.relative_to(BASE_DIR)),
                "source_type":  "reddit_ugc",
                "brand":        brand,
                "product_hint": hint,
                "scraped_at":   datetime.utcnow().isoformat(),
                "post_id":      pid,
                "post_url":     f"https://www.reddit.com{post.get('permalink','')}",
                "caption":      post.get("title", ""),
                "likes":        post.get("score", 0),
                "timestamp":    datetime.utcfromtimestamp(post.get("created_utc", 0)).isoformat() + "Z",
                "hashtag":      query or sub,
                "subreddit":    sub,
                "flair":        post.get("link_flair_text", "") or "",
                "num_comments": post.get("num_comments", 0),
            })
            saved += 1

        log.info(f"  → saved {saved} images from r/{sub}")

    return rows


def merge_into_manifest(new_rows: list[dict]):
    new_df = pd.DataFrame(new_rows)
    new_df.to_csv(REDDIT_MANIFEST, index=False)
    log.info(f"Reddit manifest → {REDDIT_MANIFEST}  ({len(new_df)} rows)")

    if not MANIFEST.exists():
        new_df.to_csv(MANIFEST, index=False)
        return

    existing = pd.read_csv(MANIFEST)
    existing_paths = set(existing["local_path"].tolist())
    fresh = new_df[~new_df["local_path"].isin(existing_paths)]
    if len(fresh) == 0:
        log.info("Nothing new to add to image_manifest.csv")
        return

    combined = pd.concat([existing, fresh], ignore_index=True)
    combined.to_csv(MANIFEST, index=False)
    log.info(f"image_manifest.csv: {len(existing)} → {len(combined)} rows (+{len(fresh)} reddit)")


def print_summary(rows: list[dict]):
    df = pd.DataFrame(rows)
    print("\n── Reddit Scrape Summary ─────────────────────────────────────────")
    print(f"Total images downloaded : {len(df)}")
    print(f"\nBy brand:")
    print(df["brand"].value_counts().to_string())
    print(f"\nBy subreddit:")
    print(df["subreddit"].value_counts().to_string())
    print(f"\nBy category:")
    print(df["product_hint"].value_counts().to_string())
    print("──────────────────────────────────────────────────────────────────\n")
    print(f"Images saved to : {IMG_DIR}")
    print(f"Manifest updated: {MANIFEST}")


if __name__ == "__main__":
    log.info("Starting Reddit scrape (no API key required)")
    rows = scrape()

    if not rows:
        log.error("No images collected — check your internet connection")
    else:
        merge_into_manifest(rows)
        print_summary(rows)
