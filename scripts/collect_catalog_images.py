"""
Collects product catalog images via Shopify's public products.json API
(works on Alo Yoga and Vuori — no auth, no scraping, fully public).

Outputs:
  data/images/catalog/          — downloaded product images
  data/metadata/catalog_manifest.csv
  data/metadata/image_manifest.csv  — appended with new rows
"""

import time
import hashlib
import logging
import requests
import pandas as pd
from pathlib import Path
from datetime import datetime

BASE_DIR     = Path(__file__).resolve().parent.parent
IMG_DIR      = BASE_DIR / "data" / "images" / "catalog"
META_DIR     = BASE_DIR / "data" / "metadata"
MANIFEST     = META_DIR / "image_manifest.csv"
CAT_MANIFEST = META_DIR / "catalog_manifest.csv"

IMG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

# Shopify collections to pull (max 250 products per page, paginated)
COLLECTIONS = [
    ("https://www.aloyoga.com/collections/womens-leggings",   "alo_yoga",  "leggings_catalog",   "catalog"),
    ("https://www.aloyoga.com/collections/womens-bottoms",    "alo_yoga",  "bottoms_catalog",    "catalog"),
    ("https://www.vuoriclothing.com/collections/womens-leggings", "vuori", "leggings_catalog",   "benchmark"),
    ("https://www.vuoriclothing.com/collections/womens-pants",    "vuori", "pants_catalog",      "benchmark"),
]


def short_hash(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:10]


def fetch_shopify_products(base_url: str) -> list[dict]:
    """Fetch all products from a Shopify collection using the products.json API."""
    all_products = []
    page = 1
    while True:
        url = f"{base_url}/products.json"
        resp = requests.get(url, headers=HEADERS, params={"limit": 250, "page": page}, timeout=20)
        if resp.status_code != 200:
            log.warning(f"HTTP {resp.status_code} for {url}")
            break
        data = resp.json()
        products = data.get("products", [])
        if not products:
            break
        all_products.extend(products)
        log.info(f"  Page {page}: {len(products)} products (total: {len(all_products)})")
        if len(products) < 250:
            break
        page += 1
        time.sleep(0.5)
    return all_products


def download_image(img_url: str, dest: Path) -> bool:
    try:
        # Remove Shopify size params to get full-size image
        clean_url = img_url.split("?")[0]
        resp = requests.get(clean_url, headers=HEADERS, timeout=15, stream=True)
        if resp.status_code == 200:
            with open(dest, "wb") as f:
                for chunk in resp.iter_content(8192):
                    f.write(chunk)
            if dest.stat().st_size < 2000:
                dest.unlink()
                return False
            return True
        return False
    except Exception as e:
        log.debug(f"Download error: {e}")
        return False


def scrape() -> list[dict]:
    rows = []

    for base_url, brand, hint, source_type in COLLECTIONS:
        log.info(f"Fetching {base_url}")
        products = fetch_shopify_products(base_url)
        log.info(f"  {len(products)} products found")

        saved = 0
        for product in products:
            title       = product.get("title", "")
            product_type = product.get("product_type", "")
            handle      = product.get("handle", "")
            product_url = f"{base_url.split('/collections')[0]}/products/{handle}"
            description = product.get("body_html", "")

            images = product.get("images", [])
            # Limit to first 3 images per product to avoid duplicates
            for img in images[:3]:
                img_url = img.get("src", "")
                if not img_url:
                    continue

                clean = img_url.split("?")[0]
                ext   = "." + clean.rsplit(".", 1)[-1].lower() if "." in clean else ".jpg"
                if ext not in {".jpg", ".jpeg", ".png", ".webp", ".gif"}:
                    ext = ".jpg"

                filename = f"catalog_{brand}_{short_hash(clean)}{ext}"
                dest     = IMG_DIR / filename

                if not dest.exists():
                    ok = download_image(img_url, dest)
                    if not ok:
                        continue
                    time.sleep(0.2)

                rows.append({
                    "filename":     filename,
                    "source_url":   clean,
                    "local_path":   str(dest.relative_to(BASE_DIR)),
                    "source_type":  source_type,
                    "brand":        brand,
                    "product_hint": hint,
                    "scraped_at":   datetime.utcnow().isoformat(),
                    "post_id":      short_hash(clean),
                    "post_url":     product_url,
                    "caption":      title,
                    "title":        title,
                    "likes":        None,
                    "timestamp":    datetime.utcnow().isoformat() + "Z",
                    "hashtag":      product_type or hint,
                    "product_type": product_type,
                })
                saved += 1

        log.info(f"  → saved {saved} images from {base_url}")
        time.sleep(1)

    return rows


def merge_into_manifest(new_rows: list[dict]):
    new_df = pd.DataFrame(new_rows)
    new_df.to_csv(CAT_MANIFEST, index=False)
    log.info(f"Catalog manifest → {CAT_MANIFEST}  ({len(new_df)} rows)")

    if not MANIFEST.exists():
        new_df.to_csv(MANIFEST, index=False)
        return

    existing       = pd.read_csv(MANIFEST)
    existing_paths = set(existing["local_path"].tolist())
    fresh          = new_df[~new_df["local_path"].isin(existing_paths)]

    if len(fresh) == 0:
        log.info("Nothing new to add")
        return

    combined = pd.concat([existing, fresh], ignore_index=True)
    combined.to_csv(MANIFEST, index=False)
    log.info(f"image_manifest.csv: {len(existing)} → {len(combined)} rows (+{len(fresh)} catalog)")


def print_summary(rows: list[dict]):
    df = pd.DataFrame(rows)
    print("\n── Catalog Scrape Summary ────────────────────────────────────────")
    print(f"Total images downloaded : {len(df)}")
    print(f"\nBy brand:")
    print(df["brand"].value_counts().to_string())
    print(f"\nBy source type:")
    print(df["source_type"].value_counts().to_string())
    print(f"\nBy category:")
    print(df["product_hint"].value_counts().to_string())
    print(f"\nImages folder : {IMG_DIR}")
    print(f"Manifest      : {MANIFEST}")
    print("──────────────────────────────────────────────────────────────────\n")


if __name__ == "__main__":
    log.info("Starting Shopify catalog scrape")
    rows = scrape()
    if not rows:
        log.error("No images collected")
    else:
        merge_into_manifest(rows)
        print_summary(rows)
