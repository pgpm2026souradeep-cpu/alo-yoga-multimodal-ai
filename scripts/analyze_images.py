"""
Image analysis pipeline for Alo Yoga Multimodal AI Strategy project.

For each image in image_manifest.csv:
  1. CLIP embeddings        — for similarity search in RAG later
  2. Gemini vision labels   — structured analysis per image type

Outputs:
  data/metadata/image_analysis.csv   — per-image analysis results
  data/metadata/image_embeddings.npy — CLIP embedding matrix
  data/metadata/embedding_index.csv  — maps row index → filename
"""

import os
import json
import time
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm
from google import genai
from google.genai import types
from PIL import Image

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL   = "models/gemini-flash-latest"   # fastest model, Pro account

BASE_DIR = Path(__file__).resolve().parent.parent
META_DIR = BASE_DIR / "data" / "metadata"
MANIFEST = META_DIR / "image_manifest.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)


# ── Gemini setup ──────────────────────────────────────────────────────────────

def init_gemini():
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY not set in .env")
    return genai.Client(api_key=GEMINI_API_KEY)


# ── CLIP embeddings ───────────────────────────────────────────────────────────

def load_clip():
    """Load CLIP model. Done once, reused for all images."""
    log.info("Loading CLIP model (first run downloads ~350 MB)...")
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai"
    )
    model.eval()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    log.info(f"CLIP loaded on {device}")
    return model, preprocess, device


def get_clip_embedding(image_path: Path, model, preprocess, device) -> np.ndarray:
    import torch
    try:
        img = Image.open(image_path).convert("RGB")
        tensor = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            emb = model.encode_image(tensor)
            emb = emb / emb.norm(dim=-1, keepdim=True)  # L2-normalize
        return emb.cpu().numpy().flatten()
    except Exception as e:
        log.debug(f"CLIP failed for {image_path.name}: {e}")
        return np.zeros(512)


# ── Gemini vision prompts ─────────────────────────────────────────────────────

CATALOG_PROMPT = """
You are analyzing an official product catalog image for a D2C activewear brand (Alo Yoga).

Return a JSON object with these fields:
{
  "product_category": "leggings | sports_bra | top | other | unclear",
  "product_name_guess": "short name if visible on page or inferred",
  "fit_style": "high_waist | mid_waist | compression | relaxed | unclear",
  "color_palette": ["list of dominant colors"],
  "model_body_type_visible": true | false,
  "sizing_chart_visible": true | false,
  "brand_aesthetic_score": 1-5,
  "luxury_cues": ["list of luxury visual cues: lighting, background, styling etc"],
  "notes": "any other relevant observation in ≤20 words"
}
Only return valid JSON. No markdown fences.
"""

UGC_PROMPT = """
You are analyzing a user-generated content (UGC) photo posted on Instagram about activewear.
This photo may show a real customer wearing leggings or posting a fit review.

Return a JSON object with these fields:
{
  "content_type": "fit_photo | unboxing | flat_lay | lifestyle | unclear",
  "product_visible": true | false,
  "product_category_guess": "leggings | other | unclear",
  "fit_appearance": "tight | loose | well_fitted | bunching | camel_toe | gaping_waistband | unclear",
  "fit_issues_visible": ["list any visible fit problems, empty list if none"],
  "sentiment_visual": "positive | neutral | negative | unclear",
  "body_diversity_present": true | false,
  "return_signal": "likely return candidate | likely keeper | unclear",
  "notes": "any other relevant observation in ≤20 words"
}
Only return valid JSON. No markdown fences.
"""

THUMBNAIL_PROMPT = """
You are analyzing a YouTube video thumbnail. This video is likely a try-on haul,
unboxing, or review of activewear leggings (Alo Yoga, Lululemon, or Vuori).

Return a JSON object with these fields:
{
  "video_type": "try_on_haul | unboxing | review | comparison | workout | unclear",
  "product_shown": true | false,
  "brand_visible": "alo_yoga | lululemon | vuori | multiple | none | unclear",
  "creator_sentiment_signal": "positive | negative | neutral | mixed | unclear",
  "clickbait_signals": ["list visual clickbait cues: arrows, shocked face, text overlays"],
  "text_on_thumbnail": "exact text visible on thumbnail or empty string",
  "return_mention_signal": "yes | no | unclear",
  "notes": "any other relevant observation in ≤20 words"
}
Only return valid JSON. No markdown fences.
"""

BENCHMARK_PROMPT = """
You are comparing a benchmark competitor product catalog image (Lululemon or Vuori)
to evaluate their sizing communication and visual merchandising quality.

Return a JSON object with these fields:
{
  "brand_guess": "lululemon | vuori | unclear",
  "product_category": "leggings | other | unclear",
  "sizing_info_visible": true | false,
  "fit_guide_visible": true | false,
  "size_range_communicated": "XS-XL | 0-20 | numeric | none | unclear",
  "visual_quality_score": 1-5,
  "communication_clarity_score": 1-5,
  "alo_comparison_note": "one sentence on how this compares to Alo Yoga catalog images",
  "notes": "any other relevant observation in ≤20 words"
}
Only return valid JSON. No markdown fences.
"""

PROMPT_MAP = {
    "catalog":   CATALOG_PROMPT,
    "ugc":       UGC_PROMPT,
    "thumbnail": THUMBNAIL_PROMPT,
    "benchmark": BENCHMARK_PROMPT,
}


def analyze_with_gemini(image_path: Path, source_type: str, client) -> dict:
    prompt = PROMPT_MAP.get(source_type, UGC_PROMPT)
    raw_text = ""
    try:
        img = Image.open(image_path).convert("RGB")
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[prompt, img],
        )
        raw_text = response.text.strip()
        # Strip markdown fences if model adds them
        if raw_text.startswith("```"):
            raw_text = raw_text.split("```")[1]
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]
        return json.loads(raw_text)
    except json.JSONDecodeError as e:
        log.debug(f"JSON parse failed for {image_path.name}: {e}")
        return {"parse_error": str(e), "raw_response": raw_text[:200]}
    except Exception as e:
        log.debug(f"Gemini failed for {image_path.name}: {e}")
        return {"gemini_error": str(e)}


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_analysis(skip_clip: bool = False, filter_source_type: str = None, filter_brand: str = None):
    if not MANIFEST.exists():
        raise FileNotFoundError(
            f"Manifest not found at {MANIFEST}. Run collect_images.py first."
        )

    df = pd.read_csv(MANIFEST)
    log.info(f"Loaded manifest: {len(df)} images")

    # Filter to images that actually exist on disk
    df["abs_path"] = df["local_path"].apply(lambda p: BASE_DIR / p)
    df = df[df["abs_path"].apply(lambda p: p.exists())].copy()
    log.info(f"Images present on disk: {len(df)}")

    # Optional filters
    if filter_source_type:
        df = df[df["source_type"] == filter_source_type].copy()
        log.info(f"Filtered to source_type='{filter_source_type}': {len(df)} images")
    if filter_brand:
        df = df[df["brand"] == filter_brand].copy()
        log.info(f"Filtered to brand='{filter_brand}': {len(df)} images")

    if len(df) == 0:
        log.error("No images found on disk. Run collect_images.py first.")
        return

    # ── CLIP embeddings ──
    embeddings = []
    embedding_index = []

    if not skip_clip:
        try:
            clip_model, clip_preprocess, device = load_clip()
            log.info("Computing CLIP embeddings...")
            for _, row in tqdm(df.iterrows(), total=len(df), desc="CLIP"):
                emb = get_clip_embedding(row["abs_path"], clip_model, clip_preprocess, device)
                embeddings.append(emb)
                embedding_index.append(row["filename"])

            emb_matrix = np.array(embeddings)
            np.save(META_DIR / "image_embeddings.npy", emb_matrix)
            pd.DataFrame({"filename": embedding_index}).to_csv(
                META_DIR / "embedding_index.csv", index=False
            )
            log.info(f"Embeddings saved: shape {emb_matrix.shape}")
        except ImportError:
            log.warning("open_clip not installed — skipping CLIP embeddings. Run: pip install open-clip-torch")
    else:
        log.info("Skipping CLIP embeddings (skip_clip=True)")

    # ── Gemini vision analysis ──
    gemini_model = init_gemini()
    analysis_rows = []

    # Load existing results so we can skip already-successful rows
    out_path = META_DIR / "image_analysis.csv"
    existing_ok = set()
    if out_path.exists():
        existing_df = pd.read_csv(out_path)
        # error column is prefixed as gemini_gemini_error by the flattening loop
        err_col = "gemini_gemini_error"
        if err_col in existing_df.columns:
            ok_rows = existing_df[existing_df[err_col].isna()]
        else:
            ok_rows = existing_df
        existing_ok = set(ok_rows["filename"].tolist())
        analysis_rows = ok_rows.to_dict("records")
        log.info(f"Skipping {len(existing_ok)} already-analysed images, re-running {len(df) - len(existing_ok)}")

    log.info("Running Gemini vision analysis...")
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Gemini"):
        if row["filename"] in existing_ok:
            continue
        result = analyze_with_gemini(row["abs_path"], row["source_type"], gemini_model)

        analysis_row = {
            "filename":    row["filename"],
            "source_type": row["source_type"],
            "brand":       row["brand"],
            "local_path":  row["local_path"],
        }
        # Copy key manifest fields
        for col in ["product_hint", "caption", "title", "hashtag", "yt_url", "post_url"]:
            if col in row:
                analysis_row[col] = row.get(col, "")

        # Flatten Gemini result into columns
        for k, v in result.items():
            analysis_row[f"gemini_{k}"] = json.dumps(v) if isinstance(v, (list, dict)) else v

        analysis_rows.append(analysis_row)
        time.sleep(1)   # Pro account has high RPM limits

    analysis_df = pd.DataFrame(analysis_rows)
    out_path = META_DIR / "image_analysis.csv"
    analysis_df.to_csv(out_path, index=False)
    log.info(f"Analysis saved → {out_path}  ({len(analysis_df)} rows)")

    # ── Summary insights ──
    print_summary(analysis_df)


def print_summary(df: pd.DataFrame):
    print("\n── Analysis Summary ────────────────────────────────────────────")
    print(f"Total images analyzed: {len(df)}")

    # UGC fit issues for Alo Yoga
    ugc_alo = df[(df["source_type"] == "ugc") & (df["brand"] == "alo_yoga")]
    if len(ugc_alo) > 0 and "gemini_fit_appearance" in ugc_alo.columns:
        fit_dist = ugc_alo["gemini_fit_appearance"].value_counts()
        print(f"\nAlo Yoga UGC — fit appearance distribution ({len(ugc_alo)} photos):")
        print(fit_dist.to_string())

    # Return signals
    if "gemini_return_signal" in df.columns:
        return_signals = df[df["source_type"] == "ugc"]["gemini_return_signal"].value_counts()
        print(f"\nUGC return signals:")
        print(return_signals.to_string())

    # Video types
    thumbs = df[df["source_type"] == "thumbnail"]
    if len(thumbs) > 0 and "gemini_video_type" in thumbs.columns:
        vtype = thumbs["gemini_video_type"].value_counts()
        print(f"\nYouTube thumbnail video types ({len(thumbs)} thumbnails):")
        print(vtype.to_string())

    print("────────────────────────────────────────────────────────────────\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-clip", action="store_true",
        help="Skip CLIP embeddings")
    parser.add_argument("--source-type", default=None,
        help="Only analyze images of this source_type (e.g. ugc, thumbnail, catalog)")
    parser.add_argument("--brand", default=None,
        help="Only analyze images of this brand (e.g. alo_yoga)")
    args = parser.parse_args()
    run_analysis(skip_clip=args.skip_clip,
                 filter_source_type=args.source_type,
                 filter_brand=args.brand)
