"""
Export image manifest to a formatted Excel workbook for team RAG development.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent.parent
META_DIR = BASE_DIR / "data" / "metadata"
OUT_FILE = BASE_DIR / "Alo_Yoga_Image_Dataset_RAG_v2.xlsx"

df = pd.read_csv(META_DIR / "image_manifest.csv")

# ── Clean up columns ──────────────────────────────────────────────────────────
# Keep RAG-relevant columns, drop raw CDN URLs
keep_cols = [
    "filename", "source_type", "brand", "local_path",
    "post_url", "yt_url", "caption", "title",
    "hashtag", "query", "likes", "timestamp",
    "product_hint", "scraped_at",
]
keep_cols = [c for c in keep_cols if c in df.columns]
clean = df[keep_cols].copy()

# Friendly labels
clean["brand"] = clean["brand"].str.replace("_", " ").str.title()
clean["source_type"] = clean["source_type"].map({
    "ugc":        "Instagram UGC",
    "thumbnail":  "YouTube Thumbnail",
    "catalog":    "Brand Catalog",
    "benchmark":  "Competitor Catalog",
    "reddit_ugc": "Reddit UGC",
}).fillna(clean["source_type"])

# Merge caption + title into one "text_content" column for RAG
clean["text_content"] = clean["caption"].fillna("") + clean["title"].fillna("")
clean["text_content"] = clean["text_content"].str.strip()

# Merge post_url + yt_url
clean["source_url"] = clean["post_url"].fillna("") + clean["yt_url"].fillna("")

# Final column order for the RAG sheet
rag_cols = [
    "filename", "source_type", "brand",
    "text_content", "hashtag", "query",
    "likes", "timestamp", "source_url", "local_path",
]
rag_cols = [c for c in rag_cols if c in clean.columns]
rag_df = clean[rag_cols].copy()

# ── Summary stats ──────────────────────────────────────────────────────────────
summary_rows = []
for brand, grp in df.groupby("brand"):
    for stype, sg in grp.groupby("source_type"):
        summary_rows.append({
            "Brand": brand.replace("_", " ").title(),
            "Source Type": stype,
            "Image Count": len(sg),
            "Has Caption / Title": int(
                sg["caption"].notna().sum() + sg["title"].notna().sum()
            ),
        })
summary_df = pd.DataFrame(summary_rows)
total_row = pd.DataFrame([{
    "Brand": "TOTAL",
    "Source Type": "",
    "Image Count": len(df),
    "Has Caption / Title": int(df["caption"].notna().sum() + df["title"].notna().sum()),
}])
summary_df = pd.concat([summary_df, total_row], ignore_index=True)

# ── RAG Instructions sheet ─────────────────────────────────────────────────────
instructions = pd.DataFrame({
    "Step": [
        "1. Load images",
        "2. Generate embeddings",
        "3. Store in vector DB",
        "4. Query",
        "5. Gemini analysis (optional)",
    ],
    "What to do": [
        "Read each row's local_path column. Images are in data/images/ sub-folders.",
        "Use CLIP (ViT-B-32) to encode each image → 512-dim vector. Use text_content for text embeddings (SentenceTransformer).",
        "Insert into ChromaDB with metadata: filename, brand, source_type, text_content, source_url.",
        "Encode query text/image with same model. Search by cosine similarity. Return top-K results with metadata.",
        "Run analyze_images.py with a fresh Gemini API key (free tier: 20 calls/day). Adds fit_appearance, return_signal, sentiment columns.",
    ],
    "Key column": [
        "local_path",
        "filename + text_content",
        "All metadata columns",
        "text_content / filename",
        "source_type (use correct prompt per type: ugc, thumbnail, catalog, benchmark)",
    ],
})

# ── Write Excel ────────────────────────────────────────────────────────────────
with pd.ExcelWriter(OUT_FILE, engine="openpyxl") as writer:
    # Sheet 1: Summary
    summary_df.to_excel(writer, sheet_name="Summary", index=False)

    # Sheet 2: All images (RAG-ready)
    rag_df.to_excel(writer, sheet_name="Image Dataset (213 images)", index=False)

    # Sheet 3: UGC only (Alo Yoga) — most relevant for return-friction analysis
    ugc_alo = rag_df[
        (rag_df["source_type"] == "Instagram UGC") &
        (rag_df["brand"] == "Alo Yoga")
    ].copy()
    ugc_alo.to_excel(writer, sheet_name="Alo UGC (key for RAG)", index=False)

    # Sheet 4: Brand catalog (Alo Yoga official product images)
    catalog = rag_df[rag_df["source_type"] == "Brand Catalog"].copy()
    catalog.to_excel(writer, sheet_name="Alo Catalog (846 products)", index=False)

    # Sheet 5: YouTube thumbnails
    thumbs = rag_df[rag_df["source_type"] == "YouTube Thumbnail"].copy()
    thumbs.to_excel(writer, sheet_name="YouTube Thumbnails", index=False)

    # Sheet 6: Instructions
    instructions.to_excel(writer, sheet_name="RAG Build Instructions", index=False)

    # ── Auto-size columns ──
    from openpyxl.utils import get_column_letter
    from openpyxl.styles import Font, PatternFill, Alignment

    for sheet_name in writer.sheets:
        ws = writer.sheets[sheet_name]

        # Header styling
        header_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", wrap_text=True)

        # Column widths
        for col_idx, col in enumerate(ws.columns, 1):
            max_len = max(
                (len(str(cell.value or "")) for cell in col),
                default=10
            )
            ws.column_dimensions[get_column_letter(col_idx)].width = min(max_len + 4, 60)

        # Freeze top row
        ws.freeze_panes = "A2"

print(f"\nExcel saved → {OUT_FILE}")
print(f"Sheets: Summary | Image Dataset (213 images) | Alo UGC (key for RAG) | YouTube Thumbnails | RAG Build Instructions")
