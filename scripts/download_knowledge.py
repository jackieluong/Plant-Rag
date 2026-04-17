"""
scripts/download_knowledge.py
------------------------------
Downloads plant disease fact sheets from Wikipedia's free public API
and saves them as clean .txt files in data/wikipedia/.

No API key required. Wikipedia's API is completely open.

Usage:
    python3 scripts/download_knowledge.py           # download all
    python3 scripts/download_knowledge.py --list    # show what will be downloaded
    python3 scripts/download_knowledge.py --force   # re-download even if file exists

After running, execute:
    python3 main.py --reindex
to embed the new documents into ChromaDB.
"""

import argparse
import json
import re
import time
import urllib.request
import urllib.parse
from pathlib import Path

# ---------------------------------------------------------------------------
# Disease catalogue
# Each entry: ("Wikipedia article title", "local filename prefix")
# Grouped by crop so the knowledge base is easy to audit.
# ---------------------------------------------------------------------------

DISEASE_CATALOGUE = {
    "Tomato": [
        ("Phytophthora infestans",          "tomato_late_blight"),
        ("Alternaria solani",               "tomato_early_blight"),
        ("Septoria lycopersici",            "tomato_septoria_leaf_spot"),
        ("Tomato yellow leaf curl virus",   "tomato_yellow_leaf_curl"),
        ("Tomato mosaic virus",             "tomato_mosaic_virus"),
        ("Xanthomonas vesicatoria",         "tomato_bacterial_spot"),
    ],
    "Potato": [
        ("Phytophthora infestans",          "potato_late_blight"),
        ("Rhizoctonia solani",              "potato_black_scurf"),
        ("Potato virus Y",                  "potato_virus_y"),
    ],
    "Rice": [
        ("Rice blast",                      "rice_blast"),
        ("Rice bacterial blight",           "rice_bacterial_blight"),
        ("Brown spot of rice",              "rice_brown_spot"),
        ("Rice tungro disease",             "rice_tungro"),
    ],
    "Maize / Corn": [
        ("Gray leaf spot of maize",         "maize_gray_leaf_spot"),
        ("Common smut",                     "maize_common_smut"),
        ("Northern corn leaf blight",       "maize_northern_leaf_blight"),
        ("Maize streak virus",              "maize_streak_virus"),
    ],
    "Wheat": [
        ("Puccinia graminis",               "wheat_stem_rust"),
        ("Wheat leaf rust",                 "wheat_leaf_rust"),
        ("Wheat yellow rust",               "wheat_yellow_rust"),
        ("Blumeria graminis",               "wheat_powdery_mildew"),
        ("Fusarium head blight",            "wheat_fusarium_blight"),
    ],
    "Apple": [
        ("Apple scab",                      "apple_scab"),
        ("Botryosphaeria obtusa",           "apple_black_rot"),
        ("Gymnosporangium juniperi-virginianae", "apple_cedar_rust"),
    ],
    "Grape": [
        ("Plasmopara viticola",             "grape_downy_mildew"),
        ("Uncinula necator",                "grape_powdery_mildew"),
        ("Botrytis cinerea",                "grape_gray_mold"),
        ("Guignardia bidwellii",            "grape_black_rot"),
    ],
    "Citrus": [
        ("Citrus greening disease",         "citrus_greening_hlb"),
        ("Citrus canker",                   "citrus_canker"),
        ("Citrus tristeza virus",           "citrus_tristeza"),
    ],
    "General / Cross-crop": [
        ("Powdery mildew",                  "general_powdery_mildew"),
        ("Downy mildew",                    "general_downy_mildew"),
        ("Botrytis cinerea",                "general_gray_mold_botrytis"),
        ("Integrated pest management",      "general_ipm"),
        ("Plant pathology",                 "general_plant_pathology"),
    ],
}

OUTPUT_DIR = Path("data/wikipedia")
WIKI_API   = "https://en.wikipedia.org/w/api.php"
RATE_LIMIT = 1.0   # seconds between requests — be polite to Wikipedia


# ---------------------------------------------------------------------------
# Wikipedia API helpers
# ---------------------------------------------------------------------------

def fetch_article(title: str) -> str | None:
    """
    Fetch the plain-text content of a Wikipedia article via the API.
    Returns None if the article is not found or an error occurs.
    """
    params = {
        "action":      "query",
        "prop":        "extracts",
        "explaintext": "true",     # plain text, no wikitext markup
        "redirects":   "1",        # follow redirects automatically
        "titles":      title,
        "format":      "json",
    }
    url = WIKI_API + "?" + urllib.parse.urlencode(params)

    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "PlantDiseaseRAG/1.0 (educational project)"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(f"  [ERROR] Network error for '{title}': {exc}")
        return None

    pages = data.get("query", {}).get("pages", {})
    page  = next(iter(pages.values()))

    if "missing" in page:
        print(f"  [WARN]  Article not found: '{title}'")
        return None

    return page.get("extract", "").strip()


def clean_text(text: str) -> str:
    """
    Light cleaning of Wikipedia extract:
    - Collapse 3+ consecutive blank lines to 2
    - Remove section headers that are just "== References ==" etc.
    - Strip trailing whitespace per line
    """
    # Remove edit section markers like [edit]
    text = re.sub(r"\[edit\]", "", text)
    # Collapse excess blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Strip trailing spaces per line
    lines = [line.rstrip() for line in text.splitlines()]
    return "\n".join(lines).strip()


def save_article(filename_prefix: str, title: str, content: str) -> Path:
    """Save cleaned article content to data/wikipedia/<prefix>.txt"""
    output_path = OUTPUT_DIR / f"{filename_prefix}.txt"
    header = (
        f"SOURCE: Wikipedia — {title}\n"
        f"URL: https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}\n"
        f"{'=' * 70}\n\n"
    )
    output_path.write_text(header + content, encoding="utf-8")
    return output_path


# ---------------------------------------------------------------------------
# Main download logic
# ---------------------------------------------------------------------------

def download_all(force: bool = False) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total    = sum(len(v) for v in DISEASE_CATALOGUE.values())
    done     = 0
    skipped  = 0
    failed   = 0

    for crop, articles in DISEASE_CATALOGUE.items():
        print(f"\n{'─' * 60}")
        print(f"  Crop: {crop}")
        print(f"{'─' * 60}")

        for wiki_title, filename_prefix in articles:
            out_path = OUTPUT_DIR / f"{filename_prefix}.txt"

            if out_path.exists() and not force:
                print(f"  [SKIP]  {filename_prefix}.txt already exists")
                skipped += 1
                continue

            print(f"  Fetching: {wiki_title} …", end=" ", flush=True)
            content = fetch_article(wiki_title)

            if content is None:
                failed += 1
                print("FAILED")
                continue

            content = clean_text(content)
            saved   = save_article(filename_prefix, wiki_title, content)
            word_count = len(content.split())
            print(f"saved ({word_count:,} words) → {saved.name}")
            done += 1

            time.sleep(RATE_LIMIT)   # respect Wikipedia's servers

    print(f"\n{'=' * 60}")
    print(f"  Done:    {done}/{total}")
    print(f"  Skipped: {skipped} (already exist, use --force to re-download)")
    print(f"  Failed:  {failed}")
    print(f"{'=' * 60}")
    if done > 0:
        print("\nNext step: re-index the knowledge base with:")
        print("  python3 main.py --reindex\n")


def list_catalogue() -> None:
    print("\nPlant Disease Knowledge Catalogue")
    print("=" * 60)
    total = 0
    for crop, articles in DISEASE_CATALOGUE.items():
        print(f"\n{crop}:")
        for wiki_title, filename_prefix in articles:
            out_path = OUTPUT_DIR / f"{filename_prefix}.txt"
            status   = "✓ downloaded" if out_path.exists() else "○ not downloaded"
            print(f"  [{status}]  {wiki_title}")
            total += 1
    print(f"\nTotal: {total} articles")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download plant disease fact sheets from Wikipedia"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all articles in the catalogue without downloading",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the file already exists",
    )
    args = parser.parse_args()

    if args.list:
        list_catalogue()
    else:
        download_all(force=args.force)
