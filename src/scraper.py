"""
AllRecipes Multimodal Diabetic Meal Dataset Scraper  v4
=======================================================
Research-grade MULTIMODAL MEDICAL MEAL DATASET pipeline for:

  - Glucose spike prediction
  - Diabetic meal risk analysis
  - Multimodal fusion AI (image + nutrition + ingredient NLP + clinical branches)

ARCHITECTURE OVERVIEW
━━━━━━━━━━━━━━━━━━━━━
Each saved sample is one coherent meal with fully aligned modalities:

  IMAGE BRANCH      → image_url, image_path, image_width, image_height, image_format
  NUTRITION BRANCH  → 10 raw fields + 7 per-serving fields + nutrition_source_type
  TEXT BRANCH       → title, description, instructions
  INGREDIENT BRANCH → ingredients (raw), ingredient_count, ingredient_tokens,
                      cleaned_ingredients, main_ingredients
  METADATA BRANCH   → category, cuisine, servings, times, ratings, meal_id
  CLINICAL STUB     → schema reserved for future patient-level fusion fields
                      (HbA1c, fasting_glucose, diabetes_type, age, bmi, etc.)
  RISK LABEL        → risk_score, risk_label (nutrition-derived only, no category)

KEY DESIGN PRINCIPLES (v4)
━━━━━━━━━━━━━━━━━━━━━━━━━━
1.  NO CATEGORY-BASED LABELING.  Labels derive ONLY from per-serving nutrition.
2.  NUTRITION SOURCE DETECTION.  AllRecipes often reports per-serving values
    already.  A heuristic detects whether values are per-serving or whole-recipe
    to prevent double-division.
3.  RAW JSON SAVED.  Every parsed recipe is saved to dataset/raw/meal_xxx.json
    for reproducibility, future relabeling, and auditability.
4.  PILLOW IMAGE VALIDATION.  Images are opened and verified with PIL; corrupted
    or non-image files are rejected; width/height/format are recorded.
5.  INGREDIENT NLP PREPROCESSING.  Quantities, units, and noise tokens are
    stripped to produce clean ingredient vocabulary for NLP encoders.
6.  STRICT CSV SCHEMA.  DictWriter(extrasaction='raise') + per-row validation
    (key set, column count, no nested dicts/lists).  Nested objects are
    serialized to JSON strings automatically.
7.  IMPROVED DEDUPLICATION.  URL + normalized title + image file hash (MD5).
8.  QUALITY FILTERS.  Minimum instruction length, minimum ingredient count,
    and cross-field nutrition plausibility checks.
9.  DATASET DISTRIBUTION REPORT.  Generated at end of run and saved to
    dataset/metadata/dataset_report.json.
10. FUTURE CLINICAL FUSION READY.  Schema is modular; clinical columns are
    documented but kept empty until patient-level data is available.

Output directory layout:
    dataset/
    ├── images/          <- flat image store (label-free filesystem)
    ├── raw/             <- per-recipe raw JSON-LD + parsed fields
    ├── processed/       <- reserved for downstream preprocessing
    ├── metadata/        <- run snapshots + dataset_report.json
    ├── logs/            <- rotating scraper logs
    └── dataset.csv      <- master aligned multimodal CSV
"""

# ===============================================================
# STANDARD LIBRARY IMPORTS
# ===============================================================

import os
import re
import csv
import json
import time
import uuid
import random
import logging
import hashlib
import logging.handlers
from collections import Counter
from urllib.parse import urlparse, quote_plus
from datetime import datetime

# ===============================================================
# THIRD-PARTY IMPORTS
# ===============================================================

import requests
from bs4 import BeautifulSoup

# PIL is optional — gracefully degrade if not installed
try:
    from PIL import Image as PILImage
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

# ===============================================================
# PATH CONFIGURATION
# ===============================================================

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR   = os.path.join(BASE_DIR, "dataset")
IMAGES_DIR    = os.path.join(DATASET_DIR, "images")       # flat — no label subdirs
RAW_DIR       = os.path.join(DATASET_DIR, "raw")          # per-recipe JSON dumps
PROCESSED_DIR = os.path.join(DATASET_DIR, "processed")    # downstream reserved
METADATA_DIR  = os.path.join(DATASET_DIR, "metadata")     # run snapshots + report
LOGS_DIR      = os.path.join(DATASET_DIR, "logs")
CSV_PATH      = os.path.join(DATASET_DIR, "dataset.csv")

# ===============================================================
# SCRAPING CONFIGURATION
# ===============================================================

MAX_RECIPES_PER_TERM = 300   # max URLs collected per search keyword
REQUEST_DELAY_MIN    = 2.0
REQUEST_DELAY_MAX    = 4.5
MAX_PAGES_PER_SEARCH = 20    # Allrecipes returns ~24 results / page
REQUEST_TIMEOUT      = 20
MAX_RETRIES          = 3

# ===============================================================
# NUTRITION SANITY BOUNDS  (per-serving expected ranges)
# Values outside these bounds are flagged or rejected.
# ===============================================================

CALORIE_MIN,  CALORIE_MAX  = 30.0,  3000.0
CARB_MIN,     CARB_MAX     = 0.0,   500.0
PROTEIN_MIN,  PROTEIN_MAX  = 0.0,   200.0
FAT_MIN,      FAT_MAX      = 0.0,   300.0
SERVING_MIN,  SERVING_MAX  = 1,     50

# Heuristic: if calories are above this we assume whole-recipe total.
# A single meal serving rarely exceeds 1200 kcal.
CALORIES_PER_SERVING_MAX_PLAUSIBLE = 1200.0

# ===============================================================
# RISK SCORE CONFIGURATION
# ===============================================================
#
# Formula (per-serving values used):
#   risk_score = carbs_ps * 0.45
#              + sugar_ps * 0.35
#              + calories_ps * 0.10
#              - fiber_ps * 0.15
#              - protein_ps * 0.10
#
# Weakly-supervised nutrition-derived diabetic risk approximation.
# Labels MUST NOT be interpreted as clinical ground truth.
#
RISK_THRESHOLD_SAFE  = 20   # score < 20          -> safe
RISK_THRESHOLD_RISKY = 40   # 20 <= score < 40    -> risky
                             # score >= 40         -> dangerous

# ===============================================================
# QUALITY FILTER THRESHOLDS
# ===============================================================

MIN_INGREDIENT_COUNT  = 2     # reject recipes with fewer ingredients
MIN_INSTRUCTION_CHARS = 30    # reject recipes with very short instructions
MIN_IMAGE_BYTES       = 1024  # reject images smaller than 1 KB

# ===============================================================
# HTTP HEADERS
# ===============================================================

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept":                    "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language":           "en-US,en;q=0.9",
    "Accept-Encoding":           "gzip, deflate, br",
    "Connection":                "keep-alive",
    "Upgrade-Insecure-Requests": "1",
    "Cache-Control":             "max-age=0",
    "Sec-Fetch-Dest":            "document",
    "Sec-Fetch-Mode":            "navigate",
    "Sec-Fetch-Site":            "none",
    "Sec-Fetch-User":            "?1",
}

# ===============================================================
# SEARCH TERMS
# Used ONLY for scraping diversity — NEVER influence labels.
# Each entry: (keyword, optional_fallback_legacy_url)
# ===============================================================

SEARCH_TERMS = [
    # Everyday meals
    ("breakfast recipes",           None),
    ("lunch recipes",               None),
    ("dinner recipes",              None),
    ("snack recipes",               None),
    # Proteins
    ("grilled chicken",             "https://www.allrecipes.com/recipes/201/meat-and-poultry/chicken/"),
    ("salmon recipes",              None),
    ("grilled fish",                None),
    ("beef recipes",                None),
    ("pork recipes",                None),
    # Carb-heavy dishes (intentional diversity — high-risk samples needed)
    ("pasta recipes",               "https://www.allrecipes.com/recipes/95/pasta-and-noodles/"),
    ("rice dishes",                 None),
    ("pizza recipes",               "https://www.allrecipes.com/recipes/362/main-dish/pizza/"),
    ("burger recipes",              "https://www.allrecipes.com/recipes/14586/lunch/sandwiches/burgers/"),
    ("sandwich recipes",            "https://www.allrecipes.com/recipes/139/lunch/sandwiches/"),
    ("taco recipes",                None),
    ("lasagna",                     "https://www.allrecipes.com/recipes/1110/pasta-and-noodles/pasta-by-shape/lasagna/"),
    ("mac and cheese",              None),
    # Vegetables & salads
    ("salad recipes",               "https://www.allrecipes.com/recipes/96/salad/"),
    ("vegetable soup",              None),
    ("vegan recipes",               None),
    # Low-carb / diabetic-conscious
    ("low carb dinner",             None),
    ("keto recipes",                None),
    ("diabetic friendly meal",      None),
    # Soups & stews
    ("soup recipes",                None),
    ("stew recipes",                None),
    # Seafood
    ("seafood recipes",             None),
    ("shrimp recipes",              None),
    # Sweet & desserts (diversity — high-risk samples needed too)
    ("dessert recipes",             "https://www.allrecipes.com/recipes/156/desserts/"),
    ("cake recipes",                "https://www.allrecipes.com/recipes/78/desserts/cakes/"),
    ("chocolate cake",              "https://www.allrecipes.com/recipes/79/desserts/cakes/chocolate-cake/"),
    ("cookie recipes",              None),
    # Beverages / smoothies
    ("smoothie recipes",            None),
    ("beverage recipes",            None),
]

# ===============================================================
# MASTER CSV SCHEMA  (v4)
# ===============================================================
#
# COLUMN ORDER IS FIXED.  DictWriter always uses this exact list.
# Never use positional writes.  All writes are key-based.
#
# CLINICAL FUSION STUB: columns marked [CLINICAL-STUB] are kept empty
# by this scraper.  They exist so the schema is immediately compatible
# with future patient-level data fusion without a schema migration.
#
CSV_COLUMNS = [
    # -- Identity -----------------------------------------------
    "meal_id",
    "recipe_url",

    # -- Image modality -----------------------------------------
    "image_url",
    "image_path",
    "image_width",
    "image_height",
    "image_format",

    # -- Text modality ------------------------------------------
    "title",
    "description",
    "instructions",

    # -- Ingredient modality ------------------------------------
    "ingredients",            # raw pipe-separated string
    "ingredient_count",       # integer count
    "ingredient_tokens",      # JSON list of cleaned tokens
    "cleaned_ingredients",    # pipe-separated cleaned names
    "main_ingredients",       # pipe-separated top ingredients

    # -- Recipe metadata ----------------------------------------
    "category",
    "cuisine",
    "servings",
    "prep_time",
    "cook_time",
    "total_time",
    "ratings",

    # -- Nutrition provenance -----------------------------------
    "nutrition_source_type",  # "per_serving" | "whole_recipe" | "unknown"

    # -- Raw nutrition (as scraped — may already be per-serving) -
    "calories",
    "carbs",
    "protein",
    "fat",
    "sugar",
    "fiber",
    "sodium",
    "cholesterol",
    "saturated_fat",
    "unsaturated_fat",

    # -- Per-serving normalized nutrition -----------------------
    "calories_per_serving",
    "carbs_per_serving",
    "protein_per_serving",
    "fat_per_serving",
    "sugar_per_serving",
    "fiber_per_serving",
    "sodium_per_serving",

    # -- Risk label (derived LAST, after normalization) ---------
    "risk_score",
    "risk_label",

    # -- Clinical fusion stub (empty until patient join) --------
    # [CLINICAL-STUB] Filled downstream when patient records are joined.
    # Do NOT remove these columns — schema must stay stable.
    "patient_id",             # [CLINICAL-STUB]
    "hba1c",                  # [CLINICAL-STUB] HbA1c %
    "fasting_glucose",        # [CLINICAL-STUB] mg/dL
    "diabetes_type",          # [CLINICAL-STUB] type1 | type2 | prediabetes | none
    "age",                    # [CLINICAL-STUB]
    "bmi",                    # [CLINICAL-STUB]
    "insulin_resistance",     # [CLINICAL-STUB] boolean
    "medications",            # [CLINICAL-STUB] pipe-separated medication names
    "glucose_spike_observed", # [CLINICAL-STUB] measured post-meal glucose delta
]

# ===============================================================
# INGREDIENT NLP PREPROCESSING  vocabulary
# ===============================================================

# Cooking units to strip from ingredient strings
_UNITS = {
    "cup", "cups", "tablespoon", "tablespoons", "tbsp", "tbsps",
    "teaspoon", "teaspoons", "tsp", "tsps", "ounce", "ounces", "oz",
    "pound", "pounds", "lb", "lbs", "gram", "grams", "g", "kg",
    "kilogram", "kilograms", "liter", "liters", "l", "ml", "milliliter",
    "milliliters", "pint", "pints", "quart", "quarts", "gallon", "gallons",
    "fluid", "fl", "can", "cans", "package", "packages", "pkg", "box",
    "boxes", "bag", "bags", "jar", "jars", "bottle", "bottles", "bunch",
    "bunches", "head", "heads", "clove", "cloves", "slice", "slices",
    "piece", "pieces", "pinch", "dash", "handful", "sprig", "sprigs",
    "stalk", "stalks", "strip", "strips", "sheet", "sheets",
    "small", "medium", "large", "extra", "thin", "thick", "whole",
    "halved", "chopped", "minced", "diced", "sliced", "grated", "shredded",
    "crushed", "ground", "fresh", "dried", "frozen", "canned", "cooked",
    "raw", "peeled", "seeded", "trimmed", "optional", "or", "to", "taste",
}

# Stopwords for NLP cleaning (cooking context)
_STOPWORDS = {
    "and", "with", "of", "a", "an", "the", "for", "in", "at", "on",
    "as", "if", "it", "its", "is", "are", "into", "about", "more", "less",
    "such", "per",
}

# Basic lemma map (avoids NLTK dependency)
_LEMMA_MAP = {
    "tomatoes": "tomato", "potatoes": "potato", "onions": "onion",
    "carrots": "carrot", "peppers": "pepper", "mushrooms": "mushroom",
    "eggs": "egg", "beans": "bean", "peas": "pea", "olives": "olive",
    "lemons": "lemon", "limes": "lime", "oranges": "orange",
    "apples": "apple", "berries": "berry", "strawberries": "strawberry",
    "blueberries": "blueberry", "raspberries": "raspberry",
    "almonds": "almond", "walnuts": "walnut", "cashews": "cashew",
    "chickpeas": "chickpea", "lentils": "lentil", "noodles": "noodle",
    "herbs": "herb", "spices": "spice", "leaves": "leaf",
    "fillets": "fillet", "steaks": "steak", "cloves": "clove",
    "strips": "strip", "chunks": "chunk", "cubes": "cube",
}

# ===============================================================
# LOGGING
# ===============================================================

def setup_logging():
    """Configure rotating file handler + console handler."""
    os.makedirs(LOGS_DIR, exist_ok=True)
    log_path = os.path.join(LOGS_DIR, "scraper.log")
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"
    )
    fh = logging.handlers.RotatingFileHandler(
        log_path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(fh)
    root.addHandler(ch)


logger = logging.getLogger(__name__)

# ===============================================================
# DIRECTORY SETUP
# ===============================================================

def create_dirs():
    for d in [DATASET_DIR, IMAGES_DIR, RAW_DIR, PROCESSED_DIR,
              METADATA_DIR, LOGS_DIR]:
        os.makedirs(d, exist_ok=True)
    logger.info("Directory structure verified.")

# ===============================================================
# UTILITY FUNCTIONS
# ===============================================================

def delay():
    """Polite random sleep between HTTP requests."""
    time.sleep(random.uniform(REQUEST_DELAY_MIN, REQUEST_DELAY_MAX))


def safe_get(url, retries=MAX_RETRIES, stream=False):
    """
    GET with retry + exponential backoff.
    Returns Response (status 200) or None on permanent failure.
    """
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(
                url, headers=HEADERS, timeout=REQUEST_TIMEOUT,
                stream=stream, allow_redirects=True,
            )
            code = resp.status_code
            if code == 200:
                return resp
            if code == 429:
                wait = 20 * attempt
                logger.warning(f"429 rate-limited — sleeping {wait}s [{url}]")
                time.sleep(wait)
                continue
            if code in (404, 403, 410):
                logger.warning(f"HTTP {code} permanent — skipping: {url}")
                return None
            logger.warning(f"HTTP {code} attempt {attempt}: {url}")
            time.sleep(5 * attempt)
        except requests.exceptions.Timeout:
            logger.warning(f"Timeout attempt {attempt}: {url}")
            time.sleep(6 * attempt)
        except requests.exceptions.ConnectionError as exc:
            logger.warning(f"Connection error attempt {attempt}: {exc}")
            time.sleep(6 * attempt)
        except Exception as exc:
            logger.error(f"Unexpected error: {exc}")
            return None
    logger.error(f"All {retries} retries exhausted: {url}")
    return None


def clean_numeric(value):
    """
    Extract first number from a messy string.
    '448 kcal' -> 448.0  |  '12.5g' -> 12.5  |  None/'' -> None
    """
    if value is None:
        return None
    m = re.search(r"(\d+(?:[.,]\d+)?)", str(value).replace(",", "."))
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def url_to_filename(url, ext=".jpg"):
    """Deterministic filename from URL via MD5 hash."""
    return hashlib.md5(url.encode()).hexdigest() + ext


def image_file_hash(filepath):
    """MD5 of image file bytes — used for content-based deduplication."""
    h = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def is_recipe_url(href):
    """True if href matches Allrecipes individual recipe pattern."""
    return bool(re.match(r"https://www\.allrecipes\.com/recipe/\d+/", href))


def normalise_recipe_url(href):
    """Strip query/fragment, ensure trailing slash."""
    return href.split("?")[0].split("#")[0].rstrip("/") + "/"


def normalise_title(title):
    """Lowercase + collapse whitespace — used as dedup key."""
    return re.sub(r"\s+", " ", str(title).lower().strip())


def generate_meal_id():
    """Short unique ID per sample."""
    return "meal_" + uuid.uuid4().hex[:12]

# ===============================================================
# JSON-LD EXTRACTION
# ===============================================================

def extract_jsonld(soup):
    """
    Find first JSON-LD block where @type == 'Recipe'.
    Handles: plain dict, list, @graph wrapper, @type as list.
    """
    for script in soup.find_all("script", type="application/ld+json"):
        raw = script.string
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            continue

        candidates = []
        if isinstance(data, list):
            candidates = data
        elif