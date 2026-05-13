"""
utils/preprocessing.py
-----------------------
Preprocessing pipeline that EXACTLY replicates notebook preprocessing.

Ground truth from notebooks:
  NB-02: RobustScaler on nutrition (7 features) and clinical (4 continuous features)
  NB-03: ImageNet normalization (Resize 224, ToTensor, Normalize)
  NB-04: Trains on NB-02 scaled nutrition data
  NB-05: Trains on NB-02 scaled clinical data (only 4 continuous cols scaled)
  NB-06: Same preprocessing pipeline

Scaler details (from inspection of saved .pkl files):
  nutrition_scaler → RobustScaler, n_features=7
    center_ = [348, 23, 18, 17, 5, 2, 481]
    scale_  = [239.5, 32, 17, 23, 10, 2, 640]

  clinical_scaler  → RobustScaler, n_features=4
    center_ = [43, 27.32, 5.8, 140]
    scale_  = [35, 6.46, 1.4, 59]
    Applied to: [age, bmi, hbA1c_level, blood_glucose_level]
    (binary / one-hot features are NOT scaled)
"""

import io
import numpy as np
import pickle
from pathlib import Path
from PIL import Image

import torch
from torchvision import transforms

# ── Paths ───────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
CLINICAL_SCALER_PATH  = MODELS_DIR / "clinical"  / "clinical_scaler.pkl"
NUTRITION_SCALER_PATH = MODELS_DIR / "nutrition" / "nutrition_scaler.pkl"

# ── Constants ────────────────────────────────────────────────────────────────
IMAGE_SIZE   = 224
CLASSES      = ["safe", "risky", "dangerous"]
LABEL_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_LABEL = {i: c for i, c in enumerate(CLASSES)}
NUM_CLASSES  = 3

# ── Image Transform (matches val_test_transforms from NB-03 / NB-06) ─────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# ── Feature column definitions ───────────────────────────────────────────────
# NB-04 / NB-06
NUTRITION_FEATURE_NAMES = ["calories", "carbs", "fat", "protein", "sugar", "fiber", "sodium"]
NUT_DIM = 7

# NB-05 / NB-06  (13 features, no 'diabetes' column)
CLINICAL_FEATURE_NAMES = [
    "age", "hypertension", "heart_disease", "bmi",
    "hbA1c_level", "blood_glucose_level",
    "gender_Female", "gender_Male", "gender_Unknown",
    "smoking_history_current", "smoking_history_former",
    "smoking_history_never", "smoking_history_unknown",
]
CLI_DIM = 13

# NB-02: Clinical RobustScaler applies only to 4 continuous features
# Indices within the 13-feature vector: age=0, bmi=3, hbA1c_level=4, blood_glucose_level=5
_CLINICAL_CONTINUOUS_IDX = [0, 3, 4, 5]

# ── Cached scaler loaders ─────────────────────────────────────────────────────
_nutrition_scaler = None
_clinical_scaler  = None


def _load_nutrition_scaler():
    global _nutrition_scaler
    if _nutrition_scaler is None and NUTRITION_SCALER_PATH.exists():
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with open(NUTRITION_SCALER_PATH, "rb") as f:
                    _nutrition_scaler = pickle.load(f)
        except Exception:
            pass
    return _nutrition_scaler


def _load_clinical_scaler():
    global _clinical_scaler
    if _clinical_scaler is None and CLINICAL_SCALER_PATH.exists():
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with open(CLINICAL_SCALER_PATH, "rb") as f:
                    _clinical_scaler = pickle.load(f)
        except Exception:
            pass
    return _clinical_scaler


# ═══════════════════════════════════════════════════════════════════════════════
# Image Preprocessing
# ═══════════════════════════════════════════════════════════════════════════════

def load_and_preprocess_image(source) -> torch.Tensor:
    """
    Load and preprocess image using the EXACT val/test transform from NB-03/NB-06:
      Resize(224, 224) → ToTensor → ImageNet Normalize
    Returns float32 tensor of shape (1, 3, 224, 224).
    """
    if isinstance(source, (str, Path)):
        img = Image.open(source).convert("RGB")
    elif isinstance(source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(source)).convert("RGB")
    elif hasattr(source, "read"):
        img = Image.open(source).convert("RGB")
    elif isinstance(source, Image.Image):
        img = source.convert("RGB")
    else:
        raise TypeError(f"Unsupported image source type: {type(source)}")

    return IMAGE_TRANSFORM(img).unsqueeze(0)  # (1, 3, 224, 224)


def pil_from_source(source) -> Image.Image:
    """Return a PIL image for display from any supported source."""
    if isinstance(source, (str, Path)):
        return Image.open(source).convert("RGB")
    elif isinstance(source, (bytes, bytearray)):
        return Image.open(io.BytesIO(source)).convert("RGB")
    elif hasattr(source, "read"):
        pos = source.tell() if hasattr(source, "tell") else None
        img = Image.open(source).convert("RGB")
        if pos is not None and hasattr(source, "seek"):
            source.seek(pos)
        return img
    elif isinstance(source, Image.Image):
        return source.convert("RGB")
    raise TypeError(f"Unsupported image source type: {type(source)}")


# ═══════════════════════════════════════════════════════════════════════════════
# Nutrition Feature Preprocessing
# ═══════════════════════════════════════════════════════════════════════════════

# RobustScaler fallback (from inspecting nutrition_scaler.pkl)
# Formula: (x - center_) / scale_
_NUT_CENTER = np.array([348.0,  23.0, 18.0, 17.0,  5.0, 2.0, 481.0], dtype=np.float32)
_NUT_SCALE  = np.array([239.5,  32.0, 17.0, 23.0, 10.0, 2.0, 640.0], dtype=np.float32)


def preprocess_nutrition_features(
    calories: float,
    carbs:    float,
    fat:      float,
    protein:  float,
    sugar:    float = 0.0,
    fiber:    float = 0.0,
    sodium:   float = 0.0,
) -> torch.Tensor:
    """
    Scale 7 nutrition features using the trained RobustScaler from NB-02.
    Formula: scaled = (raw - median) / IQR

    The model was trained on RobustScaler-transformed data, so raw inputs
    MUST be scaled before inference. Unscaled inputs → garbage predictions.

    Returns float32 tensor of shape (1, 7).
    """
    import warnings
    raw = np.array([[calories, carbs, fat, protein, sugar, fiber, sodium]], dtype=np.float32)

    scaler = _load_nutrition_scaler()
    if scaler is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scaled = scaler.transform(raw).astype(np.float32)
    else:
        # Fallback: manual RobustScaler using saved statistics
        scaled = ((raw - _NUT_CENTER) / (_NUT_SCALE + 1e-8)).astype(np.float32)

    return torch.tensor(scaled, dtype=torch.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# Clinical Feature Preprocessing
# ═══════════════════════════════════════════════════════════════════════════════

# RobustScaler fallback for the 4 continuous clinical features
# Applies to indices [0, 3, 4, 5] = [age, bmi, hbA1c_level, blood_glucose_level]
_CLI_CENTER = np.array([43.0, 27.32, 5.8,  140.0], dtype=np.float32)
_CLI_SCALE  = np.array([35.0,  6.46, 1.4,   59.0], dtype=np.float32)


def preprocess_clinical_features(
    age:             float,
    bmi:             float,
    hbA1c_level:     float,
    blood_glucose:   float,
    hypertension:    int = 0,
    heart_disease:   int = 0,
    gender:          str = "Male",
    smoking_history: str = "never",
) -> torch.Tensor:
    """
    Build and scale the 13-dim clinical feature vector matching NB-05/NB-06.

    Column order (NB-05 FEATURE_COLUMNS):
      age, hypertension, heart_disease, bmi, hbA1c_level, blood_glucose_level,
      gender_Female, gender_Male, gender_Unknown,
      smoking_history_current, smoking_history_former,
      smoking_history_never, smoking_history_unknown

    Scaling (NB-02 clinical_scaler, RobustScaler on 4 continuous cols):
      Only age, bmi, hbA1c_level, blood_glucose_level are scaled.
      Binary and one-hot features remain as 0/1 floats.

    Returns float32 tensor of shape (1, 13).
    """
    # Gender one-hot
    g = gender.strip().lower()
    gender_female  = 1.0 if g in ("female", "f") else 0.0
    gender_male    = 1.0 if g in ("male", "m")   else 0.0
    gender_unknown = 1.0 if g not in ("male", "m", "female", "f") else 0.0

    # Smoking one-hot
    sh = smoking_history.strip().lower().replace(" ", "_").replace("-", "_")
    smk_current = 1.0 if sh == "current"                       else 0.0
    smk_former  = 1.0 if sh == "former"                        else 0.0
    smk_never   = 1.0 if sh in ("never", "no", "none")         else 0.0
    smk_unknown = 1.0 if sh in ("unknown", "ever", "not_current", "no_info") else 0.0

    # Build raw 13-dim vector
    raw = np.array([[
        float(age),            # 0 → will be scaled
        float(hypertension),   # 1 binary, not scaled
        float(heart_disease),  # 2 binary, not scaled
        float(bmi),            # 3 → will be scaled
        float(hbA1c_level),    # 4 → will be scaled
        float(blood_glucose),  # 5 → will be scaled
        gender_female,         # 6 one-hot
        gender_male,           # 7 one-hot
        gender_unknown,        # 8 one-hot
        smk_current,           # 9 one-hot
        smk_former,            # 10 one-hot
        smk_never,             # 11 one-hot
        smk_unknown,           # 12 one-hot
    ]], dtype=np.float32)

    # Scale only the 4 continuous features using the trained RobustScaler
    import warnings
    scaler = _load_clinical_scaler()
    continuous = raw[:, _CLINICAL_CONTINUOUS_IDX]   # shape (1, 4)

    if scaler is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scaled_continuous = scaler.transform(continuous).astype(np.float32)
    else:
        scaled_continuous = ((continuous - _CLI_CENTER) / (_CLI_SCALE + 1e-8)).astype(np.float32)

    result = raw.copy()
    result[:, _CLINICAL_CONTINUOUS_IDX] = scaled_continuous

    return torch.tensor(result, dtype=torch.float32)


# ── Utility ───────────────────────────────────────────────────────────────────

def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)
