"""
utils/inference.py
------------------
Real PyTorch inference layer on top of the trained notebook models.

Architecture ground truth extracted directly from notebooks:

  NB-03  image_encoder.pth   → ImageEncoder (EfficientNet-B0, output_dim=1280)
                               image_classifier.pth → ImageClassifier
                               (encoder + Dropout(0.35) + Linear(1280, 3))

  NB-04  nutrition_encoder.pth    → NutritionEncoder
                                    Linear(7,64)-BN-GELU-Drop(0.30)
                                    Linear(64,32)-BN-GELU-Drop(0.25)
                                    Linear(32,16)-BN-GELU-Drop(0.20)
                                    output_dim = 16
         nutrition_classifier.pth → NutritionClassifier
                                    (encoder + Linear(16, 3))

  NB-05  clinical_encoder.pth    → ClinicalEncoder
                                    Linear(13,128)-BN-GELU-Drop(0.35)
                                    Linear(128,64)-BN-GELU-Drop(0.30)
                                    Linear(64,32)-BN-GELU-Drop(0.20)
                                    Linear(32,16)-BN-GELU
                                    output_dim = 16
         clinical_classifier.pth → ClinicalClassifier
                                    (encoder + Linear(16, 3))

  NB-06  fusion_model.pth → MultimodalFusionModel
                             image_projection: Linear(1280,32)-BN-GELU-Drop(0.20)
                             fusion_input_dim: 32+16+16 = 64
                             fusion_head: Linear(64,32)-BN-GELU-Drop(0.20) → Linear(32,3)

Preprocessing:
  - Images: Resize(224) → ToTensor → Normalize(ImageNet)
  - Nutrition: raw float32 values, NO scaler
  - Clinical: one-hot encoded, NO scaler, 13 features (no 'diabetes' col)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from torchvision import models
import streamlit as st

from utils.preprocessing import (
    load_and_preprocess_image,
    preprocess_nutrition_features,
    preprocess_clinical_features,
    CLASSES,
    IDX_TO_LABEL,
    NUM_CLASSES,
    NUT_DIM,
    CLI_DIM,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"

IMG_ENCODER_PATH  = MODELS_DIR / "image"     / "image_encoder.pth"
IMG_CLASSIF_PATH  = MODELS_DIR / "image"     / "image_classifier.pth"
NUT_ENCODER_PATH  = MODELS_DIR / "nutrition" / "nutrition_encoder.pth"
NUT_CLASSIF_PATH  = MODELS_DIR / "nutrition" / "nutrition_classifier.pth"
CLI_ENCODER_PATH  = MODELS_DIR / "clinical"  / "clinical_encoder.pth"
CLI_CLASSIF_PATH  = MODELS_DIR / "clinical"  / "clinical_classifier.pth"
FUS_MODEL_PATH    = MODELS_DIR / "fusion"    / "fusion_model.pth"

DEVICE = torch.device("cpu")   # CPU inference — safe for all deployment environments


# ═══════════════════════════════════════════════════════════════════════════════
# Model Architecture Definitions  (EXACT copies from notebooks)
# ═══════════════════════════════════════════════════════════════════════════════

class ImageEncoderNB03(nn.Module):
    """
    NB-03 ImageEncoder: EfficientNet-B0 where backbone layers are
    directly exposed as self.features / self.avgpool (no .backbone wrapper).

    Saved keys in image_encoder.pth and image_classifier.pth:
        encoder.features.0.0.weight, encoder.avgpool.*, etc.
    (No 'encoder.backbone.' prefix — backbone is unrolled into encoder directly)
    """
    def __init__(self):
        super().__init__()
        base = models.efficientnet_b0(weights=None)
        # Expose features and avgpool directly (mirrors NB-03 ImageEncoder structure)
        self.features   = base.features
        self.avgpool    = base.avgpool
        self.output_dim = 1280  # EfficientNet-B0 feature dim

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)   # (B, 1280)
        return x


class ImageClassifier(nn.Module):
    """
    NB-03 full model: ImageEncoderNB03 + head.
    Saved as: image_classifier.pth → model.state_dict()
    Keys: 'encoder.features.*', 'encoder.avgpool.*', 'classifier.1.weight', 'classifier.1.bias'
    head = Sequential(Dropout(0.35), Linear(1280, 3))  → classifier.0 / classifier.1
    """
    def __init__(self):
        super().__init__()
        self.encoder    = ImageEncoderNB03()
        self.classifier = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(self.encoder.output_dim, NUM_CLASSES),
        )

    def forward(self, x):
        return self.classifier(self.encoder(x))


class ImageEncoderNB06(nn.Module):
    """
    NB-06 ImageEncoder: EfficientNet-B0 wrapped as self.backbone.
    Saved keys in fusion_model.pth:
        image_encoder.backbone.features.*, image_encoder.backbone.avgpool.*, etc.
    """
    def __init__(self):
        super().__init__()
        self.backbone = models.efficientnet_b0(weights=None)
        self.backbone.classifier = nn.Identity()
        self.output_dim = 1280

    def forward(self, x):
        return self.backbone(x)


class NutritionEncoder(nn.Module):
    """
    NB-04: NutritionEncoder
    Input: [B, 7]  → Output: [B, 16]
    Activation: GELU  (NOT ReLU — important for weight compatibility)
    """
    def __init__(self, input_dim: int = NUT_DIM):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(0.30),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Dropout(0.25),

            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.output_dim = 16

    def forward(self, x):
        return self.network(x)


class NutritionClassifier(nn.Module):
    """
    NB-04: NutritionClassifier = encoder + Linear(16, 3)
    Saved as: nutrition_classifier.pth → model.state_dict()
    Keys: 'encoder.*', 'classifier.*'
    """
    def __init__(self):
        super().__init__()
        self.encoder    = NutritionEncoder()
        self.classifier = nn.Linear(self.encoder.output_dim, NUM_CLASSES)

    def forward(self, x):
        return self.classifier(self.encoder(x))


class ClinicalEncoder(nn.Module):
    """
    NB-05: ClinicalEncoder
    Input: [B, 13]  → Output: [B, 16]
    No 'diabetes' feature — input_dim is 13, not 14.
    """
    def __init__(self, input_dim: int = CLI_DIM):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.35),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(0.30),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Dropout(0.20),

            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.GELU(),
        )
        self.output_dim = 16

    def forward(self, x):
        return self.network(x)


class ClinicalClassifier(nn.Module):
    """
    NB-05: ClinicalClassifier = encoder + Linear(16, 3)
    Saved as: clinical_classifier.pth → model.state_dict()
    """
    def __init__(self):
        super().__init__()
        self.encoder    = ClinicalEncoder()
        self.classifier = nn.Linear(self.encoder.output_dim, NUM_CLASSES)

    def forward(self, x):
        return self.classifier(self.encoder(x))


class MultimodalFusionModel(nn.Module):
    """
    NB-06: MultimodalFusionModel
    Architecture:
      image_encoder:      ImageEncoderNB06 (backbone wrapper)  → 1280
      image_projection:   Linear(1280,32)-BN-GELU-Drop(0.20)  → 32
      nutrition_encoder:  NutritionEncoder                     → 16
      clinical_encoder:   ClinicalEncoder                      → 16
      fusion input:       32 + 16 + 16 = 64
      fusion_head:        Linear(64,32)-BN-GELU-Drop(0.20) → Linear(32,3)

    Saved keys: image_encoder.backbone.features.*, nutrition_encoder.network.*,
                clinical_encoder.network.*, image_projection.*, fusion_head.*
    """
    def __init__(self):
        super().__init__()
        self.image_encoder     = ImageEncoderNB06()     # uses .backbone wrapper
        self.nutrition_encoder = NutritionEncoder()
        self.clinical_encoder  = ClinicalEncoder()

        self.image_projection = nn.Sequential(
            nn.Linear(self.image_encoder.output_dim, 32),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Dropout(0.20),
        )

        fusion_input_dim = 32 + self.nutrition_encoder.output_dim + self.clinical_encoder.output_dim  # 64
        self.fusion_head = nn.Sequential(
            nn.Linear(fusion_input_dim, 32),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(32, NUM_CLASSES),
        )

    def forward(self, images, nutrition_features, clinical_features):
        img_feats          = self.image_encoder(images)
        img_feats_balanced = self.image_projection(img_feats)
        nutri_feats        = self.nutrition_encoder(nutrition_features)
        clin_feats         = self.clinical_encoder(clinical_features)
        fused              = torch.cat([img_feats_balanced, nutri_feats, clin_feats], dim=1)
        return self.fusion_head(fused)


# ═══════════════════════════════════════════════════════════════════════════════
# Weight Loading Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _safe_load(model: nn.Module, path: Path, name: str, strict: bool = True) -> bool:
    """
    Load a state_dict into model with detailed error reporting.
    Returns True on success, False on failure.
    """
    if not path.exists():
        st.warning(f"Model file not found: `{path.name}` — using random weights for {name}.")
        return False
    try:
        state = torch.load(str(path), map_location=DEVICE, weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=strict)
        if missing:
            st.info(f"{name}: {len(missing)} missing keys (expected for frozen encoders).")
        return True
    except Exception as exc:
        st.error(f"Failed to load {name} from `{path.name}`: {exc}")
        return False


def _load_image_encoder_from_classifier(encoder: ImageEncoderNB03, classif_path: Path) -> bool:
    """
    The image_encoder.pth was saved as model.encoder.state_dict() which contains
    the EfficientNet backbone keys directly (features.*, avgpool.*).
    But we also try loading from the full classifier checkpoint.
    """
    if not classif_path.exists():
        return False
    try:
        full_state = torch.load(str(classif_path), map_location=DEVICE, weights_only=True)
        # Extract encoder sub-module keys
        enc_state = {
            k[len("encoder."):]: v
            for k, v in full_state.items()
            if k.startswith("encoder.")
        }
        if enc_state:
            encoder.load_state_dict(enc_state, strict=False)
            return True
    except Exception:
        pass
    return False


# ═══════════════════════════════════════════════════════════════════════════════
# Cached Model Loaders  (one load per Streamlit session)
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_image_models():
    """
    Load ImageEncoder and ImageClassifier.
    Strategy:
      1. Try loading full classifier from image_classifier.pth
      2. Load encoder weights from image_encoder.pth (backbone keys)
    """
    classifier = ImageClassifier().to(DEVICE)
    loaded_classifier = _safe_load(classifier, IMG_CLASSIF_PATH, "Image Classifier", strict=True)

    if not loaded_classifier:
        # Fallback: load encoder weights separately into standalone encoder
        encoder = ImageEncoder().to(DEVICE)
        # image_encoder.pth contains EfficientNet backbone keys directly
        # (saved via model.encoder.state_dict(), so keys = backbone.features.* etc.)
        if IMG_ENCODER_PATH.exists():
            try:
                enc_state = torch.load(str(IMG_ENCODER_PATH), map_location=DEVICE, weights_only=True)
                # Keys may or may not have 'backbone.' prefix
                first_key = next(iter(enc_state.keys()), "")
                if first_key.startswith("backbone."):
                    encoder.load_state_dict(enc_state, strict=False)
                else:
                    # Keys are bare EfficientNet keys → load into backbone
                    encoder.backbone.load_state_dict(enc_state, strict=False)
            except Exception as e:
                st.warning(f"Image encoder load fallback failed: {e}")
        classifier.encoder = encoder

    classifier.eval()
    return classifier


@st.cache_resource(show_spinner=False)
def load_nutrition_models():
    """
    Load NutritionEncoder and NutritionClassifier.
    nutrition_classifier.pth contains full state_dict with 'encoder.*' and 'classifier.*'.
    nutrition_encoder.pth  contains only encoder weights ('network.*').
    """
    classifier = NutritionClassifier().to(DEVICE)
    loaded = _safe_load(classifier, NUT_CLASSIF_PATH, "Nutrition Classifier", strict=True)

    if not loaded:
        # Try loading encoder alone
        _safe_load(classifier.encoder, NUT_ENCODER_PATH, "Nutrition Encoder", strict=True)

    classifier.eval()
    return classifier


@st.cache_resource(show_spinner=False)
def load_clinical_models():
    """
    Load ClinicalEncoder and ClinicalClassifier.
    clinical_classifier.pth contains full state_dict.
    """
    classifier = ClinicalClassifier().to(DEVICE)
    loaded = _safe_load(classifier, CLI_CLASSIF_PATH, "Clinical Classifier", strict=True)

    if not loaded:
        _safe_load(classifier.encoder, CLI_ENCODER_PATH, "Clinical Encoder", strict=True)

    classifier.eval()
    return classifier


@st.cache_resource(show_spinner=False)
def load_fusion_model():
    """
    Load the full MultimodalFusionModel from fusion_model.pth.
    This single checkpoint contains all sub-module weights including
    frozen encoder weights + trained projection + fusion_head.
    """
    model = MultimodalFusionModel().to(DEVICE)
    _safe_load(model, FUS_MODEL_PATH, "Fusion Model", strict=True)
    model.eval()
    return model


# ═══════════════════════════════════════════════════════════════════════════════
# Result Formatting
# ═══════════════════════════════════════════════════════════════════════════════

def _probs_to_result(probs: np.ndarray) -> dict:
    """
    Convert (3,) probability array to structured result dict.
    Label order: 0=safe, 1=risky, 2=dangerous  (matches notebook LabelEncoder)
    """
    idx = int(np.argmax(probs))
    return {
        "label":      IDX_TO_LABEL[idx],
        "confidence": float(probs[idx]),
        "probs":      {CLASSES[i]: float(probs[i]) for i in range(NUM_CLASSES)},
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Public Inference APIs
# ═══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def predict_from_image(image_source) -> dict:
    """
    Image-only prediction using the NB-03 trained model.

    Pipeline:
      Resize(224,224) → ImageNet normalize → EfficientNet-B0 → Dropout → Linear(1280,3) → Softmax

    Returns: {label, confidence, probs}
    """
    classifier = load_image_models()
    classifier.eval()   # ensure eval mode (disables Dropout, BN uses running stats)

    tensor = load_and_preprocess_image(image_source).to(DEVICE)   # (1, 3, 224, 224)

    logits = classifier(tensor)                                    # (1, 3)
    probs  = F.softmax(logits, dim=1).cpu().numpy()[0]            # (3,)

    return _probs_to_result(probs)


@torch.no_grad()
def predict_from_nutrition(
    calories: float,
    carbs:    float,
    fat:      float,
    protein:  float,
    sugar:    float = 0.0,
    fiber:    float = 0.0,
    sodium:   float = 0.0,
) -> dict:
    """
    Nutrition-only prediction using the NB-04 trained model.

    Pipeline:
      Raw [calories, carbs, fat, protein, sugar, fiber, sodium]
      → NutritionEncoder → Linear(16,3) → Softmax

    Returns: {label, confidence, probs}
    """
    classifier = load_nutrition_models()
    classifier.eval()

    tensor = preprocess_nutrition_features(
        calories, carbs, fat, protein, sugar, fiber, sodium
    ).to(DEVICE)   # (1, 7)

    logits = classifier(tensor)
    probs  = F.softmax(logits, dim=1).cpu().numpy()[0]

    return _probs_to_result(probs)


@torch.no_grad()
def predict_from_clinical(
    age:             float,
    bmi:             float,
    hbA1c_level:     float,
    blood_glucose:   float,
    hypertension:    int = 0,
    heart_disease:   int = 0,
    gender:          str = "Male",
    smoking_history: str = "never",
) -> dict:
    """
    Clinical-only prediction using the NB-05 trained model.

    Pipeline:
      13-dim one-hot encoded vector (NO diabetes col, NO scaler)
      → ClinicalEncoder → Linear(16,3) → Softmax

    Returns: {label, confidence, probs}
    Note: The clinical model predicts patient archetype (A/B/C), mapped to risk.
    """
    classifier = load_clinical_models()
    classifier.eval()

    tensor = preprocess_clinical_features(
        age, bmi, hbA1c_level, blood_glucose,
        hypertension, heart_disease,
        gender, smoking_history,
    ).to(DEVICE)   # (1, 13)

    logits = classifier(tensor)
    probs  = F.softmax(logits, dim=1).cpu().numpy()[0]

    return _probs_to_result(probs)


@torch.no_grad()
def predict_fusion(
    image_source,
    calories:        float,
    carbs:           float,
    fat:             float,
    protein:         float,
    sugar:           float,
    fiber:           float,
    sodium:          float,
    age:             float,
    bmi:             float,
    hbA1c_level:     float,
    blood_glucose:   float,
    hypertension:    int = 0,
    heart_disease:   int = 0,
    gender:          str = "Male",
    smoking_history: str = "never",
) -> dict:
    """
    Multimodal fusion prediction using the NB-06 trained model.

    Pipeline (exact NB-06 forward pass):
      img_feats          = ImageEncoder(image)                  # (1, 1280)
      img_feats_balanced = image_projection(img_feats)          # (1, 32)
      nutri_feats        = NutritionEncoder(nutrition)          # (1, 16)
      clin_feats         = ClinicalEncoder(clinical)            # (1, 16)
      fused              = concat([img_balanced, nutri, clin])  # (1, 64)
      logits             = fusion_head(fused)                   # (1, 3)
      probs              = softmax(logits)

    Also runs each individual classifier to provide the comparison panel.

    Returns: {
        "fusion":    {label, confidence, probs},
        "image":     {label, confidence, probs},
        "nutrition": {label, confidence, probs},
        "clinical":  {label, confidence, probs},
    }
    """
    fusion_model     = load_fusion_model()
    img_classifier   = load_image_models()
    nut_classifier   = load_nutrition_models()
    cli_classifier   = load_clinical_models()

    # Set all to eval mode
    fusion_model.eval()
    img_classifier.eval()
    nut_classifier.eval()
    cli_classifier.eval()

    # Preprocess inputs
    img_tensor = load_and_preprocess_image(image_source).to(DEVICE)   # (1, 3, 224, 224)
    nut_tensor = preprocess_nutrition_features(
        calories, carbs, fat, protein, sugar, fiber, sodium
    ).to(DEVICE)                                                        # (1, 7)
    cli_tensor = preprocess_clinical_features(
        age, bmi, hbA1c_level, blood_glucose,
        hypertension, heart_disease,
        gender, smoking_history,
    ).to(DEVICE)                                                        # (1, 13)

    # ── Fusion prediction (NB-06 forward pass) ────────────────────────────────
    fus_logits = fusion_model(img_tensor, nut_tensor, cli_tensor)
    fus_probs  = F.softmax(fus_logits, dim=1).cpu().numpy()[0]

    # ── Individual predictions (for comparison panel) ─────────────────────────
    img_probs = F.softmax(img_classifier(img_tensor),  dim=1).cpu().numpy()[0]
    nut_probs = F.softmax(nut_classifier(nut_tensor),  dim=1).cpu().numpy()[0]
    cli_probs = F.softmax(cli_classifier(cli_tensor),  dim=1).cpu().numpy()[0]

    return {
        "fusion":    _probs_to_result(fus_probs),
        "image":     _probs_to_result(img_probs),
        "nutrition": _probs_to_result(nut_probs),
        "clinical":  _probs_to_result(cli_probs),
    }
